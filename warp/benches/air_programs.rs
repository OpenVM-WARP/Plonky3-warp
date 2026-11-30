//! End-to-end comparison of independent WHIR and terminal WARP proofs of the
//! same N traces. `P3_AIR_BENCH_HEIGHTS` selects `program:log_height` pairs;
//! see `scripts/run_air_programs_bench.sh` for the other knobs.

use std::env;
use std::fs::{File, OpenOptions, create_dir_all, read_to_string};
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_challenger::{CanObserve, DuplexChallenger, FieldChallenger};
use p3_circuit::test_utils::{FibonacciAir, generate_trace_rows as fibonacci_trace};
use p3_commit::Mmcs;
use p3_dft::Radix2DFTSmallBatch;
use p3_field::extension::BinomialExtensionField;
use p3_field::{Field, PrimeCharacteristicRing, TwoAdicField};
use p3_keccak_air::{KeccakAir, NUM_ROUNDS};
use p3_koala_bear::{
    GenericPoseidon2LinearLayersKoalaBear, KOALABEAR_POSEIDON2_RC_16_EXTERNAL_FINAL,
    KOALABEAR_POSEIDON2_RC_16_EXTERNAL_INITIAL, KOALABEAR_POSEIDON2_RC_16_INTERNAL, KoalaBear,
    Poseidon2KoalaBear, default_koalabear_poseidon2_16,
};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::current_num_threads;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_poseidon2_air::{Poseidon2Air, RoundConstants};
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use p3_warp::relation::air::PesatAir;
use p3_warp::relation::{AirPesat, BundledPesat};
use p3_warp::sumcheck::SumcheckProof;
use p3_warp::terminal::{
    AirRowReduction, AirTerminalFinalizer, AirTerminalProof, TerminalRootError, TerminalRootSystem,
    WarpTerminalConfig, WarpTerminalProof, WarpTerminalSystem, air_row_reduction_prove,
    air_row_reduction_verify, message_claim_residual, message_claim_weights, prove_claim_reduction,
    verify_claim_reduction,
};
use p3_warp::{AccumulatorInstance, ReedSolomonCode, WarpParams};
use p3_whir::parameters::{
    FoldingFactor, ProtocolParameters, SecurityAssumption, SumcheckStrategy,
};
use p3_whir::pcs::WhirPcs;
use p3_whir::pcs::proof::WhirProof;
use p3_whir::sumcheck::SumcheckData;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;
use serde_json::{Value, json};

const LOG_INV_RATE: usize = 1;
const FOLDING_FACTOR: usize = 4;
const DIGEST_ELEMS: usize = 8;
const PROGRAMS: &str = "boolean,fibonacci,poseidon2,keccak";
const HEIGHTS: &str = "boolean:12,fibonacci:12,poseidon2:10,keccak:5";
const INPUT_SEED: u64 = 0x00B0_01EA;

type F = KoalaBear;
type EF = BinomialExtensionField<F, 4>;
type Perm = Poseidon2KoalaBear<16>;
type Packed = <F as Field>::Packing;
type Hash = PaddingFreeSponge<Perm, 16, 8, DIGEST_ELEMS>;
type Compress = TruncatedPermutation<Perm, 2, DIGEST_ELEMS, 16>;
type Tree = MerkleTreeMmcs<Packed, Packed, Hash, Compress, 2, DIGEST_ELEMS>;
type Commitment = <Tree as Mmcs<F>>::Commitment;
type Challenger = DuplexChallenger<F, Perm, 16, 8>;
type Dft = Radix2DFTSmallBatch<F>;
type Pcs = WhirPcs<EF, F, Tree, Challenger, Dft, DIGEST_ELEMS>;
type Finalizer<'a, A> = AirTerminalFinalizer<'a, F, EF, A, Tree, Challenger, Dft, DIGEST_ELEMS>;
type Warp<'a, A> =
    WarpTerminalSystem<'a, F, EF, Tree, Challenger, Dft, DIGEST_ELEMS, Finalizer<'a, A>>;
type ChainProof = WarpTerminalProof<F, EF, Tree, AirTerminalProof<F, EF, Tree>>;
type Instance = AccumulatorInstance<EF, Commitment>;
type PoseidonAir = Poseidon2Air<F, GenericPoseidon2LinearLayersKoalaBear, 16, 3, 0, 4, 20>;

struct BooleanAir;

impl<T> BaseAir<T> for BooleanAir {
    fn width(&self) -> usize {
        1
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }
}

impl<AB: AirBuilder> Air<AB> for BooleanAir {
    fn eval(&self, builder: &mut AB) {
        let x = builder.main().current_slice()[0];
        builder.assert_bool(x);
    }
}

fn challenger() -> Challenger {
    Challenger::new(default_koalabear_poseidon2_16())
}

fn make_pcs(log_vars: usize, security_level: usize) -> (Pcs, Tree) {
    let perm = default_koalabear_poseidon2_16();
    let mmcs = Tree::new(Hash::new(perm.clone()), Compress::new(perm), 0);
    let params = ProtocolParameters {
        security_level,
        pow_bits: 0,
        round_log_inv_rates: vec![],
        folding_factor: FoldingFactor::Constant(FOLDING_FACTOR),
        soundness_type: SecurityAssumption::JohnsonBound,
        starting_log_inv_rate: LOG_INV_RATE,
    };
    (
        Pcs::new(
            log_vars,
            params,
            Dft::default(),
            SumcheckStrategy::Svo,
            mmcs.clone(),
        ),
        mmcs,
    )
}

fn warp_config(pcs: &Pcs, security_level: usize) -> WarpTerminalConfig {
    let delta_acc = pcs.initial_proximity_delta();
    let t = WarpTerminalConfig::checked_min_shift_queries_for(security_level, delta_acc)
        .expect("attainable WARP shift security");
    let s = (t + 2).next_power_of_two() - t - 1;
    WarpTerminalConfig::new(WarpParams::new(s, t), delta_acc)
}

#[derive(Serialize)]
struct IndependentProof {
    commitment: Commitment,
    row_sumcheck: SumcheckProof<EF>,
    column_evals: Vec<EF>,
    column_next_evals: Vec<EF>,
    opening: Opening,
}

// The independent lane has only message claims and keeps its original wire shape.
#[derive(Serialize)]
struct Opening {
    sumcheck: SumcheckData<F, EF>,
    residual_eval: EF,
    whir: WhirProof<F, EF, Tree>,
}

fn bind_statement<A: PesatAir<F, EF>>(
    ch: &mut Challenger,
    pesat: &AirPesat<F, EF, A>,
    public: &[F],
) -> Result<(), TerminalRootError> {
    if public.len() != pesat.num_public_values() {
        return Err(TerminalRootError::ExplicitInstances(
            "AIR public-value count",
        ));
    }
    let tag = b"p3-warp/bench/independent-whir-air/v1";
    ch.observe(F::from_usize(tag.len()));
    for &byte in tag {
        ch.observe(F::from_u8(byte));
    }
    let description = pesat.description();
    ch.observe(F::from_usize(description.len()));
    for byte in description {
        ch.observe(F::from_u8(byte));
    }
    ch.observe(F::from_usize(pesat.log_height()));
    ch.observe(F::from_usize(pesat.width()));
    ch.observe(F::from_usize(pesat.num_constraints()));
    ch.observe(F::from_usize(pesat.preprocessed_width()));
    ch.observe_slice(pesat.preprocessed_columns());
    ch.observe(F::from_usize(pesat.num_periodic_columns()));
    ch.observe_slice(pesat.periodic_columns());
    ch.observe(F::from_usize(public.len()));
    ch.observe_slice(public);
    Ok(())
}

fn sample_air_point<A: PesatAir<F, EF>>(
    ch: &mut Challenger,
    pesat: &AirPesat<F, EF, A>,
) -> Vec<EF> {
    (0..pesat.log_height() + pesat.log_constraints_per_row())
        .map(|_| ch.sample_algebra_element())
        .collect()
}

#[derive(Clone, Copy)]
enum Claim {
    Satisfied,
    // Only the untimed negative check uses a nonzero eta; the verifier always uses zero.
    ActualSum,
}

const INDEPENDENT_PROVE: [&str; 4] = [
    "commit_ns",
    "row_reduction_ns",
    "claim_reduction_ns",
    "open_ns",
];
const INDEPENDENT_VERIFY: [&str; 4] = [
    "verify_parse_commitment_ns",
    "verify_row_reduction_ns",
    "verify_claim_reduction_ns",
    "verify_open_ns",
];
const WARP_PROVE: [&str; 2] = ["accumulation_prove_ns", "terminal_prove_ns"];
const WARP_VERIFY: [&str; 2] = ["step_replay_verify_ns", "terminal_verify_ns"];

fn prove_independent<A: PesatAir<F, EF>>(
    pcs: &Pcs,
    pesat: &AirPesat<F, EF, A>,
    witness: &[F],
    public: &[F],
    claim: Claim,
) -> Result<(IndependentProof, [Duration; 4]), TerminalRootError> {
    let start = Instant::now();
    let mut ch = challenger();
    bind_statement(&mut ch, pesat, public)?;
    // commit_deferred also absorbs the PCS configuration and commitment.
    let (commitment, data) = pcs.commit_deferred(RowMajorMatrix::new(witness.to_vec(), 1), &mut ch);
    let commit = start.elapsed();

    let start = Instant::now();
    let beta = sample_air_point(&mut ch, pesat);
    let (beta_row, beta_con) = beta.split_at(pesat.log_height());
    // z = (x, w), with only the AIR public values in x.
    let mut z = Vec::with_capacity(public.len() + witness.len());
    z.extend(public.iter().chain(witness).copied().map(EF::from));
    let (public, message) = z.split_at(public.len());
    let eta = match claim {
        Claim::Satisfied => EF::ZERO,
        Claim::ActualSum => {
            let eq = Poly::new_from_point(&beta, EF::ONE);
            let eta = pesat.evaluate_bundled(eq.as_slice(), &z);
            assert_ne!(eta, EF::ZERO, "the corrupted trace must violate the AIR");
            eta
        }
    };
    let AirRowReduction {
        row_sumcheck,
        column_evals,
        column_next_evals,
        claims,
    } = air_row_reduction_prove(pesat, beta_row, beta_con, public, eta, message, &mut ch)?;
    let row = start.elapsed();

    let start = Instant::now();
    let (sumcheck, point, residual_eval) = prove_claim_reduction(
        &mut ch,
        message,
        &claims,
        None,
        |p| message_claim_weights(p).ok_or(TerminalRootError::Shape("expected a message claim")),
        true,
    )?;
    drop(z);
    let reduce = start.elapsed();

    let start = Instant::now();
    let (opened, whir) = pcs.open_deferred(data, &[vec![Point::new(point)]], &mut ch);
    if opened.first().and_then(|values| values.first()) != Some(&residual_eval) {
        return Err(TerminalRootError::Residual);
    }
    let open = start.elapsed();
    Ok((
        IndependentProof {
            commitment,
            row_sumcheck,
            column_evals,
            column_next_evals,
            opening: Opening {
                sumcheck,
                residual_eval,
                whir,
            },
        },
        [commit, row, reduce, open],
    ))
}

fn verify_independent<A: PesatAir<F, EF>>(
    pcs: &Pcs,
    pesat: &AirPesat<F, EF, A>,
    public: &[F],
    proof: &IndependentProof,
) -> Result<[Duration; 4], TerminalRootError> {
    let start = Instant::now();
    let mut ch = challenger();
    bind_statement(&mut ch, pesat, public)?;
    let parsed = pcs.parse_initial_commitment(&proof.commitment, &proof.opening.whir, &mut ch)?;
    let commit = start.elapsed();

    let start = Instant::now();
    let beta = sample_air_point(&mut ch, pesat);
    let (beta_row, beta_con) = beta.split_at(pesat.log_height());
    let public: Vec<_> = public.iter().copied().map(EF::from).collect();
    let claims = air_row_reduction_verify(
        pesat,
        beta_row,
        beta_con,
        &public,
        EF::ZERO,
        &proof.row_sumcheck,
        &proof.column_evals,
        &proof.column_next_evals,
        &mut ch,
    )?;
    let row = start.elapsed();

    let start = Instant::now();
    let Opening {
        sumcheck,
        residual_eval,
        whir,
    } = &proof.opening;
    let point = verify_claim_reduction(
        &mut ch,
        &claims,
        None,
        pesat.shape().log_witness,
        sumcheck,
        *residual_eval,
        |p, r| {
            message_claim_residual(p, r).ok_or(TerminalRootError::Shape("expected a message claim"))
        },
    )?;
    let reduce = start.elapsed();

    let start = Instant::now();
    pcs.verify_deferred_after_commitment(&parsed, &[vec![(point, *residual_eval)]], whir, &mut ch)?;
    Ok([commit, row, reduce, start.elapsed()])
}

struct Batch {
    witnesses: Vec<Vec<F>>,
    public: Vec<Vec<F>>,
}

/// One batch per step; both lanes read these very same witnesses.
fn prove_independent_batch<A: PesatAir<F, EF>>(
    pcs: &Pcs,
    pesat: &AirPesat<F, EF, A>,
    batches: &[Batch],
    n: usize,
) -> Result<(Vec<IndependentProof>, [Duration; 4]), TerminalRootError> {
    let mut proofs = Vec::with_capacity(n);
    let mut phases = [Duration::ZERO; 4];
    for batch in batches {
        for (witness, public) in batch.witnesses.iter().zip(&batch.public) {
            let (proof, times) = prove_independent(pcs, pesat, witness, public, Claim::Satisfied)?;
            proofs.push(proof);
            for (total, time) in phases.iter_mut().zip(times) {
                *total += time;
            }
        }
    }
    Ok((proofs, phases))
}

fn verify_independent_batch<A: PesatAir<F, EF>>(
    pcs: &Pcs,
    pesat: &AirPesat<F, EF, A>,
    expected: &[Vec<Vec<F>>],
    proofs: &[IndependentProof],
) -> Result<[Duration; 4], TerminalRootError> {
    if proofs.len() != expected.iter().map(Vec::len).sum::<usize>() {
        return Err(TerminalRootError::Shape("independent proof count"));
    }
    let mut phases = [Duration::ZERO; 4];
    for (public, proof) in expected.iter().flatten().zip(proofs) {
        let times = verify_independent(pcs, pesat, public, proof)?;
        for (total, time) in phases.iter_mut().zip(times) {
            *total += time;
        }
    }
    Ok(phases)
}

fn prove_warp<A: PesatAir<F, EF>>(
    warp: &Warp<'_, A>,
    batches: &[Batch],
) -> Result<((Instance, ChainProof), [Duration; 2]), TerminalRootError> {
    let start = Instant::now();
    let base = challenger();
    let mut current = None;
    let mut steps = Vec::with_capacity(batches.len());
    for batch in batches {
        let (next, step) = warp.accumulate(&base, &batch.witnesses, &batch.public, current)?;
        current = Some(next);
        steps.push(step);
    }
    let last = current.ok_or(TerminalRootError::Shape("empty WARP chain"))?;
    let accumulation = start.elapsed();

    let start = Instant::now();
    let instance = last.instance.clone();
    let terminal = warp.finalizer().prove(&mut base.clone(), last)?;
    Ok((
        (instance, WarpTerminalProof { steps, terminal }),
        [accumulation, start.elapsed()],
    ))
}

fn verify_warp<A: PesatAir<F, EF>>(
    warp: &Warp<'_, A>,
    (instance, proof): &(Instance, ChainProof),
    expected: &[Vec<Vec<F>>],
) -> Result<[Duration; 2], TerminalRootError> {
    let start = Instant::now();
    if proof.steps.len() != expected.len()
        || proof
            .steps
            .iter()
            .zip(expected)
            .any(|(step, x)| step.num_fresh != x.len())
    {
        return Err(TerminalRootError::Shape(
            "WARP chain does not match expected fresh counts",
        ));
    }
    // The same two phases as WarpTerminalSystem::verify, timed separately.
    let base = challenger();
    let replayed = warp.verify_steps(&base, &proof.steps, expected)?;
    let replay = start.elapsed();

    let start = Instant::now();
    warp.finalizer()
        .verify(&mut base.clone(), &replayed, &proof.terminal)?;
    if &replayed != instance {
        return Err(TerminalRootError::Shape(
            "terminal instance does not match step replay",
        ));
    }
    Ok([replay, start.elapsed()])
}

/// Exercise the actual verifiers before timing. One WARP step, and one
/// independent proof of its first trace, suffice to exercise each relation.
fn check_inputs<A: PesatAir<F, EF>>(
    pcs: &Pcs,
    pesat: &AirPesat<F, EF, A>,
    warp: &Warp<'_, A>,
    batch: &mut Batch,
    program: &str,
    bad_column: usize,
) {
    let (independent, _) = prove_independent(
        pcs,
        pesat,
        &batch.witnesses[0],
        &batch.public[0],
        Claim::Satisfied,
    )
    .expect("honest independent prover");
    verify_independent(pcs, pesat, &batch.public[0], &independent)
        .expect("honest independent proof");
    let mut expected = [batch.public.clone()];
    let witnesses = std::slice::from_ref(&batch.witnesses);
    let (instance, chain) = warp
        .prove(&challenger(), witnesses, &expected)
        .expect("honest WARP prover");
    assert_eq!(
        warp.verify(&challenger(), &chain, &expected)
            .expect("honest WARP proof"),
        instance,
    );
    if program == "fibonacci" {
        expected[0][0][2] += F::ONE;
        assert!(
            verify_independent(pcs, pesat, &expected[0][0], &independent).is_err(),
            "independent verifier accepted wrong Fibonacci public values",
        );
        assert!(
            matches!(
                warp.verify(&challenger(), &chain, &expected),
                Err(TerminalRootError::ExplicitInstances(_)),
            ),
            "WARP verifier did not reject wrong Fibonacci public values",
        );
        expected[0][0][2] -= F::ONE;
    }
    drop((independent, chain));

    // Row 1 of the selected column is on an actual constraint in each AIR.
    let cell = bad_column * pesat.height() + 1;
    let saved = batch.witnesses[0][cell];
    batch.witnesses[0][cell] = if program == "boolean" {
        F::TWO
    } else {
        saved + F::ONE
    };
    let (forged, _) = prove_independent(
        pcs,
        pesat,
        &batch.witnesses[0],
        &batch.public[0],
        Claim::ActualSum,
    )
    .expect("independent prover running on the actual nonzero sum");
    assert!(
        matches!(
            verify_independent(pcs, pesat, &batch.public[0], &forged),
            Err(TerminalRootError::FinalizerSumcheck(_)),
        ),
        "independent verifier did not reject the corrupted trace's row sumcheck",
    );
    drop(forged);
    let witnesses = std::slice::from_ref(&batch.witnesses);
    let (_, forged) = warp
        .prove(&challenger(), witnesses, &expected)
        .expect("WARP prover still emits an accumulation proof for the corrupted trace");
    assert!(
        matches!(
            warp.verify(&challenger(), &forged, &expected),
            Err(TerminalRootError::Step { step: 0, .. }),
        ),
        "WARP replay did not reject the corrupted trace",
    );
    batch.witnesses[0][cell] = saved;
}

fn median_ns(times: impl Iterator<Item = Duration>) -> u128 {
    let mut ns: Vec<_> = times.map(|time| time.as_nanos()).collect();
    ns.sort_unstable();
    (ns[(ns.len() - 1) / 2] + ns[ns.len() / 2]) / 2
}

struct Samples<const PHASES: usize> {
    prove: Vec<(Duration, [Duration; PHASES])>,
    verify: Vec<(Duration, [Duration; PHASES])>,
}

impl<const PHASES: usize> Samples<PHASES> {
    fn new(iterations: usize) -> Self {
        Self {
            prove: Vec::with_capacity(iterations),
            verify: Vec::with_capacity(iterations),
        }
    }

    fn add_times(
        &self,
        row: &mut Value,
        prove_names: [&str; PHASES],
        verify_names: [&str; PHASES],
    ) {
        row["prove_ns"] = json!(median_ns(self.prove.iter().map(|sample| sample.0)));
        row["verify_ns"] = json!(median_ns(self.verify.iter().map(|sample| sample.0)));
        for (i, (prove, verify)) in prove_names.into_iter().zip(verify_names).enumerate() {
            row[prove] = json!(median_ns(self.prove.iter().map(|sample| sample.1[i])));
            row[verify] = json!(median_ns(self.verify.iter().map(|sample| sample.1[i])));
        }
    }
}

fn peak_rss_kib() -> Option<usize> {
    let status = read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn serialized_bytes<T: Serialize>(proof: &T) -> usize {
    postcard::to_stdvec(proof)
        .expect("serialize benchmark proof")
        .len()
}

struct Settings {
    arity: usize,
    counts: Vec<usize>,
    security: usize,
    iterations: usize,
    warmup: usize,
    output: Option<File>,
}

fn emit(output: Option<&mut File>, row: &Value) -> io::Result<()> {
    eprintln!("{row}");
    if let Some(output) = output {
        writeln!(output, "{row}")?;
    }
    Ok(())
}

fn benchmark<A: PesatAir<F, EF>>(
    settings: &mut Settings,
    program: &str,
    log_height: usize,
    air: A,
    bad_column: usize,
    make_trace: impl Fn(usize, &mut SmallRng) -> (RowMajorMatrix<F>, Vec<F>),
) -> io::Result<()> {
    let num_public_values = air.num_public_values();
    let pesat = AirPesat::new(
        air,
        log_height,
        num_public_values,
        format!("p3-warp/air-programs/{program}/v1").into_bytes(),
    )
    .expect("valid AIR PESAT shape");
    let log_vars = pesat.shape().log_witness;
    assert!(
        log_height >= 1 && log_vars >= FOLDING_FACTOR,
        "{program}:{log_height}: message too short for folding factor {FOLDING_FACTOR}",
    );
    assert!(
        log_vars + LOG_INV_RATE <= F::TWO_ADICITY,
        "{program}:{log_height}: codeword exceeds KoalaBear two-adicity",
    );
    let (pcs, mmcs) = make_pcs(log_vars, settings.security);
    let code = ReedSolomonCode::new_whir_boolean(
        log_vars,
        LOG_INV_RATE,
        pcs.initial_folding_factor(),
        Dft::default(),
    );
    let config = warp_config(&pcs, settings.security);
    let mle_delegation = match env::var("P3_WARP_MLE_DELEGATION").as_deref() {
        Ok("0") => false,
        Ok("1") | Err(env::VarError::NotPresent) => true,
        _ => panic!("P3_WARP_MLE_DELEGATION must be 0 or 1"),
    };
    let finalizer = AirTerminalFinalizer::new(
        TerminalRootSystem::new(&pcs, &code).with_mle_delegation(mle_delegation),
        &pesat,
    );
    let warp = WarpTerminalSystem::with_finalizer(&mmcs, &pcs, &code, finalizer, config);
    let arity = settings.arity;
    let mut checked = false;

    for &n in &settings.counts {
        if n < arity || !(n - arity).is_multiple_of(arity - 1) {
            eprintln!("skip {program}:{log_height} N={n}: invalid WARP N for arity {arity}");
            continue;
        }
        eprintln!(
            "== {program}:{log_height} N={n} ({} columns, {} constraints per row)",
            pesat.width(),
            pesat.num_constraints(),
        );
        let step_count = 1 + (n - arity) / (arity - 1);
        let mut batches = Vec::with_capacity(step_count);
        let mut index = 0_u64;
        for step in 0..step_count {
            let fresh = if step == 0 { arity } else { arity - 1 };
            let mut witnesses = Vec::with_capacity(fresh);
            let mut public = Vec::with_capacity(fresh);
            for _ in 0..fresh {
                // Mirror the upstream air_aggregation example's seed and generator.
                let seed = INPUT_SEED ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                let mut rng = SmallRng::seed_from_u64(seed);
                let (trace, x) = make_trace(pesat.height(), &mut rng);
                witnesses.push(
                    pesat
                        .witness_from_trace(&trace)
                        .expect("generated trace shape"),
                );
                public.push(x);
                index += 1;
            }
            batches.push(Batch { witnesses, public });
        }
        if !checked {
            check_inputs(&pcs, &pesat, &warp, &mut batches[0], program, bad_column);
            checked = true;
        }
        let mut independent_times = Samples::new(settings.iterations);
        let mut warp_times = Samples::new(settings.iterations);
        let (mut last_independent, mut last_warp) = (None, None);
        let samples = settings.iterations + settings.warmup;

        for sample in 0..samples {
            let measured = sample >= settings.warmup;
            let independent_first = sample % 2 == 0;
            for independent in [independent_first, !independent_first] {
                if independent {
                    drop(last_independent.take());
                    let start = Instant::now();
                    let (proofs, phases) = prove_independent_batch(&pcs, &pesat, &batches, n)
                        .expect("prove independent AIR batch");
                    if measured {
                        independent_times.prove.push((start.elapsed(), phases));
                    }
                    last_independent = Some(proofs);
                } else {
                    drop(last_warp.take());
                    let start = Instant::now();
                    let (bundle, phases) =
                        prove_warp(&warp, &batches).expect("prove WARP AIR chain");
                    if measured {
                        warp_times.prove.push((start.elapsed(), phases));
                    }
                    last_warp = Some(bundle);
                }
            }
        }
        let expected: Vec<_> = batches.into_iter().map(|batch| batch.public).collect();
        let independent = last_independent.expect("independent proofs");
        let chain = last_warp.expect("WARP proof");
        for sample in 0..samples {
            let measured = sample >= settings.warmup;
            let independent_first = sample % 2 == 0;
            for independent_lane in [independent_first, !independent_first] {
                let start = Instant::now();
                if independent_lane {
                    let phases = verify_independent_batch(&pcs, &pesat, &expected, &independent)
                        .expect("verify independent AIR batch");
                    if measured {
                        independent_times.verify.push((start.elapsed(), phases));
                    }
                } else {
                    let phases =
                        verify_warp(&warp, &chain, &expected).expect("verify WARP AIR chain");
                    if measured {
                        warp_times.verify.push((start.elapsed(), phases));
                    }
                }
            }
        }

        let common = json!({
            "program": program, "log_height": log_height, "n": n, "field": "KoalaBear",
            "security_level": settings.security, "threads": current_num_threads(),
            "samples": settings.iterations, "warmup": settings.warmup,
            "trace_width": pesat.width(), "log_width": pesat.log_width(),
            "num_constraints": pesat.num_constraints(), "pesat_degree": pesat.witness_degree(),
            "row_degree": pesat.row_degree(), "num_public_values": num_public_values,
            "log_inv_rate": LOG_INV_RATE, "folding_factor": FOLDING_FACTOR,
            "whir_soundness": "JohnsonBound", "pow_bits": 0,
            // Process-wide cumulative high-water mark, not a per-lane measurement.
            "peak_rss_kib": peak_rss_kib(),
        });
        let mut ind_row = common.clone();
        ind_row["lane"] = json!("independent_whir_air");
        ind_row["proof_bytes"] = json!(serialized_bytes(&independent));
        independent_times.add_times(&mut ind_row, INDEPENDENT_PROVE, INDEPENDENT_VERIFY);
        emit(settings.output.as_mut(), &ind_row)?;

        let mut warp_row = common;
        warp_row["lane"] = json!("warp_terminal_air");
        warp_row["proof_bytes"] = json!(serialized_bytes(&chain));
        warp_row["terminal_root_proof_bytes"] = json!(serialized_bytes(&chain.1.terminal.opening));
        warp_row["mle_delegation"] = json!(mle_delegation);
        warp_row["steps"] = json!(step_count);
        warp_row["arity"] = json!(arity);
        warp_row["s"] = json!(config.params.num_ood);
        warp_row["t"] = json!(config.params.num_shift_queries);
        warp_times.add_times(&mut warp_row, WARP_PROVE, WARP_VERIFY);
        emit(settings.output.as_mut(), &warp_row)?;
    }
    Ok(())
}

fn usize_env(name: &str, default: usize) -> usize {
    env::var(name).map_or(default, |v| {
        v.parse()
            .unwrap_or_else(|_| panic!("{name} must be an unsigned integer"))
    })
}

fn main() -> io::Result<()> {
    let programs = env::var("P3_AIR_BENCH_PROGRAMS").unwrap_or_else(|_| PROGRAMS.into());
    let selected: Vec<_> = programs.split(',').map(str::trim).collect();
    assert!(
        selected
            .iter()
            .all(|name| PROGRAMS.split(',').any(|p| p == *name)),
        "unknown program in P3_AIR_BENCH_PROGRAMS",
    );
    let heights = env::var("P3_AIR_BENCH_HEIGHTS").unwrap_or_else(|_| HEIGHTS.into());
    let counts = env::var("P3_AIR_BENCH_N").unwrap_or_else(|_| "8".into());
    let mut settings = Settings {
        arity: usize_env("P3_WARP_ARITY", 8),
        counts: counts
            .split(',')
            .map(|n| {
                n.trim()
                    .parse()
                    .expect("P3_AIR_BENCH_N: comma-separated instance counts")
            })
            .collect(),
        security: usize_env("P3_WHIR_SECURITY_LEVEL", 32),
        iterations: usize_env("P3_AIR_BENCH_ITERS", 5),
        warmup: usize_env("P3_AIR_BENCH_WARMUP", 1),
        output: None,
    };
    assert!(
        settings.arity >= 2 && settings.arity.is_power_of_two(),
        "P3_WARP_ARITY must be a power of two >= 2",
    );
    assert!(
        settings.security > 0,
        "WHIR security level must be positive"
    );
    assert!(
        settings.iterations > 0,
        "benchmark samples must be positive"
    );
    if let Some(path) = env::var_os("P3_AIR_BENCH_JSON").filter(|p| !p.is_empty()) {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
        if let Some(parent) = path.parent() {
            create_dir_all(parent)?;
        }
        settings.output = Some(OpenOptions::new().create(true).append(true).open(path)?);
    }

    for point in heights.split(',').map(str::trim) {
        let (program, h) = point
            .split_once(':')
            .expect("P3_AIR_BENCH_HEIGHTS: expected program:log_height pairs");
        assert!(
            PROGRAMS.split(',').any(|p| p == program),
            "unknown AIR program {program}",
        );
        if !selected.contains(&program) {
            continue;
        }
        let h: usize = h
            .parse()
            .expect("P3_AIR_BENCH_HEIGHTS: log_height must be an unsigned integer");
        assert!(
            h < F::TWO_ADICITY,
            "{program}:{h}: trace height exceeds PCS domain"
        );
        match program {
            "boolean" => benchmark(&mut settings, program, h, BooleanAir, 0, |rows, rng| {
                let values = (0..rows)
                    .map(|_| F::from_u32(rng.random::<u32>() & 1))
                    .collect();
                (RowMajorMatrix::new(values, 1), vec![])
            })?,
            "fibonacci" => benchmark(
                &mut settings,
                program,
                h,
                FibonacciAir {},
                0,
                |rows, rng| {
                    let (a, b) = (
                        u64::from(rng.random::<u32>()),
                        u64::from(rng.random::<u32>()),
                    );
                    let trace = fibonacci_trace::<F>(a, b, rows);
                    let x = trace.values[2 * rows - 1];
                    (trace, vec![F::from_u64(a), F::from_u64(b), x])
                },
            )?,
            "poseidon2" => {
                let constants = RoundConstants::new(
                    KOALABEAR_POSEIDON2_RC_16_EXTERNAL_INITIAL,
                    KOALABEAR_POSEIDON2_RC_16_INTERNAL,
                    KOALABEAR_POSEIDON2_RC_16_EXTERNAL_FINAL,
                );
                let air = PoseidonAir::new(constants.clone());
                benchmark(&mut settings, program, h, air, 3, |rows, rng| {
                    let inputs = (0..rows)
                        .map(|_| std::array::from_fn(|_| F::from_u64(rng.random::<u64>())))
                        .collect();
                    let trace = p3_poseidon2_air::generate_trace_rows::<
                        F,
                        GenericPoseidon2LinearLayersKoalaBear,
                        16,
                        3,
                        0,
                        4,
                        20,
                    >(inputs, &constants, 0);
                    (trace, vec![])
                })?;
            }
            "keccak" => {
                assert!(h >= 5, "Keccak needs log_height >= 5");
                benchmark(&mut settings, program, h, KeccakAir {}, 5, |rows, rng| {
                    let inputs = (0..rows / NUM_ROUNDS)
                        .map(|_| std::array::from_fn(|_| rng.random::<u64>()))
                        .collect();
                    (p3_keccak_air::generate_trace_rows(inputs, 0), vec![])
                })?;
            }
            _ => unreachable!("validated program"),
        }
    }
    Ok(())
}
