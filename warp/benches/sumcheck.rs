//! Kernel-style WARP benchmark mirroring `whir/benches/sumcheck.rs`.
//!
//! This is intentionally a Plonky3-native benchmark. It answers a smaller question:
//!
//! ```text
//! How does native WARP accumulation/finalization scale against N independent
//! WHIR sumcheck kernels on synthetic multilinear data?
//! ```
//!
//! The `n_whir_*` lanes measure only the WHIR sumcheck kernel. The
//! `n_whir_commit_*` lanes add WHIR's own PCS commitment phase first, including
//! transpose/pad, DFT-based Reed-Solomon encoding, and Merkle commitment.
//!
//! The recursive-WHIR comparison builds one circuit that verifies the native
//! `p3_whir::pcs::WhirProof` objects produced by the WHIR lane, then proves
//! that verifier trace with a WHIR-native table proof. WARP is not part of that
//! recursive circuit; it remains the separate accumulation pipeline being
//! compared against recursive aggregation.
//!
//! The legacy three-way mode's independent lane proves evaluation claims at
//! random points, not Booleanity, so it is not the same statement as the WARP lane;
//! its in-fork recursive lane is experimental.
//!
//! `P3_WARP_PESAT_COMPARE=1` runs the like-for-like Boolean comparison instead: for
//! each `(P3_WARP_SUMCHECK_K, P3_WARP_SUMCHECK_N)` it proves "every witness is
//! Boolean" with N independent WHIR proofs (`independent_whir_boolean`: commit,
//! degree-3 Boolean sumcheck, one WHIR opening each) and with the WARP terminal lane
//! (`warp_terminal`) on identical witnesses, and appends one JSON row per lane to
//! `P3_WARP_PESAT_JSON`. Sampling uses `P3_WARP_WHIR_ROOT_COMPARE_ITERS` and
//! `P3_WARP_WHIR_ROOT_COMPARE_WARMUP`; the mode needs no recursive feature.
//!
//! The WARP lane runs `p3_warp::WarpTerminalSystem` over KoalaBear: each step
//! accumulates fresh Boolean codewords (stacked `rt_0` commitment, twin-constraint
//! and batching sumchecks, accumulator committed in WHIR's first-round layout) with
//! every shift query authenticated by a Merkle path, and one terminal WHIR proof
//! decides the final accumulator. The code is WHIR's own encoding by default;
//! `P3_WARP_RS_LAYOUT=systematic` selects the paper's systematic variant, and
//! `P3_WARP_MLE_DELEGATION=0` disables codeword-MLE delegation (on by default).
//! `P3_WHIR_SECURITY_LEVEL`, `P3_WARP_SHIFT_QUERIES`, `P3_WARP_OOD` set the shift-query and
//! out-of-domain counts.
//!
//! Publication-grade three-way comparison runs should be generated through:
//!
//! ```bash
//! CARGO_PROFILE_BENCH_DEBUG=1 \
//! RUSTFLAGS="-C force-frame-pointers=yes" \
//! scripts/run_recursive_whir_warp_bench.sh
//! ```
//!
//! The runner records independent WHIR, recursive WHIR, and WARP lanes,
//! metadata, low-noise headline rows with
//! `P3_WHIR_RECURSIVE_COMPARE_ITERS >= 5` and
//! `P3_WHIR_RECURSIVE_COMPARE_WARMUP >= 1`, phase-instrumented attribution
//! rows, WARP arity sweep rows, raw JSONL, logs, and generated figures.
//!
//! Minimal recursive WHIR outer-proof profiler smoke recipe:
//!
//! ```bash
//! CARGO_PROFILE_BENCH_DEBUG=1 \
//! RUSTFLAGS="-C force-frame-pointers=yes" \
//! P3_WHIR_RECURSIVE_COMPARE=1 \
//! P3_WHIR_SOUNDNESS=ld \
//! P3_WHIR_RECURSIVE_PHASES=1 \
//! P3_WHIR_NATIVE_PHASES=1 \
//! P3_WHIR_RECURSIVE_COMPARE_ITERS=1 \
//! P3_WHIR_RECURSIVE_COMPARE_WARMUP=0 \
//! P3_WARP_SUMCHECK_K=2 \
//! P3_WARP_SUMCHECK_N=4 \
//! P3_WARP_ARITY=2 \
//! samply record -- cargo bench -p p3-warp --features recursive-parallel --bench sumcheck
//! ```
//!
//! Linux `perf` fallback:
//!
//! ```bash
//! CARGO_PROFILE_BENCH_DEBUG=1 \
//! RUSTFLAGS="-C force-frame-pointers=yes" \
//! P3_WHIR_RECURSIVE_COMPARE=1 \
//! P3_WHIR_SOUNDNESS=ld \
//! P3_WHIR_RECURSIVE_PHASES=1 \
//! P3_WHIR_NATIVE_PHASES=1 \
//! P3_WHIR_RECURSIVE_COMPARE_ITERS=1 \
//! P3_WHIR_RECURSIVE_COMPARE_WARMUP=0 \
//! P3_WARP_SUMCHECK_K=2 \
//! P3_WARP_SUMCHECK_N=4 \
//! P3_WARP_ARITY=2 \
//! perf record -g -- cargo bench -p p3-warp --features recursive-parallel --bench sumcheck
//! ```
//!
//! This file exists so we can inspect the algebraic kernels without pulling in
//! a full zkVM stack.

use std::env;
use std::fs::{File, OpenOptions, create_dir_all};
use std::hint::black_box;
use std::io::{self, Write};
use std::time::{Duration, Instant};
use std::vec::Vec;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use p3_challenger::{
    CanObserve, CanSample, CanSampleBits, CanSampleUniformBits, DuplexChallenger, FieldChallenger,
    GrindingChallenger, ResamplingError,
};
use p3_circuit::CircuitBuilder;
use p3_circuit::ops::{Poseidon2Config, generate_poseidon2_trace, generate_recompose_trace};
use p3_circuit_prover::{
    WhirNativeCircuitError, WhirNativeCircuitOptions, WhirNativeCircuitProof,
    WhirNativeLocalConstraintKind, prove_whir_native_circuit, verify_whir_native_circuit_proof,
    whir_native_expected_table_metadata,
};
use p3_dft::Radix2DFTSmallBatch;
use p3_field::extension::BinomialExtensionField;
use p3_field::{BasedVectorSpace, ExtensionField, Field, PrimeCharacteristicRing, TwoAdicField};
use p3_koala_bear::{KoalaBear, Poseidon2KoalaBear, default_koalabear_poseidon2_16};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::current_num_threads;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_poseidon2_circuit_air::KoalaBearD4Width16;
use p3_recursion::CircuitChallenger;
use p3_recursion::pcs::fri::{MerkleCapTargets, RecValMmcs};
use p3_recursion::pcs::set_whir_mmcs_private_data;
use p3_recursion::pcs::whir::{
    WhirProofVerificationInput, WhirProofVerificationTargets, verify_native_whir_proof_circuit,
};
use p3_symmetric::{MerkleCap, PaddingFreeSponge, Permutation, TruncatedPermutation};
use p3_warp::sumcheck::{SumcheckProof, verify_sumcheck};
use p3_warp::terminal::boolean_sumcheck;
use p3_warp::{
    AccumulatorInstance, BooleanPesat, BooleanTerminalFinalizer, ReedSolomonCode,
    TerminalRootSystem, WarpParams, WarpTerminalConfig, WarpTerminalProof, WarpTerminalSystem,
};
use p3_whir::fiat_shamir::domain_separator::DomainSeparator;
use p3_whir::parameters::{
    FoldingFactor, ProtocolParameters, SecurityAssumption, SumcheckStrategy, WhirConfig,
};
use p3_whir::pcs::WhirPcs;
use p3_whir::pcs::proof::{QueryOpening, WhirProof};
use p3_whir::sumcheck::SumcheckData;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use serde::Serialize;

type F = KoalaBear;
type EF = BinomialExtensionField<F, 4>;
type Perm = Poseidon2KoalaBear<16>;
type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;
type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;
type PackedF = <F as Field>::Packing;
type MyMmcs = MerkleTreeMmcs<PackedF, PackedF, MyHash, MyCompress, 2, 8>;
type MyChallenger = DuplexChallenger<F, Perm, 16, 8>;
type MyDft = Radix2DFTSmallBatch<F>;
type MyWhirConfig = WhirConfig<EF, F, MyChallenger>;
type MyWhirProof = WhirProof<F, EF, MyMmcs>;
type MyWhirNativeCircuitProof = WhirNativeCircuitProof<F, EF, MyMmcs>;
type MyCommitment = MerkleCap<F, [F; WHIR_DIGEST_ELEMS]>;
type MyWhirPcs = WhirPcs<EF, F, MyMmcs, BenchChallenger, MyDft, WHIR_DIGEST_ELEMS>;
type RecursiveWhirMmcs = RecValMmcs<F, WHIR_DIGEST_ELEMS, MyHash, MyCompress>;
type RecursiveWhirCommitment = MerkleCapTargets<F, WHIR_DIGEST_ELEMS>;
type RecursiveWhirInput = WhirProofVerificationInput<F, EF, MyMmcs, MyCommitment>;
type RecursiveWhirTargets =
    WhirProofVerificationTargets<F, EF, RecursiveWhirCommitment, RecursiveWhirMmcs>;
const LOG_INV_RATE: usize = 1;
const DEFAULT_SECURITY_LEVEL: usize = 32;
const DEFAULT_WARP_FRESH_PER_STEP: usize = 4;
const DEFAULT_WHIR_FOLDING_FACTOR: usize = 4;
const WHIR_CONSTRAINTS: usize = 4;
const WHIR_DIGEST_ELEMS: usize = 8;
const DEFAULT_NUM_VARIABLES: &[usize] = &[14, 16, 18];
const DEFAULT_N_VALUES: &[usize] = &[4, 7, 13];
const DEFAULT_WHIR_NATIVE_OUTER_OPENINGS: usize = 2;

type NativeBenchPesat = BooleanPesat<F, EF>;

#[derive(Clone)]
struct InitialStatement<F, EF>
where
    F: Field,
    EF: ExtensionField<F>,
{
    poly: Poly<F>,
    points: Vec<Point<EF>>,
    folding_factor: usize,
    mode: SumcheckStrategy,
}

impl<F, EF> InitialStatement<F, EF>
where
    F: Field,
    EF: ExtensionField<F>,
{
    fn new(poly: Poly<F>, folding_factor: usize, mode: SumcheckStrategy) -> Self {
        Self {
            poly,
            points: Vec::new(),
            folding_factor,
            mode,
        }
    }

    fn evaluate(&mut self, point: &Point<EF>) -> EF {
        let value = self.poly.eval_base(point);
        self.points.push(point.clone());
        value
    }

    fn num_variables(&self) -> usize {
        self.poly.num_variables()
    }
}

fn malicious_test_mode() -> bool {
    env::var("P3_WHIR_RECURSIVE_MALICIOUS_TESTS").as_deref() == Ok("1")
}

struct WarpKernelFixture {
    mmcs: MyMmcs,
    pcs: MyWhirPcs,
    code: ReedSolomonCode<F, MyDft>,
    pesat: NativeBenchPesat,
    layout: WarpRsLayout,
    security: WarpSecurity,
}

fn make_permutation() -> Perm {
    default_koalabear_poseidon2_16()
}

fn make_challenger() -> MyChallenger {
    MyChallenger::new(make_permutation())
}

#[derive(Clone)]
struct BenchChallenger(MyChallenger);

impl BenchChallenger {
    fn new() -> Self {
        Self(make_challenger())
    }
}

impl CanObserve<F> for BenchChallenger {
    fn observe(&mut self, value: F) {
        self.0.observe(value);
    }
}

impl CanObserve<MyCommitment> for BenchChallenger {
    fn observe(&mut self, value: MyCommitment) {
        self.0.observe(value);
    }
}

impl CanObserve<Vec<MyCommitment>> for BenchChallenger {
    fn observe(&mut self, value: Vec<MyCommitment>) {
        for commitment in value {
            self.0.observe(commitment);
        }
    }
}

impl CanSample<F> for BenchChallenger {
    fn sample(&mut self) -> F {
        self.0.sample()
    }
}

impl CanSampleBits<usize> for BenchChallenger {
    fn sample_bits(&mut self, bits: usize) -> usize {
        self.0.sample_bits(bits)
    }
}

impl CanSampleUniformBits<F> for BenchChallenger {
    fn sample_uniform_bits<const RESAMPLE: bool>(
        &mut self,
        bits: usize,
    ) -> Result<usize, ResamplingError> {
        self.0.sample_uniform_bits::<RESAMPLE>(bits)
    }
}

impl FieldChallenger<F> for BenchChallenger {}

impl GrindingChallenger for BenchChallenger {
    type Witness = F;

    fn grind(&mut self, bits: usize) -> Self::Witness {
        self.0.grind(bits)
    }
}

fn make_warp_fixture(num_variables: usize) -> WarpKernelFixture {
    let perm = make_permutation();
    let mmcs = MyMmcs::new(MyHash::new(perm.clone()), MyCompress::new(perm.clone()), 0);
    let dft = MyDft::default();
    let pcs = make_whir_pcs_for_num_vars(&mmcs, num_variables);
    let pesat = BooleanPesat::new(num_variables, b"BooleanPesat/warp-sumcheck-bench".to_vec());
    let layout = warp_rs_layout();
    let code = match layout {
        WarpRsLayout::WhirBoolean => ReedSolomonCode::<F, MyDft>::new_whir_boolean(
            num_variables,
            LOG_INV_RATE,
            pcs.initial_folding_factor(),
            dft,
        ),
        WarpRsLayout::Systematic => {
            ReedSolomonCode::<F, MyDft>::new_systematic(num_variables, LOG_INV_RATE, dft)
        }
    };
    let security = warp_security(pcs.initial_proximity_delta());
    WarpKernelFixture {
        mmcs,
        pcs,
        code,
        pesat,
        layout,
        security,
    }
}

fn whir_security_level() -> usize {
    let level = parse_usize_env("P3_WHIR_SECURITY_LEVEL", DEFAULT_SECURITY_LEVEL);
    assert!(level > 0, "P3_WHIR_SECURITY_LEVEL must be non-zero");
    level
}

fn warp_fresh_per_step() -> usize {
    let default = if malicious_test_mode() {
        2
    } else {
        DEFAULT_WARP_FRESH_PER_STEP
    };
    let arity = parse_usize_env("P3_WARP_ARITY", default);
    assert!(
        arity >= 2 && arity.is_power_of_two(),
        "P3_WARP_ARITY must be a power of two >= 2"
    );
    arity
}

fn whir_folding_factor() -> usize {
    let factor = parse_usize_env("P3_WARP_WHIR_FOLDING_FACTOR", DEFAULT_WHIR_FOLDING_FACTOR);
    assert!(factor > 0, "P3_WARP_WHIR_FOLDING_FACTOR must be non-zero");
    factor
}

fn whir_soundness_type() -> SecurityAssumption {
    match env::var("P3_WHIR_SOUNDNESS") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "ld" | "list" | "list-decoding" | "list_decoding" | "johnson"
            | "johnson-bound" | "johnson_bound" | "jb" => SecurityAssumption::JohnsonBound,
            "ud" | "unique" | "unique-decoding" | "unique_decoding" => {
                SecurityAssumption::UniqueDecoding
            }
            other => {
                panic!("P3_WHIR_SOUNDNESS must be `ld`/`johnson` or `ud`/`unique`, got `{other}`")
            }
        },
        Err(_) => SecurityAssumption::JohnsonBound,
    }
}

fn whir_soundness_label(soundness: SecurityAssumption) -> &'static str {
    match soundness {
        SecurityAssumption::UniqueDecoding => "UniqueDecoding",
        SecurityAssumption::JohnsonBound => "JohnsonBound",
        SecurityAssumption::CapacityBound => "CapacityBound",
    }
}

fn effective_whir_folding_factor(num_variables: usize) -> usize {
    let configured = whir_folding_factor().min(num_variables.max(1));
    let required_for_two_adicity = (num_variables + LOG_INV_RATE).saturating_sub(F::TWO_ADICITY);
    configured
        .max(required_for_two_adicity)
        .min(num_variables.max(1))
}

fn effective_whir_rest_folding_factor(num_variables: usize) -> usize {
    let configured = whir_folding_factor().min(num_variables.max(1));
    let required_for_two_adicity =
        (num_variables + LOG_INV_RATE).saturating_sub(F::TWO_ADICITY + 1);
    configured
        .max(required_for_two_adicity)
        .min(num_variables.max(1))
}

fn whir_folding_strategy(num_variables: usize) -> FoldingFactor {
    let first = effective_whir_folding_factor(num_variables);
    let rest = effective_whir_rest_folding_factor(num_variables);
    if first == rest {
        FoldingFactor::Constant(rest)
    } else {
        FoldingFactor::ConstantFromSecondRound(first, rest)
    }
}

#[derive(Clone, Copy, Debug)]
struct WhirRoundShape {
    rounds: usize,
    final_sumcheck_rounds: usize,
    final_queries: usize,
}

fn whir_round_shape(mmcs: &MyMmcs, num_variables: usize) -> WhirRoundShape {
    let config = WhirConfig::<EF, F, MyChallenger>::new(
        num_variables,
        make_whir_protocol_params(mmcs, num_variables),
    )
    .expect("valid WHIR config");
    WhirRoundShape {
        rounds: config.n_rounds(),
        final_sumcheck_rounds: config.final_sumcheck_rounds,
        final_queries: config.final_queries,
    }
}

fn make_whir_protocol_params(_mmcs: &MyMmcs, num_variables: usize) -> ProtocolParameters {
    ProtocolParameters {
        security_level: whir_security_level(),
        pow_bits: 0,
        round_log_inv_rates: vec![],
        folding_factor: whir_folding_strategy(num_variables),
        soundness_type: whir_soundness_type(),
        starting_log_inv_rate: LOG_INV_RATE,
    }
}

fn make_whir_config(mmcs: &MyMmcs, num_variables: usize) -> MyWhirConfig {
    WhirConfig::new(
        num_variables,
        make_whir_protocol_params(mmcs, num_variables),
    )
    .expect("valid WHIR config")
}

fn make_whir_domain_separator(config: &MyWhirConfig) -> DomainSeparator<EF, F> {
    let mut ds = DomainSeparator::new(Vec::new());
    ds.commit_statement::<MyChallenger, WHIR_DIGEST_ELEMS>(config);
    ds.add_whir_proof::<MyChallenger, WHIR_DIGEST_ELEMS>(config);
    ds
}

fn make_whir_statement(
    num_variables: usize,
    folding_factor: usize,
    num_constraints: usize,
    mode: SumcheckStrategy,
    seed: u64,
) -> InitialStatement<F, EF> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let poly = Poly::new((0..1 << num_variables).map(|_| rng.random()).collect());
    let mut stmt = InitialStatement::<F, EF>::new(poly, folding_factor, mode);
    for _ in 0..num_constraints {
        let point = Point::<EF>::rand(&mut rng, num_variables);
        let _ = stmt.evaluate(&point);
    }
    stmt
}

fn make_whir_statements(
    num_variables: usize,
    n: usize,
    mode: SumcheckStrategy,
) -> Vec<InitialStatement<F, EF>> {
    (0..n)
        .map(|i| {
            make_whir_statement(
                num_variables,
                effective_whir_folding_factor(num_variables),
                WHIR_CONSTRAINTS,
                mode,
                0x5750_0000 ^ ((num_variables as u64) << 16) ^ i as u64,
            )
        })
        .collect()
}

fn prove_n_whir_sumchecks(statements: &[InitialStatement<F, EF>]) {
    for statement in statements {
        let mut data = SumcheckData::default();
        let mut challenger = make_challenger();
        let mut rng = SmallRng::seed_from_u64(
            0x5c0c_0000
                ^ statement.num_variables() as u64
                ^ ((statement.points.len() as u64) << 32),
        );
        for _ in 0..statement.folding_factor {
            let c0: EF = rng.random();
            let c_inf: EF = rng.random();
            let _ = black_box(data.observe_and_sample::<_, F>(&mut challenger, c0, c_inf, 0));
        }
        black_box(statement.mode);
        black_box(data);
    }
}

fn prove_n_whir_commit_sumchecks(
    config: &MyWhirConfig,
    protocol_params: &ProtocolParameters,
    statements: &[InitialStatement<F, EF>],
) {
    for statement_template in statements {
        let mut challenger = make_challenger();
        make_whir_domain_separator(config).observe_domain_separator(&mut challenger);
        black_box(protocol_params);
        black_box(config);
        let mut data = SumcheckData::default();
        let mut rng = SmallRng::seed_from_u64(
            0x5c0c_c000
                ^ statement_template.num_variables() as u64
                ^ ((statement_template.points.len() as u64) << 32),
        );
        for _ in 0..statement_template.folding_factor {
            let c0: EF = rng.random();
            let c_inf: EF = rng.random();
            let _ = black_box(data.observe_and_sample::<_, F>(&mut challenger, c0, c_inf, 0));
        }
        black_box(statement_template.mode);
        black_box(data);
    }
}

fn make_boolean_witness(seed: u64, num_variables: usize) -> Vec<F> {
    let mut rng = SmallRng::seed_from_u64(seed);
    (0..1 << num_variables)
        .map(|_| F::from_u64(rng.random::<u64>() & 1))
        .collect()
}

fn make_boolean_witnesses(num_variables: usize, n: usize) -> Vec<Vec<F>> {
    (0..n)
        .map(|i| {
            make_boolean_witness(
                0xAACC_0000 ^ ((num_variables as u64) << 16) ^ i as u64,
                num_variables,
            )
        })
        .collect()
}

fn step_plan(n: usize, fresh_per_step: usize) -> Vec<usize> {
    assert!(n >= fresh_per_step, "need at least one WARP step");
    assert!(
        (n - fresh_per_step) % (fresh_per_step - 1) == 0,
        "n must be ell + k * (ell - 1)"
    );
    let mut plan = vec![fresh_per_step];
    let mut remaining = n - fresh_per_step;
    while remaining > 0 {
        plan.push(fresh_per_step - 1);
        remaining -= fresh_per_step - 1;
    }
    plan
}

fn step_witness_groups(witnesses: &[Vec<F>], fresh_per_step: usize) -> Vec<Vec<Vec<F>>> {
    let mut groups = Vec::new();
    let mut start = 0;
    for fresh_count in step_plan(witnesses.len(), fresh_per_step) {
        let end = start + fresh_count;
        groups.push(witnesses[start..end].to_vec());
        start = end;
    }
    groups
}

fn make_whir_pcs_for_num_vars(mmcs: &MyMmcs, num_variables: usize) -> MyWhirPcs {
    WhirPcs::new(
        num_variables,
        make_whir_protocol_params(mmcs, num_variables),
        MyDft::default(),
        SumcheckStrategy::Svo,
        mmcs.clone(),
    )
}

fn whir_native_circuit_options() -> WhirNativeCircuitOptions {
    let default_openings = if malicious_test_mode() {
        1
    } else {
        DEFAULT_WHIR_NATIVE_OUTER_OPENINGS
    };
    WhirNativeCircuitOptions {
        openings_per_table: parse_usize_env("P3_WHIR_RECURSIVE_OUTER_OPENINGS", default_openings)
            .max(1),
        min_num_variables: whir_folding_factor().max(4),
        // The other lanes' provers do not self-verify; only malicious-test mode keeps it.
        verify_after_prove: malicious_test_mode(),
    }
}

fn eval_bench_poseidon2(config: Poseidon2Config, input: &[EF]) -> Option<Vec<EF>> {
    let perm = make_permutation();
    match config {
        Poseidon2Config::KoalaBearD4Width16 => {
            if input.len() != config.width_ext() {
                return None;
            }
            let mut base_input = [F::ZERO; 16];
            for (i, ext_elem) in input.iter().enumerate() {
                let coeffs = ext_elem.as_basis_coefficients_slice();
                base_input[i * config.d()..(i + 1) * config.d()].copy_from_slice(coeffs);
            }
            let base_output = perm.permute(base_input);
            Some(
                (0..config.width_ext())
                    .map(|i| {
                        EF::from_basis_coefficients_slice(
                            &base_output[i * config.d()..(i + 1) * config.d()],
                        )
                        .expect(
                            "Poseidon2 output coefficients must reconstruct an extension element",
                        )
                    })
                    .collect(),
            )
        }
        _ => None,
    }
}

#[allow(dead_code)]
struct WhirFullBundle {
    commitments: Vec<MyCommitment>,
    claims: Vec<Vec<(Point<EF>, EF)>>,
    proofs: Vec<MyWhirProof>,
}

fn whir_full_bundle_bytes(bundle: &WhirFullBundle) -> usize {
    postcard::to_stdvec(&(&bundle.commitments, &bundle.proofs))
        .expect("serialize WHIR full bundle")
        .len()
}

#[allow(dead_code)]
fn make_whir_opening_points(num_variables: usize, proof_index: usize) -> Vec<Point<EF>> {
    let mut rng =
        SmallRng::seed_from_u64(0x5750_4655 ^ ((num_variables as u64) << 16) ^ proof_index as u64);
    (0..WHIR_CONSTRAINTS)
        .map(|_| Point::expand_from_univariate(rng.random(), num_variables))
        .collect()
}

#[allow(dead_code)]
fn build_n_whir_full_pcs(fixture: &WarpKernelFixture, witnesses: &[Vec<F>]) -> WhirFullBundle {
    let num_variables = fixture.code.log_msg_len();
    let pcs = make_whir_pcs_for_num_vars(&fixture.mmcs, num_variables);
    let mut commitments = Vec::with_capacity(witnesses.len());
    let mut claims = Vec::with_capacity(witnesses.len());
    let mut proofs = Vec::with_capacity(witnesses.len());

    for (i, witness) in witnesses.iter().enumerate() {
        let opening_points = make_whir_opening_points(num_variables, i);
        let mut challenger = BenchChallenger::new();
        let (commitment, prover_data) =
            pcs.commit_deferred(RowMajorMatrix::new(witness.clone(), 1), &mut challenger);
        let (opened_values, proof) = pcs.open_deferred(
            prover_data,
            core::slice::from_ref(&opening_points),
            &mut challenger,
        );
        let proof_claims = opening_points
            .into_iter()
            .zip(opened_values[0].iter().copied())
            .collect::<Vec<_>>();
        commitments.push(commitment);
        claims.push(proof_claims);
        proofs.push(proof);
    }

    WhirFullBundle {
        commitments,
        claims,
        proofs,
    }
}

#[allow(dead_code)]
fn prove_n_whir_full_pcs(fixture: &WarpKernelFixture, witnesses: &[Vec<F>]) {
    black_box(build_n_whir_full_pcs(fixture, witnesses));
}

#[allow(dead_code)]
fn verify_n_whir_full_pcs_bundle(fixture: &WarpKernelFixture, bundle: &WhirFullBundle) {
    let pcs = make_whir_pcs_for_num_vars(&fixture.mmcs, fixture.code.log_msg_len());
    for ((commitment, claims), proof) in bundle
        .commitments
        .iter()
        .zip(bundle.claims.iter())
        .zip(bundle.proofs.iter())
    {
        pcs.verify_deferred(
            commitment,
            core::slice::from_ref(claims),
            proof,
            &mut BenchChallenger::new(),
        )
        .expect("N WHIR full PCS verify");
    }
}

#[allow(dead_code)]
struct WhirRecursiveVerifierKey {
    outer_mmcs: MyMmcs,
    outer_options: WhirNativeCircuitOptions,
    verification_circuit: p3_circuit::Circuit<EF>,
}

#[allow(dead_code)]
struct WhirRecursiveProofBundle {
    outer_proof: MyWhirNativeCircuitProof,
    public_statement: Vec<EF>,
}

#[allow(dead_code)]
struct WhirRecursiveBundle {
    native: WhirFullBundle,
    verifier_key: WhirRecursiveVerifierKey,
    proof: WhirRecursiveProofBundle,
    recursive_public_inputs: usize,
    recursive_private_inputs: usize,
    recursive_mmcs_ops: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct WhirRecursivePhaseDurations {
    native_whir: Duration,
    circuit_build: Duration,
    trace_generation: Duration,
    outer_proof: Duration,
    total: Duration,
}

#[derive(Clone, Copy, Debug, Default)]
struct WhirRecursiveVerifyPhaseDurations {
    outer_verify: Duration,
    total: Duration,
}

#[allow(dead_code)]
fn query_index_bits(index: usize, bits: usize) -> Vec<EF> {
    (0..bits)
        .map(|bit| {
            if (index >> bit) & 1 == 1 {
                EF::ONE
            } else {
                EF::ZERO
            }
        })
        .collect()
}

#[allow(dead_code)]
fn make_recursive_whir_inputs(
    bundle: &WhirFullBundle,
    config: &MyWhirConfig,
) -> Vec<RecursiveWhirInput> {
    bundle
        .commitments
        .iter()
        .cloned()
        .zip(bundle.claims.iter().cloned())
        .zip(bundle.proofs.iter().cloned())
        .map(|((commitment, claims), proof)| {
            let round_query_index_bits = proof
                .rounds
                .iter()
                .zip(config.round_parameters.iter())
                .map(|(round, params)| {
                    let bits = (params.domain_size >> params.folding_factor).ilog2() as usize;
                    round
                        .query_indices
                        .iter()
                        .map(|&index| query_index_bits(index, bits))
                        .collect()
                })
                .collect();
            let round_query_sample_index_bits = proof
                .rounds
                .iter()
                .zip(config.round_parameters.iter())
                .map(|(round, params)| {
                    let bits = (params.domain_size >> params.folding_factor).ilog2() as usize;
                    round
                        .query_sample_indices
                        .iter()
                        .map(|&index| query_index_bits(index, bits))
                        .collect()
                })
                .collect();
            let final_round = config.final_round_config();
            let final_bits =
                (final_round.domain_size >> final_round.folding_factor).ilog2() as usize;
            let final_query_index_bits = proof
                .final_query_indices
                .iter()
                .map(|&index| query_index_bits(index, final_bits))
                .collect();
            let final_query_sample_index_bits = proof
                .final_query_sample_indices
                .iter()
                .map(|&index| query_index_bits(index, final_bits))
                .collect();
            WhirProofVerificationInput {
                commitment,
                opening_claims: vec![claims],
                proof,
                round_query_index_bits,
                round_query_sample_index_bits,
                final_query_index_bits,
                final_query_sample_index_bits,
            }
        })
        .collect()
}

#[allow(dead_code)]
fn whir_query_opening_public_labels(
    query: &p3_whir::pcs::proof::QueryOpening<F, EF, <MyMmcs as p3_commit::Mmcs<F>>::Proof>,
    prefix: &str,
) -> Vec<String> {
    match query {
        p3_whir::pcs::proof::QueryOpening::Base { values, proof: _ } => (0..values.len())
            .map(|i| format!("{prefix}.base_value[{i}]"))
            .chain((0..0).map(|i| format!("{prefix}.base_proof_public[{i}]")))
            .collect(),
        p3_whir::pcs::proof::QueryOpening::Extension { values, proof: _ } => (0..values.len())
            .map(|i| format!("{prefix}.extension_value[{i}]"))
            .chain((0..0).map(|i| format!("{prefix}.extension_proof_public[{i}]")))
            .collect(),
        p3_whir::pcs::proof::QueryOpening::SharedBase { values, proof: _ } => values
            .iter()
            .enumerate()
            .flat_map(|(row, values)| {
                (0..values.len()).map(move |i| format!("{prefix}.shared_row[{row}][{i}]"))
            })
            .chain((0..0).map(|i| format!("{prefix}.shared_proof_public[{i}]")))
            .collect(),
        p3_whir::pcs::proof::QueryOpening::SharedExtension { values, proof: _ } => values
            .iter()
            .enumerate()
            .flat_map(|(row, values)| {
                (0..values.len()).map(move |i| format!("{prefix}.shared_ext_row[{row}][{i}]"))
            })
            .chain((0..0).map(|i| format!("{prefix}.shared_ext_proof_public[{i}]")))
            .collect(),
        p3_whir::pcs::proof::QueryOpening::Batched { openings } => openings
            .iter()
            .enumerate()
            .flat_map(|(i, opening)| {
                whir_query_opening_public_labels(opening, &format!("{prefix}.batched[{i}]"))
            })
            .collect(),
    }
}

#[allow(dead_code)]
fn recursive_whir_public_labels(input: &RecursiveWhirInput, proof_index: usize) -> Vec<String> {
    let prefix = format!("proof[{proof_index}]");
    let mut labels = Vec::new();
    labels.extend(
        (0..input.commitment.num_roots() * WHIR_DIGEST_ELEMS)
            .map(|i| format!("{prefix}.statement_commitment[{i}]")),
    );
    for (poly_index, claims) in input.opening_claims.iter().enumerate() {
        for (claim_index, (point, _)) in claims.iter().enumerate() {
            labels.extend(
                (0..point.num_variables())
                    .map(|i| format!("{prefix}.claim[{poly_index}][{claim_index}].point[{i}]")),
            );
            labels.push(format!("{prefix}.claim[{poly_index}][{claim_index}].value"));
        }
    }

    labels
}

#[allow(dead_code)]
fn try_build_n_whir_recursive_bundle(
    fixture: &WarpKernelFixture,
    witnesses: &[Vec<F>],
) -> Result<WhirRecursiveBundle, WhirNativeCircuitError> {
    try_build_n_whir_recursive_bundle_with_phases(fixture, witnesses).map(|(bundle, _)| bundle)
}

#[allow(dead_code)]
fn try_build_n_whir_recursive_bundle_with_phases(
    fixture: &WarpKernelFixture,
    witnesses: &[Vec<F>],
) -> Result<(WhirRecursiveBundle, WhirRecursivePhaseDurations), WhirNativeCircuitError> {
    let total_start = Instant::now();
    let phase_start = Instant::now();
    let native = build_n_whir_full_pcs(fixture, witnesses);
    let native_whir = phase_start.elapsed();
    try_build_n_whir_recursive_bundle_from_native_with_phases(
        fixture,
        native,
        native_whir,
        total_start,
    )
}

#[allow(dead_code)]
fn try_build_n_whir_recursive_bundle_from_native(
    fixture: &WarpKernelFixture,
    native: WhirFullBundle,
) -> Result<WhirRecursiveBundle, WhirNativeCircuitError> {
    try_build_n_whir_recursive_bundle_from_native_with_phases(
        fixture,
        native,
        Duration::ZERO,
        Instant::now(),
    )
    .map(|(bundle, _)| bundle)
}

fn try_build_n_whir_recursive_bundle_from_native_with_phases(
    fixture: &WarpKernelFixture,
    native: WhirFullBundle,
    native_whir: Duration,
    total_start: Instant,
) -> Result<(WhirRecursiveBundle, WhirRecursivePhaseDurations), WhirNativeCircuitError> {
    let phase_start = Instant::now();
    let whir_config = make_whir_config(&fixture.mmcs, fixture.code.log_msg_len());
    let recursive_inputs = make_recursive_whir_inputs(&native, &whir_config);
    let poseidon2_config = Poseidon2Config::KoalaBearD4Width16;

    let mut circuit_builder = CircuitBuilder::new();
    circuit_builder.enable_poseidon2_perm::<KoalaBearD4Width16, _>(
        generate_poseidon2_trace::<EF, KoalaBearD4Width16>,
        make_permutation(),
    );
    circuit_builder.enable_recompose::<F>(generate_recompose_trace::<F, EF>);

    let mut per_proof_op_ids = Vec::with_capacity(recursive_inputs.len());
    for input in &recursive_inputs {
        let targets = RecursiveWhirTargets::new_private_proof(&mut circuit_builder, input);
        let mut challenger = CircuitChallenger::<16, 8, Poseidon2Config>::new_koalabear();
        challenger.init::<F, EF>(&mut circuit_builder);
        let op_ids = verify_native_whir_proof_circuit::<
            F,
            EF,
            _,
            RecursiveWhirMmcs,
            MyChallenger,
            WHIR_DIGEST_ELEMS,
        >(
            &mut circuit_builder,
            &mut challenger,
            poseidon2_config,
            &whir_config,
            &targets,
        )
        .map_err(|err| {
            WhirNativeCircuitError::ConstraintViolation(format!(
                "build recursive WHIR verifier circuit failed: {err}"
            ))
        })?;
        per_proof_op_ids.push(op_ids);
    }

    let verification_circuit = circuit_builder.build().map_err(|err| {
        WhirNativeCircuitError::ConstraintViolation(format!(
            "build recursive WHIR verification circuit failed: {err}"
        ))
    })?;
    let public_inputs = recursive_inputs
        .iter()
        .flat_map(RecursiveWhirTargets::public_values_for_private_proof)
        .collect::<Vec<_>>();
    let private_inputs = recursive_inputs
        .iter()
        .flat_map(RecursiveWhirTargets::private_values_for_private_proof)
        .collect::<Vec<_>>();
    assert_eq!(
        public_inputs.len(),
        verification_circuit.public_flat_len,
        "recursive WHIR public input packing mismatch"
    );
    let public_labels = recursive_inputs
        .iter()
        .enumerate()
        .flat_map(|(proof_index, input)| recursive_whir_public_labels(input, proof_index))
        .collect::<Vec<_>>();
    assert_eq!(
        public_labels.len(),
        public_inputs.len(),
        "recursive WHIR public input label mismatch"
    );
    let mut seen_public_rows = std::collections::HashMap::new();
    for (pos, (&row, &value)) in verification_circuit
        .public_rows
        .iter()
        .zip(&public_inputs)
        .enumerate()
    {
        if let Some((prev_pos, prev_value)) = seen_public_rows.insert(row, (pos, value)) {
            assert_eq!(
                prev_value, value,
                "recursive WHIR public inputs {prev_pos} ({}) and {pos} ({}) alias witness {row:?} with different values",
                public_labels[prev_pos], public_labels[pos]
            );
        }
    }
    assert_eq!(
        private_inputs.len(),
        verification_circuit.private_flat_len,
        "recursive WHIR private input packing mismatch"
    );
    let circuit_build = phase_start.elapsed();

    let phase_start = Instant::now();
    let mut runner = verification_circuit.runner();
    runner.set_public_inputs(&public_inputs).map_err(|err| {
        WhirNativeCircuitError::ConstraintViolation(format!(
            "set recursive WHIR public inputs failed: {err}"
        ))
    })?;
    runner.set_private_inputs(&private_inputs).map_err(|err| {
        WhirNativeCircuitError::ConstraintViolation(format!(
            "set recursive WHIR private inputs failed: {err}"
        ))
    })?;
    for (input, op_ids) in recursive_inputs.iter().zip(&per_proof_op_ids) {
        set_whir_mmcs_private_data::<F, EF, MyMmcs, MyHash, MyCompress, WHIR_DIGEST_ELEMS>(
            &mut runner,
            op_ids,
            &input.proof,
        )
        .map_err(|err| {
            WhirNativeCircuitError::ConstraintViolation(format!(
                "set recursive WHIR MMCS private data failed: {err}"
            ))
        })?;
    }

    let verification_traces = runner.run().map_err(|err| {
        WhirNativeCircuitError::ConstraintViolation(format!(
            "run recursive WHIR verifier circuit failed: {err}"
        ))
    })?;
    let trace_generation = phase_start.elapsed();

    let phase_start = Instant::now();
    let outer_options = whir_native_circuit_options();
    let outer_proof = prove_whir_native_circuit(
        &verification_circuit,
        &public_inputs,
        &private_inputs,
        &[],
        &verification_traces,
        outer_options,
        |num_variables| make_whir_pcs_for_num_vars(&fixture.mmcs, num_variables),
        BenchChallenger::new,
        eval_bench_poseidon2,
    )?;
    let outer_proof_duration = phase_start.elapsed();

    let bundle = WhirRecursiveBundle {
        native,
        verifier_key: WhirRecursiveVerifierKey {
            outer_mmcs: fixture.mmcs.clone(),
            outer_options,
            verification_circuit,
        },
        proof: WhirRecursiveProofBundle {
            outer_proof,
            public_statement: public_inputs.clone(),
        },
        recursive_public_inputs: public_inputs.len(),
        recursive_private_inputs: private_inputs.len(),
        recursive_mmcs_ops: per_proof_op_ids.iter().map(Vec::len).sum(),
    };
    Ok((
        bundle,
        WhirRecursivePhaseDurations {
            native_whir,
            circuit_build,
            trace_generation,
            outer_proof: outer_proof_duration,
            total: total_start.elapsed(),
        },
    ))
}

#[allow(dead_code)]
fn build_n_whir_recursive_bundle(
    fixture: &WarpKernelFixture,
    witnesses: &[Vec<F>],
) -> WhirRecursiveBundle {
    try_build_n_whir_recursive_bundle(fixture, witnesses)
        .expect("build WHIR-native recursive circuit proof")
}

#[allow(dead_code)]
fn prove_n_whir_recursive(fixture: &WarpKernelFixture, witnesses: &[Vec<F>]) {
    black_box(build_n_whir_recursive_bundle(fixture, witnesses));
}

#[allow(dead_code)]
fn try_verify_n_whir_recursive_bundle(bundle: &WhirRecursiveBundle) -> Result<(), String> {
    try_verify_n_whir_recursive_proof(&bundle.verifier_key, &bundle.proof)
}

#[allow(dead_code)]
fn try_verify_n_whir_recursive_bundle_with_phases(
    bundle: &WhirRecursiveBundle,
) -> Result<WhirRecursiveVerifyPhaseDurations, String> {
    try_verify_n_whir_recursive_proof_with_phases(&bundle.verifier_key, &bundle.proof)
}

#[allow(dead_code)]
fn try_verify_n_whir_recursive_proof(
    verifier_key: &WhirRecursiveVerifierKey,
    proof: &WhirRecursiveProofBundle,
) -> Result<(), String> {
    try_verify_n_whir_recursive_proof_with_phases(verifier_key, proof).map(|_| ())
}

#[allow(dead_code)]
fn try_verify_n_whir_recursive_proof_with_phases(
    verifier_key: &WhirRecursiveVerifierKey,
    proof: &WhirRecursiveProofBundle,
) -> Result<WhirRecursiveVerifyPhaseDurations, String> {
    let total_start = Instant::now();
    let phase_start = Instant::now();
    verify_whir_native_circuit_proof(
        &verifier_key.verification_circuit,
        &proof.public_statement,
        verifier_key.outer_options,
        &proof.outer_proof,
        |num_variables| make_whir_pcs_for_num_vars(&verifier_key.outer_mmcs, num_variables),
        BenchChallenger::new,
        eval_bench_poseidon2,
    )
    .map_err(|err| err.to_string())?;
    let outer_verify = phase_start.elapsed();
    Ok(WhirRecursiveVerifyPhaseDurations {
        outer_verify,
        total: total_start.elapsed(),
    })
}

#[allow(dead_code)]
fn verify_n_whir_recursive_bundle(bundle: &WhirRecursiveBundle) {
    try_verify_n_whir_recursive_bundle(bundle).expect("verify WHIR-native recursive circuit proof");
}

#[derive(Clone, Copy, Debug, Default)]
struct LaneMetrics {
    proof_bytes: usize,
    verifier_payload_bytes: usize,
    total_artifact_bytes: usize,
    commitments: usize,
    opening_claims: usize,
    whir_queries: usize,
    sumcheck_rounds: usize,
    table_count: usize,
    max_table_height: usize,
    total_table_cells: usize,
    /// Recursive lane only: bytes of the N inner native WHIR proofs (not in `proof_bytes`).
    native_proof_bytes: usize,
}

fn serialized_len<T: Serialize>(value: &T, label: &str) -> usize {
    postcard::to_stdvec(value)
        .unwrap_or_else(|err| panic!("serialize {label}: {err}"))
        .len()
}

fn whir_proof_query_count<F, EF, MT>(proof: &WhirProof<F, EF, MT>) -> usize
where
    F: Send + Sync + Clone,
    MT: p3_commit::Mmcs<F>,
{
    proof
        .rounds
        .iter()
        .map(|round| {
            round
                .queries
                .iter()
                .map(query_opening_count::<F, EF, MT::Proof>)
                .sum::<usize>()
        })
        .sum::<usize>()
        + proof
            .final_queries
            .iter()
            .map(query_opening_count::<F, EF, MT::Proof>)
            .sum::<usize>()
}

fn query_opening_count<F, EF, Proof>(query: &QueryOpening<F, EF, Proof>) -> usize {
    match query {
        QueryOpening::Base { .. }
        | QueryOpening::Extension { .. }
        | QueryOpening::SharedBase { .. }
        | QueryOpening::SharedExtension { .. } => 1,
        QueryOpening::Batched { openings } => openings.iter().map(query_opening_count).sum(),
    }
}

fn whir_proof_sumcheck_rounds<F, EF, MT>(proof: &WhirProof<F, EF, MT>) -> usize
where
    F: Send + Sync + Clone,
    MT: p3_commit::Mmcs<F>,
{
    proof.initial_sumcheck.num_rounds()
        + proof
            .rounds
            .iter()
            .map(|round| round.sumcheck.num_rounds())
            .sum::<usize>()
        + proof
            .final_sumcheck
            .as_ref()
            .map_or(0, SumcheckData::num_rounds)
}

fn independent_whir_lane_metrics(bundle: &WhirFullBundle) -> LaneMetrics {
    let proof_bytes = serialized_len(&bundle.proofs, "independent WHIR proofs");
    let commitment_bytes = serialized_len(&bundle.commitments, "independent WHIR commitments");
    let field_elem_bytes = serialized_len(&EF::ZERO, "independent WHIR claim field element");
    let claim_bytes = bundle
        .claims
        .iter()
        .flatten()
        .map(|(point, _)| (point.num_variables() + 1) * field_elem_bytes)
        .sum::<usize>();
    let verifier_payload_bytes = commitment_bytes + claim_bytes;
    LaneMetrics {
        proof_bytes,
        verifier_payload_bytes,
        total_artifact_bytes: proof_bytes + verifier_payload_bytes,
        commitments: bundle.commitments.len(),
        opening_claims: bundle.claims.iter().map(Vec::len).sum(),
        whir_queries: bundle.proofs.iter().map(whir_proof_query_count).sum(),
        sumcheck_rounds: bundle.proofs.iter().map(whir_proof_sumcheck_rounds).sum(),
        table_count: 0,
        max_table_height: 0,
        total_table_cells: 0,
        native_proof_bytes: 0,
    }
}

fn recursive_lane_metrics(bundle: &WhirRecursiveBundle) -> LaneMetrics {
    let outer_proof = &bundle.proof.outer_proof;
    let expected_metadata = whir_native_expected_table_metadata::<F, EF>(
        &bundle.verifier_key.verification_circuit,
        &bundle.proof.public_statement,
        bundle.verifier_key.outer_options,
    )
    .expect("recursive outer metadata");
    let table_count = expected_metadata.len();
    let max_table_height = expected_metadata
        .iter()
        .map(|metadata| metadata.padded_height)
        .max()
        .unwrap_or(0);
    let total_table_cells = expected_metadata
        .iter()
        .map(|metadata| metadata.padded_height * metadata.padded_width)
        .sum();
    let outer_column_batch_random_claims = outer_proof
        .column_batch_opening_proofs
        .iter()
        .flat_map(|proof| &proof.random_opening_values)
        .map(Vec::len)
        .sum::<usize>();
    let outer_terminal_claims = outer_proof
        .constraint_sumcheck_proofs
        .iter()
        .filter_map(|proof| proof.local_proof.as_ref())
        .map(|proof| proof.terminal_openings.len())
        .sum::<usize>();
    LaneMetrics {
        proof_bytes: serialized_len(outer_proof, "recursive outer proof"),
        verifier_payload_bytes: serialized_len(
            &(outer_proof, &bundle.proof.public_statement),
            "recursive verifier payload",
        ),
        total_artifact_bytes: serialized_len(
            &(
                &bundle.native.commitments,
                &bundle.native.proofs,
                outer_proof,
            ),
            "recursive total artifact",
        ),
        commitments: bundle.native.commitments.len()
            + outer_proof.table_commitments.len()
            + outer_proof.column_batch_commitments.len(),
        opening_claims: bundle.native.claims.iter().map(Vec::len).sum::<usize>()
            + outer_proof
                .opening_proofs
                .iter()
                .map(|proof| proof.opening_claims.len())
                .sum::<usize>()
            + outer_column_batch_random_claims
            + outer_terminal_claims,
        whir_queries: bundle
            .native
            .proofs
            .iter()
            .map(whir_proof_query_count)
            .sum::<usize>()
            + outer_proof
                .opening_proofs
                .iter()
                .map(|proof| whir_proof_query_count(&proof.proof))
                .sum::<usize>()
            + outer_proof
                .column_batch_opening_proofs
                .iter()
                .map(|proof| whir_proof_query_count(&proof.proof))
                .sum::<usize>(),
        sumcheck_rounds: bundle
            .native
            .proofs
            .iter()
            .map(whir_proof_sumcheck_rounds)
            .sum::<usize>()
            + outer_proof
                .opening_proofs
                .iter()
                .map(|proof| whir_proof_sumcheck_rounds(&proof.proof))
                .sum::<usize>()
            + outer_proof
                .column_batch_opening_proofs
                .iter()
                .map(|proof| {
                    whir_proof_sumcheck_rounds(&proof.proof)
                        + proof.reduction_proof.sumcheck.num_rounds()
                })
                .sum::<usize>()
            + outer_proof
                .constraint_sumcheck_proofs
                .iter()
                .filter_map(|proof| proof.local_proof.as_ref())
                .map(|proof| proof.sumcheck.num_rounds())
                .sum::<usize>(),
        table_count,
        max_table_height,
        total_table_cells,
        native_proof_bytes: serialized_len(&bundle.native.proofs, "recursive native WHIR proofs"),
    }
}

type BenchTerminalSystem<'a> =
    WarpTerminalSystem<'a, F, EF, MyMmcs, BenchChallenger, MyDft, WHIR_DIGEST_ELEMS>;
type BenchTerminalProof = WarpTerminalProof<F, EF, MyMmcs>;
type BenchInstance = AccumulatorInstance<EF, MyCommitment>;

/// Reed-Solomon layout of the WARP codeword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarpRsLayout {
    /// The PESAT witness is WHIR's table and the code is WHIR's own encoding.
    WhirBoolean,
    /// The paper's systematic variant.
    Systematic,
}

impl WarpRsLayout {
    const fn label(self) -> &'static str {
        match self {
            Self::WhirBoolean => "whir-boolean",
            Self::Systematic => "systematic",
        }
    }
}

fn warp_rs_layout() -> WarpRsLayout {
    match env::var("P3_WARP_RS_LAYOUT") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "whir-boolean" | "whir_boolean" | "whir" => WarpRsLayout::WhirBoolean,
            "systematic" => WarpRsLayout::Systematic,
            other => {
                panic!("P3_WARP_RS_LAYOUT must be `whir-boolean` or `systematic`, got `{other}`")
            }
        },
        Err(_) => WarpRsLayout::WhirBoolean,
    }
}

/// WARP accumulation parameters derived from the security target.
#[derive(Clone, Copy, Debug)]
struct WarpSecurity {
    security_level: usize,
    delta_acc: f64,
    shift_queries: usize,
    ood_samples: usize,
}

impl WarpSecurity {
    /// Shift-query bits `-t * log2(1 - delta_ACC)`.
    fn shift_query_bits(&self) -> f64 {
        -(self.shift_queries as f64) * (1.0 - self.delta_acc).log2()
    }

    fn params(&self) -> WarpParams {
        WarpParams::new(self.ood_samples, self.shift_queries)
    }
}

/// Smallest `s >= 1` such that `1 + s + t` is a power of two.
fn smallest_ood_for_shift_queries(shift_queries: usize) -> usize {
    (2 + shift_queries).next_power_of_two() - 1 - shift_queries
}

fn optional_usize_env(name: &str) -> Option<usize> {
    env::var(name)
        .ok()
        .filter(|raw| !raw.trim().is_empty())
        .map(|raw| {
            raw.trim()
                .parse::<usize>()
                .unwrap_or_else(|err| panic!("{name} must be an unsigned integer: {err}"))
        })
}

fn warp_security(delta_acc: f64) -> WarpSecurity {
    let security_level = whir_security_level();
    assert!(
        delta_acc > 0.0 && delta_acc < 1.0,
        "delta_ACC = {delta_acc} must lie in (0, 1)"
    );
    let bits_per_query = -(1.0 - delta_acc).log2();
    // The tolerance absorbs rounding when the quotient is an exact integer.
    let derived_t = ((security_level as f64 / bits_per_query) - 1e-9)
        .ceil()
        .max(1.0) as usize;
    let shift_queries = optional_usize_env("P3_WARP_SHIFT_QUERIES").unwrap_or(derived_t);
    assert!(
        shift_queries >= 1,
        "P3_WARP_SHIFT_QUERIES must be at least 1"
    );
    let ood_samples = optional_usize_env("P3_WARP_OOD")
        .unwrap_or_else(|| smallest_ood_for_shift_queries(shift_queries));
    assert!(
        ood_samples >= 1,
        "P3_WARP_OOD must be at least 1 (s = {ood_samples})"
    );
    let r = 1 + ood_samples + shift_queries;
    assert!(
        r.is_power_of_two(),
        "WARP parameters need 1 + s + t to be a power of two, got 1 + {ood_samples} + {shift_queries} = {r}; \
         adjust P3_WARP_SHIFT_QUERIES / P3_WARP_OOD"
    );
    WarpSecurity {
        security_level,
        delta_acc,
        shift_queries,
        ood_samples,
    }
}

fn warp_proof_serialized_len<T: Serialize>(value: &T, label: &str) -> usize {
    serialized_len(value, label)
}

/// Byte sizes of the accumulator-chain and terminal parts of a WARP proof.
#[derive(Clone, Copy, Debug, Default)]
struct WarpProofSizeBreakdown {
    steps_bytes: usize,
    terminal_bytes: usize,
    total_bytes: usize,
    shift_opening_bytes: usize,
    instance_bytes: usize,
}

/// Structural counts of a WARP proof.
#[derive(Clone, Copy, Debug, Default)]
struct WarpStructure {
    commitments: usize,
    root_oracles: usize,
    root_claims: usize,
    whir_constraints: usize,
    terminal_whir_queries: usize,
    terminal_whir_sumcheck_rounds: usize,
    finalizer_sumcheck_rounds: usize,
    root_sumcheck_rounds: usize,
    step_sumcheck_rounds: usize,
}

struct WarpTerminalBundle {
    instance: BenchInstance,
    proof: BenchTerminalProof,
    security: WarpSecurity,
    layout: WarpRsLayout,
    structure: WarpStructure,
}

fn warp_proof_size_breakdown(bundle: &WarpTerminalBundle) -> WarpProofSizeBreakdown {
    let steps_bytes = warp_proof_serialized_len(&bundle.proof.steps, "WARP chain steps");
    let terminal_bytes = warp_proof_serialized_len(&bundle.proof.terminal, "WARP terminal proof");
    let shift_opening_bytes = bundle
        .proof
        .steps
        .iter()
        .map(|step| {
            let proof = &step.proof;
            warp_proof_serialized_len(
                &(
                    &proof.fresh_shift_answers,
                    &proof.fresh_merkle_proofs,
                    &proof.acc_shift_answers,
                    &proof.acc_merkle_proofs,
                ),
                "WARP shift-query openings",
            )
        })
        .sum();
    WarpProofSizeBreakdown {
        steps_bytes,
        terminal_bytes,
        total_bytes: steps_bytes + terminal_bytes,
        shift_opening_bytes,
        instance_bytes: warp_proof_serialized_len(&bundle.instance, "WARP final instance"),
    }
}

fn warp_structure(system: &BenchTerminalSystem<'_>, proof: &BenchTerminalProof) -> WarpStructure {
    let terminal = &proof.terminal;
    WarpStructure {
        // One stacked fresh commitment `rt_0` and one accumulator root per step.
        commitments: 2 * proof.steps.len(),
        root_oracles: 1,
        root_claims: 2,
        whir_constraints: system.finalizer().root().num_whir_constraints(),
        terminal_whir_queries: whir_proof_query_count(&terminal.opening.whir),
        terminal_whir_sumcheck_rounds: whir_proof_sumcheck_rounds(&terminal.opening.whir),
        finalizer_sumcheck_rounds: terminal.pesat_sumcheck.num_rounds(),
        root_sumcheck_rounds: terminal.opening.sumcheck.num_rounds(),
        step_sumcheck_rounds: proof
            .steps
            .iter()
            .map(|step| {
                step.proof.twin_constraint_sumcheck.num_rounds()
                    + step.proof.batching_sumcheck.num_rounds()
            })
            .sum(),
    }
}

fn warp_lane_metrics(bundle: &WarpTerminalBundle) -> LaneMetrics {
    let sizes = warp_proof_size_breakdown(bundle);
    let structure = &bundle.structure;
    let artifact_bytes = sizes.total_bytes + sizes.instance_bytes;
    LaneMetrics {
        proof_bytes: sizes.total_bytes,
        verifier_payload_bytes: artifact_bytes,
        total_artifact_bytes: artifact_bytes,
        commitments: structure.commitments,
        opening_claims: structure.root_claims,
        whir_queries: structure.terminal_whir_queries,
        sumcheck_rounds: structure.step_sumcheck_rounds
            + structure.finalizer_sumcheck_rounds
            + structure.root_sumcheck_rounds
            + structure.terminal_whir_sumcheck_rounds,
        table_count: 0,
        max_table_height: 0,
        total_table_cells: 0,
        native_proof_bytes: 0,
    }
}

#[derive(Clone, Debug, Default)]
struct WarpTerminalPhaseDurations {
    /// Construction of the terminal system (backend, finalizer, root system).
    setup: Duration,
    /// Sum of the per-step `accumulate` calls (`V_ACC` chain).
    vacc_total: Duration,
    /// `finalizer().prove`.
    terminal_prove: Duration,
    total: Duration,
    step_times: Vec<Duration>,
}

#[derive(Clone, Debug, Default)]
struct WarpTerminalVerifyPhaseDurations {
    setup: Duration,
    verify_steps: Duration,
    terminal_verify: Duration,
    total: Duration,
}

fn mle_delegation_enabled(layout: WarpRsLayout) -> bool {
    let enabled = match env::var("P3_WARP_MLE_DELEGATION").as_deref() {
        Ok("0") => false,
        Ok("1") | Err(env::VarError::NotPresent) => true,
        _ => panic!("P3_WARP_MLE_DELEGATION must be 0 or 1"),
    };
    enabled && layout == WarpRsLayout::WhirBoolean
}

fn warp_terminal_system(fixture: &WarpKernelFixture) -> BenchTerminalSystem<'_> {
    WarpTerminalSystem::with_finalizer(
        &fixture.mmcs,
        &fixture.pcs,
        &fixture.code,
        BooleanTerminalFinalizer::new(
            TerminalRootSystem::new(&fixture.pcs, &fixture.code)
                .with_mle_delegation(mle_delegation_enabled(fixture.layout)),
            &fixture.pesat,
        ),
        WarpTerminalConfig::new(fixture.security.params(), fixture.security.delta_acc),
    )
}

fn build_warp_terminal_bundle(
    fixture: &WarpKernelFixture,
    witnesses: &[Vec<F>],
) -> WarpTerminalBundle {
    build_warp_terminal_bundle_with_phases(fixture, witnesses).0
}

fn build_warp_terminal_bundle_with_phases(
    fixture: &WarpKernelFixture,
    witnesses: &[Vec<F>],
) -> (WarpTerminalBundle, WarpTerminalPhaseDurations) {
    let total_start = Instant::now();
    let phase_start = Instant::now();
    let system = warp_terminal_system(fixture);
    let base_challenger = BenchChallenger::new();
    let witness_groups = step_witness_groups(witnesses, warp_fresh_per_step());
    let setup = phase_start.elapsed();

    let mut current = None;
    let mut steps = Vec::with_capacity(witness_groups.len());
    let mut step_times = Vec::with_capacity(witness_groups.len());
    for fresh in &witness_groups {
        let step_start = Instant::now();
        let (next, step) = system
            .accumulate(&base_challenger, fresh, &[], current.take())
            .expect("WARP accumulation step");
        step_times.push(step_start.elapsed());
        steps.push(step);
        current = Some(next);
    }
    let vacc_total = step_times.iter().sum();
    let last = current.expect("WARP chain has at least one step");
    let instance = last.instance.clone();

    let terminal_start = Instant::now();
    let mut terminal_challenger = base_challenger.clone();
    let terminal = system
        .finalizer()
        .prove(&mut terminal_challenger, last)
        .expect("WARP terminal proof");
    let terminal_prove = terminal_start.elapsed();

    let proof = WarpTerminalProof { steps, terminal };
    let structure = warp_structure(&system, &proof);
    (
        WarpTerminalBundle {
            instance,
            proof,
            security: fixture.security,
            layout: fixture.layout,
            structure,
        },
        WarpTerminalPhaseDurations {
            setup,
            vacc_total,
            terminal_prove,
            total: total_start.elapsed(),
            step_times,
        },
    )
}

fn prove_warp_terminal(fixture: &WarpKernelFixture, witnesses: &[Vec<F>]) {
    black_box(build_warp_terminal_bundle(fixture, witnesses));
}

fn try_verify_warp_terminal_bundle(
    fixture: &WarpKernelFixture,
    bundle: &WarpTerminalBundle,
) -> Result<(), String> {
    try_verify_warp_terminal_bundle_with_phases(fixture, bundle).map(|_| ())
}

fn verify_warp_terminal_bundle(fixture: &WarpKernelFixture, bundle: &WarpTerminalBundle) {
    try_verify_warp_terminal_bundle(fixture, bundle).expect("verify WARP terminal bundle");
}

fn try_verify_warp_terminal_bundle_with_phases(
    fixture: &WarpKernelFixture,
    bundle: &WarpTerminalBundle,
) -> Result<WarpTerminalVerifyPhaseDurations, String> {
    let total_start = Instant::now();
    let phase_start = Instant::now();
    let system = warp_terminal_system(fixture);
    let base_challenger = BenchChallenger::new();
    let setup = phase_start.elapsed();

    let phase_start = Instant::now();
    let instance = system
        .verify_steps(&base_challenger, &bundle.proof.steps, &[])
        .map_err(|err| format!("WARP chain verification failed: {err}"))?;
    let verify_steps = phase_start.elapsed();

    let phase_start = Instant::now();
    let mut terminal_challenger = base_challenger.clone();
    system
        .finalizer()
        .verify(&mut terminal_challenger, &instance, &bundle.proof.terminal)
        .map_err(|err| format!("WARP terminal proof verification failed: {err}"))?;
    let terminal_verify = phase_start.elapsed();

    if instance != bundle.instance {
        return Err("WARP verified accumulator mismatch".to_string());
    }
    Ok(WarpTerminalVerifyPhaseDurations {
        setup,
        verify_steps,
        terminal_verify,
        total: total_start.elapsed(),
    })
}

fn verify_warp_terminal_bundle_with_phases(
    fixture: &WarpKernelFixture,
    bundle: &WarpTerminalBundle,
) -> WarpTerminalVerifyPhaseDurations {
    try_verify_warp_terminal_bundle_with_phases(fixture, bundle)
        .expect("verify WARP terminal bundle")
}

/// JSON object fields (without braces) shared by the WARP rows of both writers.
fn warp_json_fields(
    bundle: &WarpTerminalBundle,
    phases: &WarpTerminalPhaseDurations,
    verify_phases: Option<&WarpTerminalVerifyPhaseDurations>,
) -> String {
    let sizes = warp_proof_size_breakdown(bundle);
    let structure = &bundle.structure;
    let security = &bundle.security;
    let step_times = phases
        .step_times
        .iter()
        .map(|duration| duration_nanos(*duration).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let default_verify = WarpTerminalVerifyPhaseDurations::default();
    let verify = verify_phases.unwrap_or(&default_verify);
    format!(
        concat!(
            "\"rs_layout\":\"{}\",",
            "\"mle_delegation\":{},",
            "\"security_level\":{},",
            "\"warp_delta_acc\":{},",
            "\"warp_shift_queries\":{},",
            "\"warp_ood_samples\":{},",
            "\"warp_shift_query_bits\":{},",
            "\"warp_commitments\":{},",
            "\"warp_oracles\":{},",
            "\"warp_claims\":{},",
            "\"warp_whir_constraints\":{},",
            "\"warp_terminal_whir_queries\":{},",
            "\"warp_terminal_whir_sumcheck_rounds\":{},",
            "\"warp_finalizer_sumcheck_rounds\":{},",
            "\"warp_root_sumcheck_rounds\":{},",
            "\"warp_step_sumcheck_rounds\":{},",
            "\"warp_phases_nanos\":{{",
            "\"setup\":{},",
            "\"vacc_total\":{},",
            "\"terminal_prove\":{},",
            "\"total\":{},",
            "\"step_times\":[{}]",
            "}},",
            "\"warp_verify_phases_nanos\":{{",
            "\"setup\":{},",
            "\"verify_steps\":{},",
            "\"terminal_verify\":{},",
            "\"total\":{}",
            "}},",
            "\"warp_size_breakdown_bytes\":{{",
            "\"steps\":{},",
            "\"terminal\":{},",
            "\"total\":{},",
            "\"shift_openings\":{},",
            "\"final_instance\":{}",
            "}}"
        ),
        bundle.layout.label(),
        mle_delegation_enabled(bundle.layout),
        security.security_level,
        security.delta_acc,
        security.shift_queries,
        security.ood_samples,
        security.shift_query_bits(),
        structure.commitments,
        structure.root_oracles,
        structure.root_claims,
        structure.whir_constraints,
        structure.terminal_whir_queries,
        structure.terminal_whir_sumcheck_rounds,
        structure.finalizer_sumcheck_rounds,
        structure.root_sumcheck_rounds,
        structure.step_sumcheck_rounds,
        duration_nanos(phases.setup),
        duration_nanos(phases.vacc_total),
        duration_nanos(phases.terminal_prove),
        duration_nanos(phases.total),
        step_times,
        duration_nanos(verify.setup),
        duration_nanos(verify.verify_steps),
        duration_nanos(verify.terminal_verify),
        duration_nanos(verify.total),
        sizes.steps_bytes,
        sizes.terminal_bytes,
        sizes.total_bytes,
        sizes.shift_opening_bytes,
        sizes.instance_bytes,
    )
}

fn print_warp_terminal_summary(
    bundle: &WarpTerminalBundle,
    phases: &WarpTerminalPhaseDurations,
    verify_phases: Option<&WarpTerminalVerifyPhaseDurations>,
) {
    let sizes = warp_proof_size_breakdown(bundle);
    let structure = &bundle.structure;
    let security = &bundle.security;
    eprintln!(
        "      WARP params: layout={} security_level={} delta_ACC={:.6} t={} s={} shift_query_bits={:.2}",
        bundle.layout.label(),
        security.security_level,
        security.delta_acc,
        security.shift_queries,
        security.ood_samples,
        security.shift_query_bits(),
    );
    eprintln!(
        "      WARP structure: commitments={} root_oracles={} root_claims={} whir_constraints={} terminal_whir_queries={} terminal_whir_sumcheck_rounds={} finalizer_sumcheck_rounds={} root_sumcheck_rounds={}",
        structure.commitments,
        structure.root_oracles,
        structure.root_claims,
        structure.whir_constraints,
        structure.terminal_whir_queries,
        structure.terminal_whir_sumcheck_rounds,
        structure.finalizer_sumcheck_rounds,
        structure.root_sumcheck_rounds,
    );
    eprintln!(
        "      WARP size: steps={} terminal={} total={} shift_openings={} final_instance={}",
        sizes.steps_bytes,
        sizes.terminal_bytes,
        sizes.total_bytes,
        sizes.shift_opening_bytes,
        sizes.instance_bytes,
    );
    let steps = phases
        .step_times
        .iter()
        .enumerate()
        .map(|(i, duration)| format!("s{i}={}", format_duration(*duration)))
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "      WARP prove phases: setup={} vacc_total={} terminal_prove={} total={}",
        format_duration(phases.setup),
        format_duration(phases.vacc_total),
        format_duration(phases.terminal_prove),
        format_duration(phases.total),
    );
    eprintln!("      WARP step phases: {steps}");
    if let Some(verify) = verify_phases {
        eprintln!(
            "      WARP verify phases: setup={} verify_steps={} terminal_verify={} total={}",
            format_duration(verify.setup),
            format_duration(verify.verify_steps),
            format_duration(verify.terminal_verify),
            format_duration(verify.total),
        );
    }
}

fn parse_usize_list_env(name: &str, default: &[usize]) -> Vec<usize> {
    match env::var(name) {
        Ok(raw) => {
            let values: Vec<_> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse::<usize>()
                        .unwrap_or_else(|_| panic!("{name} must be a comma-separated usize list"))
                })
                .collect();
            if values.is_empty() {
                default.to_vec()
            } else {
                values
            }
        }
        Err(_) => default.to_vec(),
    }
}

fn parse_usize_env(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .map(|raw| {
            raw.parse::<usize>()
                .unwrap_or_else(|_| panic!("{name} must be a usize"))
        })
        .unwrap_or(default)
}

fn parse_first_usize_list_env(name: &str, default: usize) -> usize {
    parse_usize_list_env(name, &[default])
        .into_iter()
        .next()
        .unwrap_or(default)
}

fn expect_malicious_reject(name: &str, field: &str, result: Result<(), String>) {
    match result {
        Ok(()) => panic!("{name} unexpectedly verified after mutating {field}"),
        Err(_) => eprintln!("ok reject {name}"),
    }
}

fn first_recursive_opening_claim_indices(
    proof: &MyWhirNativeCircuitProof,
) -> Option<(usize, usize)> {
    proof
        .opening_proofs
        .iter()
        .enumerate()
        .find_map(|(proof_index, opening_proof)| {
            (!opening_proof.opening_claims.is_empty()).then_some((proof_index, 0))
        })
}

fn first_poseidon2_terminal_opening_indices(
    proof: &MyWhirNativeCircuitProof,
) -> Option<(usize, usize)> {
    proof
        .constraint_sumcheck_proofs
        .iter()
        .enumerate()
        .find_map(|(proof_index, constraint_proof)| {
            let local_proof = constraint_proof.local_proof.as_ref()?;
            (local_proof.kind == WhirNativeLocalConstraintKind::Poseidon2Air
                && !local_proof.terminal_openings.is_empty())
            .then_some((proof_index, 0))
        })
}

fn first_whir_initial_sumcheck_eval_indices<MT>(
    proof: &WhirProof<F, EF, MT>,
) -> Option<(usize, usize)>
where
    MT: p3_commit::Mmcs<F>,
{
    proof
        .initial_sumcheck
        .polynomial_evaluations
        .iter()
        .enumerate()
        .find_map(|(round_index, evals)| (!evals.is_empty()).then_some((round_index, 0)))
}

fn tamper_first_query_opening_value(
    query: &mut QueryOpening<F, EF, <MyMmcs as p3_commit::Mmcs<F>>::Proof>,
) -> bool {
    match query {
        QueryOpening::Base { values, .. } => {
            if let Some(value) = values.first_mut() {
                *value += F::ONE;
                true
            } else {
                false
            }
        }
        QueryOpening::Extension { values, .. } => {
            if let Some(value) = values.first_mut() {
                *value += EF::ONE;
                true
            } else {
                false
            }
        }
        QueryOpening::SharedBase { values, .. } => {
            if let Some(value) = values.iter_mut().find_map(|row| row.first_mut()) {
                *value += F::ONE;
                true
            } else {
                false
            }
        }
        QueryOpening::SharedExtension { values, .. } => {
            if let Some(value) = values.iter_mut().find_map(|row| row.first_mut()) {
                *value += EF::ONE;
                true
            } else {
                false
            }
        }
        QueryOpening::Batched { openings } => {
            openings.iter_mut().any(tamper_first_query_opening_value)
        }
    }
}

fn tamper_first_whir_query_value(proof: &mut MyWhirProof) -> bool {
    proof
        .rounds
        .iter_mut()
        .flat_map(|round| round.queries.iter_mut())
        .chain(proof.final_queries.iter_mut())
        .any(tamper_first_query_opening_value)
}

fn tamper_first_whir_query_index(proof: &mut MyWhirProof) -> bool {
    if let Some(index) = proof
        .rounds
        .iter_mut()
        .find_map(|round| round.query_indices.first_mut())
    {
        *index += 1;
        true
    } else if let Some(index) = proof.final_query_indices.first_mut() {
        *index += 1;
        true
    } else {
        false
    }
}

fn tamper_first_merkle_cap_word(commitment: &mut MyCommitment) -> bool {
    let mut roots = commitment.roots().to_vec();
    if let Some(first_root) = roots.first_mut() {
        first_root[0] += F::ONE;
        *commitment = MerkleCap::new(roots);
        true
    } else {
        false
    }
}

fn tamper_first_whir_round_commitment(proof: &mut MyWhirProof) -> bool {
    proof
        .rounds
        .iter_mut()
        .find_map(|round| round.commitment.as_mut())
        .is_some_and(tamper_first_merkle_cap_word)
}

fn tamper_first_whir_final_poly_value(proof: &mut MyWhirProof) -> bool {
    if let Some(value) = proof
        .final_poly
        .as_mut()
        .and_then(|poly| poly.as_mut_slice().first_mut())
    {
        *value += EF::ONE;
        true
    } else {
        false
    }
}

fn run_warp_malicious_soundness_tests(
    fixture: &WarpKernelFixture,
    witnesses: &[Vec<F>],
    num_variables: usize,
    arity: usize,
) {
    let honest_warp = build_warp_terminal_bundle(fixture, &witnesses);
    try_verify_warp_terminal_bundle(fixture, &honest_warp).expect("honest WARP bundle must verify");

    // Step tampering needs a prior accumulator, so use a two-step chain.
    let two_step_n = arity + (arity - 1);
    let two_step_witnesses = make_boolean_witnesses(num_variables, two_step_n);
    let honest_two_step = build_warp_terminal_bundle(fixture, &two_step_witnesses);
    assert!(
        honest_two_step.proof.steps.len() >= 2,
        "WARP tamper cases need at least two accumulation steps"
    );
    try_verify_warp_terminal_bundle(fixture, &honest_two_step)
        .expect("honest two-step WARP bundle must verify");

    let warp_cases: [(&str, &str, fn(&mut WarpTerminalBundle) -> bool); 8] = [
        (
            "warp_acc_leaf_row_tamper",
            "steps[1].proof.acc_merkle_proofs[0][0].row[0]",
            |bundle| {
                bundle.proof.steps[1].proof.acc_merkle_proofs[0][0].row[0] += EF::ONE;
                true
            },
        ),
        (
            "warp_acc_shift_answer_tamper",
            "steps[1].proof.acc_shift_answers[0][0][0]",
            |bundle| {
                bundle.proof.steps[1].proof.acc_shift_answers[0][0][0] += EF::ONE;
                true
            },
        ),
        (
            "warp_fresh_shift_answer_tamper",
            "steps[1].proof.fresh_shift_answers[0][0]",
            |bundle| {
                bundle.proof.steps[1].proof.fresh_shift_answers[0][0] += F::ONE;
                true
            },
        ),
        (
            "warp_intermediate_accumulator_root_tamper",
            "steps[0].instance.rt",
            |bundle| {
                bundle.proof.steps[0].instance.rt = bundle.proof.steps[1].instance.rt.clone();
                true
            },
        ),
        (
            "warp_terminal_message_eval_tamper",
            "terminal.message_eval",
            |bundle| {
                bundle.proof.terminal.message_eval += EF::ONE;
                true
            },
        ),
        (
            "warp_terminal_residual_eval_tamper",
            "terminal.opening.residual_eval",
            |bundle| {
                bundle.proof.terminal.opening.residual_eval += EF::ONE;
                true
            },
        ),
        (
            "warp_terminal_whir_query_value_tamper",
            "terminal.opening.whir.{rounds,final_queries}[*].queries[*].values[*]",
            |bundle| tamper_first_whir_query_value(&mut bundle.proof.terminal.opening.whir),
        ),
        (
            "warp_terminal_whir_final_poly_tamper",
            "terminal.opening.whir.final_poly[0]",
            |bundle| tamper_first_whir_final_poly_value(&mut bundle.proof.terminal.opening.whir),
        ),
    ];
    for (name, field, tamper) in warp_cases {
        let mut bundle = WarpTerminalBundle {
            instance: honest_two_step.instance.clone(),
            proof: honest_two_step.proof.clone(),
            security: honest_two_step.security,
            layout: honest_two_step.layout,
            structure: honest_two_step.structure,
        };
        assert!(tamper(&mut bundle), "{name}: nothing to tamper at {field}");
        expect_malicious_reject(
            name,
            field,
            try_verify_warp_terminal_bundle(fixture, &bundle),
        );
    }
}

fn run_malicious_soundness_tests() {
    let num_variables = parse_first_usize_list_env("P3_WARP_SUMCHECK_K", 2);
    let n = parse_first_usize_list_env("P3_WARP_SUMCHECK_N", 2);
    let arity = warp_fresh_per_step();
    assert!(
        n >= arity && (n - arity).is_multiple_of(arity - 1),
        "malicious tests need N >= arity and N = arity + k * (arity - 1); got N={n}, arity={arity}"
    );

    let fixture = make_warp_fixture(num_variables);
    let witnesses = make_boolean_witnesses(num_variables, n);

    run_warp_malicious_soundness_tests(&fixture, &witnesses, num_variables, arity);

    let mut recursive_bundle = try_build_n_whir_recursive_bundle(&fixture, &witnesses)
        .expect("build honest WHIR-native recursive bundle");
    try_verify_n_whir_recursive_bundle(&recursive_bundle)
        .expect("honest WHIR-native recursive bundle must verify");

    let old_public_input = *recursive_bundle
        .proof
        .public_statement
        .first()
        .expect("recursive bundle has public inputs");
    recursive_bundle.proof.public_statement[0] += EF::ONE;
    expect_malicious_reject(
        "recursive_public_input_tamper",
        "recursive_public_statement[0]",
        try_verify_n_whir_recursive_bundle(&recursive_bundle),
    );
    recursive_bundle.proof.public_statement[0] = old_public_input;

    let old_public_digest = *recursive_bundle
        .proof
        .outer_proof
        .public_io_digest
        .first()
        .expect("recursive outer proof has public digest");
    recursive_bundle.proof.outer_proof.public_io_digest[0] += F::ONE;
    expect_malicious_reject(
        "recursive_public_digest_tamper",
        "outer_proof.public_io_digest[0]",
        try_verify_n_whir_recursive_bundle(&recursive_bundle),
    );
    recursive_bundle.proof.outer_proof.public_io_digest[0] = old_public_digest;

    let (opening_proof_index, opening_claim_index) =
        first_recursive_opening_claim_indices(&recursive_bundle.proof.outer_proof)
            .expect("recursive outer proof has WHIR opening claims");
    let old_opening_claim = recursive_bundle.proof.outer_proof.opening_proofs[opening_proof_index]
        .opening_claims[opening_claim_index]
        .1;
    recursive_bundle.proof.outer_proof.opening_proofs[opening_proof_index].opening_claims
        [opening_claim_index]
        .1 += EF::ONE;
    expect_malicious_reject(
        "recursive_outer_opening_claim_tamper",
        "outer_proof.opening_proofs[*].opening_claims[*].1",
        try_verify_n_whir_recursive_bundle(&recursive_bundle),
    );
    recursive_bundle.proof.outer_proof.opening_proofs[opening_proof_index].opening_claims
        [opening_claim_index]
        .1 = old_opening_claim;

    let (constraint_proof_index, terminal_opening_index) =
        first_poseidon2_terminal_opening_indices(&recursive_bundle.proof.outer_proof)
            .expect("recursive outer proof has a Poseidon2 terminal opening");
    let local_proof = recursive_bundle
        .proof
        .outer_proof
        .constraint_sumcheck_proofs[constraint_proof_index]
        .local_proof
        .as_mut()
        .expect("Poseidon2 local proof exists");
    let old_terminal_opening = local_proof.terminal_openings[terminal_opening_index].value;
    local_proof.terminal_openings[terminal_opening_index].value += EF::ONE;
    expect_malicious_reject(
        "recursive_local_terminal_opening_tamper",
        "outer_proof.constraint_sumcheck_proofs[*].local_proof.terminal_openings[*].value",
        try_verify_n_whir_recursive_bundle(&recursive_bundle),
    );
    recursive_bundle
        .proof
        .outer_proof
        .constraint_sumcheck_proofs[constraint_proof_index]
        .local_proof
        .as_mut()
        .expect("Poseidon2 local proof exists")
        .terminal_openings[terminal_opening_index]
        .value = old_terminal_opening;

    let mut native = build_n_whir_full_pcs(&fixture, &witnesses);
    let (sumcheck_round, sumcheck_eval) =
        first_whir_initial_sumcheck_eval_indices(&native.proofs[0])
            .expect("native WHIR proof has initial sumcheck evaluations");
    native.proofs[0].initial_sumcheck.polynomial_evaluations[sumcheck_round][sumcheck_eval] +=
        EF::ONE;
    expect_malicious_reject(
        "recursive_native_whir_sumcheck_tamper",
        "native.proofs[0].initial_sumcheck.polynomial_evaluations[*][*]",
        try_build_n_whir_recursive_bundle_from_native(&fixture, native)
            .map(|_| ())
            .map_err(|err| err.to_string()),
    );

    let mut native = build_n_whir_full_pcs(&fixture, &witnesses);
    assert!(
        tamper_first_whir_query_value(&mut native.proofs[0]),
        "native WHIR proof has query values"
    );
    expect_malicious_reject(
        "recursive_native_whir_query_value_tamper",
        "native.proofs[0].{rounds,final_queries}[*].queries[*].values[*]",
        try_build_n_whir_recursive_bundle_from_native(&fixture, native)
            .map(|_| ())
            .map_err(|err| err.to_string()),
    );

    let mut native = build_n_whir_full_pcs(&fixture, &witnesses);
    assert!(
        tamper_first_whir_query_index(&mut native.proofs[0]),
        "native WHIR proof has query indices"
    );
    expect_malicious_reject(
        "recursive_native_whir_query_index_tamper",
        "native.proofs[0].{round,final}_query_indices[*]",
        try_build_n_whir_recursive_bundle_from_native(&fixture, native)
            .map(|_| ())
            .map_err(|err| err.to_string()),
    );

    let mut native = build_n_whir_full_pcs(&fixture, &witnesses);
    if tamper_first_whir_round_commitment(&mut native.proofs[0]) {
        expect_malicious_reject(
            "recursive_native_whir_round_commitment_tamper",
            "native.proofs[0].rounds[*].commitment.roots()[0][0]",
            try_build_n_whir_recursive_bundle_from_native(&fixture, native)
                .map(|_| ())
                .map_err(|err| err.to_string()),
        );
    }

    let mut native = build_n_whir_full_pcs(&fixture, &witnesses);
    assert!(
        tamper_first_whir_final_poly_value(&mut native.proofs[0]),
        "native WHIR proof has final polynomial values"
    );
    expect_malicious_reject(
        "recursive_native_whir_final_poly_tamper",
        "native.proofs[0].final_poly[0]",
        try_build_n_whir_recursive_bundle_from_native(&fixture, native)
            .map(|_| ())
            .map_err(|err| err.to_string()),
    );

    let mut native = build_n_whir_full_pcs(&fixture, &witnesses);
    native.claims[0][0].1 += EF::ONE;
    expect_malicious_reject(
        "recursive_native_opening_claim_tamper",
        "native.claims[0][0].1",
        try_build_n_whir_recursive_bundle_from_native(&fixture, native)
            .map(|_| ())
            .map_err(|err| err.to_string()),
    );

    recursive_bundle
        .verifier_key
        .outer_options
        .min_num_variables += 1;
    expect_malicious_reject(
        "recursive_mismatched_verifier_key",
        "verifier_key.outer_options.min_num_variables",
        try_verify_n_whir_recursive_bundle(&recursive_bundle),
    );
    recursive_bundle
        .verifier_key
        .outer_options
        .min_num_variables -= 1;
}

#[derive(Clone, Copy, Debug)]
struct DurationStats {
    min: Duration,
    median: Duration,
    mean: Duration,
    max: Duration,
    stddev: Duration,
}

fn duration_from_nanos(nanos: u128) -> Duration {
    Duration::from_nanos(nanos.min(u64::MAX as u128) as u64)
}

fn duration_stats(samples: &mut [Duration]) -> DurationStats {
    assert!(
        !samples.is_empty(),
        "duration_stats needs at least one sample"
    );
    samples.sort_unstable();
    let len = samples.len();
    let median = if len % 2 == 0 {
        duration_from_nanos((samples[len / 2 - 1].as_nanos() + samples[len / 2].as_nanos()) / 2)
    } else {
        samples[len / 2]
    };
    let sum = samples.iter().map(Duration::as_nanos).sum::<u128>();
    let mean_nanos = sum / len as u128;
    let mean_f64 = mean_nanos as f64;
    let variance = samples
        .iter()
        .map(|sample| {
            let delta = sample.as_nanos() as f64 - mean_f64;
            delta * delta
        })
        .sum::<f64>()
        / len as f64;
    DurationStats {
        min: samples[0],
        median,
        mean: duration_from_nanos(mean_nanos),
        max: samples[len - 1],
        stddev: duration_from_nanos(variance.sqrt() as u128),
    }
}

fn time_paired_stats(
    iterations: usize,
    warmup: usize,
    mut left: impl FnMut(),
    mut right: impl FnMut(),
) -> (DurationStats, DurationStats) {
    for _ in 0..warmup {
        left();
        right();
    }

    let mut left_samples = Vec::with_capacity(iterations);
    let mut right_samples = Vec::with_capacity(iterations);
    for i in 0..iterations {
        if i % 2 == 0 {
            let start = Instant::now();
            left();
            left_samples.push(start.elapsed());
            let start = Instant::now();
            right();
            right_samples.push(start.elapsed());
        } else {
            let start = Instant::now();
            right();
            right_samples.push(start.elapsed());
            let start = Instant::now();
            left();
            left_samples.push(start.elapsed());
        }
    }

    (
        duration_stats(&mut left_samples),
        duration_stats(&mut right_samples),
    )
}

fn time_three_way_stats(
    iterations: usize,
    warmup: usize,
    mut first: impl FnMut(),
    mut second: impl FnMut(),
    mut third: impl FnMut(),
) -> (DurationStats, DurationStats, DurationStats) {
    for _ in 0..warmup {
        first();
        second();
        third();
    }

    let mut first_samples = Vec::with_capacity(iterations);
    let mut second_samples = Vec::with_capacity(iterations);
    let mut third_samples = Vec::with_capacity(iterations);
    for i in 0..iterations {
        match i % 6 {
            0 => {
                measure_into(&mut first_samples, &mut first);
                measure_into(&mut second_samples, &mut second);
                measure_into(&mut third_samples, &mut third);
            }
            1 => {
                measure_into(&mut first_samples, &mut first);
                measure_into(&mut third_samples, &mut third);
                measure_into(&mut second_samples, &mut second);
            }
            2 => {
                measure_into(&mut second_samples, &mut second);
                measure_into(&mut first_samples, &mut first);
                measure_into(&mut third_samples, &mut third);
            }
            3 => {
                measure_into(&mut second_samples, &mut second);
                measure_into(&mut third_samples, &mut third);
                measure_into(&mut first_samples, &mut first);
            }
            4 => {
                measure_into(&mut third_samples, &mut third);
                measure_into(&mut first_samples, &mut first);
                measure_into(&mut second_samples, &mut second);
            }
            _ => {
                measure_into(&mut third_samples, &mut third);
                measure_into(&mut second_samples, &mut second);
                measure_into(&mut first_samples, &mut first);
            }
        }
    }

    (
        duration_stats(&mut first_samples),
        duration_stats(&mut second_samples),
        duration_stats(&mut third_samples),
    )
}

fn measure_into(samples: &mut Vec<Duration>, mut f: impl FnMut()) {
    let start = Instant::now();
    f();
    samples.push(start.elapsed());
}

#[allow(dead_code)]
fn print_progress(message: impl core::fmt::Display) {
    eprintln!("{message}");
    let _ = io::stderr().flush();
}

fn format_duration(d: Duration) -> String {
    let secs = d.as_secs_f64();
    if secs >= 1.0 {
        format!("{secs:.3} s")
    } else if secs >= 1e-3 {
        format!("{:.2} ms", secs * 1e3)
    } else if secs >= 1e-6 {
        format!("{:.2} us", secs * 1e6)
    } else {
        format!("{:.0} ns", secs * 1e9)
    }
}

fn format_warp_over_whir(warp: Duration, whir: Duration) -> String {
    let ratio = warp.as_secs_f64() / whir.as_secs_f64();
    let pct = (ratio - 1.0) * 100.0;
    if ratio >= 1.0 {
        format!("{ratio:.1}x (+{pct:.0}%)")
    } else {
        format!("{ratio:.2}x ({pct:.0}%)")
    }
}

fn format_duration_stats(stats: DurationStats) -> String {
    format!(
        "min={} med={} mean={} max={} sd={}",
        format_duration(stats.min),
        format_duration(stats.median),
        format_duration(stats.mean),
        format_duration(stats.max),
        format_duration(stats.stddev),
    )
}

fn duration_nanos(duration: Duration) -> u128 {
    duration.as_nanos()
}

fn ensure_jsonl_parent(path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        create_dir_all(parent)
            .unwrap_or_else(|err| panic!("create JSONL parent `{}`: {err}", parent.display()));
    }
}

fn reset_jsonl_output(path: &str) {
    ensure_jsonl_parent(path);
    File::create(path).unwrap_or_else(|err| panic!("create JSONL output `{path}`: {err}"));
}

fn append_jsonl_output(path: &str, line: &str) {
    ensure_jsonl_parent(path);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap_or_else(|err| panic!("open JSONL output `{path}`: {err}"));
    writeln!(file, "{line}").unwrap_or_else(|err| panic!("write JSONL output `{path}`: {err}"));
}

fn stats_json(stats: DurationStats) -> String {
    format!(
        "{{\"min\":{},\"median\":{},\"mean\":{},\"max\":{},\"stddev\":{}}}",
        duration_nanos(stats.min),
        duration_nanos(stats.median),
        duration_nanos(stats.mean),
        duration_nanos(stats.max),
        duration_nanos(stats.stddev),
    )
}

fn lane_metrics_json(metrics: LaneMetrics, with_tables: bool) -> String {
    let tables = if with_tables {
        format!(
            ",\"table_count\":{},\"max_table_height\":{},\"total_table_cells\":{},\"outer_proof_bytes\":{},\"native_proof_bytes\":{}",
            metrics.table_count,
            metrics.max_table_height,
            metrics.total_table_cells,
            metrics.proof_bytes,
            metrics.native_proof_bytes
        )
    } else {
        String::new()
    };
    format!(
        "{{\"proof_bytes\":{},\"verifier_payload_bytes\":{},\"total_artifact_bytes\":{},\"commitments\":{},\"opening_claims\":{},\"whir_queries\":{},\"sumcheck_rounds\":{}{}}}",
        metrics.proof_bytes,
        metrics.verifier_payload_bytes,
        metrics.total_artifact_bytes,
        metrics.commitments,
        metrics.opening_claims,
        metrics.whir_queries,
        metrics.sumcheck_rounds,
        tables,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_recursive_compare_jsonl(
    path: &str,
    num_variables: usize,
    n: usize,
    steps: usize,
    arity: usize,
    folding_factor: usize,
    outer_openings: usize,
    iterations: usize,
    warmup: usize,
    independent_prove_stats: DurationStats,
    recursive_prove_stats: DurationStats,
    warp_prove_stats: DurationStats,
    independent_verify_stats: DurationStats,
    recursive_verify_stats: DurationStats,
    warp_verify_stats: DurationStats,
    independent_metrics: LaneMetrics,
    recursive_metrics: LaneMetrics,
    warp_metrics: LaneMetrics,
    recursive_phases: WhirRecursivePhaseDurations,
    warp_phases: &WarpTerminalPhaseDurations,
    warp_verify_phases: Option<&WarpTerminalVerifyPhaseDurations>,
    recursive_bundle: &WhirRecursiveBundle,
    warp_bundle: &WarpTerminalBundle,
) {
    let warp_fields = warp_json_fields(warp_bundle, warp_phases, warp_verify_phases);
    append_jsonl_output(
        path,
        &format!(
            concat!(
                "{{",
                "\"benchmark\":\"recursive_whir_vs_warp_whir_root\",",
                "\"k\":{},",
                "\"n\":{},",
                "\"steps\":{},",
                "\"arity\":{},",
                "\"whir_soundness\":\"{}\",",
                "\"whir_starting_log_inv_rate\":{},",
                "\"whir_folding_factor\":{},",
                "\"recursive_outer_openings\":{},",
                "\"iterations\":{},",
                "\"warmup\":{},",
                "\"parallel_feature\":{},",
                "\"rayon_threads\":{},",
                "\"cpu_available_parallelism\":{},",
                "\"independent_whir_proofs\":{},",
                "\"recursive_public_inputs\":{},",
                "\"recursive_private_inputs\":{},",
                "\"recursive_native_whir_proofs\":{},",
                "\"recursive_mmcs_ops\":{},",
                "{},",
                "\"timing_nanos\":{{",
                "\"independent_prove_median\":{},",
                "\"recursive_prove_median\":{},",
                "\"warp_prove_median\":{},",
                "\"independent_verify_median\":{},",
                "\"recursive_verify_median\":{},",
                "\"warp_verify_median\":{}",
                "}},",
                "\"timing_stats_nanos\":{{",
                "\"independent_prove\":{},",
                "\"recursive_prove\":{},",
                "\"warp_prove\":{},",
                "\"independent_verify\":{},",
                "\"recursive_verify\":{},",
                "\"warp_verify\":{}",
                "}},",
                "\"independent_phases_nanos\":{{",
                "\"full_pcs\":{},",
                "\"total\":{}",
                "}},",
                "\"recursive_phases_nanos\":{{",
                "\"native_whir\":{},",
                "\"circuit_build\":{},",
                "\"trace_generation\":{},",
                "\"outer_proof\":{},",
                "\"total\":{}",
                "}},",
                "\"independent_metrics\":{},",
                "\"recursive_metrics\":{},",
                "\"warp_metrics\":{}",
                "}}"
            ),
            num_variables,
            n,
            steps,
            arity,
            whir_soundness_label(whir_soundness_type()),
            LOG_INV_RATE,
            folding_factor,
            outer_openings,
            iterations,
            warmup,
            cfg!(feature = "parallel"),
            current_num_threads(),
            std::thread::available_parallelism().map_or(1, usize::from),
            recursive_bundle.native.proofs.len(),
            recursive_bundle.recursive_public_inputs,
            recursive_bundle.recursive_private_inputs,
            recursive_bundle.native.proofs.len(),
            recursive_bundle.recursive_mmcs_ops,
            warp_fields,
            duration_nanos(independent_prove_stats.median),
            duration_nanos(recursive_prove_stats.median),
            duration_nanos(warp_prove_stats.median),
            duration_nanos(independent_verify_stats.median),
            duration_nanos(recursive_verify_stats.median),
            duration_nanos(warp_verify_stats.median),
            stats_json(independent_prove_stats),
            stats_json(recursive_prove_stats),
            stats_json(warp_prove_stats),
            stats_json(independent_verify_stats),
            stats_json(recursive_verify_stats),
            stats_json(warp_verify_stats),
            duration_nanos(recursive_phases.native_whir),
            duration_nanos(recursive_phases.native_whir),
            duration_nanos(recursive_phases.native_whir),
            duration_nanos(recursive_phases.circuit_build),
            duration_nanos(recursive_phases.trace_generation),
            duration_nanos(recursive_phases.outer_proof),
            duration_nanos(recursive_phases.total),
            lane_metrics_json(independent_metrics, false),
            lane_metrics_json(recursive_metrics, true),
            lane_metrics_json(warp_metrics, false),
        ),
    );
}

#[allow(clippy::too_many_arguments)]
fn write_warp_whir_root_compare_jsonl(
    path: &str,
    num_variables: usize,
    n: usize,
    steps: usize,
    arity: usize,
    folding_factor: usize,
    iterations: usize,
    warmup: usize,
    whir_prove_stats: DurationStats,
    warp_prove_stats: DurationStats,
    whir_verify_stats: DurationStats,
    warp_verify_stats: DurationStats,
    whir_shape: WhirRoundShape,
    whir_bytes: usize,
    warp_bytes: usize,
    bundle: &WarpTerminalBundle,
    warp_phases: &WarpTerminalPhaseDurations,
    warp_verify_phases: Option<&WarpTerminalVerifyPhaseDurations>,
) {
    let warp_fields = warp_json_fields(bundle, warp_phases, warp_verify_phases);
    append_jsonl_output(
        path,
        &format!(
            concat!(
                "{{",
                "\"benchmark\":\"warp_whir_root_vs_n_whir\",",
                "\"k\":{},",
                "\"n\":{},",
                "\"steps\":{},",
                "\"arity\":{},",
                "\"whir_soundness\":\"{}\",",
                "\"whir_starting_log_inv_rate\":{},",
                "\"whir_folding_factor\":{},",
                "\"iterations\":{},",
                "\"warmup\":{},",
                "\"parallel_feature\":{},",
                "\"rayon_threads\":{},",
                "\"cpu_available_parallelism\":{},",
                "{},",
                "\"whir_shape\":{{",
                "\"rounds\":{},",
                "\"final_sumcheck_rounds\":{},",
                "\"final_queries\":{}",
                "}},",
                "\"timing_nanos\":{{",
                "\"whir_prove_median\":{},",
                "\"warp_prove_median\":{},",
                "\"whir_verify_median\":{},",
                "\"warp_verify_median\":{}",
                "}},",
                "\"timing_stats_nanos\":{{",
                "\"whir_prove\":{},",
                "\"warp_prove\":{},",
                "\"whir_verify\":{},",
                "\"warp_verify\":{}",
                "}},",
                "\"proof_bytes\":{{",
                "\"whir_artifact\":{},",
                "\"warp_proof\":{}",
                "}}",
                "}}"
            ),
            num_variables,
            n,
            steps,
            arity,
            whir_soundness_label(whir_soundness_type()),
            LOG_INV_RATE,
            folding_factor,
            iterations,
            warmup,
            cfg!(feature = "parallel"),
            current_num_threads(),
            std::thread::available_parallelism().map_or(1, usize::from),
            warp_fields,
            whir_shape.rounds,
            whir_shape.final_sumcheck_rounds,
            whir_shape.final_queries,
            duration_nanos(whir_prove_stats.median),
            duration_nanos(warp_prove_stats.median),
            duration_nanos(whir_verify_stats.median),
            duration_nanos(warp_verify_stats.median),
            stats_json(whir_prove_stats),
            stats_json(warp_prove_stats),
            stats_json(whir_verify_stats),
            stats_json(warp_verify_stats),
            whir_bytes,
            warp_bytes,
        ),
    );
}

fn print_warp_whir_root_comparison(num_variable_cases: &[usize], n_values: &[usize]) {
    let iterations = parse_usize_env("P3_WARP_WHIR_ROOT_COMPARE_ITERS", 1).max(1);
    let warmup = parse_usize_env("P3_WARP_WHIR_ROOT_COMPARE_WARMUP", 1);
    let print_phases = env::var("P3_WARP_WHIR_ROOT_PHASES").as_deref() == Ok("1");
    let print_stats = iterations > 1 || env::var("P3_WARP_WHIR_ROOT_STATS").as_deref() == Ok("1");
    let json_path = env::var("P3_WARP_WHIR_ROOT_JSON")
        .ok()
        .filter(|path| !path.is_empty());
    if let Some(path) = &json_path {
        reset_jsonl_output(path);
    }
    let arity = warp_fresh_per_step();
    let folding_factor = whir_folding_factor();
    let soundness = whir_soundness_type();
    let soundness_label = whir_soundness_label(soundness);
    eprintln!();
    eprintln!("=== WHIR-backed WARP root vs N full WHIR PCS comparison ===");
    eprintln!("    WHIR lane: N full WhirPcs commit+open proofs and WhirPcs verifications.");
    eprintln!(
        "    WARP lane: V_ACC chain with Merkle-authenticated shift queries + one terminal WHIR proof on the final accumulator."
    );
    eprintln!(
        "    WARP arity: {arity} fresh inputs in the first step, then {} per chained step.",
        arity - 1
    );
    eprintln!("    WHIR folding factor: {folding_factor} variables per folding round.");
    eprintln!("    WHIR soundness mode: {soundness_label} (set P3_WHIR_SOUNDNESS=ud or ld).");
    eprintln!(
        "    Times are paired medians over {iterations} sample(s) after {warmup} warmup iteration(s)."
    );
    eprintln!(
        "    Each sample alternates WHIR/WARP order to reduce thermal, allocator, and scheduler bias."
    );
    if print_phases {
        eprintln!("    Extra WARP phase timings are single setup runs used for verifier input.");
    }
    if let Some(path) = &json_path {
        eprintln!("    JSONL rows: {path}");
    }
    eprintln!(
        "{:<6}{:<8}{:<8}{:<10}{:<10}{:<12}{:<16}{:<16}{:<24}{:<16}{:<16}{:<24}",
        "k",
        "N",
        "steps",
        "oracles",
        "claims",
        "WHIR cons",
        "whir prove",
        "warp prove",
        "prove Δ",
        "whir verify",
        "warp verify",
        "verify Δ"
    );

    for &num_variables in num_variable_cases {
        for &n in n_values {
            if n < arity || (n - arity) % (arity - 1) != 0 {
                eprintln!(
                    "{:<6}{:<8}{:<8}{:<10}{:<10}{:<12}{:<16}{:<16}{:<24}{:<16}{:<16}{:<24}",
                    num_variables,
                    n,
                    "-",
                    "-",
                    "-",
                    "-",
                    "skip",
                    "skip",
                    "-",
                    "skip",
                    "skip",
                    "invalid WARP N"
                );
                continue;
            }

            let fixture = make_warp_fixture(num_variables);
            let warp_witnesses = make_boolean_witnesses(num_variables, n);
            let steps = step_plan(n, arity).len();

            print_progress(format!(
                "    running k={num_variables}, N={n}: paired WHIR/WARP prover samples..."
            ));
            let (whir_prove_stats, warp_prove_stats) = time_paired_stats(
                iterations,
                warmup,
                || {
                    prove_n_whir_full_pcs(&fixture, &warp_witnesses);
                },
                || {
                    prove_warp_terminal(&fixture, &warp_witnesses);
                },
            );
            print_progress(format!(
                "    running k={num_variables}, N={n}: verifier setup..."
            ));
            let whir_bundle = build_n_whir_full_pcs(&fixture, &warp_witnesses);
            let (bundle, warp_phases) =
                build_warp_terminal_bundle_with_phases(&fixture, &warp_witnesses);
            let whir_shape = whir_round_shape(&fixture.mmcs, num_variables);
            let whir_bytes = whir_full_bundle_bytes(&whir_bundle);
            let warp_bytes = warp_proof_size_breakdown(&bundle).total_bytes;
            let warp_verify_phases =
                Some(verify_warp_terminal_bundle_with_phases(&fixture, &bundle));
            print_progress(format!(
                "    running k={num_variables}, N={n}: paired WHIR/WARP verifier samples..."
            ));
            let (whir_verify_stats, warp_verify_stats) = time_paired_stats(
                iterations,
                warmup,
                || {
                    verify_n_whir_full_pcs_bundle(&fixture, &whir_bundle);
                },
                || {
                    verify_warp_terminal_bundle(&fixture, &bundle);
                },
            );
            if let Some(path) = &json_path {
                write_warp_whir_root_compare_jsonl(
                    path,
                    num_variables,
                    n,
                    steps,
                    arity,
                    folding_factor,
                    iterations,
                    warmup,
                    whir_prove_stats,
                    warp_prove_stats,
                    whir_verify_stats,
                    warp_verify_stats,
                    whir_shape,
                    whir_bytes,
                    warp_bytes,
                    &bundle,
                    &warp_phases,
                    warp_verify_phases.as_ref(),
                );
            }

            eprintln!(
                "{:<6}{:<8}{:<8}{:<10}{:<10}{:<12}{:<16}{:<16}{:<24}{:<16}{:<16}{:<24}",
                num_variables,
                n,
                steps,
                bundle.structure.root_oracles,
                bundle.structure.root_claims,
                bundle.structure.whir_constraints,
                format_duration(whir_prove_stats.median),
                format_duration(warp_prove_stats.median),
                format_warp_over_whir(warp_prove_stats.median, whir_prove_stats.median),
                format_duration(whir_verify_stats.median),
                format_duration(warp_verify_stats.median),
                format_warp_over_whir(warp_verify_stats.median, whir_verify_stats.median),
            );
            if print_stats {
                eprintln!(
                    "      Prove stats:  WHIR [{}] | WARP [{}]",
                    format_duration_stats(whir_prove_stats),
                    format_duration_stats(warp_prove_stats),
                );
                eprintln!(
                    "      Verify stats: WHIR [{}] | WARP [{}]",
                    format_duration_stats(whir_verify_stats),
                    format_duration_stats(warp_verify_stats),
                );
            }
            print_warp_terminal_summary(&bundle, &warp_phases, warp_verify_phases.as_ref());
            if print_phases {
                eprintln!(
                    "      WHIR shape: rounds={} final_sumcheck_rounds={} final_queries={}; serialized bytes: WHIR_artifact={} WARP_proof={} ({})",
                    whir_shape.rounds,
                    whir_shape.final_sumcheck_rounds,
                    whir_shape.final_queries,
                    whir_bytes,
                    warp_bytes,
                    format_warp_over_whir(
                        Duration::from_nanos(warp_bytes as u64),
                        Duration::from_nanos(whir_bytes as u64),
                    ),
                );
            }
        }
    }
    eprintln!();
}

fn print_warp_whir_root_verify_profile(num_variable_cases: &[usize], n_values: &[usize]) {
    let iterations = parse_usize_env("P3_WARP_WHIR_ROOT_VERIFY_ITERS", 64).max(1);
    let warmup = parse_usize_env("P3_WARP_WHIR_ROOT_VERIFY_WARMUP", 2);
    let arity = warp_fresh_per_step();
    eprintln!();
    eprintln!("=== WARP terminal verifier-only profile harness ===");
    eprintln!(
        "    Builds one WARP proof, then repeatedly verifies it to make verifier profiling visible."
    );
    eprintln!(
        "    Times are medians over {iterations} verifier sample(s) after {warmup} warmup iteration(s)."
    );
    eprintln!(
        "{:<6}{:<8}{:<8}{:<16}{:<16}{:<16}{:<16}",
        "k", "N", "steps", "verify", "setup", "verify_steps", "terminal",
    );

    for &num_variables in num_variable_cases {
        for &n in n_values {
            if n < arity || (n - arity) % (arity - 1) != 0 {
                eprintln!(
                    "{:<6}{:<8}{:<8}{:<16}{:<16}{:<16}{:<16}",
                    num_variables, n, "-", "skip", "-", "-", "invalid N",
                );
                continue;
            }

            let fixture = make_warp_fixture(num_variables);
            let warp_witnesses = make_boolean_witnesses(num_variables, n);
            let steps = step_plan(n, arity).len();

            print_progress(format!(
                "    running k={num_variables}, N={n}: building one WARP proof..."
            ));
            let (bundle, _warp_phases) =
                build_warp_terminal_bundle_with_phases(&fixture, &warp_witnesses);

            for _ in 0..warmup {
                verify_warp_terminal_bundle(&fixture, &bundle);
            }

            print_progress(format!(
                "    running k={num_variables}, N={n}: verifier-only samples..."
            ));
            let mut total_samples = Vec::with_capacity(iterations);
            let mut last_phases = WarpTerminalVerifyPhaseDurations::default();
            for _ in 0..iterations {
                let phases = verify_warp_terminal_bundle_with_phases(&fixture, &bundle);
                total_samples.push(phases.total);
                last_phases = phases;
            }
            let stats = duration_stats(&mut total_samples);

            eprintln!(
                "{:<6}{:<8}{:<8}{:<16}{:<16}{:<16}{:<16}",
                num_variables,
                n,
                steps,
                format_duration(stats.median),
                format_duration(last_phases.setup),
                format_duration(last_phases.verify_steps),
                format_duration(last_phases.terminal_verify),
            );
            eprintln!(
                "      Verify stats: WARP [{}]",
                format_duration_stats(stats)
            );
        }
    }
    eprintln!();
}

fn print_recursive_whir_vs_warp_comparison(num_variable_cases: &[usize], n_values: &[usize]) {
    let iterations = parse_usize_env("P3_WHIR_RECURSIVE_COMPARE_ITERS", 1).max(1);
    let warmup = parse_usize_env("P3_WHIR_RECURSIVE_COMPARE_WARMUP", 0);
    let arity = warp_fresh_per_step();
    let folding_factor = whir_folding_factor();
    let soundness = whir_soundness_type();
    let soundness_label = whir_soundness_label(soundness);
    let outer_openings = whir_native_circuit_options().openings_per_table;
    let cpu_parallelism = std::thread::available_parallelism().map_or(1, usize::from);
    let print_phases = env::var("P3_WHIR_RECURSIVE_PHASES").as_deref() == Ok("1");
    let json_path = env::var("P3_WHIR_RECURSIVE_JSON")
        .ok()
        .filter(|path| !path.trim().is_empty());
    let native_json_path = env::var("P3_WHIR_NATIVE_JSON")
        .ok()
        .filter(|path| !path.trim().is_empty());
    if let Some(path) = &json_path {
        reset_jsonl_output(path);
    }
    if let Some(path) = &native_json_path {
        reset_jsonl_output(path);
    }
    eprintln!();
    eprintln!(
        "=== Independent WHIR vs recursive N-WHIR aggregate proof vs WARP (terminal WHIR) comparison ==="
    );
    eprintln!(
        "    Independent lane: build and verify N full native WHIR PCS proofs with no aggregation."
    );
    eprintln!(
        "    Recursive lane: build N native WHIR proofs, run one verifier circuit for those N proofs, then use the WHIR-native outer path for its trace."
    );
    eprintln!(
        "    Outer recursive proof: WHIR-native table proof with committed read columns, a witness read bus, shifted Poseidon2 next-row columns, local sumchecks, WHIR openings, and public/shape binding."
    );
    eprintln!(
        "    WARP lane: V_ACC chain with Merkle-authenticated shift queries plus one terminal WHIR proof, kept outside recursion."
    );
    eprintln!(
        "    Comparison contract: all lanes use the same Boolean witnesses, k/N grid, KoalaBear D4 field, WHIR folding factor, MMCS, challenger, and Reed-Solomon code."
    );
    eprintln!(
        "    Recursive prove samples rebuild the verifier circuit (circuit build, witness generation, trace) inside every sample; the outer prover does not self-verify in timed runs."
    );
    eprintln!(
        "    WHIR folding factor: configured {folding_factor}, clamped to k for tiny smoke cases, and raised per table when needed for field two-adicity; recursive outer openings per table: {outer_openings}."
    );
    eprintln!("    WHIR soundness mode: {soundness_label} (set P3_WHIR_SOUNDNESS=ud or ld).");
    eprintln!(
        "    parallel_feature={} rayon_threads={} cpu_available_parallelism={}",
        cfg!(feature = "parallel"),
        current_num_threads(),
        cpu_parallelism,
    );
    eprintln!(
        "    Recursive prove samples include native WHIR proofs, verifier-circuit witness generation, and the outer WHIR-native proof. Independent WHIR samples stop after the N native proofs."
    );
    eprintln!(
        "    Times are medians over {iterations} sample(s) after {warmup} warmup iteration(s); verifier timings are paired."
    );
    if print_phases {
        eprintln!(
            "    Phase timings are single setup runs: recursive native-WHIR/circuit/trace/outer-proof and WARP setup/V_ACC/terminal-prove."
        );
        eprintln!(
            "    Inner outer-proof breakdown: set P3_WHIR_NATIVE_PHASES=1 for per-phase/table WHIR-native timings; set P3_WHIR_NATIVE_JSON=/path/file.jsonl for JSONL rows."
        );
    }
    if let Some(path) = &json_path {
        eprintln!("    JSONL rows: {path}");
    }
    if let Some(path) = &native_json_path {
        eprintln!("    WHIR-native JSONL rows: {path}");
    }
    eprintln!(
        "{:<6}{:<8}{:<8}{:<18}{:<18}{:<18}{:<18}{:<22}{:<18}{:<18}{:<18}{:<18}{:<22}{:<14}{:<14}{:<14}{:<14}",
        "k",
        "N",
        "steps",
        "indep prove",
        "recursive prove",
        "warp prove",
        "WARP/ind prove",
        "WARP/rec prove",
        "indep verify",
        "recursive verify",
        "warp verify",
        "WARP/ind verify",
        "WARP/rec verify",
        "ind proof B",
        "rec proof B",
        "warp proof B",
        "mmcs ops",
    );

    for &num_variables in num_variable_cases {
        for &n in n_values {
            if n < arity || (n - arity) % (arity - 1) != 0 {
                eprintln!(
                    "{:<6}{:<8}{:<8}{:<18}{:<18}{:<18}{:<18}{:<22}{:<18}{:<18}{:<18}{:<18}{:<22}{:<14}{:<14}{:<14}{:<14}",
                    num_variables,
                    n,
                    "-",
                    "skip",
                    "skip",
                    "skip",
                    "-",
                    "-",
                    "skip",
                    "skip",
                    "skip",
                    "-",
                    "invalid WARP N",
                    "-",
                    "-",
                    "-",
                    "-",
                );
                continue;
            }

            let fixture = make_warp_fixture(num_variables);
            let warp_witnesses = make_boolean_witnesses(num_variables, n);
            let steps = step_plan(n, arity).len();

            print_progress(format!(
                "    running k={num_variables}, N={n}: recursive verifier setup..."
            ));
            let (recursive_bundle, recursive_phases) =
                match try_build_n_whir_recursive_bundle_with_phases(&fixture, &warp_witnesses) {
                    Ok(bundle) => bundle,
                    Err(err) => panic!("build WHIR-native recursive circuit proof failed: {err}"),
                };

            print_progress(format!(
                "    running k={num_variables}, N={n}: independent-WHIR/recursive-WHIR/WARP prover samples..."
            ));
            let (independent_prove_stats, recursive_prove_stats, warp_prove_stats) =
                time_three_way_stats(
                    iterations,
                    warmup,
                    || {
                        prove_n_whir_full_pcs(&fixture, &warp_witnesses);
                    },
                    || {
                        prove_n_whir_recursive(&fixture, &warp_witnesses);
                    },
                    || {
                        prove_warp_terminal(&fixture, &warp_witnesses);
                    },
                );

            print_progress(format!(
                "    running k={num_variables}, N={n}: WARP verifier setup..."
            ));
            let (warp_bundle, _warp_phases) =
                build_warp_terminal_bundle_with_phases(&fixture, &warp_witnesses);
            let independent_metrics = independent_whir_lane_metrics(&recursive_bundle.native);
            let recursive_metrics = recursive_lane_metrics(&recursive_bundle);
            let warp_metrics = warp_lane_metrics(&warp_bundle);
            let recursive_verify_phases = if print_phases {
                Some(
                    try_verify_n_whir_recursive_bundle_with_phases(&recursive_bundle)
                        .expect("recursive verify phase timing"),
                )
            } else {
                None
            };
            let warp_verify_phases = Some(verify_warp_terminal_bundle_with_phases(
                &fixture,
                &warp_bundle,
            ));

            print_progress(format!(
                "    running k={num_variables}, N={n}: independent-WHIR/recursive-WHIR/WARP verifier samples..."
            ));
            let (independent_verify_stats, recursive_verify_stats, warp_verify_stats) =
                time_three_way_stats(
                    iterations,
                    warmup,
                    || {
                        verify_n_whir_full_pcs_bundle(&fixture, &recursive_bundle.native);
                    },
                    || {
                        verify_n_whir_recursive_bundle(&recursive_bundle);
                    },
                    || {
                        verify_warp_terminal_bundle(&fixture, &warp_bundle);
                    },
                );

            eprintln!(
                "{:<6}{:<8}{:<8}{:<18}{:<18}{:<18}{:<18}{:<22}{:<18}{:<18}{:<18}{:<18}{:<22}{:<14}{:<14}{:<14}{:<14}",
                num_variables,
                n,
                steps,
                format_duration(independent_prove_stats.median),
                format_duration(recursive_prove_stats.median),
                format_duration(warp_prove_stats.median),
                format_warp_over_whir(warp_prove_stats.median, independent_prove_stats.median),
                format_warp_over_whir(warp_prove_stats.median, recursive_prove_stats.median),
                format_duration(independent_verify_stats.median),
                format_duration(recursive_verify_stats.median),
                format_duration(warp_verify_stats.median),
                format_warp_over_whir(warp_verify_stats.median, independent_verify_stats.median),
                format_warp_over_whir(warp_verify_stats.median, recursive_verify_stats.median),
                independent_metrics.proof_bytes,
                recursive_metrics.proof_bytes,
                warp_metrics.proof_bytes,
                recursive_bundle.recursive_mmcs_ops,
            );
            eprintln!(
                "      Independent WHIR metrics: proof_bytes={} verifier_payload_bytes={} total_artifact_bytes={} commitments={} opening_claims={} whir_queries={} sumcheck_rounds={}",
                independent_metrics.proof_bytes,
                independent_metrics.verifier_payload_bytes,
                independent_metrics.total_artifact_bytes,
                independent_metrics.commitments,
                independent_metrics.opening_claims,
                independent_metrics.whir_queries,
                independent_metrics.sumcheck_rounds,
            );
            eprintln!(
                "      Recursive stats: public_inputs={} private_inputs={} native_whir_proofs={}",
                recursive_bundle.recursive_public_inputs,
                recursive_bundle.recursive_private_inputs,
                recursive_bundle.native.proofs.len(),
            );
            eprintln!(
                "      Recursive proof bytes: outer_proof={} native_proofs={}",
                recursive_metrics.proof_bytes, recursive_metrics.native_proof_bytes,
            );
            eprintln!(
                "      Recursive metrics: proof_bytes={} verifier_payload_bytes={} total_artifact_bytes={} commitments={} opening_claims={} whir_queries={} sumcheck_rounds={} table_count={} max_table_height={} total_table_cells={}",
                recursive_metrics.proof_bytes,
                recursive_metrics.verifier_payload_bytes,
                recursive_metrics.total_artifact_bytes,
                recursive_metrics.commitments,
                recursive_metrics.opening_claims,
                recursive_metrics.whir_queries,
                recursive_metrics.sumcheck_rounds,
                recursive_metrics.table_count,
                recursive_metrics.max_table_height,
                recursive_metrics.total_table_cells,
            );
            eprintln!(
                "      WARP metrics: proof_bytes={} verifier_payload_bytes={} total_artifact_bytes={} commitments={} opening_claims={} whir_queries={} sumcheck_rounds={}",
                warp_metrics.proof_bytes,
                warp_metrics.verifier_payload_bytes,
                warp_metrics.total_artifact_bytes,
                warp_metrics.commitments,
                warp_metrics.opening_claims,
                warp_metrics.whir_queries,
                warp_metrics.sumcheck_rounds,
            );
            print_warp_terminal_summary(&warp_bundle, &_warp_phases, warp_verify_phases.as_ref());
            if print_phases {
                let recursive_verify_phases = recursive_verify_phases
                    .as_ref()
                    .expect("recursive verify phases exist");
                eprintln!(
                    "      Recursive phases: native_whir={} circuit_build={} trace_generation={} outer_proof={} total={}",
                    format_duration(recursive_phases.native_whir),
                    format_duration(recursive_phases.circuit_build),
                    format_duration(recursive_phases.trace_generation),
                    format_duration(recursive_phases.outer_proof),
                    format_duration(recursive_phases.total),
                );
                eprintln!(
                    "      Recursive verify phases: outer_verify={} total={}",
                    format_duration(recursive_verify_phases.outer_verify),
                    format_duration(recursive_verify_phases.total),
                );
            }
            if let Some(path) = &json_path {
                write_recursive_compare_jsonl(
                    path,
                    num_variables,
                    n,
                    steps,
                    arity,
                    folding_factor,
                    outer_openings,
                    iterations,
                    warmup,
                    independent_prove_stats,
                    recursive_prove_stats,
                    warp_prove_stats,
                    independent_verify_stats,
                    recursive_verify_stats,
                    warp_verify_stats,
                    independent_metrics,
                    recursive_metrics,
                    warp_metrics,
                    recursive_phases,
                    &_warp_phases,
                    warp_verify_phases.as_ref(),
                    &recursive_bundle,
                    &warp_bundle,
                );
            }
        }
    }
    eprintln!();
}

fn print_recursive_whir_only(num_variable_cases: &[usize], n_values: &[usize]) {
    let iterations = parse_usize_env("P3_WHIR_RECURSIVE_COMPARE_ITERS", 1).max(1);
    let warmup = parse_usize_env("P3_WHIR_RECURSIVE_COMPARE_WARMUP", 0);
    let print_phases = env::var("P3_WHIR_RECURSIVE_PHASES").as_deref() == Ok("1");
    eprintln!();
    eprintln!("=== Recursive WHIR-native aggregate proof smoke ===");
    eprintln!(
        "    Lane: build N native WHIR proofs, verify them in one circuit, then prove that verifier trace with the WHIR-native outer path."
    );
    eprintln!(
        "    Times are medians over {iterations} sample(s) after {warmup} warmup iteration(s)."
    );
    eprintln!(
        "{:<6}{:<8}{:<18}{:<18}{:<14}{:<14}{:<14}{:<14}{:<14}",
        "k",
        "N",
        "recursive prove",
        "recursive verify",
        "proof B",
        "payload B",
        "queries",
        "sumchecks",
        "mmcs ops",
    );

    for &num_variables in num_variable_cases {
        for &n in n_values {
            let fixture = make_warp_fixture(num_variables);
            let witnesses = make_boolean_witnesses(num_variables, n);
            print_progress(format!(
                "    running k={num_variables}, N={n}: recursive WHIR setup..."
            ));
            let (bundle, phases) =
                match try_build_n_whir_recursive_bundle_with_phases(&fixture, &witnesses) {
                    Ok(bundle) => bundle,
                    Err(WhirNativeCircuitError::UnsupportedSoundComponent(message)) => {
                        eprintln!(
                            "{:<6}{:<8}{:<18}{:<18}{:<14}{:<14}{:<14}{:<14}{:<14}",
                            num_variables, n, "unsupported", "unsupported", "-", "-", "-", "-", "-",
                        );
                        eprintln!("      Recursive lane unsupported: {message}");
                        continue;
                    }
                    Err(err) => panic!("build WHIR-native recursive circuit proof failed: {err}"),
                };
            let metrics = recursive_lane_metrics(&bundle);
            let verify_phases = if print_phases {
                Some(
                    try_verify_n_whir_recursive_bundle_with_phases(&bundle)
                        .expect("recursive verify phase timing"),
                )
            } else {
                None
            };

            print_progress(format!(
                "    running k={num_variables}, N={n}: recursive WHIR samples..."
            ));
            let (prove_stats, verify_stats) = time_paired_stats(
                iterations,
                warmup,
                || {
                    prove_n_whir_recursive(&fixture, &witnesses);
                },
                || {
                    verify_n_whir_recursive_bundle(&bundle);
                },
            );

            eprintln!(
                "{:<6}{:<8}{:<18}{:<18}{:<14}{:<14}{:<14}{:<14}{:<14}",
                num_variables,
                n,
                format_duration(prove_stats.median),
                format_duration(verify_stats.median),
                metrics.proof_bytes,
                metrics.verifier_payload_bytes,
                metrics.whir_queries,
                metrics.sumcheck_rounds,
                bundle.recursive_mmcs_ops,
            );
            if print_phases {
                let verify_phases = verify_phases
                    .as_ref()
                    .expect("recursive verify phases exist");
                eprintln!(
                    "      Recursive phases: native_whir={} circuit_build={} trace_generation={} outer_proof={} total={}",
                    format_duration(phases.native_whir),
                    format_duration(phases.circuit_build),
                    format_duration(phases.trace_generation),
                    format_duration(phases.outer_proof),
                    format_duration(phases.total),
                );
                eprintln!(
                    "      Recursive verify phases: outer_verify={} total={}",
                    format_duration(verify_phases.outer_verify),
                    format_duration(verify_phases.total),
                );
            }
        }
    }
    eprintln!();
}

// ---------------------------------------------------------------------------
// PESAT comparison: N independent WHIR Boolean proofs vs WARP terminal.
// ---------------------------------------------------------------------------

/// One independent Boolean-relation proof: a WHIR commitment to `w`, the
/// degree-3 sumcheck of `sum_c eq(beta, c) w[c] (w[c] - 1) = 0`, the claimed
/// `v = MLE(w)(r)`, and one WHIR opening proof of `(r, v)`.
#[derive(Serialize)]
struct IndependentBooleanProof {
    commitment: MyCommitment,
    sumcheck: SumcheckProof<EF>,
    message_eval: EF,
    whir: MyWhirProof,
}

#[derive(Clone, Copy, Debug, Default)]
struct IndependentProvePhases {
    commit: Duration,
    sumcheck: Duration,
    open: Duration,
}

#[derive(Clone, Copy, Debug, Default)]
struct IndependentVerifyPhases {
    parse_commitment: Duration,
    sumcheck: Duration,
    open: Duration,
}

/// How the independent prover treats a witness that may not be Boolean.
#[derive(Clone, Copy, PartialEq, Eq)]
enum IndependentProveMode {
    /// Claim a zero sum; fail if the witness is not Boolean.
    Honest,
    /// Claim the actual (non-zero) sum and run the sumcheck on it, as a prover
    /// following the protocol on a false statement would. Only used by the
    /// untimed negative check.
    ClaimActualSum,
}

fn prove_independent_boolean(
    fixture: &WarpKernelFixture,
    witness: &[F],
    mode: IndependentProveMode,
) -> Result<(IndependentBooleanProof, IndependentProvePhases), String> {
    let num_variables = fixture.code.log_msg_len();
    let mut challenger = BenchChallenger::new();

    let start = Instant::now();
    let (commitment, prover_data) = fixture
        .pcs
        .commit_deferred(RowMajorMatrix::new(witness.to_vec(), 1), &mut challenger);
    let commit = start.elapsed();

    let start = Instant::now();
    let beta: Vec<EF> = (0..num_variables)
        .map(|_| challenger.sample_algebra_element())
        .collect();
    let message: Vec<EF> = witness.iter().map(|&value| EF::from(value)).collect();
    let claimed_sum = match mode {
        IndependentProveMode::Honest => EF::ZERO,
        IndependentProveMode::ClaimActualSum => Poly::new_from_point(&beta, EF::ONE)
            .as_slice()
            .iter()
            .zip(&message)
            .map(|(&weight, &value)| weight * value * (value - EF::ONE))
            .sum(),
    };
    let (sumcheck, r_fin, final_claim, message_eval) =
        boolean_sumcheck::<F, EF, _>(&beta, claimed_sum, &message, &mut challenger)
            .map_err(|err| format!("Boolean sumcheck: {err}"))?;
    if Point::eval_eq(&beta, &r_fin) * message_eval * (message_eval - EF::ONE) != final_claim {
        return Err("Boolean sumcheck final claim mismatch".to_string());
    }
    challenger.observe_algebra_element(message_eval);
    let sumcheck_time = start.elapsed();

    let start = Instant::now();
    let (opened, whir) =
        fixture
            .pcs
            .open_deferred(prover_data, &[vec![Point::new(r_fin)]], &mut challenger);
    let open = start.elapsed();
    if opened.first().and_then(|values| values.first()) != Some(&message_eval) {
        return Err("WHIR opening disagrees with the sumcheck message evaluation".to_string());
    }

    Ok((
        IndependentBooleanProof {
            commitment,
            sumcheck,
            message_eval,
            whir,
        },
        IndependentProvePhases {
            commit,
            sumcheck: sumcheck_time,
            open,
        },
    ))
}

fn verify_independent_boolean(
    fixture: &WarpKernelFixture,
    proof: &IndependentBooleanProof,
) -> Result<IndependentVerifyPhases, String> {
    let num_variables = fixture.code.log_msg_len();
    let mut challenger = BenchChallenger::new();

    let start = Instant::now();
    let parsed = fixture
        .pcs
        .parse_initial_commitment(&proof.commitment, &proof.whir, &mut challenger)
        .map_err(|err| format!("WHIR commitment rejected: {err}"))?;
    let parse_commitment = start.elapsed();

    let start = Instant::now();
    let beta: Vec<EF> = (0..num_variables)
        .map(|_| challenger.sample_algebra_element())
        .collect();
    let (r_fin, final_claim) = verify_sumcheck::<F, EF, _>(
        &proof.sumcheck,
        &mut challenger,
        EF::ZERO,
        num_variables,
        3,
        "independent-boolean",
    )
    .map_err(|err| format!("Boolean sumcheck rejected: {err}"))?;
    let v = proof.message_eval;
    if Point::eval_eq(&beta, r_fin.as_slice()) * v * (v - EF::ONE) != final_claim {
        return Err("Boolean sumcheck final claim mismatch".to_string());
    }
    challenger.observe_algebra_element(v);
    let sumcheck = start.elapsed();

    let start = Instant::now();
    fixture
        .pcs
        .verify_deferred_after_commitment(
            &parsed,
            &[vec![(r_fin, v)]],
            &proof.whir,
            &mut challenger,
        )
        .map_err(|err| format!("WHIR opening rejected: {err}"))?;
    let open = start.elapsed();

    Ok(IndependentVerifyPhases {
        parse_commitment,
        sumcheck,
        open,
    })
}

/// N independent proofs, sequential over the instances (each WHIR call is
/// internally rayon-parallel), one fresh challenger per instance. Same policy
/// as the legacy independent lane.
fn prove_n_independent_boolean(
    fixture: &WarpKernelFixture,
    witnesses: &[Vec<F>],
) -> (Vec<IndependentBooleanProof>, IndependentProvePhases) {
    let mut proofs = Vec::with_capacity(witnesses.len());
    let mut total = IndependentProvePhases::default();
    for witness in witnesses {
        let (proof, phases) =
            prove_independent_boolean(fixture, witness, IndependentProveMode::Honest)
                .expect("independent Boolean proof");
        total.commit += phases.commit;
        total.sumcheck += phases.sumcheck;
        total.open += phases.open;
        proofs.push(proof);
    }
    (proofs, total)
}

fn verify_n_independent_boolean(
    fixture: &WarpKernelFixture,
    proofs: &[IndependentBooleanProof],
) -> Result<IndependentVerifyPhases, String> {
    let mut total = IndependentVerifyPhases::default();
    for (i, proof) in proofs.iter().enumerate() {
        let phases = verify_independent_boolean(fixture, proof)
            .map_err(|err| format!("independent proof {i}: {err}"))?;
        total.parse_commitment += phases.parse_commitment;
        total.sumcheck += phases.sumcheck;
        total.open += phases.open;
    }
    Ok(total)
}

/// Untimed setup check: the independent verifier accepts an honest proof and
/// rejects both a tampered proof and the proof of a non-Boolean witness.
fn check_independent_boolean_negative(fixture: &WarpKernelFixture, witness: &[F]) {
    let (honest, _) = prove_independent_boolean(fixture, witness, IndependentProveMode::Honest)
        .expect("honest independent proof");
    verify_independent_boolean(fixture, &honest).expect("honest independent proof must verify");

    let mut bad_witness = witness.to_vec();
    bad_witness[0] = F::TWO;
    assert!(
        prove_independent_boolean(fixture, &bad_witness, IndependentProveMode::Honest).is_err(),
        "honest prover must refuse a non-Boolean witness"
    );
    let (forged, _) =
        prove_independent_boolean(fixture, &bad_witness, IndependentProveMode::ClaimActualSum)
            .expect("protocol-following proof of a false statement");
    assert!(
        verify_independent_boolean(fixture, &forged).is_err(),
        "independent verifier accepted a non-Boolean witness"
    );

    let mut tampered = honest;
    tampered.message_eval += EF::ONE;
    assert!(
        verify_independent_boolean(fixture, &tampered).is_err(),
        "independent verifier accepted a tampered message evaluation"
    );
}

fn median_of(samples: &mut [Duration]) -> Duration {
    duration_stats(samples).median
}

fn pesat_common_fields(lane: &str, k: usize, n: usize, samples: usize, warmup: usize) -> String {
    format!(
        concat!(
            "\"lane\":\"{}\",",
            "\"field\":\"KoalaBear\",",
            "\"k\":{},",
            "\"n\":{},",
            "\"security_level\":{},",
            "\"threads\":{},",
            "\"samples\":{},",
            "\"warmup\":{},",
            "\"whir_soundness\":\"{}\",",
            "\"log_inv_rate\":{},",
            "\"folding_factor\":{},",
            "\"pow_bits\":0"
        ),
        lane,
        k,
        n,
        whir_security_level(),
        current_num_threads(),
        samples,
        warmup,
        whir_soundness_label(whir_soundness_type()),
        LOG_INV_RATE,
        whir_folding_factor(),
    )
}

fn run_pesat_compare(num_variable_cases: &[usize], n_values: &[usize]) {
    let iterations = parse_usize_env("P3_WARP_WHIR_ROOT_COMPARE_ITERS", 1).max(1);
    let warmup = parse_usize_env("P3_WARP_WHIR_ROOT_COMPARE_WARMUP", 1);
    let json_path = env::var("P3_WARP_PESAT_JSON")
        .ok()
        .filter(|path| !path.is_empty());
    let arity = warp_fresh_per_step();
    eprintln!();
    eprintln!("=== PESAT comparison: N independent WHIR Boolean proofs vs WARP terminal ===");
    eprintln!(
        "    Both lanes prove: every witness is Boolean. Medians over {iterations} sample(s), {warmup} warmup; lane order alternates."
    );
    if let Some(path) = &json_path {
        eprintln!("    JSONL rows (appended): {path}");
    }

    for &k in num_variable_cases {
        for &n in n_values {
            if n < arity || (n - arity) % (arity - 1) != 0 {
                eprintln!("    skip k={k} N={n}: invalid WARP N for arity {arity}");
                continue;
            }
            let fixture = make_warp_fixture(k);
            let witnesses = make_boolean_witnesses(k, n);
            let steps = step_plan(n, arity).len();

            // Untimed negative check (once per k, on the first witness).
            check_independent_boolean_negative(&fixture, &witnesses[0]);

            let mut ind_prove = Vec::with_capacity(iterations);
            let mut ind_commit = Vec::with_capacity(iterations);
            let mut ind_sumcheck = Vec::with_capacity(iterations);
            let mut ind_open = Vec::with_capacity(iterations);
            let mut warp_prove = Vec::with_capacity(iterations);
            let mut warp_acc = Vec::with_capacity(iterations);
            let mut warp_term = Vec::with_capacity(iterations);
            let mut last_ind = None;
            let mut last_warp = None;

            for sample in 0..warmup + iterations {
                let measured = sample >= warmup;
                let independent_first = sample % 2 == 0;
                for lane_is_independent in [independent_first, !independent_first] {
                    if lane_is_independent {
                        let start = Instant::now();
                        let (proofs, phases) = prove_n_independent_boolean(&fixture, &witnesses);
                        let elapsed = start.elapsed();
                        if measured {
                            ind_prove.push(elapsed);
                            ind_commit.push(phases.commit);
                            ind_sumcheck.push(phases.sumcheck);
                            ind_open.push(phases.open);
                        }
                        last_ind = Some(proofs);
                    } else {
                        let start = Instant::now();
                        let (bundle, phases) =
                            build_warp_terminal_bundle_with_phases(&fixture, &witnesses);
                        let elapsed = start.elapsed();
                        if measured {
                            warp_prove.push(elapsed);
                            warp_acc.push(phases.vacc_total);
                            warp_term.push(phases.terminal_prove);
                        }
                        last_warp = Some((bundle, phases));
                    }
                }
            }
            let ind_proofs = last_ind.expect("independent proofs");
            let (bundle, warp_phases) = last_warp.expect("WARP bundle");

            let mut ind_verify = Vec::with_capacity(iterations);
            let mut ind_parse = Vec::with_capacity(iterations);
            let mut ind_vsumcheck = Vec::with_capacity(iterations);
            let mut ind_vopen = Vec::with_capacity(iterations);
            let mut warp_verify = Vec::with_capacity(iterations);
            let mut warp_replay = Vec::with_capacity(iterations);
            let mut warp_tverify = Vec::with_capacity(iterations);
            for sample in 0..warmup + iterations {
                let measured = sample >= warmup;
                let independent_first = sample % 2 == 0;
                for lane_is_independent in [independent_first, !independent_first] {
                    if lane_is_independent {
                        let start = Instant::now();
                        let phases = verify_n_independent_boolean(&fixture, &ind_proofs)
                            .expect("verify independent Boolean proofs");
                        let elapsed = start.elapsed();
                        if measured {
                            ind_verify.push(elapsed);
                            ind_parse.push(phases.parse_commitment);
                            ind_vsumcheck.push(phases.sumcheck);
                            ind_vopen.push(phases.open);
                        }
                    } else {
                        let start = Instant::now();
                        let phases = verify_warp_terminal_bundle_with_phases(&fixture, &bundle);
                        let elapsed = start.elapsed();
                        if measured {
                            warp_verify.push(elapsed);
                            warp_replay.push(phases.verify_steps);
                            warp_tverify.push(phases.terminal_verify);
                        }
                    }
                }
            }

            let ind_bytes = serialized_len(&ind_proofs, "independent Boolean proofs");
            let per_proof: Vec<usize> = ind_proofs
                .iter()
                .map(|proof| serialized_len(proof, "independent Boolean proof"))
                .collect();
            let per_proof_min = per_proof.iter().copied().min().unwrap_or(0);
            let per_proof_max = per_proof.iter().copied().max().unwrap_or(0);
            let per_proof_mean = per_proof.iter().sum::<usize>() as f64 / per_proof.len() as f64;
            let sizes = warp_proof_size_breakdown(&bundle);
            let terminal_root_bytes =
                serialized_len(&bundle.proof.terminal.opening, "WARP terminal root proof");

            let ind_prove_stats = duration_stats(&mut ind_prove);
            let ind_verify_stats = duration_stats(&mut ind_verify);
            let warp_prove_stats = duration_stats(&mut warp_prove);
            let warp_verify_stats = duration_stats(&mut warp_verify);

            let ind_row = format!(
                concat!(
                    "{{{},",
                    "\"prove_ns\":{},\"verify_ns\":{},\"proof_bytes\":{},",
                    "\"per_proof_bytes_mean\":{:.1},\"per_proof_bytes_min\":{},\"per_proof_bytes_max\":{},",
                    "\"prove_stats_ns\":{},\"verify_stats_ns\":{},",
                    "\"commit_ns\":{},\"sumcheck_ns\":{},\"open_ns\":{},",
                    "\"verify_parse_commitment_ns\":{},\"verify_sumcheck_ns\":{},\"verify_open_ns\":{},",
                    "\"parallelism\":\"sequential over N, rayon inside each proof\"}}"
                ),
                pesat_common_fields("independent_whir_boolean", k, n, iterations, warmup),
                duration_nanos(ind_prove_stats.median),
                duration_nanos(ind_verify_stats.median),
                ind_bytes,
                per_proof_mean,
                per_proof_min,
                per_proof_max,
                stats_json(ind_prove_stats),
                stats_json(ind_verify_stats),
                duration_nanos(median_of(&mut ind_commit)),
                duration_nanos(median_of(&mut ind_sumcheck)),
                duration_nanos(median_of(&mut ind_open)),
                duration_nanos(median_of(&mut ind_parse)),
                duration_nanos(median_of(&mut ind_vsumcheck)),
                duration_nanos(median_of(&mut ind_vopen)),
            );
            let step_times = warp_phases
                .step_times
                .iter()
                .map(|duration| duration_nanos(*duration).to_string())
                .collect::<Vec<_>>()
                .join(",");
            let warp_row = format!(
                concat!(
                    "{{{},",
                    "\"prove_ns\":{},\"verify_ns\":{},\"proof_bytes\":{},",
                    "\"prove_stats_ns\":{},\"verify_stats_ns\":{},",
                    "\"accumulation_prove_ns\":{},\"terminal_prove_ns\":{},",
                    "\"step_replay_verify_ns\":{},\"terminal_verify_ns\":{},",
                    "\"terminal_root_proof_bytes\":{},",
                    "\"mle_delegation\":{},",
                    "\"steps_bytes\":{},\"terminal_bytes\":{},\"final_instance_bytes\":{},",
                    "\"steps\":{},\"arity\":{},\"s\":{},\"t\":{},",
                    "\"rs_layout\":\"{}\",\"step_times_ns\":[{}]}}"
                ),
                pesat_common_fields("warp_terminal", k, n, iterations, warmup),
                duration_nanos(warp_prove_stats.median),
                duration_nanos(warp_verify_stats.median),
                sizes.total_bytes,
                stats_json(warp_prove_stats),
                stats_json(warp_verify_stats),
                duration_nanos(median_of(&mut warp_acc)),
                duration_nanos(median_of(&mut warp_term)),
                duration_nanos(median_of(&mut warp_replay)),
                duration_nanos(median_of(&mut warp_tverify)),
                terminal_root_bytes,
                mle_delegation_enabled(bundle.layout),
                sizes.steps_bytes,
                sizes.terminal_bytes,
                sizes.instance_bytes,
                steps,
                arity,
                bundle.security.ood_samples,
                bundle.security.shift_queries,
                bundle.layout.label(),
                step_times,
            );
            eprintln!("{ind_row}");
            eprintln!("{warp_row}");
            if let Some(path) = &json_path {
                append_jsonl_output(path, &ind_row);
                append_jsonl_output(path, &warp_row);
            }
        }
    }
    eprintln!();
}

fn bench_sumcheck_like_prover(c: &mut Criterion) {
    if malicious_test_mode() {
        run_malicious_soundness_tests();
        return;
    }

    let num_variable_cases = parse_usize_list_env("P3_WARP_SUMCHECK_K", DEFAULT_NUM_VARIABLES);
    let n_values = parse_usize_list_env("P3_WARP_SUMCHECK_N", DEFAULT_N_VALUES);

    if env::var("P3_WARP_PESAT_COMPARE").as_deref() == Ok("1") {
        run_pesat_compare(&num_variable_cases, &n_values);
        return;
    }
    if env::var("P3_WARP_WHIR_ROOT_COMPARE").as_deref() == Ok("1") {
        print_warp_whir_root_comparison(&num_variable_cases, &n_values);
        return;
    }
    if env::var("P3_WHIR_RECURSIVE_ONLY").as_deref() == Ok("1") {
        print_recursive_whir_only(&num_variable_cases, &n_values);
        return;
    }
    if env::var("P3_WHIR_RECURSIVE_COMPARE").as_deref() == Ok("1") {
        print_recursive_whir_vs_warp_comparison(&num_variable_cases, &n_values);
        return;
    }
    if env::var("P3_WARP_WHIR_ROOT_VERIFY_PROFILE").as_deref() == Ok("1") {
        print_warp_whir_root_verify_profile(&num_variable_cases, &n_values);
        return;
    }

    let mut group = c.benchmark_group("warp/sumcheck_like_prover");
    group.sample_size(parse_usize_env("P3_WARP_SUMCHECK_SAMPLES", 10).max(10));
    group.measurement_time(Duration::from_secs(
        parse_usize_env("P3_WARP_SUMCHECK_SECONDS", 5) as u64,
    ));

    for &num_variables in &num_variable_cases {
        let label = format!("k{num_variables}");
        for &n in &n_values {
            let classic_statements =
                make_whir_statements(num_variables, n, SumcheckStrategy::Classic);
            let svo_statements = make_whir_statements(num_variables, n, SumcheckStrategy::Svo);
            let warp_fixture = make_warp_fixture(num_variables);
            let whir_config = make_whir_config(&warp_fixture.mmcs, num_variables);
            let whir_protocol_params = make_whir_protocol_params(&warp_fixture.mmcs, num_variables);

            group.bench_with_input(
                BenchmarkId::new(format!("n_whir_classic_{label}"), n),
                &n,
                |b, _| b.iter(|| prove_n_whir_sumchecks(&classic_statements)),
            );
            group.bench_with_input(
                BenchmarkId::new(format!("n_whir_svo_{label}"), n),
                &n,
                |b, _| b.iter(|| prove_n_whir_sumchecks(&svo_statements)),
            );
            group.bench_with_input(
                BenchmarkId::new(format!("n_whir_commit_classic_{label}"), n),
                &n,
                |b, _| {
                    b.iter(|| {
                        prove_n_whir_commit_sumchecks(
                            &whir_config,
                            &whir_protocol_params,
                            &classic_statements,
                        )
                    })
                },
            );
            group.bench_with_input(
                BenchmarkId::new(format!("n_whir_commit_svo_{label}"), n),
                &n,
                |b, _| {
                    b.iter(|| {
                        prove_n_whir_commit_sumchecks(
                            &whir_config,
                            &whir_protocol_params,
                            &svo_statements,
                        )
                    })
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_sumcheck_like_prover);
criterion_main!(benches);
