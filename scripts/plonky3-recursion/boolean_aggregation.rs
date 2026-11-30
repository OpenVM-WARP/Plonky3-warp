//! Boolean-vector aggregation over WHIR with upstream's recursive aggregation.
//!
//! Statement: "`N` committed vectors `w_1..w_N` in `F^{2^k}` are Boolean".
//!
//! Pipeline (KoalaBear, degree-4 binomial challenge extension, Poseidon2 width 16, WHIR PCS):
//!
//! 1. **Base proofs**: `N` uni-STARK proofs of [`BooleanAir`] (one main column, `2^k` rows,
//!    constraint `x * (x - 1) = 0` on every row) over `WhirUniPcs`. Witnesses are deterministic
//!    seeded random Boolean columns; witness generation is not timed.
//! 2. **Layer 1**: groups of `--aggregation-arity` base proofs are verified inside one recursive
//!    circuit (`RecursionInput::UniStark`) and the circuit is proved with batch-STARK over WHIR.
//!    A trailing partial group is verified in its own (smaller) circuit.
//! 3. **Layers 2..**: groups of `--aggregation-arity` batch proofs are verified inside one circuit
//!    (`RecursionInput::BatchStark`) until one proof remains. A lone trailing proof is carried to
//!    the next level unchanged; a trailing group of two or more is aggregated by a smaller circuit.
//! 4. The final proof is serialized with `postcard`, deserialized, and verified natively against
//!    the circuit verifier retained from preparation (pinned relation and preprocessing).
//!
//! `prove_ns` covers base proving plus all aggregation layers (including each layer's circuit
//! construction and preprocessing preparation). `verify_ns` is deserialization plus native
//! verification of the final proof only.
//!
//! ```bash
//! cargo run -p p3-recursion --profile optimized --features parallel --example boolean_aggregation -- \
//!     --log-size 8 --num-proofs 8 --aggregation-arity 2 --security-level 32 --samples 3 \
//!     --json target/bench-json/boolean-aggregation.jsonl
//! ```

#[macro_use]
mod common;

use std::fs::OpenOptions;
use std::io::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::Instant;

use common::*;
use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_circuit_prover::{AirVariant, BatchStarkProof, CircuitVerifier, PreparedCircuitProver};
use p3_recursion::pcs::whir::uni::WhirRatePolicy;
use p3_recursion::{PreparedPcsRecursionBackend, VerifierCircuitResult};
use p3_uni_stark::Proof;
use rand::RngExt;
use rayon::prelude::*;

/// Lane tag written into every JSONL row.
const LANE: &str = "recursive_stark_whir_upstream";

/// One main column that must be Boolean on every row.
#[derive(Clone, Copy, Debug, Default)]
pub struct BooleanAir;

impl<F> BaseAir<F> for BooleanAir {
    fn width(&self) -> usize {
        1
    }

    /// The only constraint is local to a row, so the next row is never opened.
    fn main_next_row_columns(&self) -> Vec<usize> {
        Vec::new()
    }
}

impl<AB: AirBuilder> Air<AB> for BooleanAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let x: AB::Expr = main.current_slice()[0].into();
        builder.assert_zero(x.clone() * (x - AB::Expr::ONE));
    }
}

static BOOLEAN_AIR: BooleanAir = BooleanAir;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Soundness {
    Johnson,
    Capacity,
    Unique,
}

#[derive(Parser, Debug, Clone)]
#[command(version, about = "N Boolean vectors: base uni-STARK proofs over WHIR, N-to-1 recursive aggregation")]
pub struct Args {
    /// log2 of the number of rows (= vector length) of every Boolean column.
    #[arg(long, default_value_t = 8)]
    log_size: usize,

    /// Number of base proofs (any N >= 1).
    #[arg(long, default_value_t = 8)]
    num_proofs: usize,

    /// Proofs verified inside one aggregation circuit (at least 2).
    #[arg(long, default_value_t = 2, value_parser = parse_arity)]
    aggregation_arity: usize,

    /// Per-error-term WHIR security target in bits.
    #[arg(long, default_value_t = 32)]
    security_level: usize,

    /// Repetitions of the whole lane; reported times are medians.
    #[arg(long, default_value_t = 1)]
    samples: usize,

    /// Append one JSONL row per run to this file.
    #[arg(long)]
    json: Option<PathBuf>,

    /// Rayon worker threads.
    #[arg(long, default_value_t = 32)]
    threads: usize,

    /// Seed of the deterministic Boolean witnesses.
    #[arg(long, default_value_t = 0x00B0_01EA)]
    seed: u64,

    /// WHIR soundness assumption.
    #[arg(long, value_enum, default_value_t = Soundness::Johnson)]
    soundness: Soundness,

    /// WHIR starting log2 inverse rate.
    #[arg(long, default_value_t = 1)]
    log_blowup: usize,

    /// Variables folded per WHIR round.
    #[arg(long, default_value_t = 4)]
    whir_folding_factor: usize,

    /// WHIR maximum proof-of-work bits.
    #[arg(long, default_value_t = 0)]
    pow_bits: usize,

    /// Bits by which the first intermediate WHIR domain shrinks (1 = native rates).
    #[arg(long, default_value_t = 1)]
    first_round_domain_reduction: usize,

    /// Public-table lanes at layer 1 [default: 2].
    #[arg(long)]
    l1_public_lanes: Option<usize>,

    /// ALU lanes at layer 1 [default: 3 for arity != 2, 2 for arity 2 (upstream's choice)].
    #[arg(long)]
    l1_alu_lanes: Option<usize>,

    /// Public-table lanes at layers >= 2.
    #[arg(long, default_value_t = 1)]
    public_lanes: usize,

    /// ALU lanes at layers >= 2.
    #[arg(long, default_value_t = 3)]
    alu_lanes: usize,

    /// Recompose lanes at layers >= 2.
    #[arg(long, default_value_t = 1)]
    recompose_lanes: usize,

    /// Prove the base proofs concurrently (first proof alone to warm the DFT caches).
    #[arg(long, default_value_t = false)]
    parallel_base: bool,

    /// Prove the groups of one aggregation level concurrently against one shared preparation.
    #[arg(long, default_value_t = false)]
    concurrent_groups: bool,

    /// Natively verify every intermediate layer proof (untimed, outside prove_ns).
    #[arg(long, default_value_t = false)]
    verify_intermediate: bool,

    /// Print the derived WHIR schedule (rounds, queries, PoW, OOD samples, rates) for each listed
    /// stacked-polynomial arity and exit.
    #[arg(long, value_delimiter = ',')]
    describe_whir: Vec<usize>,

    /// Run once, outside timing: a non-Boolean column must fail proving or verification, and
    /// corrupted final-proof bytes must be rejected with an error. Prints the outcome and exits.
    #[arg(long, default_value_t = false)]
    negative_check: bool,
}

fn parse_arity(value: &str) -> Result<usize, String> {
    let arity = value.parse::<usize>().map_err(|e| e.to_string())?;
    if arity < 2 {
        return Err("aggregation arity must be at least 2".into());
    }
    Ok(arity)
}

fn main() {
    keep_freed_memory_mapped();
    init_quiet_logger();
    let args = Args::parse();
    if let Err(message) = kb::run(&args) {
        eprintln!("boolean_aggregation: {message}");
        std::process::exit(1);
    }
}

/// Like upstream's `init_logger`, but defaults to WARN so tracing output does not perturb timings;
/// `RUST_LOG` still overrides it.
fn init_quiet_logger() {
    let env_filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::WARN.into())
        .from_env_lossy();
    let _ = Registry::default()
        .with(env_filter)
        .with(ForestLayer::default())
        .try_init();
}

fn median(values: &[u128]) -> u128 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

/// Peak resident set size of this process in KiB (`VmHWM`), if `/proc` is available.
fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse().ok())
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Per-level record of one sample.
#[derive(Clone, Debug)]
struct LevelStat {
    level: usize,
    kind: &'static str,
    inputs: usize,
    outputs: usize,
    ns: u128,
    /// Table row counts and trace degrees of the first output proof of the level.
    shape: String,
}

#[allow(dead_code)]
mod kb {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    define_field_module_types!(
        p3_koala_bear::KoalaBear,
        p3_koala_bear::Poseidon2KoalaBear<16>,
        p3_koala_bear::default_koalabear_poseidon2_16,
        Poseidon2Config::KOALA_BEAR_D4_W16,
        p3_poseidon2_circuit_air::KoalaBearD4Width16,
        4,
        16,
        8,
        8,
        enable_poseidon2_perm,
        p3_koala_bear::default_koalabear_poseidon2_16,
        16,
        8,
        enable_recompose,
        generate_poseidon2_trace,
        p3_circuit::ops::Poseidon2Params
    );

    define_whir_module_types!(
        p3_koala_bear::default_koalabear_poseidon2_16,
        Poseidon2Config::KOALA_BEAR_D4_W16,
        p3_poseidon2_circuit_air::KoalaBearD4Width16,
        enable_poseidon2_perm,
        p3_koala_bear::default_koalabear_poseidon2_16,
        generate_poseidon2_trace
    );

    type Cfg = ConfigWithWhirParams;
    type Backend = p3_recursion::backend::whir::WhirRecursionBackendForExt<D, 16, 8, Poseidon2Config>;
    type BaseProof = Proof<Cfg>;

    fn assumption(soundness: Soundness) -> p3_whir::parameters::SecurityAssumption {
        use p3_whir::parameters::SecurityAssumption;
        match soundness {
            Soundness::Johnson => SecurityAssumption::JohnsonBound,
            Soundness::Capacity => SecurityAssumption::CapacityBound,
            Soundness::Unique => SecurityAssumption::UniqueDecoding,
        }
    }

    fn protocol_params(args: &Args) -> p3_whir::parameters::ProtocolParameters {
        use p3_whir::parameters::{FoldingFactor, ProtocolParameters};
        ProtocolParameters {
            security_level: args.security_level,
            pow_bits: args.pow_bits,
            starting_log_inv_rate: args.log_blowup,
            round_log_inv_rates: vec![],
            folding_factor: FoldingFactor::Constant(args.whir_folding_factor),
            soundness_type: assumption(args.soundness),
        }
    }

    /// WHIR config used for the base proofs and for every recursion layer.
    fn whir_config(args: &Args) -> Result<Cfg, String> {
        use p3_sumcheck::layout::Layout;

        let perm = p3_koala_bear::default_koalabear_poseidon2_16();
        let mmcs = MyMmcs::new(MyHash::new(perm.clone()), MyCompress::new(perm.clone()), 0);
        let challenger = Challenger::new(perm);
        let protocol = protocol_params(args);
        let policy = if args.first_round_domain_reduction == 1 {
            WhirRatePolicy::Native
        } else {
            WhirRatePolicy::FirstRoundReduction(args.first_round_domain_reduction)
        };
        let pcs = MyWhirPcs::new(
            protocol.clone(),
            p3_dft::Radix2DFTSmallBatch::default(),
            mmcs.clone(),
            challenger.clone(),
            <F as p3_field::TwoAdicField>::TWO_ADICITY,
        )
        .with_rate_policy(policy)
        .map_err(|e| format!("invalid WHIR rate policy: {e:?}"))?;
        let verifier_params = p3_recursion::pcs::whir::uni::WhirUniVerifierParams::new(
            protocol,
            p3_sumcheck::layout::PrefixProver::<F, Challenge>::variable_order(),
            Poseidon2Config::KOALA_BEAR_D4_W16,
        )
        .map_err(|e| format!("invalid WHIR verifier params: {e:?}"))?
        .with_rate_policy(policy)
        .map_err(|e| format!("invalid WHIR rate policy: {e:?}"))?;
        Ok(ConfigWithWhirParams {
            config: Arc::new(MyWhirConfig::new(pcs, challenger)),
            verifier_params,
            mmcs,
            disable_recompose_npo: false,
        })
    }

    /// Minimum table height that keeps WHIR's query set valid, using the soundness assumption
    /// that is actually configured (upstream's helper hard-codes the capacity bound).
    fn min_trace_height(args: &Args) -> Result<usize, String> {
        if args.pow_bits >= args.security_level {
            return Err("--pow-bits must be below --security-level".into());
        }
        let queries = assumption(args.soundness)
            .queries(args.security_level - args.pow_bits, args.log_blowup);
        (1usize << args.whir_folding_factor)
            .checked_mul(queries.next_power_of_two())
            .ok_or_else(|| "WHIR minimum trace height overflows".to_string())
    }

    /// Nanosecond counters summed over all groups of a sample (per-thread time when groups run
    /// concurrently).
    #[derive(Default)]
    struct Counters {
        /// Optional intermediate native verification, excluded from aggregation time.
        self_check_ns: AtomicU64,
        /// Verifier-circuit construction plus proving-key preparation (preprocessing commitment).
        prepare_ns: AtomicU64,
        /// Circuit witness generation (`CircuitRunner::run`), including Merkle-path restoration.
        witness_ns: AtomicU64,
        /// Batch-STARK proving of the verifier circuit's traces.
        prove_ns: AtomicU64,
    }

    impl Counters {
        fn add(counter: &AtomicU64, started: Instant) {
            counter.fetch_add(
                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }

        fn get(counter: &AtomicU64) -> u128 {
            u128::from(counter.load(Ordering::Relaxed))
        }
    }

    struct Packings {
        layer1: TablePacking,
        upper: TablePacking,
        min_height: usize,
    }

    fn packings(args: &Args) -> Result<Packings, String> {
        let min_height = min_trace_height(args)?;
        let l1_public = args.l1_public_lanes.unwrap_or(2);
        let l1_alu = args
            .l1_alu_lanes
            .unwrap_or(if args.aggregation_arity == 2 { 2 } else { 3 });
        let layer1 = TablePacking::new(l1_public, l1_alu)
            .with_horner_pack_k(1)
            .with_min_trace_height(min_height);
        let upper = TablePacking::new(args.public_lanes, args.alu_lanes)
            .with_horner_pack_k(1)
            .with_npo_lanes(NpoTypeId::recompose(), args.recompose_lanes)
            .with_min_trace_height(min_height);
        Ok(Packings {
            layer1,
            upper,
            min_height,
        })
    }

    /// Deterministic Boolean column of `2^log_size` rows for proof `index`.
    fn boolean_trace(seed: u64, index: usize, log_size: usize) -> RowMajorMatrix<F> {
        let mut rng = SmallRng::seed_from_u64(
            seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1),
        );
        let values = (0..1usize << log_size)
            .map(|_| F::from_u32(rng.random::<u32>() & 1))
            .collect();
        RowMajorMatrix::new(values, 1)
    }

    fn prove_base(config: &Cfg, trace: RowMajorMatrix<F>) -> Result<BaseProof, String> {
        p3_uni_stark::prove(config, &BOOLEAN_AIR, trace, &[])
            .map_err(|e| format!("base proving failed: {e:?}"))
    }

    fn prove_all_base(
        config: &Cfg,
        traces: Vec<RowMajorMatrix<F>>,
        parallel: bool,
    ) -> Result<Vec<BaseProof>, String> {
        if !parallel {
            return traces
                .into_iter()
                .map(|trace| prove_base(config, trace))
                .collect();
        }
        // The first proof runs alone so shared DFT twiddle caches are filled before concurrent
        // proving (see upstream's `n_to_one::aggregate_level`).
        let mut traces = traces.into_iter();
        let Some(first) = traces.next() else {
            return Ok(Vec::new());
        };
        let mut proofs = vec![prove_base(config, first)?];
        let rest: Vec<_> = traces.collect();
        let rest: Vec<Result<BaseProof, String>> = rest
            .into_par_iter()
            .map(|trace| prove_base(config, trace))
            .collect();
        for proof in rest {
            proofs.push(proof?);
        }
        Ok(proofs)
    }

    /// An input proof type one aggregation level can consume.
    trait LevelItem: Sync {
        type Air: RecursiveAir<F, Challenge, LogUpGadget> + Sync + 'static;
        /// Owned data a borrowed [`PreparedInput`] needs.
        type Ctx: Sync;
        fn recursion_input(&self) -> RecursionInput<'_, Cfg, Self::Air>;
        fn ctx(&self) -> Self::Ctx;
        fn prepared<'a>(&'a self, ctx: &'a Self::Ctx) -> PreparedInput<'a, Cfg>;
    }

    impl LevelItem for BaseProof {
        type Air = BooleanAir;
        type Ctx = ();

        fn recursion_input(&self) -> RecursionInput<'_, Cfg, BooleanAir> {
            RecursionInput::UniStark {
                proof: self,
                air: &BOOLEAN_AIR,
                public_inputs: Vec::new(),
                preprocessed_commit: None,
            }
        }

        fn ctx(&self) {}

        fn prepared<'a>(&'a self, _ctx: &'a ()) -> PreparedInput<'a, Cfg> {
            PreparedInput::UniStark {
                proof: self,
                public_inputs: &[],
                preprocessed_commit: None,
            }
        }
    }

    impl LevelItem for RecursionOutput<Cfg> {
        type Air = BatchOnly;
        type Ctx = Vec<Vec<F>>;

        fn recursion_input(&self) -> RecursionInput<'_, Cfg, BatchOnly> {
            self.into_recursion_input::<BatchOnly>()
        }

        fn ctx(&self) -> Vec<Vec<F>> {
            vec![vec![]; self.0.proof.opened_values.instances.len()]
        }

        fn prepared<'a>(&'a self, ctx: &'a Vec<Vec<F>>) -> PreparedInput<'a, Cfg> {
            batch_prepared_input(self, ctx)
        }
    }

    struct PreparedGroup<T: LevelItem>
    where
        Backend: PreparedPcsRecursionBackend<Cfg, T::Air, D>,
    {
        circuit: Circuit<Challenge>,
        results: Vec<<Backend as PcsRecursionBackend<Cfg, T::Air, D>>::VerifierResult>,
        contracts: Vec<<Backend as PreparedPcsRecursionBackend<Cfg, T::Air, D>>::InputContract>,
        prover: PreparedCircuitProver<Cfg>,
        verifier: CircuitVerifier<Cfg>,
    }

    /// Aggregates `items` in consecutive groups of exactly `arity` (`items.len()` must be a
    /// multiple of `arity`). Every group gets one verifier circuit; groups with identical input
    /// shapes share a single preparation.
    #[allow(clippy::type_complexity)]
    fn aggregate_level<T: LevelItem>(
        items: &[T],
        arity: usize,
        config: &Cfg,
        backend: &Backend,
        packing: &TablePacking,
        concurrent: bool,
        verify_outputs: bool,
        counters: &Counters,
    ) -> Result<(Vec<RecursionOutput<Cfg>>, Vec<CircuitVerifier<Cfg>>), VerificationError>
    where
        Backend: PreparedPcsRecursionBackend<Cfg, T::Air, D>,
        <Backend as PcsRecursionBackend<Cfg, T::Air, D>>::VerifierResult: Sync,
        <Backend as PreparedPcsRecursionBackend<Cfg, T::Air, D>>::InputContract: Sync,
    {
        assert!(arity >= 1 && !items.is_empty() && items.len().is_multiple_of(arity));

        let prepare_group = |group: &[T]| -> Result<PreparedGroup<T>, VerificationError> {
            let prepare_started = Instant::now();
            let inputs: Vec<_> = group.iter().map(T::recursion_input).collect();
            let ctxs: Vec<_> = group.iter().map(T::ctx).collect();
            for (index, input) in inputs.iter().enumerate() {
                let prepared = group[index].prepared(&ctxs[index]);
                <Backend as PreparedPcsRecursionBackend<Cfg, T::Air, D>>::preflight_input(
                    backend, config, &prepared,
                )?;
                <Backend as PcsRecursionBackend<Cfg, T::Air, D>>::preflight_input(
                    backend, config, input,
                )?;
                <Backend as PcsRecursionBackend<Cfg, T::Air, D>>::validate_input(
                    backend, config, input,
                )?;
            }
            let contracts = inputs
                .iter()
                .map(|input| {
                    <Backend as PreparedPcsRecursionBackend<Cfg, T::Air, D>>::capture_input_contract(
                        backend, config, input,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut builder = CircuitBuilder::new();
            <Backend as PcsRecursionBackend<Cfg, T::Air, D>>::prepare_circuit(
                backend,
                config,
                &mut builder,
            )?;
            let results = inputs
                .iter()
                .map(|input| {
                    <Backend as PcsRecursionBackend<Cfg, T::Air, D>>::build_verifier_circuit(
                        backend,
                        input,
                        config,
                        &mut builder,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let circuit = builder.build().map_err(VerificationError::CircuitBuilder)?;

            let mut prover = BatchStarkProver::new(config.clone())
                .with_table_packing(packing.clone())
                .with_alu_variant(AirVariant::Baseline);
            for table in
                <Backend as PcsRecursionBackend<Cfg, BatchOnly, D>>::non_primitive_provers(backend, D)
            {
                prover.register_table_prover(table);
            }
            let prepared = prover
                .prepare_circuit::<Challenge, D>(
                    &circuit,
                    &<Backend as PcsRecursionBackend<Cfg, BatchOnly, D>>::non_primitive_preprocessors(
                        backend,
                    ),
                    &<Backend as PcsRecursionBackend<Cfg, BatchOnly, D>>::non_primitive_air_builders(
                        backend,
                    ),
                    ConstraintProfile::Standard,
                )
                .map_err(VerificationError::Prover)?;
            let verifier = prepared.verifier();
            Counters::add(&counters.prepare_ns, prepare_started);
            Ok(PreparedGroup {
                circuit,
                results,
                contracts,
                prover: prepared,
                verifier,
            })
        };

        let check_group = |group: &[T], owner: &PreparedGroup<T>| -> Result<(), VerificationError> {
            let ctxs: Vec<_> = group.iter().map(T::ctx).collect();
            for (item, ctx) in group.iter().zip(&ctxs) {
                <Backend as PreparedPcsRecursionBackend<Cfg, T::Air, D>>::preflight_input(
                    backend,
                    config,
                    &item.prepared(ctx),
                )?;
            }
            for ((item, ctx), contract) in group.iter().zip(&ctxs).zip(&owner.contracts) {
                <Backend as PreparedPcsRecursionBackend<Cfg, T::Air, D>>::validate_prepared_input(
                    backend,
                    config,
                    contract,
                    &item.prepared(ctx),
                )?;
            }
            Ok(())
        };

        let prove_group = |group: &[T], owner: &PreparedGroup<T>| -> Result<RecursionOutput<Cfg>, VerificationError> {
            let inputs: Vec<_> = group.iter().map(T::recursion_input).collect();
            let witness_started = Instant::now();
            let mut public_inputs = Vec::new();
            let mut private_inputs = Vec::new();
            for (input, result) in inputs.iter().zip(&owner.results) {
                public_inputs.extend(VerifierCircuitResult::pack_public_inputs(result, input)?);
                private_inputs.extend(VerifierCircuitResult::pack_private_inputs(result, input)?);
            }
            let mut runner = owner.circuit.runner();
            runner
                .set_public_inputs(&public_inputs)
                .map_err(VerificationError::Circuit)?;
            runner
                .set_private_inputs(&private_inputs)
                .map_err(VerificationError::Circuit)?;
            for (input, result) in inputs.iter().zip(&owner.results) {
                <Backend as PcsRecursionBackend<Cfg, T::Air, D>>::set_private_data_for_result(
                    backend,
                    config,
                    &mut runner,
                    result,
                    input,
                )
                .map_err(|error| VerificationError::InvalidProofShape(error.into()))?;
            }
            let traces = runner.run().map_err(VerificationError::Circuit)?;
            Counters::add(&counters.witness_ns, witness_started);
            let prove_started = Instant::now();
            let (proof, data) = owner
                .prover
                .prove_with_legacy_data(&traces)
                .map_err(VerificationError::Prover)?;
            Counters::add(&counters.prove_ns, prove_started);
            let output = RecursionOutput(proof, data);
            if verify_outputs {
                let started = Instant::now();
                owner
                    .verifier
                    .verify(&output.0, &[])
                    .map_err(VerificationError::Prover)?;
                Counters::add(&counters.self_check_ns, started);
            }
            Ok(output)
        };

        // Each unit is the proof of one group plus the verifier handle of the preparation that
        // proved it.
        let unit = |group: &[T], owner: &PreparedGroup<T>| {
            prove_group(group, owner).map(|out| (out, owner.verifier.clone()))
        };
        let groups: Vec<&[T]> = items.chunks_exact(arity).collect();
        let owner = prepare_group(groups[0])?;
        check_group(groups[0], &owner)?;
        let mut units = vec![unit(groups[0], &owner)?];
        let remaining = |group: &&[T]| match check_group(group, &owner) {
            Ok(()) => unit(group, &owner),
            Err(error) if is_prepared_input_mismatch(&error) => {
                let replacement = prepare_group(group)?;
                check_group(group, &replacement)?;
                unit(group, &replacement)
            }
            Err(error) => Err(error),
        };
        let rest = if concurrent {
            groups[1..]
                .par_iter()
                .map(remaining)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            groups[1..]
                .iter()
                .map(remaining)
                .collect::<Result<Vec<_>, _>>()?
        };
        units.extend(rest);
        Ok(units.into_iter().unzip())
    }

    fn shape_of(output: &RecursionOutput<Cfg>) -> String {
        format!(
            "rows={:?}; degree_bits={:?}; ext_degree={}",
            output.0.rows, output.0.proof.degree_bits, output.0.ext_degree
        )
    }

    struct LayerRun {
        output: RecursionOutput<Cfg>,
        verifier: CircuitVerifier<Cfg>,
        levels: Vec<LevelStat>,
        self_check_ns: u128,
        prepare_ns: u128,
        witness_ns: u128,
        circuit_prove_ns: u128,
    }

    fn pack_error(level: usize, error: VerificationError) -> String {
        format!("aggregation level {level} failed: {error:?}")
    }

    /// Layer 1 over base proofs, then layers >= 2 until one proof remains.
    fn aggregate(
        args: &Args,
        packs: &Packings,
        config: &Cfg,
        backend: &Backend,
        base: Vec<BaseProof>,
    ) -> Result<LayerRun, String> {
        let arity = args.aggregation_arity;
        let counters = Counters::default();
        let mut levels = Vec::new();

        // Layer 1: UniStark inputs. A trailing partial group (of size >= 1) gets its own circuit.
        let started = Instant::now();
        let full = base.len() / arity * arity;
        let mut outputs = Vec::new();
        let mut verifiers = Vec::new();
        if full > 0 {
            let (o, v) = aggregate_level::<BaseProof>(
                &base[..full],
                arity,
                config,
                backend,
                &packs.layer1,
                args.concurrent_groups,
                args.verify_intermediate,
                &counters,
            )
            .map_err(|e| pack_error(1, e))?;
            outputs.extend(o);
            verifiers.extend(v);
        }
        if full < base.len() {
            let tail = base.len() - full;
            let (o, v) = aggregate_level::<BaseProof>(
                &base[full..],
                tail,
                config,
                backend,
                &packs.layer1,
                args.concurrent_groups,
                args.verify_intermediate,
                &counters,
            )
            .map_err(|e| pack_error(1, e))?;
            outputs.extend(o);
            verifiers.extend(v);
        }
        levels.push(LevelStat {
            level: 1,
            kind: "uni_stark_to_batch",
            inputs: base.len(),
            outputs: outputs.len(),
            ns: started.elapsed().as_nanos(),
            shape: shape_of(&outputs[0]),
        });
        drop(base);

        // Layers >= 2: BatchStark inputs.
        let mut level = 1;
        while outputs.len() > 1 {
            level += 1;
            let started = Instant::now();
            let inputs = outputs.len();
            let mut carried = None;
            let mut carried_verifier = None;
            if inputs % arity == 1 {
                carried = outputs.pop();
                carried_verifier = verifiers.pop();
            }
            let remaining = outputs.len();
            let full = remaining / arity * arity;
            let mut next = Vec::new();
            let mut next_verifiers = Vec::new();
            if full > 0 {
                let (o, v) = aggregate_level::<RecursionOutput<Cfg>>(
                    &outputs[..full],
                    arity,
                    config,
                    backend,
                    &packs.upper,
                    args.concurrent_groups,
                    args.verify_intermediate,
                    &counters,
                )
                .map_err(|e| pack_error(level, e))?;
                next.extend(o);
                next_verifiers.extend(v);
            }
            if full < remaining {
                let tail = remaining - full;
                let (o, v) = aggregate_level::<RecursionOutput<Cfg>>(
                    &outputs[full..],
                    tail,
                    config,
                    backend,
                    &packs.upper,
                    args.concurrent_groups,
                    args.verify_intermediate,
                    &counters,
                )
                .map_err(|e| pack_error(level, e))?;
                next.extend(o);
                next_verifiers.extend(v);
            }
            if let Some(proof) = carried {
                next.push(proof);
                next_verifiers.extend(carried_verifier);
            }
            levels.push(LevelStat {
                level,
                kind: "batch_to_batch",
                inputs,
                outputs: next.len(),
                ns: started.elapsed().as_nanos(),
                shape: shape_of(&next[0]),
            });
            outputs = next;
            verifiers = next_verifiers;
        }

        let output = outputs.pop().ok_or("no proof produced")?;
        let verifier = verifiers.pop().ok_or("no verifier produced")?;
        Ok(LayerRun {
            output,
            verifier,
            levels,
            self_check_ns: Counters::get(&counters.self_check_ns),
            prepare_ns: Counters::get(&counters.prepare_ns),
            witness_ns: Counters::get(&counters.witness_ns),
            circuit_prove_ns: Counters::get(&counters.prove_ns),
        })
    }

    /// Deserializes `bytes` and verifies the result against the pinned circuit verifier.
    fn verify_bytes(verifier: &CircuitVerifier<Cfg>, bytes: &[u8]) -> Result<(), String> {
        let proof: BatchStarkProof<Cfg> =
            postcard::from_bytes(bytes).map_err(|e| format!("deserialize: {e}"))?;
        verifier
            .verify(&proof, &[])
            .map_err(|e| format!("verify: {e:?}"))
    }

    struct Sample {
        base_ns: u128,
        agg_ns: u128,
        prove_ns: u128,
        verify_ns: u128,
        verify_decode_ns: u128,
        verify_only_ns: u128,
        self_check_ns: u128,
        prepare_ns: u128,
        witness_ns: u128,
        circuit_prove_ns: u128,
        levels: Vec<LevelStat>,
        base_proof_bytes: usize,
        final_proof_bytes: usize,
        final_shape: String,
        statement: String,
    }

    fn one_sample(
        args: &Args,
        packs: &Packings,
        config: &Cfg,
        backend: &Backend,
    ) -> Result<Sample, String> {
        // Untimed witness generation.
        let traces: Vec<_> = (0..args.num_proofs)
            .map(|i| boolean_trace(args.seed, i, args.log_size))
            .collect();

        let started = Instant::now();
        let base = prove_all_base(config, traces, args.parallel_base)?;
        let base_ns = started.elapsed().as_nanos();

        let base_proof_bytes = postcard::to_allocvec(&base[0])
            .map_err(|e| format!("serialize base proof: {e}"))?
            .len();

        // Sanity (untimed): the first base proof verifies natively.
        p3_uni_stark::verify(config, &BOOLEAN_AIR, &base[0], &[])
            .map_err(|e| format!("base proof does not verify: {e:?}"))?;

        let started = Instant::now();
        let run = aggregate(args, packs, config, backend, base)?;
        let agg_total_ns = started.elapsed().as_nanos();
        let agg_ns = agg_total_ns.saturating_sub(run.self_check_ns);

        let bytes = postcard::to_allocvec(&run.output.0)
            .map_err(|e| format!("serialize final proof: {e}"))?;

        // Decode and verification are timed separately; `verify_ns` is their sum (everything the
        // final verifier does with the received bytes).
        let started = Instant::now();
        let decoded: BatchStarkProof<Cfg> =
            postcard::from_bytes(&bytes).map_err(|e| format!("deserialize: {e}"))?;
        let verify_decode_ns = started.elapsed().as_nanos();
        let started = Instant::now();
        run.verifier
            .verify(&decoded, &[])
            .map_err(|e| format!("verify: {e:?}"))?;
        let verify_only_ns = started.elapsed().as_nanos();
        let verify_ns = verify_decode_ns + verify_only_ns;

        let statement = format!(
            "{:?}; non_primitive_public_value_lens={:?}",
            run.verifier.statement_layout(),
            run.output
                .0
                .non_primitives
                .iter()
                .map(|entry| entry.public_values.len())
                .collect::<Vec<_>>()
        );
        Ok(Sample {
            base_ns,
            agg_ns,
            prove_ns: base_ns + agg_ns,
            verify_ns,
            verify_decode_ns,
            verify_only_ns,
            self_check_ns: run.self_check_ns,
            prepare_ns: run.prepare_ns,
            witness_ns: run.witness_ns,
            circuit_prove_ns: run.circuit_prove_ns,
            levels: run.levels,
            base_proof_bytes,
            final_proof_bytes: bytes.len(),
            final_shape: shape_of(&run.output),
            statement,
        })
    }

    pub fn run(args: &Args) -> Result<(), String> {
        if args.num_proofs == 0 || args.samples == 0 {
            return Err("--num-proofs and --samples must be positive".into());
        }
        if args.log_size < args.whir_folding_factor {
            return Err("--log-size must be at least the WHIR folding factor".into());
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global()
            .map_err(|e| format!("cannot set rayon threads: {e}"))?;

        let config = whir_config(args)?;
        let packs = packings(args)?;
        let backend = WhirRecursionBackend::<16, 8, _>::new(Poseidon2Config::KOALA_BEAR_D4_W16)
            .for_extension_degree::<D>();

        if !args.describe_whir.is_empty() {
            describe_whir(args, &config);
            return Ok(());
        }
        if args.negative_check {
            return negative_check(args, &packs, &config, &backend);
        }

        let mut samples = Vec::new();
        for index in 0..args.samples {
            let sample = one_sample(args, &packs, &config, &backend)?;
            eprintln!(
                "sample {index}: base {:.3}s agg {:.3}s verify {:.3}ms final {} B",
                sample.base_ns as f64 / 1e9,
                sample.agg_ns as f64 / 1e9,
                sample.verify_ns as f64 / 1e6,
                sample.final_proof_bytes
            );
            samples.push(sample);
        }

        let med = |f: fn(&Sample) -> u128| median(&samples.iter().map(f).collect::<Vec<_>>());
        let last = samples.last().expect("at least one sample");
        let level_json: Vec<String> = last
            .levels
            .iter()
            .map(|level| {
                let per_sample: Vec<u128> = samples
                    .iter()
                    .filter_map(|s| s.levels.iter().find(|l| l.level == level.level))
                    .map(|l| l.ns)
                    .collect();
                format!(
                    "{{\"level\":{},\"kind\":\"{}\",\"inputs\":{},\"outputs\":{},\"ns_median\":{},\"shape\":\"{}\"}}",
                    level.level,
                    level.kind,
                    level.inputs,
                    level.outputs,
                    median(&per_sample),
                    json_escape(&level.shape)
                )
            })
            .collect();
        let assumption_name = format!("{}", assumption(args.soundness));
        let row = format!(
            concat!(
                "{{\"lane\":\"{lane}\",\"field\":\"KoalaBear\",\"extension_degree\":4,\"hash\":\"Poseidon2\",",
                "\"k\":{k},\"n\":{n},\"security_level\":{sec},\"threads\":{threads},\"samples\":{samples},",
                "\"prove_ns\":{prove},\"verify_ns\":{verify},\"verify_decode_ns\":{vdec},\"verify_only_ns\":{vonly},\"proof_bytes\":{bytes},",
                "\"base_prove_ns\":{base},\"aggregation_ns\":{agg},\"aggregation_self_check_ns_excluded\":{selfcheck},",
                "\"agg_prepare_ns\":{prep},\"agg_witness_ns\":{wit},\"agg_circuit_prove_ns\":{cprove},",
                "\"num_layers\":{layers},\"aggregation_arity\":{arity},",
                "\"base_proof_bytes\":{base_bytes},\"final_proof_bytes\":{bytes},\"serialization\":\"postcard\",",
                "\"peak_rss_kib\":{rss},\"soundness\":\"{soundness}\",\"log_blowup\":{blowup},",
                "\"whir_folding_factor\":{fold},\"pow_bits\":{pow},\"first_round_domain_reduction\":{reduction},",
                "\"parallel_base\":{pbase},\"concurrent_groups\":{conc},",
                "\"min_trace_height\":{minh},\"final_shape\":\"{shape}\",\"statement\":\"{statement}\",",
                "\"levels\":[{levels}]}}"
            ),
            lane = LANE,
            k = args.log_size,
            n = args.num_proofs,
            sec = args.security_level,
            threads = args.threads,
            samples = args.samples,
            prove = med(|s| s.prove_ns),
            verify = med(|s| s.verify_ns),
            vdec = med(|s| s.verify_decode_ns),
            vonly = med(|s| s.verify_only_ns),
            bytes = last.final_proof_bytes,
            base = med(|s| s.base_ns),
            agg = med(|s| s.agg_ns),
            selfcheck = med(|s| s.self_check_ns),
            prep = med(|s| s.prepare_ns),
            wit = med(|s| s.witness_ns),
            cprove = med(|s| s.circuit_prove_ns),
            layers = last.levels.len(),
            arity = args.aggregation_arity,
            base_bytes = last.base_proof_bytes,
            rss = peak_rss_kib().map_or_else(|| "null".to_string(), |v| v.to_string()),
            soundness = assumption_name,
            blowup = args.log_blowup,
            fold = args.whir_folding_factor,
            pow = args.pow_bits,
            reduction = args.first_round_domain_reduction,
            pbase = args.parallel_base,
            conc = args.concurrent_groups,
            minh = packs.min_height,
            shape = json_escape(&last.final_shape),
            statement = json_escape(&last.statement),
            levels = level_json.join(","),
        );
        println!("{row}");
        if let Some(path) = &args.json {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("create {parent:?}: {e}"))?;
            }
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| format!("open {path:?}: {e}"))?;
            writeln!(file, "{row}").map_err(|e| format!("write {path:?}: {e}"))?;
        }
        Ok(())
    }

    fn describe_whir(args: &Args, config: &Cfg) {
        println!(
            "protocol: security_level={} pow_bits={} starting_log_inv_rate={} folding_factor=Constant({}) soundness={} rate_policy={:?} digest_elems={DIGEST_ELEMS} min_trace_height={:?}",
            args.security_level,
            args.pow_bits,
            args.log_blowup,
            args.whir_folding_factor,
            assumption(args.soundness),
            config.pcs().rate_policy(),
            min_trace_height(args),
        );
        for &arity in &args.describe_whir {
            let whir = config.pcs().whir_config(arity);
            println!(
                "arity {arity}: n_rounds={} folding_schedule={:?} commitment_ood_samples={} starting_folding_pow_bits={} terminal={:?} final_sumcheck_rounds={} final_folding_pow_bits={}",
                whir.round_parameters().len(),
                whir.folding_schedule(),
                whir.commitment_ood_samples(),
                whir.starting_folding_pow_bits(),
                whir.terminal(),
                whir.final_sumcheck_rounds(),
                whir.final_folding_pow_bits(),
            );
            for (index, round) in whir.round_parameters().iter().enumerate() {
                println!(
                    "  round {index}: queries={} pow_bits={} folding_pow_bits={} ood_samples={} log_inv_rate={} domain_size=2^{} variables_after={} folding_factor={}",
                    round.num_queries,
                    round.pow_bits,
                    round.folding_pow_bits,
                    round.ood_samples,
                    round.log_inv_rate,
                    round.domain_size.ilog2(),
                    round.num_variables,
                    round.folding_factor,
                );
            }
        }
    }

    /// Outside timing: a non-Boolean column must not yield an accepted proof, and corrupted final
    /// proof bytes must be rejected with an error.
    fn negative_check(
        args: &Args,
        packs: &Packings,
        config: &Cfg,
        backend: &Backend,
    ) -> Result<(), String> {
        // 1. A single non-Boolean entry (value 2) in an otherwise Boolean column.
        let mut bad = boolean_trace(args.seed, 0, args.log_size);
        bad.values[1] = F::TWO;
        let proved = catch_unwind(AssertUnwindSafe(|| prove_base(config, bad)));
        match proved {
            Err(_) => println!("negative: base proving PANICKED on a non-Boolean column"),
            Ok(Err(e)) => println!("negative: base proving rejected a non-Boolean column: {e}"),
            Ok(Ok(proof)) => {
                match catch_unwind(AssertUnwindSafe(|| {
                    p3_uni_stark::verify(config, &BOOLEAN_AIR, &proof, &[])
                })) {
                    Err(_) => println!("negative: base verification PANICKED on the bad proof"),
                    Ok(Err(e)) => {
                        println!("negative: base proving produced a proof; base verification REJECTED it: {e:?}")
                    }
                    Ok(Ok(())) => {
                        return Err("negative check FAILED: a non-Boolean column verified".into());
                    }
                }
                // 2. The recursion layer must also refuse to aggregate the bad proof.
                let good = prove_base(config, boolean_trace(args.seed, 1, args.log_size))?;
                let pair = vec![proof, good];
                let aggregated = catch_unwind(AssertUnwindSafe(|| {
                    aggregate_level::<BaseProof>(
                        &pair,
                        2,
                        config,
                        backend,
                        &packs.layer1,
                        false,
                        false,
                        &Counters::default(),
                    )
                    .map(|(outputs, _)| outputs.len())
                }));
                match aggregated {
                    Err(_) => println!("negative: layer-1 aggregation PANICKED on the bad proof"),
                    Ok(Err(e)) => println!("negative: layer-1 aggregation rejected the bad proof: {e:?}"),
                    Ok(Ok(_)) => {
                        return Err("negative check FAILED: layer 1 aggregated a bad proof".into());
                    }
                }
            }
        }

        // 3. Corrupted bytes of an honest final proof must produce errors, never a panic.
        let sample_args = Args {
            num_proofs: 2,
            ..args.clone()
        };
        let traces: Vec<_> = (0..2)
            .map(|i| boolean_trace(args.seed, i, args.log_size))
            .collect();
        let base = prove_all_base(config, traces, false)?;
        let run = aggregate(&sample_args, packs, config, backend, base)?;
        let bytes = postcard::to_allocvec(&run.output.0).map_err(|e| e.to_string())?;
        verify_bytes(&run.verifier, &bytes)?;
        let mut rng = SmallRng::seed_from_u64(args.seed ^ 0xBAD);
        let (mut rejected, mut accepted, mut panicked) = (0usize, 0usize, 0usize);
        for _ in 0..64 {
            let mut corrupt = bytes.clone();
            let position = rng.random_range(0..corrupt.len());
            corrupt[position] ^= 1 << rng.random_range(0..8u32);
            match catch_unwind(AssertUnwindSafe(|| verify_bytes(&run.verifier, &corrupt))) {
                Err(_) => panicked += 1,
                Ok(Err(_)) => rejected += 1,
                Ok(Ok(())) => accepted += 1,
            }
        }
        let truncated = catch_unwind(AssertUnwindSafe(|| {
            verify_bytes(&run.verifier, &bytes[..bytes.len() / 2])
        }));
        println!(
            "negative: 64 single-bit corruptions of the final proof: rejected={rejected} accepted={accepted} panicked={panicked}; truncated proof -> {}",
            match truncated {
                Err(_) => "PANIC".to_string(),
                Ok(Err(e)) => format!("error ({e})"),
                Ok(Ok(())) => "ACCEPTED".to_string(),
            }
        );
        if accepted > 0 || panicked > 0 {
            return Err("negative check FAILED on corrupted bytes".into());
        }
        Ok(())
    }
}
