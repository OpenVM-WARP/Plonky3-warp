//! Single-AIR aggregation over WHIR with upstream's recursive aggregation.
//!
//! Generalisation of `boolean_aggregation.rs` to a selectable base program:
//! `--air boolean|fibonacci|keccak|poseidon2`, `--log-height h` = log2 of the trace rows of ONE
//! base proof. Pipeline: `N` uni-STARK proofs over `WhirUniPcs` (KoalaBear, degree-4 binomial
//! extension, Poseidon2 width 16), verified inside one recursive circuit per group of
//! `--aggregation-arity` proofs (default: all `N`, a single layer), then batch-STARK aggregation
//! until one proof remains. The final proof is serialized with `postcard`, decoded and verified
//! natively against the retained circuit verifier.
//!
//! Extra measurements versus the Boolean driver: `base_verify_ns` (native verification of all `N`
//! base proofs, sequentially), `base_proof_bytes_total`, and per-program AIR shape.
//!
//! ```bash
//! RUSTFLAGS="-Ctarget-cpu=native" CARGO_TARGET_DIR=target/native cargo build --locked \
//!   --profile optimized -p p3-recursion --features parallel --example air_aggregation
//! target/native/optimized/examples/air_aggregation --air fibonacci --log-height 12 \
//!   --num-proofs 8 --threads 16 --samples 1 --json target/bench-json/air-aggregation.jsonl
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
use p3_keccak_air::KeccakAir;
use p3_poseidon2_air::RoundConstants;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum AirKind {
    Boolean,
    Fibonacci,
    Keccak,
    Poseidon2,
}

impl Args {
    /// Effective aggregation arity (`N`, at least 2, unless overridden).
    fn arity(&self) -> usize {
        self.aggregation_arity.unwrap_or(self.num_proofs.max(2))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Soundness {
    Johnson,
    Capacity,
    Unique,
}

#[derive(Parser, Debug, Clone)]
#[command(version, about = "N single-AIR base proofs over WHIR, recursively aggregated N-to-1")]
pub struct Args {
    /// Base program.
    #[arg(long, value_enum, default_value_t = AirKind::Boolean)]
    air: AirKind,

    /// log2 of the number of trace rows of ONE base proof.
    #[arg(long, default_value_t = 8)]
    log_height: usize,

    /// Number of base proofs (any N >= 1).
    #[arg(long, default_value_t = 8)]
    num_proofs: usize,

    /// Proofs verified inside one aggregation circuit (at least 2) [default: all N proofs].
    #[arg(long, value_parser = parse_arity)]
    aggregation_arity: Option<usize>,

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

    /// Run once, outside timing: one corrupted trace cell must make base verification (and the
    /// recursion layer) fail, wrong public values must be rejected, and corrupted final-proof
    /// bytes must be rejected with an error. Prints the outcome and exits.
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
        eprintln!("air_aggregation: {message}");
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
    /// Extra bound `prove` needs in debug builds only.
    #[cfg(debug_assertions)]
    trait DebugAir: for<'a> Air<p3_air::DebugConstraintBuilder<'a, F>> {}
    #[cfg(debug_assertions)]
    impl<A> DebugAir for A where A: for<'a> Air<p3_air::DebugConstraintBuilder<'a, F>> {}
    #[cfg(not(debug_assertions))]
    trait DebugAir {}
    #[cfg(not(debug_assertions))]
    impl<A> DebugAir for A {}

    /// Everything a base AIR must support: uni-STARK proving/verification over the WHIR config
    /// and in-circuit verification by the recursive verifier.
    trait ProgAir:
        BaseAir<F>
        + RecursiveAir<F, Challenge, LogUpGadget>
        + p3_uni_stark::QuotientAir<Cfg>
        + Air<p3_uni_stark::SymbolicAirBuilder<F>>
        + for<'a> Air<p3_uni_stark::VerifierConstraintFolder<'a, Cfg>>
        + Air<p3_lookup::symbolic::InteractionSymbolicBuilder<F, Challenge>>
        + DebugAir
        + Send
        + Sync
        + 'static
    {
    }

    impl<A> ProgAir for A where
        A: BaseAir<F>
            + RecursiveAir<F, Challenge, LogUpGadget>
            + p3_uni_stark::QuotientAir<Cfg>
            + Air<p3_uni_stark::SymbolicAirBuilder<F>>
            + for<'a> Air<p3_uni_stark::VerifierConstraintFolder<'a, Cfg>>
            + Air<p3_lookup::symbolic::InteractionSymbolicBuilder<F, Challenge>>
            + DebugAir
            + Send
            + Sync
            + 'static
    {
    }

    /// One base program: an AIR plus deterministic witness generation.
    trait Program: Sync {
        type A: ProgAir;
        fn name(&self) -> &'static str;
        fn air(&self) -> Arc<Self::A>;
        /// Trace (`2^log_height` rows) and public values of base proof `index`.
        fn witness(&self, seed: u64, index: usize, log_height: usize) -> (RowMajorMatrix<F>, Vec<F>);
        /// Corrupts exactly one trace cell so that some constraint is violated.
        fn corrupt(&self, trace: &mut RowMajorMatrix<F>);
    }

    fn rng_for(seed: u64, index: usize) -> SmallRng {
        SmallRng::seed_from_u64(
            seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1),
        )
    }

    struct BooleanProgram;

    impl Program for BooleanProgram {
        type A = BooleanAir;

        fn name(&self) -> &'static str {
            "boolean"
        }

        fn air(&self) -> Arc<BooleanAir> {
            Arc::new(BooleanAir)
        }

        fn witness(&self, seed: u64, index: usize, log_height: usize) -> (RowMajorMatrix<F>, Vec<F>) {
            let mut rng = rng_for(seed, index);
            let values = (0..1usize << log_height)
                .map(|_| F::from_u32(rng.random::<u32>() & 1))
                .collect();
            (RowMajorMatrix::new(values, 1), Vec::new())
        }

        fn corrupt(&self, trace: &mut RowMajorMatrix<F>) {
            trace.values[1] = F::TWO;
        }
    }

    struct FibonacciProgram;

    impl Program for FibonacciProgram {
        type A = p3_circuit::test_utils::FibonacciAir;

        fn name(&self) -> &'static str {
            "fibonacci"
        }

        fn air(&self) -> Arc<Self::A> {
            Arc::new(p3_circuit::test_utils::FibonacciAir {})
        }

        fn witness(&self, seed: u64, index: usize, log_height: usize) -> (RowMajorMatrix<F>, Vec<F>) {
            let mut rng = rng_for(seed, index);
            let (a, b) = (u64::from(rng.random::<u32>()), u64::from(rng.random::<u32>()));
            let n = 1usize << log_height;
            let trace = p3_circuit::test_utils::generate_trace_rows::<F>(a, b, n);
            let x = trace.values[(n - 1) * 2 + 1];
            (trace, vec![F::from_u64(a), F::from_u64(b), x])
        }

        fn corrupt(&self, trace: &mut RowMajorMatrix<F>) {
            trace.values[2] += F::ONE;
        }
    }

    struct KeccakProgram;

    impl Program for KeccakProgram {
        type A = KeccakAir;

        fn name(&self) -> &'static str {
            "keccak"
        }

        fn air(&self) -> Arc<KeccakAir> {
            Arc::new(KeccakAir {})
        }

        /// `floor(2^h / 24)` permutations (24 rows each), padded by the generator to `2^h` rows.
        fn witness(&self, seed: u64, index: usize, log_height: usize) -> (RowMajorMatrix<F>, Vec<F>) {
            let mut rng = rng_for(seed, index);
            let hashes = (1usize << log_height) / 24;
            let inputs: Vec<[u64; 25]> = (0..hashes)
                .map(|_| core::array::from_fn(|_| rng.random::<u64>()))
                .collect();
            let trace = p3_keccak_air::generate_trace_rows::<F>(inputs, 0);
            assert_eq!(trace.height(), 1 << log_height, "keccak trace height");
            (trace, Vec::new())
        }

        fn corrupt(&self, trace: &mut RowMajorMatrix<F>) {
            // Column 0 of row 0 belongs to the permutation's step flags / preimage block.
            let width = trace.width();
            trace.values[width + 5] += F::ONE;
        }
    }

    /// KoalaBear width-16 Poseidon2: `Poseidon2Air<KoalaBear, GenericPoseidon2LinearLayersKoalaBear,
    /// 16, KOALABEAR_S_BOX_DEGREE (=3), SBOX_REGISTERS = 0, KOALABEAR_POSEIDON2_HALF_FULL_ROUNDS (=4),
    /// KOALABEAR_POSEIDON2_PARTIAL_ROUNDS_16 (=20)>` with the crate's standard round constants.
    type P2Air = p3_poseidon2_air::Poseidon2Air<
        F,
        p3_koala_bear::GenericPoseidon2LinearLayersKoalaBear,
        16,
        { p3_koala_bear::KOALABEAR_S_BOX_DEGREE },
        0,
        { p3_koala_bear::KOALABEAR_POSEIDON2_HALF_FULL_ROUNDS },
        { p3_koala_bear::KOALABEAR_POSEIDON2_PARTIAL_ROUNDS_16 },
    >;

    struct Poseidon2Program {
        constants: RoundConstants<
            F,
            16,
            { p3_koala_bear::KOALABEAR_POSEIDON2_HALF_FULL_ROUNDS },
            { p3_koala_bear::KOALABEAR_POSEIDON2_PARTIAL_ROUNDS_16 },
        >,
    }

    impl Poseidon2Program {
        fn new() -> Self {
            use p3_poseidon2::ExternalLayerConstants;
            let external = ExternalLayerConstants::new(
                p3_koala_bear::KOALABEAR_POSEIDON2_RC_16_EXTERNAL_INITIAL.to_vec(),
                p3_koala_bear::KOALABEAR_POSEIDON2_RC_16_EXTERNAL_FINAL.to_vec(),
            );
            let constants = RoundConstants::try_from_layers(
                &external,
                &p3_koala_bear::KOALABEAR_POSEIDON2_RC_16_INTERNAL,
            )
            .expect("standard KoalaBear width-16 constants fit the AIR");
            Self { constants }
        }
    }

    impl Program for Poseidon2Program {
        type A = P2Air;

        fn name(&self) -> &'static str {
            "poseidon2"
        }

        fn air(&self) -> Arc<P2Air> {
            Arc::new(P2Air::new(self.constants.clone()))
        }

        /// One permutation per row.
        fn witness(&self, seed: u64, index: usize, log_height: usize) -> (RowMajorMatrix<F>, Vec<F>) {
            let mut rng = rng_for(seed, index);
            let inputs: Vec<[F; 16]> = (0..1usize << log_height)
                .map(|_| core::array::from_fn(|_| F::from_u64(rng.random::<u64>())))
                .collect();
            let trace = p3_poseidon2_air::generate_trace_rows::<
                F,
                p3_koala_bear::GenericPoseidon2LinearLayersKoalaBear,
                16,
                { p3_koala_bear::KOALABEAR_S_BOX_DEGREE },
                0,
                { p3_koala_bear::KOALABEAR_POSEIDON2_HALF_FULL_ROUNDS },
                { p3_koala_bear::KOALABEAR_POSEIDON2_PARTIAL_ROUNDS_16 },
            >(inputs, &self.constants, 0);
            (trace, Vec::new())
        }

        fn corrupt(&self, trace: &mut RowMajorMatrix<F>) {
            let width = trace.width();
            trace.values[width + 3] += F::ONE;
        }
    }

    /// Static shape of an AIR, from the symbolic builder.
    struct AirShape {
        width: usize,
        num_constraints: usize,
        max_constraint_degree: usize,
        num_public_values: usize,
        log_quotient_chunks: usize,
    }

    fn air_shape<A: ProgAir>(air: &A, trace_len: usize) -> AirShape {
        use p3_air::symbolic::AirLayout;
        let layout = AirLayout {
            main_width: BaseAir::<F>::width(air),
            num_public_values: BaseAir::<F>::num_public_values(air),
            ..Default::default()
        };
        let gadget = LogUpGadget::new();
        let (base, ext) = p3_batch_stark::symbolic::get_symbolic_constraints::<F, Challenge, A, _>(
            air,
            layout,
            &[],
            &gadget,
        );
        let max_degree = base
            .iter()
            .map(|c| c.degree_multiple())
            .chain(ext.iter().map(|c| c.degree_multiple()))
            .max()
            .unwrap_or(0);
        AirShape {
            width: BaseAir::<F>::width(air),
            num_constraints: base.len() + ext.len(),
            max_constraint_degree: max_degree,
            num_public_values: BaseAir::<F>::num_public_values(air),
            log_quotient_chunks: <A as RecursiveAir<F, Challenge, LogUpGadget>>::get_log_num_quotient_chunks(
                air, 0, trace_len, &[], 0, &gadget,
            ),
        }
    }

    /// One base proof with the AIR and public values it was proved against.
    struct BaseItem<A> {
        proof: Proof<Cfg>,
        air: Arc<A>,
        public_values: Vec<F>,
    }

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
            .unwrap_or(if args.arity() == 2 { 2 } else { 3 });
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

    fn prove_base<A: ProgAir>(
        config: &Cfg,
        air: &Arc<A>,
        witness: (RowMajorMatrix<F>, Vec<F>),
    ) -> Result<BaseItem<A>, String> {
        let (trace, public_values) = witness;
        let proof = p3_uni_stark::prove(config, air.as_ref(), trace, &public_values)
            .map_err(|e| format!("base proving failed: {e:?}"))?;
        Ok(BaseItem {
            proof,
            air: Arc::clone(air),
            public_values,
        })
    }

    fn prove_all_base<A: ProgAir>(
        config: &Cfg,
        air: &Arc<A>,
        witnesses: Vec<(RowMajorMatrix<F>, Vec<F>)>,
        parallel: bool,
    ) -> Result<Vec<BaseItem<A>>, String> {
        if !parallel {
            return witnesses
                .into_iter()
                .map(|w| prove_base(config, air, w))
                .collect();
        }
        // The first proof runs alone so shared DFT twiddle caches are filled before concurrent
        // proving (see upstream's `n_to_one::aggregate_level`).
        let mut witnesses = witnesses.into_iter();
        let Some(first) = witnesses.next() else {
            return Ok(Vec::new());
        };
        let mut proofs = vec![prove_base(config, air, first)?];
        let rest: Vec<_> = witnesses.collect();
        let rest: Vec<Result<BaseItem<A>, String>> = rest
            .into_par_iter()
            .map(|w| prove_base(config, air, w))
            .collect();
        for proof in rest {
            proofs.push(proof?);
        }
        Ok(proofs)
    }

    fn verify_base<A: ProgAir>(config: &Cfg, item: &BaseItem<A>) -> Result<(), String> {
        p3_uni_stark::verify(config, item.air.as_ref(), &item.proof, &item.public_values)
            .map_err(|e| format!("base verification failed: {e:?}"))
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

    impl<A: ProgAir> LevelItem for BaseItem<A> {
        type Air = A;
        type Ctx = ();

        /// The AIR's public values are packed as circuit public inputs, taken from the item.
        fn recursion_input(&self) -> RecursionInput<'_, Cfg, A> {
            RecursionInput::UniStark {
                proof: &self.proof,
                air: self.air.as_ref(),
                public_inputs: self.public_values.clone(),
                preprocessed_commit: None,
            }
        }

        fn ctx(&self) {}

        fn prepared<'a>(&'a self, _ctx: &'a ()) -> PreparedInput<'a, Cfg> {
            PreparedInput::UniStark {
                proof: &self.proof,
                public_inputs: &self.public_values,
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
    fn aggregate<A: ProgAir>(
        args: &Args,
        packs: &Packings,
        config: &Cfg,
        backend: &Backend,
        base: Vec<BaseItem<A>>,
    ) -> Result<LayerRun, String> {
        let arity = args.arity();
        let counters = Counters::default();
        let mut levels = Vec::new();

        // Layer 1: UniStark inputs. A trailing partial group (of size >= 1) gets its own circuit.
        let started = Instant::now();
        let full = base.len() / arity * arity;
        let mut outputs = Vec::new();
        let mut verifiers = Vec::new();
        if full > 0 {
            let (o, v) = aggregate_level::<BaseItem<A>>(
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
            let (o, v) = aggregate_level::<BaseItem<A>>(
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
        base_verify_ns: u128,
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
        base_proof_bytes_total: usize,
        final_proof_bytes: usize,
        final_shape: String,
        statement: String,
    }

    fn one_sample<P: Program>(
        args: &Args,
        program: &P,
        packs: &Packings,
        config: &Cfg,
        backend: &Backend,
    ) -> Result<Sample, String> {
        let air = program.air();
        // Untimed witness generation.
        let witnesses: Vec<_> = (0..args.num_proofs)
            .map(|i| program.witness(args.seed, i, args.log_height))
            .collect();

        let started = Instant::now();
        let base = prove_all_base(config, &air, witnesses, args.parallel_base)?;
        let base_ns = started.elapsed().as_nanos();

        let mut base_proof_bytes = 0;
        let mut base_proof_bytes_total = 0;
        for (index, item) in base.iter().enumerate() {
            let len = postcard::to_allocvec(&item.proof)
                .map_err(|e| format!("serialize base proof: {e}"))?
                .len();
            if index == 0 {
                base_proof_bytes = len;
            }
            base_proof_bytes_total += len;
        }

        // Native verification of all N base proofs against their own public values (timed).
        let started = Instant::now();
        for item in &base {
            verify_base(config, item)?;
        }
        let base_verify_ns = started.elapsed().as_nanos();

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
            base_verify_ns,
            agg_ns,
            prove_ns: base_ns + agg_ns,
            verify_ns: verify_decode_ns + verify_only_ns,
            verify_decode_ns,
            verify_only_ns,
            self_check_ns: run.self_check_ns,
            prepare_ns: run.prepare_ns,
            witness_ns: run.witness_ns,
            circuit_prove_ns: run.circuit_prove_ns,
            levels: run.levels,
            base_proof_bytes,
            base_proof_bytes_total,
            final_proof_bytes: bytes.len(),
            final_shape: shape_of(&run.output),
            statement,
        })
    }

    pub fn run(args: &Args) -> Result<(), String> {
        match args.air {
            AirKind::Boolean => run_program(&BooleanProgram, args),
            AirKind::Fibonacci => run_program(&FibonacciProgram, args),
            AirKind::Keccak => run_program(&KeccakProgram, args),
            AirKind::Poseidon2 => run_program(&Poseidon2Program::new(), args),
        }
    }

    fn run_program<P: Program>(program: &P, args: &Args) -> Result<(), String> {
        if args.num_proofs == 0 || args.samples == 0 {
            return Err("--num-proofs and --samples must be positive".into());
        }
        if args.log_height < args.whir_folding_factor {
            return Err("--log-height must be at least the WHIR folding factor".into());
        }
        if args.concurrent_groups && args.verify_intermediate {
            // Self-check durations are summed per proof and subtracted from wall time; with
            // concurrent groups they overlap, which would under-report `aggregation_ns`.
            return Err("--concurrent-groups and --verify-intermediate cannot be combined".into());
        }
        if args.air == AirKind::Keccak && args.log_height < 5 {
            return Err("keccak needs --log-height >= 5 (24 rows per permutation)".into());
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
            return negative_check(args, program, &packs, &config, &backend);
        }

        let air = program.air();
        let shape = air_shape(air.as_ref(), 1 << args.log_height);

        let mut samples = Vec::new();
        for index in 0..args.samples {
            let sample = one_sample(args, program, &packs, &config, &backend)?;
            eprintln!(
                "sample {index}: base {:.3}s base_verify {:.3}s agg {:.3}s verify {:.3}ms final {} B",
                sample.base_ns as f64 / 1e9,
                sample.base_verify_ns as f64 / 1e9,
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
        let public_values_note = if shape.num_public_values == 0 {
            "none".to_string()
        } else {
            "packed as free circuit public inputs of the layer-1 verifier circuit; not exposed in the final statement and not constrained to constants; base verification is bound to them natively".to_string()
        };
        let row = format!(
            concat!(
                "{{\"lane\":\"{lane}\",\"field\":\"KoalaBear\",\"extension_degree\":4,\"hash\":\"Poseidon2\",",
                "\"program\":\"{program}\",\"log_height\":{h},\"k\":{h},\"n\":{n},",
                "\"trace_width\":{width},\"num_constraints\":{ncons},\"max_constraint_degree\":{deg},",
                "\"num_public_values\":{npub},\"log_quotient_chunks\":{lqc},\"public_values_handling\":\"{pvh}\",",
                "\"security_level\":{sec},\"threads\":{threads},\"samples\":{samples},",
                "\"prove_ns\":{prove},\"verify_ns\":{verify},\"verify_decode_ns\":{vdec},\"verify_only_ns\":{vonly},\"proof_bytes\":{bytes},",
                "\"base_prove_ns\":{base},\"base_verify_ns\":{bverify},\"base_proof_bytes_total\":{btotal},",
                "\"aggregation_ns\":{agg},\"aggregation_self_check_ns_excluded\":{selfcheck},",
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
            program = program.name(),
            h = args.log_height,
            n = args.num_proofs,
            width = shape.width,
            ncons = shape.num_constraints,
            deg = shape.max_constraint_degree,
            npub = shape.num_public_values,
            lqc = shape.log_quotient_chunks,
            pvh = json_escape(&public_values_note),
            sec = args.security_level,
            threads = args.threads,
            samples = args.samples,
            prove = med(|s| s.prove_ns),
            verify = med(|s| s.verify_ns),
            vdec = med(|s| s.verify_decode_ns),
            vonly = med(|s| s.verify_only_ns),
            bytes = last.final_proof_bytes,
            base = med(|s| s.base_ns),
            bverify = med(|s| s.base_verify_ns),
            btotal = last.base_proof_bytes_total,
            agg = med(|s| s.agg_ns),
            selfcheck = med(|s| s.self_check_ns),
            prep = med(|s| s.prepare_ns),
            wit = med(|s| s.witness_ns),
            cprove = med(|s| s.circuit_prove_ns),
            layers = last.levels.len(),
            arity = args.arity(),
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

    /// Outside timing: one corrupted trace cell must not yield an accepted base proof or a
    /// layer-1 aggregation; wrong public values must be rejected; corrupted final-proof bytes
    /// must be rejected with an error, never a panic.
    fn negative_check<P: Program>(
        args: &Args,
        program: &P,
        packs: &Packings,
        config: &Cfg,
        backend: &Backend,
    ) -> Result<(), String> {
        let air = program.air();

        // 1. A single corrupted trace cell.
        let (mut bad, pis) = program.witness(args.seed, 0, args.log_height);
        program.corrupt(&mut bad);
        let proved = catch_unwind(AssertUnwindSafe(|| prove_base(config, &air, (bad, pis))));
        match proved {
            Err(_) => println!("negative[{}]: base proving PANICKED on a corrupted trace cell", program.name()),
            Ok(Err(e)) => println!(
                "negative[{}]: base proving rejected a corrupted trace cell: {e}",
                program.name()
            ),
            Ok(Ok(item)) => {
                match catch_unwind(AssertUnwindSafe(|| verify_base(config, &item))) {
                    Err(_) => println!("negative[{}]: base verification PANICKED on the bad proof", program.name()),
                    Ok(Err(e)) => println!(
                        "negative[{}]: base proving produced a proof; base verification REJECTED it: {e}",
                        program.name()
                    ),
                    Ok(Ok(())) => {
                        return Err("negative check FAILED: a corrupted trace verified".into());
                    }
                }
                // The recursion layer must also refuse to aggregate the bad proof.
                let good = prove_base(config, &air, program.witness(args.seed, 1, args.log_height))?;
                let pair = vec![item, good];
                let aggregated = catch_unwind(AssertUnwindSafe(|| {
                    aggregate_level::<BaseItem<P::A>>(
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
                    Err(_) => println!("negative[{}]: layer-1 aggregation PANICKED on the bad proof", program.name()),
                    Ok(Err(e)) => println!(
                        "negative[{}]: layer-1 aggregation rejected the bad proof: {}",
                        program.name(),
                        format!("{e:?}").chars().take(160).collect::<String>()
                    ),
                    Ok(Ok(_)) => {
                        return Err("negative check FAILED: layer 1 aggregated a bad proof".into());
                    }
                }
            }
        }

        // 2. Wrong public values (programs that have any).
        let (trace, pis) = program.witness(args.seed, 2, args.log_height);
        if !pis.is_empty() {
            let honest = prove_base(config, &air, (trace, pis.clone()))?;
            verify_base(config, &honest)?;
            let mut wrong = pis;
            wrong[2] += F::ONE;
            let tampered = BaseItem {
                proof: honest.proof,
                air: Arc::clone(&air),
                public_values: wrong,
            };
            let native = verify_base(config, &tampered);
            println!(
                "negative[{}]: base verification with a wrong public value -> {}",
                program.name(),
                native.as_ref().map_or_else(|e| format!("REJECTED ({e})"), |()| "ACCEPTED".to_string())
            );
            if native.is_ok() {
                return Err("negative check FAILED: wrong public values verified".into());
            }
            let other = prove_base(config, &air, program.witness(args.seed, 3, args.log_height))?;
            let pair = vec![tampered, other];
            let aggregated = catch_unwind(AssertUnwindSafe(|| {
                aggregate_level::<BaseItem<P::A>>(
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
                Err(_) => println!("negative[{}]: layer-1 aggregation PANICKED on wrong public values", program.name()),
                Ok(Err(e)) => println!(
                    "negative[{}]: layer-1 aggregation rejected wrong public values: {}",
                    program.name(),
                    format!("{e:?}").chars().take(160).collect::<String>()
                ),
                Ok(Ok(_)) => {
                    return Err("negative check FAILED: layer 1 accepted wrong public values".into());
                }
            }
        }

        // 3. Corrupted bytes of an honest final proof must produce errors, never a panic.
        let sample_args = Args {
            num_proofs: 2,
            aggregation_arity: Some(2),
            ..args.clone()
        };
        let witnesses: Vec<_> = (0..2)
            .map(|i| program.witness(args.seed, i, args.log_height))
            .collect();
        let base = prove_all_base(config, &air, witnesses, false)?;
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
        println!(
            "negative[{}]: 64 single-bit corruptions of the final proof: rejected={rejected} accepted={accepted} panicked={panicked}",
            program.name()
        );
        if accepted > 0 || panicked > 0 {
            return Err("negative check FAILED on corrupted bytes".into());
        }
        Ok(())
    }
}
