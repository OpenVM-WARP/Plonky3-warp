//! Tests of the AIR terminal finalizer and of the relation-generic chain.

use alloc::vec;
use alloc::vec::Vec;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_challenger::FieldChallenger;
use p3_field::extension::BinomialExtensionField;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_koala_bear::KoalaBear;
use p3_matrix::dense::RowMajorMatrix;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_whir::parameters::SecurityAssumption;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::air::{column_claims, row_sumcheck_prove};
use super::tests::{
    DELTA_UD_HALF, Dft, MyMmcs, TestChallenger, TestWhirPcs, challenger, mmcs, pcs,
};
use super::*;
use crate::accumulator::{Accumulator, AccumulatorInstance};
use crate::code::ReedSolomonCode;
use crate::error::VerifierError;
use crate::protocol::WarpParams;
use crate::relation::air::PesatAir;
use crate::relation::{AirPesat, BooleanPesat, BundledPesat};
use crate::sumcheck::SumcheckProof;

type F = KoalaBear;
type EF = BinomialExtensionField<F, 4>;
type AirSystem<'a, A> = WarpTerminalSystem<
    'a,
    F,
    EF,
    MyMmcs,
    TestChallenger,
    Dft,
    8,
    AirTerminalFinalizer<'a, F, EF, A, MyMmcs, TestChallenger, Dft, 8>,
>;
type AirProof = AirTerminalProof<F, EF, MyMmcs>;
type Instance = AccumulatorInstance<EF, <MyMmcs as p3_commit::Mmcs<F>>::Commitment>;

// -------------------------------------------------------------------- AIRs

/// `x * (x - 1) = 0` on one column.
struct BooleanAir;

impl<T> BaseAir<T> for BooleanAir {
    fn width(&self) -> usize {
        1
    }
}

impl<AB: AirBuilder> Air<AB> for BooleanAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let x = main.current_slice()[0];
        builder.assert_bool(x);
    }
}

/// Two columns, public values `(a, b, x)`: first row `(a, b)`, Fibonacci
/// transition, last row `l1 = x`.
struct FibAir;

impl<T> BaseAir<T> for FibAir {
    fn width(&self) -> usize {
        2
    }

    fn num_public_values(&self) -> usize {
        3
    }
}

impl<AB: AirBuilder> Air<AB> for FibAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let (a, b, x) = {
            let pis = builder.public_values();
            (pis[0], pis[1], pis[2])
        };
        let local = main.current_slice();
        let next = main.next_slice();
        let (l0, l1) = (local[0], local[1]);
        let (n0, n1) = (next[0], next[1]);

        let mut first = builder.when_first_row();
        first.assert_eq(l0, a);
        first.assert_eq(l1, b);

        let mut transition = builder.when_transition();
        transition.assert_eq(l1, n0);
        transition.assert_eq(l0 + l1, n1);

        builder.when_last_row().assert_eq(l1, x);
    }
}

/// Columns `(a, b, c)` and a preprocessed selector: `sel * (a * b - c) = 0`.
/// Three columns, so `Wp = 4 > W`; no public values.
struct SelectorAir<T> {
    selector: Vec<T>,
}

impl<T: Field> BaseAir<T> for SelectorAir<T> {
    fn width(&self) -> usize {
        3
    }

    fn preprocessed_width(&self) -> usize {
        1
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<T>> {
        Some(RowMajorMatrix::new(self.selector.clone(), 1))
    }
}

impl<AB: AirBuilder> Air<AB> for SelectorAir<AB::F>
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let sel = builder.preprocessed().current_slice()[0];
        let local = main.current_slice();
        let (a, b, c) = (local[0], local[1], local[2]);
        builder.assert_zero(sel * (a * b - c));
    }
}

/// Two main columns following two periodic columns of periods 4 and 2, with a
/// constraint through the next row.
struct PeriodicAir<T> {
    periodic: Vec<Vec<T>>,
}

impl<T: Field> PeriodicAir<T> {
    fn new() -> Self {
        Self {
            periodic: vec![
                (1..=4).map(T::from_u64).collect(),
                vec![T::from_u64(10), T::from_u64(20)],
            ],
        }
    }
}

impl<T: Field> BaseAir<T> for PeriodicAir<T> {
    fn width(&self) -> usize {
        2
    }

    fn num_periodic_columns(&self) -> usize {
        2
    }

    fn periodic_columns(&self) -> Vec<Vec<T>> {
        self.periodic.clone()
    }
}

impl<AB: AirBuilder> Air<AB> for PeriodicAir<AB::F>
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let p0: AB::Expr = builder.periodic_values()[0].into();
        let p1: AB::Expr = builder.periodic_values()[1].into();
        let local = main.current_slice();
        let next = main.next_slice();
        builder.assert_eq(local[0], p0);
        builder.assert_eq(local[1], p1.clone());
        builder.assert_eq(next[0] * local[1], next[0] * p1);
    }
}

// --------------------------------------------------------------- fixtures

struct AirFixture<A: PesatAir<F, EF>> {
    mmcs: MyMmcs,
    pcs: TestWhirPcs,
    code: ReedSolomonCode<F, Dft>,
    pesat: AirPesat<F, EF, A>,
}

fn air_fixture<A: PesatAir<F, EF>>(
    air: A,
    log_height: usize,
    num_public: usize,
    description: &[u8],
) -> AirFixture<A> {
    let pesat = AirPesat::<F, EF, A>::new(air, log_height, num_public, description.to_vec())
        .expect("valid AIR relation");
    let log_msg = pesat.log_width() + log_height;
    let pcs = pcs(log_msg, 1, 2, SecurityAssumption::UniqueDecoding);
    let code =
        ReedSolomonCode::new_whir_boolean(log_msg, 1, pcs.initial_folding_factor(), Dft::default());
    AirFixture {
        mmcs: mmcs(),
        pcs,
        code,
        pesat,
    }
}

fn air_system<A: PesatAir<F, EF>>(fx: &AirFixture<A>) -> AirSystem<'_, A> {
    air_system_with_delegation(fx, true)
}

fn air_system_with_delegation<A: PesatAir<F, EF>>(
    fx: &AirFixture<A>,
    enabled: bool,
) -> AirSystem<'_, A> {
    let finalizer = AirTerminalFinalizer::new(
        TerminalRootSystem::new(&fx.pcs, &fx.code).with_mle_delegation(enabled),
        &fx.pesat,
    );
    WarpTerminalSystem::with_finalizer(
        &fx.mmcs,
        &fx.pcs,
        &fx.code,
        finalizer,
        WarpTerminalConfig::new(WarpParams::new(1, 6), DELTA_UD_HALF),
    )
}

fn fib_fixture() -> AirFixture<FibAir> {
    air_fixture(FibAir, 4, 3, b"terminal-tests/fib")
}

fn selector_fixture(selector: Vec<F>) -> AirFixture<SelectorAir<F>> {
    let log_height = selector.len().trailing_zeros() as usize;
    air_fixture(
        SelectorAir { selector },
        log_height,
        0,
        b"terminal-tests/selector",
    )
}

fn selector_bits(seed: u64, rows: usize) -> Vec<F> {
    let mut rng = SmallRng::seed_from_u64(seed);
    (0..rows).map(|_| F::from_bool(rng.random())).collect()
}

/// Fibonacci trace of `rows` rows starting at `(a, b)` and its public values.
fn fib_trace(a: u64, b: u64, rows: usize) -> (RowMajorMatrix<F>, Vec<F>) {
    let (mut x, mut y) = (F::from_u64(a), F::from_u64(b));
    let mut values = Vec::with_capacity(2 * rows);
    for _ in 0..rows {
        values.push(x);
        values.push(y);
        (x, y) = (y, x + y);
    }
    // The last row holds `(f_{rows-1}, f_rows)`.
    let last = values[2 * rows - 1];
    (
        RowMajorMatrix::new(values, 2),
        vec![F::from_u64(a), F::from_u64(b), last],
    )
}

/// `sel * (a * b - c) = 0` trace for a selector column; `c` is free where the
/// selector is zero.
fn selector_trace(selector: &[F], seed: u64) -> RowMajorMatrix<F> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut values = Vec::with_capacity(3 * selector.len());
    for &sel in selector {
        let (a, b): (F, F) = (rng.random(), rng.random());
        let c = if sel == F::ONE { a * b } else { rng.random() };
        values.extend([a, b, c]);
    }
    RowMajorMatrix::new(values, 3)
}

/// Witnesses and public values of a chain, step by step.
struct ChainInputs {
    witnesses: Vec<Vec<Vec<F>>>,
    explicit: Vec<Vec<Vec<F>>>,
}

fn chain_inputs<A: PesatAir<F, EF>>(
    fx: &AirFixture<A>,
    arity: usize,
    steps: usize,
    mut make: impl FnMut() -> (RowMajorMatrix<F>, Vec<F>),
) -> ChainInputs {
    let mut inputs = ChainInputs {
        witnesses: Vec::new(),
        explicit: Vec::new(),
    };
    for step in 0..steps {
        let fresh = if step == 0 { arity } else { arity - 1 };
        let (mut witnesses, mut explicit) = (Vec::new(), Vec::new());
        for _ in 0..fresh {
            let (trace, public) = make();
            witnesses.push(fx.pesat.witness_from_trace(&trace).expect("trace shape"));
            explicit.push(public);
        }
        inputs.witnesses.push(witnesses);
        inputs.explicit.push(explicit);
    }
    inputs
}

/// Fibonacci inputs with a different start `(a, b)` for every instance.
fn fib_inputs(fx: &AirFixture<FibAir>, arity: usize, steps: usize) -> ChainInputs {
    let mut counter = 0u64;
    chain_inputs(fx, arity, steps, || {
        counter += 1;
        fib_trace(3 + counter, 11 * counter + 1, fx.pesat.height())
    })
}

/// The terminal accumulator of an honest chain, with the steps that led to it.
fn accumulate_all<A: PesatAir<F, EF>>(
    sys: &AirSystem<'_, A>,
    inputs: &ChainInputs,
) -> (
    TerminalAccumulator<F, EF, MyMmcs, 8>,
    Vec<WarpTerminalStep<F, EF, MyMmcs>>,
) {
    let mut current = None;
    let mut steps = Vec::new();
    for (fresh, explicit) in inputs.witnesses.iter().zip(&inputs.explicit) {
        let (next, step) = sys
            .accumulate(&challenger(), fresh, explicit, current.take())
            .expect("accumulation step");
        steps.push(step);
        current = Some(next);
    }
    (current.expect("accumulator"), steps)
}

fn rejects_with<T>(
    result: Result<T, TerminalRootError>,
    matches: impl FnOnce(&TerminalRootError) -> bool,
    what: &str,
) {
    match result {
        Err(err) if matches(&err) => {}
        Err(err) => panic!("{what}: unexpected error {err:?}"),
        Ok(_) => panic!("{what}: accepted"),
    }
}

fn is_shape<T>(result: Result<T, TerminalRootError>) -> bool {
    matches!(result, Err(TerminalRootError::Shape(_)))
}

// ------------------------------------------------------------ completeness

#[test]
fn fibonacci_chain_of_two_steps_verifies_and_agrees_with_decider() {
    let fx = fib_fixture();
    let sys = air_system(&fx);
    // Arity four: the first step takes 4 fresh instances, the second 3 fresh
    // ones and the previous accumulator.
    let inputs = fib_inputs(&fx, 4, 2);
    assert_eq!(inputs.witnesses[0].len(), 4);
    assert_eq!(inputs.witnesses[1].len(), 3);
    let all: Vec<_> = inputs.explicit.iter().flatten().collect();
    assert!(
        all.iter()
            .enumerate()
            .all(|(i, a)| all[i + 1..].iter().all(|b| a != b)),
        "every fresh instance has different public values"
    );

    let (last, steps) = accumulate_all(&sys, &inputs);
    let instance = last.instance.clone();
    let (codeword, message) = (last.witness.f.clone(), last.witness.w.clone());
    sys.decide(&instance, &codeword, &message)
        .expect("exact decider accepts the terminal accumulator");
    assert_eq!(
        instance.beta.len(),
        fx.pesat.shape().beta_len(),
        "beta = (tau_row, tau_con, public values)"
    );

    let terminal = sys
        .finalizer()
        .prove(&mut challenger(), last)
        .expect("terminal proof");
    // Shape of the proof: h rounds of degree d_row + 1, Wp column values.
    assert_eq!(fx.pesat.row_degree(), 2);
    assert_eq!(
        terminal.row_sumcheck.round_polys.len(),
        fx.pesat.log_height()
    );
    assert!(
        terminal
            .row_sumcheck
            .round_polys
            .iter()
            .all(|p| p.len() == fx.pesat.row_degree() + 2)
    );
    assert_eq!(terminal.column_evals.len(), fx.pesat.padded_width());
    assert_eq!(terminal.column_next_evals.len(), fx.pesat.padded_width());

    let proof = WarpTerminalProof { steps, terminal };
    for (step, explicit) in proof.steps.iter().zip(&inputs.explicit) {
        let lifted: Vec<Vec<EF>> = explicit
            .iter()
            .map(|x| x.iter().map(|&v| EF::from(v)).collect())
            .collect();
        assert_eq!(step.proof.fresh_explicit_instances, lifted);
    }
    sys.verify_steps(&challenger(), &proof.steps, &inputs.explicit)
        .expect("steps verify");
    let verified = sys
        .verify(&challenger(), &proof, &inputs.explicit)
        .expect("chain verifies");
    assert_eq!(verified, instance);

    // Prove-and-verify through the chain API; the proof serializes.
    for enabled in [true, false] {
        let sys = air_system_with_delegation(&fx, enabled);
        let (instance_2, proof_2) = sys
            .prove(&challenger(), &inputs.witnesses, &inputs.explicit)
            .expect("chain proves");
        assert_eq!(
            proof_2.terminal.opening.mle_delegations.len(),
            usize::from(enabled)
        );
        assert!(
            !postcard::to_allocvec(&proof_2)
                .expect("serialize")
                .is_empty()
        );
        assert_eq!(
            sys.verify(&challenger(), &proof_2, &inputs.explicit)
                .expect("chain verifies"),
            instance_2
        );
    }
}

#[test]
fn selector_air_with_padded_column_and_no_public_values() {
    let selector = selector_bits(0x5e1, 8);
    let fx = selector_fixture(selector.clone());
    assert_eq!((fx.pesat.width(), fx.pesat.padded_width()), (3, 4));
    assert_eq!(fx.pesat.num_public_values(), 0);
    let sys = air_system(&fx);
    let mut seed = 0;
    let inputs = chain_inputs(&fx, 4, 2, || {
        seed += 1;
        (selector_trace(&selector, seed), Vec::new())
    });

    let (last, steps) = accumulate_all(&sys, &inputs);
    let instance = last.instance.clone();
    sys.decide(&instance, &last.witness.f.clone(), &last.witness.w.clone())
        .expect("exact decider");
    let terminal = sys
        .finalizer()
        .prove(&mut challenger(), last)
        .expect("terminal proof");
    assert_eq!(terminal.column_evals[3], EF::ZERO, "padded column is zero");
    assert_eq!(terminal.column_next_evals[3], EF::ZERO);
    let proof = WarpTerminalProof { steps, terminal };
    // `explicit_len == 0`: empty slices, nothing to compare.
    sys.verify(&challenger(), &proof, &[]).expect("verifies");
    // Empty per-step lists are accepted as well, non-empty values are not.
    let empty_lists: Vec<Vec<Vec<F>>> = inputs.explicit.clone();
    sys.verify(&challenger(), &proof, &empty_lists)
        .expect("empty public values per instance");
    let mut bogus = empty_lists;
    bogus[0][0] = vec![F::ONE];
    rejects_with(
        sys.verify(&challenger(), &proof, &bogus),
        |e| matches!(e, TerminalRootError::ExplicitInstances(_)),
        "public values for a relation without any",
    );
}

#[test]
fn boolean_air_accepts_and_rejects_exactly_like_the_boolean_lane() {
    // One column, 32 rows: the PESAT witness of the AIR is the trace column,
    // the same vector the Boolean lane takes.
    let air_fx = air_fixture(BooleanAir, 5, 0, b"terminal-tests/boolean-air");
    assert_eq!(
        (
            air_fx.pesat.log_constraints_per_row(),
            air_fx.pesat.log_width()
        ),
        (0, 0)
    );
    let air_sys = air_system(&air_fx);

    let bool_pcs = pcs(5, 1, 2, SecurityAssumption::UniqueDecoding);
    let bool_code =
        ReedSolomonCode::new_whir_boolean(5, 1, bool_pcs.initial_folding_factor(), Dft::default());
    let bool_pesat = BooleanPesat::<F, EF>::new(5, b"terminal-tests/boolean-lane".to_vec());
    let bool_mmcs = mmcs();
    let bool_sys: WarpTerminalSystem<'_, F, EF, MyMmcs, TestChallenger, Dft, 8> =
        WarpTerminalSystem::new(
            &bool_mmcs,
            &bool_pcs,
            &bool_code,
            &bool_pesat,
            WarpTerminalConfig::new(WarpParams::new(1, 6), DELTA_UD_HALF),
        );

    let mut rng = SmallRng::seed_from_u64(0xb001);
    let boolean_witness =
        |rng: &mut SmallRng| -> Vec<F> { (0..32).map(|_| F::from_bool(rng.random())).collect() };
    let good: Vec<Vec<Vec<F>>> = (0..2)
        .map(|step| {
            (0..if step == 0 { 4 } else { 3 })
                .map(|_| boolean_witness(&mut rng))
                .collect()
        })
        .collect();
    let mut bad = good.clone();
    bad[1][0][3] = F::TWO;

    let (_, air_good) = air_sys
        .prove(&challenger(), &good, &[])
        .expect("air proves");
    let (_, bool_good) = bool_sys
        .prove(&challenger(), &good, &[])
        .expect("bool proves");
    air_sys
        .verify(&challenger(), &air_good, &[])
        .expect("AIR lane accepts the Boolean trace");
    bool_sys
        .verify(&challenger(), &bool_good, &[])
        .expect("Boolean lane accepts the Boolean trace");

    // A 2 in the trace: both honest provers still emit a transcript (the
    // prover has no way to see the violation without the check), and `V_ACC`
    // rejects the step that accumulated the bad witness in both lanes.
    let (_, air_bad) = air_sys.prove(&challenger(), &bad, &[]).expect("air emits");
    let (_, bool_bad) = bool_sys
        .prove(&challenger(), &bad, &[])
        .expect("bool emits");
    for (lane, result) in [
        ("AIR", air_sys.verify(&challenger(), &air_bad, &[]).err()),
        (
            "Boolean",
            bool_sys.verify(&challenger(), &bool_bad, &[]).err(),
        ),
    ] {
        assert!(
            matches!(result, Some(TerminalRootError::Step { step: 1, .. })),
            "{lane} lane: {result:?}"
        );
    }
}

// ------------------------------------------------------------ stand-alone

/// Check that the claims of the stand-alone reduction are true statements
/// about the message, and that prover and verifier agree.
fn reduction_roundtrip<A: PesatAir<F, EF>>(
    pesat: &AirPesat<F, EF, A>,
    trace: &RowMajorMatrix<F>,
    public: &[F],
    seed: u64,
) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let h = pesat.log_height();
    let beta_row: Vec<EF> = (0..h).map(|_| rng.random()).collect();
    let beta_con: Vec<EF> = (0..pesat.log_constraints_per_row())
        .map(|_| rng.random())
        .collect();
    let public: Vec<EF> = public.iter().map(|&v| EF::from(v)).collect();
    let message: Vec<EF> = pesat
        .witness_from_trace(trace)
        .expect("trace shape")
        .into_iter()
        .map(EF::from)
        .collect();

    // An honest trace satisfies the relation: eta = 0.
    let mut prover_challenger = challenger();
    let reduction = air_row_reduction_prove::<F, EF, A, _>(
        pesat,
        &beta_row,
        &beta_con,
        &public,
        EF::ZERO,
        &message,
        &mut prover_challenger,
    )
    .expect("honest reduction");
    assert_eq!(reduction.claims.len(), 2);

    let mut verifier_challenger = challenger();
    let claims = air_row_reduction_verify::<F, EF, A, _>(
        pesat,
        &beta_row,
        &beta_con,
        &public,
        EF::ZERO,
        &reduction.row_sumcheck,
        &reduction.column_evals,
        &reduction.column_next_evals,
        &mut verifier_challenger,
    )
    .expect("reduction verifies");
    assert_eq!(claims, reduction.claims);

    // Both claims hold for the message table.
    let (msg_claim, next_claim) = (&claims[0], &claims[1]);
    let RootClaimPoint::MsgMle(point) = &msg_claim.point else {
        panic!("first claim must be the message MLE");
    };
    assert_eq!(
        msg_claim.value,
        Poly::new(message.clone()).eval_ext::<F>(&Point::new(point.clone()))
    );
    let RootClaimPoint::MsgNextRow { prefix, row } = &next_claim.point else {
        panic!("second claim must be the next-row claim");
    };
    let hh = pesat.height();
    let eq_prefix = Poly::<EF>::new_from_point(prefix, EF::ONE).into_evals();
    let eq_row = Poly::<EF>::new_from_point(row, EF::ONE).into_evals();
    let mut expected = EF::ZERO;
    for (col, &wc) in eq_prefix.iter().enumerate() {
        for (i, &wr) in eq_row.iter().enumerate() {
            expected += wc * wr * message[col * hh + (i + 1) % hh];
        }
    }
    assert_eq!(next_claim.value, expected);

    // The claim reduction works on a bare message table, without WHIR.
    let mut p_ch = challenger();
    let (sumcheck, r, y) = prove_claim_reduction::<F, EF, _, _>(
        &mut p_ch,
        &message,
        &claims,
        None,
        |p| {
            message_claim_weights(p).ok_or(TerminalRootError::Unsupported("codeword claim in test"))
        },
        true,
    )
    .expect("claim reduction proves");
    let mut v_ch = challenger();
    let point = verify_claim_reduction::<F, EF, _, _>(
        &mut v_ch,
        &claims,
        None,
        message.len().trailing_zeros() as usize,
        &sumcheck,
        y,
        |p, r| {
            message_claim_residual(p, r)
                .ok_or(TerminalRootError::Unsupported("codeword claim in test"))
        },
    )
    .expect("claim reduction verifies");
    assert_eq!(point.as_slice(), r.as_slice());
    assert_eq!(Poly::new(message.clone()).eval_ext::<F>(&point), y);

    // A false eta is refused by the honest prover and rejected by the verifier.
    let refused = air_row_reduction_prove::<F, EF, A, _>(
        pesat,
        &beta_row,
        &beta_con,
        &public,
        EF::ONE,
        &message,
        &mut challenger(),
    );
    assert!(matches!(refused, Err(TerminalRootError::UnsatisfiedClaim)));
    rejects_with(
        air_row_reduction_verify::<F, EF, A, _>(
            pesat,
            &beta_row,
            &beta_con,
            &public,
            EF::ONE,
            &reduction.row_sumcheck,
            &reduction.column_evals,
            &reduction.column_next_evals,
            &mut challenger(),
        ),
        |e| matches!(e, TerminalRootError::FinalizerSumcheck(_)),
        "false eta",
    );
}

#[test]
fn stand_alone_reduction_on_fibonacci() {
    let fx = fib_fixture();
    let (trace, public) = fib_trace(5, 8, fx.pesat.height());
    reduction_roundtrip(&fx.pesat, &trace, &public, 1);
}

#[test]
fn stand_alone_reduction_with_preprocessed_columns_and_padding() {
    let selector = selector_bits(0x5e2, 16);
    let fx = selector_fixture(selector.clone());
    reduction_roundtrip(&fx.pesat, &selector_trace(&selector, 7), &[], 2);
}

#[test]
fn stand_alone_reduction_with_periodic_columns() {
    let air = PeriodicAir::<F>::new();
    let log_height = 3;
    let height = 1 << log_height;
    let pesat = AirPesat::<F, EF, _>::new(air, log_height, 0, b"terminal-tests/periodic".to_vec())
        .expect("relation");
    // local = (p0, p1) in every row; the coupling constraint then holds.
    let periodic = PeriodicAir::<F>::new();
    let mut values = Vec::new();
    for row in 0..height {
        values.push(periodic.periodic[0][row % 4]);
        values.push(periodic.periodic[1][row % 2]);
    }
    reduction_roundtrip(&pesat, &RowMajorMatrix::new(values, 2), &[], 3);
}

#[test]
fn stand_alone_reduction_rejects_bad_shapes() {
    let fx = fib_fixture();
    let (trace, public) = fib_trace(1, 2, fx.pesat.height());
    let message: Vec<EF> = fx
        .pesat
        .witness_from_trace(&trace)
        .expect("trace")
        .into_iter()
        .map(EF::from)
        .collect();
    let public: Vec<EF> = public.into_iter().map(EF::from).collect();
    let beta_row = vec![EF::ONE; 4];
    let beta_con = vec![EF::ONE; fx.pesat.log_constraints_per_row()];
    let prove = |beta_row: &[EF], beta_con: &[EF], public: &[EF], message: &[EF]| {
        air_row_reduction_prove::<F, EF, _, _>(
            &fx.pesat,
            beta_row,
            beta_con,
            public,
            EF::ZERO,
            message,
            &mut challenger(),
        )
    };
    prove(&beta_row, &beta_con, &public, &message).expect("baseline");
    for (name, result) in [
        (
            "row point",
            prove(&beta_row[1..], &beta_con, &public, &message),
        ),
        (
            "constraint point",
            prove(&beta_row, &beta_con[1..], &public, &message),
        ),
        (
            "public values",
            prove(&beta_row, &beta_con, &public[1..], &message),
        ),
        (
            "message",
            prove(&beta_row, &beta_con, &public, &message[1..]),
        ),
    ] {
        assert!(
            matches!(result, Err(TerminalRootError::Shape(_))),
            "{name}: {:?}",
            result.err()
        );
    }
}

// -------------------------------------------------------- lying provers

/// How the test-local prover cheats.
struct AirLie {
    mu_shift: EF,
    eta_shift: EF,
    /// Shift `c0` by `d / 2` whenever `h(0) + h(1)` misses the running claim,
    /// so that every round check passes.
    consistent_rounds: bool,
    /// Edit `(column_evals, column_next_evals)` before they are absorbed.
    tamper: fn(&mut Vec<EF>, &mut Vec<EF>),
}

impl AirLie {
    const NONE: Self = Self {
        mu_shift: EF::ZERO,
        eta_shift: EF::ZERO,
        consistent_rounds: false,
        tamper: |_, _| {},
    };
}

/// Run the terminal protocol with a test-local prover from an honest
/// terminal accumulator, then verify with the production verifier.
fn lying_run<A: PesatAir<F, EF>>(
    fx: &AirFixture<A>,
    inputs: &ChainInputs,
    lie: &AirLie,
) -> Result<(), TerminalRootError> {
    let sys = air_system(fx);
    let (accumulator, _) = accumulate_all(&sys, inputs);
    let Accumulator {
        mut instance,
        witness,
    } = accumulator;
    instance.mu += lie.mu_shift;
    instance.eta += lie.eta_shift;

    let finalizer = sys.finalizer();
    let mut prover_challenger = challenger();
    finalizer.observe_statement(&mut prover_challenger, &instance);
    let (beta_row, beta_con, public) = finalizer.split_beta(&instance.beta);
    let consistent = lie.consistent_rounds;
    let mut sumcheck = row_sumcheck_prove::<F, EF, A, _, _>(
        &fx.pesat,
        beta_row,
        beta_con,
        public,
        instance.eta,
        &witness.w,
        &mut prover_challenger,
        |_, claim, coeffs| {
            if consistent {
                let d = claim - (coeffs[0] + coeffs.iter().copied().sum::<EF>());
                coeffs[0] += d * EF::TWO.inverse();
            }
            Ok(())
        },
    )
    .expect("test-local sumcheck runs");
    (lie.tamper)(&mut sumcheck.column_evals, &mut sumcheck.column_next_evals);
    let message_claims = column_claims::<F, EF, _>(
        &mut prover_challenger,
        &sumcheck.point,
        &sumcheck.column_evals,
        &sumcheck.column_next_evals,
    );
    let claims = AirTerminalFinalizer::<F, EF, A, MyMmcs, TestChallenger, Dft, 8>::claims(
        &instance,
        message_claims,
    );
    let opening = finalizer
        .root()
        .prove_claims_unchecked(&mut prover_challenger, witness.td, &claims)
        .expect("root prover runs on unsatisfied claims");
    let proof = AirProof {
        row_sumcheck: sumcheck.proof,
        column_evals: sumcheck.column_evals,
        column_next_evals: sumcheck.column_next_evals,
        opening,
    };
    finalizer.verify(&mut challenger(), &instance, &proof)
}

fn fib_lie(lie: &AirLie) -> Result<(), TerminalRootError> {
    let fx = fib_fixture();
    lying_run(&fx, &fib_inputs(&fx, 2, 1), lie)
}

#[test]
fn honest_run_of_the_test_local_prover_verifies() {
    fib_lie(&AirLie::NONE).expect("honest");
    fib_lie(&AirLie {
        consistent_rounds: true,
        ..AirLie::NONE
    })
    .expect("honest with the liar hook on correct rounds");
}

#[test]
fn lying_prover_wrong_column_eval_is_caught_by_the_constraint_check() {
    let lie = AirLie {
        tamper: |v, _| v[1] += EF::ONE,
        ..AirLie::NONE
    };
    assert!(matches!(
        fib_lie(&lie),
        Err(TerminalRootError::FinalizerFinalClaim)
    ));
}

#[test]
fn lying_prover_wrong_next_column_eval_is_caught_by_the_constraint_check() {
    let lie = AirLie {
        tamper: |_, v_next| v_next[1] += EF::ONE,
        ..AirLie::NONE
    };
    assert!(matches!(
        fib_lie(&lie),
        Err(TerminalRootError::FinalizerFinalClaim)
    ));
}

#[test]
fn lying_prover_nonzero_padded_column_is_caught_by_the_root_claims() {
    let selector = selector_bits(0x5e3, 8);
    let fx = selector_fixture(selector.clone());
    let mut seed = 20;
    let inputs = chain_inputs(&fx, 2, 1, || {
        seed += 1;
        (selector_trace(&selector, seed), Vec::new())
    });
    for tamper in [
        (|v: &mut Vec<EF>, _: &mut Vec<EF>| v[3] = EF::ONE) as fn(&mut Vec<EF>, &mut Vec<EF>),
        |_, v_next| v_next[3] = EF::ONE,
    ] {
        let lie = AirLie {
            tamper,
            ..AirLie::NONE
        };
        // The padded entries never enter a constraint, so the constraint check
        // passes; the batched message claim then misses the table's MLE.
        assert!(
            matches!(
                lying_run(&fx, &inputs, &lie),
                Err(TerminalRootError::Residual)
            ),
            "padded column"
        );
    }
}

#[test]
fn lying_prover_false_eta_with_honest_round_polys_is_caught_in_round_zero() {
    let lie = AirLie {
        eta_shift: EF::ONE,
        ..AirLie::NONE
    };
    assert!(matches!(
        fib_lie(&lie),
        Err(TerminalRootError::FinalizerSumcheck(
            VerifierError::SumcheckConsistency {
                phase: "air-pesat",
                round: 0,
            }
        ))
    ));
}

#[test]
fn lying_prover_false_eta_with_consistent_round_polys_is_caught_by_final_claim() {
    let lie = AirLie {
        eta_shift: EF::ONE,
        consistent_rounds: true,
        ..AirLie::NONE
    };
    assert!(matches!(
        fib_lie(&lie),
        Err(TerminalRootError::FinalizerFinalClaim)
    ));
}

#[test]
fn lying_prover_false_mu_is_caught_by_the_residual_check() {
    let lie = AirLie {
        mu_shift: EF::ONE,
        ..AirLie::NONE
    };
    assert!(matches!(fib_lie(&lie), Err(TerminalRootError::Residual)));
}

#[test]
fn terminal_prover_refuses_false_eta() {
    let fx = fib_fixture();
    let sys = air_system(&fx);
    let (mut last, _) = accumulate_all(&sys, &fib_inputs(&fx, 2, 1));
    last.instance.eta += EF::ONE;
    assert!(matches!(
        sys.finalizer().prove(&mut challenger(), last),
        Err(TerminalRootError::UnsatisfiedClaim)
    ));
}

#[test]
fn transition_violation_in_one_row_is_rejected_by_the_step_replay() {
    let fx = fib_fixture();
    let sys = air_system(&fx);
    let mut inputs = fib_inputs(&fx, 4, 2);
    // Break the Fibonacci transition in one row of one trace of step 1 (`b`
    // of row 5), leaving everything else honest.
    let height = fx.pesat.height();
    inputs.witnesses[1][2][height + 5] += F::ONE;
    let (_, proof) = sys
        .prove(&challenger(), &inputs.witnesses, &inputs.explicit)
        .expect("the prover still emits a transcript");
    rejects_with(
        sys.verify(&challenger(), &proof, &inputs.explicit),
        |e| matches!(e, TerminalRootError::Step { step: 1, .. }),
        "transition violation",
    );

    // The same violation in step 0 is rejected at step 0.
    let mut inputs = fib_inputs(&fx, 4, 2);
    inputs.witnesses[0][0][3] += F::ONE;
    let (_, proof) = sys
        .prove(&challenger(), &inputs.witnesses, &inputs.explicit)
        .expect("transcript");
    rejects_with(
        sys.verify(&challenger(), &proof, &inputs.explicit),
        |e| matches!(e, TerminalRootError::Step { step: 0, .. }),
        "violation in the first step",
    );
}

// ------------------------------------------------------------ verifier

fn fib_proof() -> (
    AirFixture<FibAir>,
    ChainInputs,
    WarpTerminalProof<F, EF, MyMmcs, AirProof>,
) {
    let fx = fib_fixture();
    let inputs = fib_inputs(&fx, 2, 2);
    let proof = {
        let sys = air_system(&fx);
        sys.prove(&challenger(), &inputs.witnesses, &inputs.explicit)
            .expect("honest chain")
            .1
    };
    (fx, inputs, proof)
}

#[test]
fn wrong_expected_public_values_are_rejected() {
    let (fx, inputs, proof) = fib_proof();
    let sys = air_system(&fx);
    let is_explicit = |e: &TerminalRootError| matches!(e, TerminalRootError::ExplicitInstances(_));
    sys.verify(&challenger(), &proof, &inputs.explicit)
        .expect("baseline");

    // A different value.
    let mut wrong = inputs.explicit.clone();
    wrong[1][0][2] += F::ONE;
    rejects_with(
        sys.verify(&challenger(), &proof, &wrong),
        is_explicit,
        "value",
    );
    // A swap of two instances.
    let mut swapped = inputs.explicit.clone();
    swapped[0].swap(0, 1);
    rejects_with(
        sys.verify(&challenger(), &proof, &swapped),
        is_explicit,
        "swap",
    );
    // A shorter instance.
    let mut short = inputs.explicit.clone();
    short[0][0].pop();
    rejects_with(
        sys.verify(&challenger(), &proof, &short),
        is_explicit,
        "length",
    );
    // A missing instance in a step.
    let mut fewer = inputs.explicit.clone();
    fewer[0].pop();
    rejects_with(
        sys.verify(&challenger(), &proof, &fewer),
        is_explicit,
        "count",
    );
    // A missing step, and no expectation at all.
    rejects_with(
        sys.verify(&challenger(), &proof, &inputs.explicit[..1]),
        is_explicit,
        "step count",
    );
    rejects_with(sys.verify(&challenger(), &proof, &[]), is_explicit, "empty");
    // The verifier does not accept values the proof does not carry either.
    let mut tampered = proof.clone();
    tampered.steps[0].proof.fresh_explicit_instances[0][0] += EF::ONE;
    rejects_with(
        sys.verify(&challenger(), &tampered, &inputs.explicit),
        is_explicit,
        "tampered proof values",
    );
    // Dropping the proof's values is rejected by the expectation check too.
    let mut dropped = proof;
    dropped.steps[0].proof.fresh_explicit_instances.clear();
    rejects_with(
        sys.verify(&challenger(), &dropped, &inputs.explicit),
        is_explicit,
        "dropped proof values",
    );
}

#[test]
fn prover_rejects_malformed_public_values() {
    let fx = fib_fixture();
    let sys = air_system(&fx);
    let inputs = fib_inputs(&fx, 2, 1);
    assert!(is_shape(sys.accumulate(
        &challenger(),
        &inputs.witnesses[0],
        &[],
        None
    )));
    assert!(is_shape(sys.accumulate(
        &challenger(),
        &inputs.witnesses[0],
        &inputs.explicit[0][..1],
        None
    )));
    let mut long = inputs.explicit[0].clone();
    long[1].push(F::ONE);
    assert!(is_shape(sys.accumulate(
        &challenger(),
        &inputs.witnesses[0],
        &long,
        None
    )));
    assert!(is_shape(sys.prove(&challenger(), &inputs.witnesses, &[])));
}

#[test]
fn malformed_terminal_proofs_are_rejected_with_errors() {
    let (fx, _, proof) = fib_proof();
    let sys = air_system(&fx);
    let finalizer = sys.finalizer();
    let instance: Instance = proof.steps.last().expect("steps").instance.clone();
    let verify = |terminal: &AirProof| finalizer.verify(&mut challenger(), &instance, terminal);
    verify(&proof.terminal).expect("baseline");

    // (g) truncated or extended column values.
    let mut t = proof.terminal.clone();
    t.column_evals.pop();
    rejects_with(
        verify(&t),
        |e| matches!(e, TerminalRootError::Shape(_)),
        "short v",
    );
    let mut t = proof.terminal.clone();
    t.column_next_evals.pop();
    rejects_with(
        verify(&t),
        |e| matches!(e, TerminalRootError::Shape(_)),
        "short v+",
    );
    let mut t = proof.terminal.clone();
    t.column_evals.push(EF::ZERO);
    rejects_with(
        verify(&t),
        |e| matches!(e, TerminalRootError::Shape(_)),
        "long v",
    );
    let mut t = proof.terminal.clone();
    t.column_evals.clear();
    rejects_with(
        verify(&t),
        |e| matches!(e, TerminalRootError::Shape(_)),
        "empty v",
    );

    // Wrong round-polynomial degree, in the first and in the last round.
    let (d_row, h) = (fx.pesat.row_degree(), fx.pesat.log_height());
    for round in [0, h - 1] {
        let mut t = proof.terminal.clone();
        t.row_sumcheck.round_polys[round].pop();
        rejects_with(
            verify(&t),
            |e| {
                matches!(
                    e,
                    TerminalRootError::FinalizerSumcheck(VerifierError::SumcheckDegree {
                        phase: "air-pesat",
                        got,
                        expected,
                        ..
                    }) if *got == d_row + 1 && *expected == d_row + 2
                )
            },
            "short round polynomial",
        );
        let mut t = proof.terminal.clone();
        t.row_sumcheck.round_polys[round].push(EF::ZERO);
        rejects_with(
            verify(&t),
            |e| {
                matches!(
                    e,
                    TerminalRootError::FinalizerSumcheck(VerifierError::SumcheckDegree {
                        got,
                        expected,
                        ..
                    }) if *got == d_row + 3 && *expected == d_row + 2
                )
            },
            "long round polynomial",
        );
    }
    // Wrong number of rounds.
    let mut t = proof.terminal.clone();
    t.row_sumcheck.round_polys.pop();
    rejects_with(
        verify(&t),
        |e| {
            matches!(
                e,
                TerminalRootError::FinalizerSumcheck(VerifierError::SumcheckDegree { .. })
            )
        },
        "missing round",
    );
    let mut t = proof.terminal.clone();
    t.row_sumcheck = SumcheckProof::new();
    rejects_with(
        verify(&t),
        |e| matches!(e, TerminalRootError::FinalizerSumcheck(_)),
        "no rounds",
    );

    // Tampered values.
    let mut t = proof.terminal.clone();
    t.row_sumcheck.round_polys[0][0] += EF::ONE;
    assert!(verify(&t).is_err());
    let mut t = proof.terminal.clone();
    t.opening.residual_eval += EF::ONE;
    assert!(verify(&t).is_err());
    let mut t = proof.terminal.clone();
    t.column_evals[0] += EF::ONE;
    assert!(verify(&t).is_err());
    let mut t = proof.terminal.clone();
    t.column_next_evals[1] += EF::ONE;
    assert!(verify(&t).is_err());
    // A wrong instance shape is an error, not a panic.
    let mut short_beta = instance.clone();
    short_beta.beta.pop();
    rejects_with(
        finalizer.verify(&mut challenger(), &short_beta, &proof.terminal),
        |e| matches!(e, TerminalRootError::Shape(_)),
        "short beta",
    );
}

#[test]
fn transcript_binds_the_contents_of_the_fixed_columns() {
    // Two relations that differ only in the preprocessed column and share
    // their description: the terminal transcripts must still differ.
    let (a, b) = (selector_bits(0x5e4, 8), selector_bits(0x5e5, 8));
    assert_ne!(a, b);
    let (fx_a, fx_b) = (selector_fixture(a.clone()), selector_fixture(b));
    assert_eq!(fx_a.pesat.description(), fx_b.pesat.description());
    let (sys_a, sys_b) = (air_system(&fx_a), air_system(&fx_b));
    let mut seed = 40;
    let inputs = chain_inputs(&fx_a, 2, 1, || {
        seed += 1;
        (selector_trace(&a, seed), Vec::new())
    });
    let (last, _) = accumulate_all(&sys_a, &inputs);
    let instance = last.instance;

    let sample = |sys: &AirSystem<'_, SelectorAir<F>>| -> EF {
        let mut ch = challenger();
        sys.finalizer().observe_statement(&mut ch, &instance);
        ch.sample_algebra_element()
    };
    assert_ne!(sample(&sys_a), sample(&sys_b));
    assert_eq!(sample(&sys_a), sample(&sys_a));
}
