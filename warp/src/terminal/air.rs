//! Compact finalizer for the AIR PESAT relation.
//!
//! The terminal equation `P_b(beta, msg) = eta` of an
//! [`AirPesat`](crate::relation::AirPesat) reads, with
//! `beta = (beta_row, beta_con, beta_x)`,
//!
//! ```text
//!     sum_i eq(beta_row, i) sum_j eq(beta_con, j)
//!         C_j(T[i], T[i + 1]; fixed[i], fixed[i + 1]; sel(i); beta_x) = eta.
//! ```
//!
//! The finalizer proves it in five steps, never shipping the trace:
//!
//! 1. A sumcheck over the row index (`h` rounds, round degree `d_row + 1`,
//!    claimed sum `eta`) for
//!    `g(X) = eq(beta_row, X) * sum_j eq(beta_con, j) *
//!    C_j(T~(X), T~+(X); F~(X), F~+(X); sel~(X); beta_x)`, where `T~_col` is
//!    the multilinear extension over rows of column `col`, `T~+_col` that of
//!    the column shifted by one row (cyclically), `F~`, `F~+` the same for the
//!    fixed columns and `sel~` the multilinear selectors. It ends at a point
//!    `r in E^h`.
//! 2. The prover sends `v_col = T~_col(r)` and `v+_col = T~+_col(r)` for all
//!    `col < Wp` (padded columns included). They are absorbed.
//! 3. The verifier computes `F~(r)`, `F~+(r)` (`O(H)` per fixed column) and
//!    the selectors at `r`, and checks the last round claim against
//!    `eq(beta_row, r) * sum_j eq(beta_con, j) * C_j(v, v+; ...)`.
//! 4. Column batching: the verifier samples `rho in E^c` (nothing when
//!    `c = 0`).
//! 5. Three linear claims on the terminal oracle remain, authenticated by
//!    [`TerminalRootSystem`]:
//!    - `Mle(alpha) = mu`,
//!    - `MsgMle(rho || r) = sum_col eq(rho, col) v_col`,
//!    - `MsgNextRow { prefix: rho, row: r } = sum_col eq(rho, col) v+_col`.
//!
//! Steps 1-4 and the two message claims of step 5 form a reduction that does
//! not depend on the accumulator: [`air_row_reduction_prove`] and
//! [`air_row_reduction_verify`] take `(beta_row, beta_con, public values,
//! eta, message)` and leave the opening of the claims to the caller, so a
//! non-accumulated prover can use them on a fresh commitment.
//!
//! # Transcript
//!
//! [`AirTerminalFinalizer`] uses one transcript, in this order: domain tag,
//! the relation's description, the code shape, the fixed columns
//! (preprocessed and periodic, as base-field elements, since the description
//! does not cover their contents), the terminal instance, the row-sumcheck
//! round polynomials with their challenges, `v`, `v+`, `rho`, the root claim
//! list (see [`TerminalRootSystem::prove_claims`]), the root batching
//! challenge, the root sumcheck, the residual answer and WHIR.

use alloc::vec;
use alloc::vec::Vec;

use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_whir::pcs::WhirExtensionDeferredProverData;
use serde::{Deserialize, Serialize};

use super::TerminalRootError;
use super::chain::TerminalFinalizer;
use super::root::{RootClaim, RootClaimPoint, RootLinearOpeningProof, TerminalRootSystem};
use crate::accumulator::{Accumulator, AccumulatorInstance};
use crate::code::ReedSolomonEncoding;
use crate::relation::air::PesatAir;
use crate::relation::{
    AirPesat, AirPesatError, BundledPesat, RowView, Selectors, lagrange_interpolate_int_points,
};
use crate::sumcheck::{SumcheckProof, observe_and_sample, verify_sumcheck};

/// Domain tag of the terminal transcript.
const TERMINAL_DOMAIN: &[u8] = b"p3-warp/terminal-root/air/v1";

/// Phase label of the row sumcheck in verifier errors.
const ROW_SUMCHECK_PHASE: &str = "air-pesat";

/// Row pairs handled by one parallel task of the row sumcheck.
const PAIRS_PER_TASK: usize = 64;

/// Compact terminal proof for the AIR PESAT family.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: Serialize + Send + Sync + Clone, EF: Serialize + serde::de::DeserializeOwned, MT::Commitment: Serialize, MT::Proof: Serialize",
    deserialize = "F: Deserialize<'de> + Send + Sync + Clone, EF: Serialize + serde::de::DeserializeOwned, MT::Commitment: Deserialize<'de>, MT::Proof: Deserialize<'de>"
))]
pub struct AirTerminalProof<F: Send + Sync + Clone, EF, MT: Mmcs<F>> {
    /// Row sumcheck, `h` rounds of degree `d_row + 1`.
    pub row_sumcheck: SumcheckProof<EF>,
    /// `v_col = T~_col(r)` for every padded column `col < Wp`.
    pub column_evals: Vec<EF>,
    /// `v+_col = T~+_col(r)` for every padded column `col < Wp`.
    pub column_next_evals: Vec<EF>,
    /// Root proof of the three terminal openings.
    pub opening: RootLinearOpeningProof<F, EF, MT>,
}

/// Output of [`air_row_reduction_prove`].
#[derive(Clone, Debug)]
pub struct AirRowReduction<EF> {
    /// Row sumcheck, `h` rounds of degree `d_row + 1`.
    pub row_sumcheck: SumcheckProof<EF>,
    /// `v_col = T~_col(r)` for every padded column `col < Wp`.
    pub column_evals: Vec<EF>,
    /// `v+_col = T~+_col(r)` for every padded column `col < Wp`.
    pub column_next_evals: Vec<EF>,
    /// The two message claims `[MsgMle(rho || r), MsgNextRow { rho, r }]`.
    pub claims: Vec<RootClaim<EF>>,
}

/// Per-row table layout of the row-sumcheck prover: one table of length `H`
/// per entry of a [`RowView`], followed by the two selectors.
#[derive(Clone, Copy)]
struct TableLayout {
    width: usize,
    preprocessed: usize,
    periodic: usize,
}

impl TableLayout {
    fn of<F, EF, A>(pesat: &AirPesat<F, EF, A>) -> Self
    where
        F: Field,
        EF: ExtensionField<F>,
        A: PesatAir<F, EF>,
    {
        Self {
            width: pesat.width(),
            preprocessed: pesat.preprocessed_width(),
            periodic: pesat.num_periodic_columns(),
        }
    }

    const fn selectors(&self) -> usize {
        2 * self.width + 2 * self.preprocessed + self.periodic
    }

    const fn total(&self) -> usize {
        self.selectors() + 2
    }

    /// The row view over one evaluation of every table.
    fn view<'a, EF: Field>(&self, cur: &'a [EF], public: &'a [EF]) -> RowView<'a, EF> {
        let (w, p, q) = (self.width, self.preprocessed, self.periodic);
        let is_last = cur[self.selectors() + 1];
        RowView {
            main_local: &cur[..w],
            main_next: &cur[w..2 * w],
            preprocessed_local: &cur[2 * w..2 * w + p],
            preprocessed_next: &cur[2 * w + p..2 * w + 2 * p],
            periodic: &cur[2 * w + 2 * p..2 * w + 2 * p + q],
            public,
            selectors: Selectors {
                is_first: cur[self.selectors()],
                is_last,
                is_transition: EF::ONE - is_last,
            },
        }
    }
}

/// Check the lengths every reduction input must have.
fn check_reduction_shape<F, EF, A>(
    pesat: &AirPesat<F, EF, A>,
    beta_row: &[EF],
    beta_con: &[EF],
    public: &[EF],
) -> Result<(), TerminalRootError>
where
    F: Field,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
{
    if pesat.log_height() == 0 {
        return Err(TerminalRootError::Unsupported(
            "AIR finalizer needs at least two trace rows",
        ));
    }
    if beta_row.len() != pesat.log_height() {
        return Err(TerminalRootError::Shape("AIR row point dimension"));
    }
    if beta_con.len() != pesat.log_constraints_per_row() {
        return Err(TerminalRootError::Shape("AIR constraint point dimension"));
    }
    if public.len() != pesat.num_public_values() {
        return Err(TerminalRootError::Shape("AIR public values length"));
    }
    Ok(())
}

/// Build the tables of the row sumcheck: local and shifted main columns,
/// local and shifted preprocessed columns, periodic columns, `is_first`,
/// `is_last`.
fn build_tables<F, EF, A>(pesat: &AirPesat<F, EF, A>, message: &[EF]) -> Vec<Vec<EF>>
where
    F: Field,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
{
    let h = pesat.height();
    let layout = TableLayout::of(pesat);
    let mut tables = Vec::with_capacity(layout.total());
    for col in 0..layout.width {
        tables.push(message[col * h..(col + 1) * h].to_vec());
    }
    for col in 0..layout.width {
        let mut shifted = message[col * h..(col + 1) * h].to_vec();
        shifted.rotate_left(1);
        tables.push(shifted);
    }
    for col in 0..layout.preprocessed {
        tables.push(
            pesat
                .preprocessed_column(col)
                .iter()
                .map(|&v| EF::from(v))
                .collect(),
        );
    }
    for col in 0..layout.preprocessed {
        let mut shifted: Vec<EF> = pesat
            .preprocessed_column(col)
            .iter()
            .map(|&v| EF::from(v))
            .collect();
        shifted.rotate_left(1);
        tables.push(shifted);
    }
    for col in 0..layout.periodic {
        tables.push(
            pesat
                .periodic_column(col)
                .iter()
                .map(|&v| EF::from(v))
                .collect(),
        );
    }
    let mut is_first = vec![EF::ZERO; h];
    is_first[0] = EF::ONE;
    let mut is_last = vec![EF::ZERO; h];
    is_last[h - 1] = EF::ONE;
    tables.push(is_first);
    tables.push(is_last);
    tables
}

/// Transcript-independent result of the row sumcheck.
pub(super) struct RowSumcheckOutput<EF> {
    pub(super) proof: SumcheckProof<EF>,
    /// Sumcheck point `r`.
    pub(super) point: Vec<EF>,
    /// Padded column values `T~_col(r)`.
    pub(super) column_evals: Vec<EF>,
    /// Padded shifted column values `T~+_col(r)`.
    pub(super) column_next_evals: Vec<EF>,
}

/// The default round hook of the prover: refuse a round polynomial whose sum
/// does not match the running claim.
fn enforce_round_sum<EF: Field>(
    _round: usize,
    claim: EF,
    coeffs: &mut [EF],
) -> Result<(), TerminalRootError> {
    if coeffs[0] + coeffs.iter().copied().sum::<EF>() == claim {
        Ok(())
    } else {
        Err(TerminalRootError::UnsatisfiedClaim)
    }
}

/// Prover of the row sumcheck of the module documentation.
///
/// `adjust(round, claim, coeffs)` sees every round polynomial before it is
/// sent; the production hook only checks `h(0) + h(1) = claim`.
#[allow(clippy::too_many_arguments)]
pub(super) fn row_sumcheck_prove<F, EF, A, Challenger, Adjust>(
    pesat: &AirPesat<F, EF, A>,
    beta_row: &[EF],
    beta_con: &[EF],
    public: &[EF],
    eta: EF,
    message: &[EF],
    challenger: &mut Challenger,
    mut adjust: Adjust,
) -> Result<RowSumcheckOutput<EF>, TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
    Adjust: FnMut(usize, EF, &mut [EF]) -> Result<(), TerminalRootError>,
{
    check_reduction_shape(pesat, beta_row, beta_con, public)?;
    let h = pesat.height();
    let log_h = pesat.log_height();
    let width = pesat.width();
    let padded_width = pesat.padded_width();
    if message.len() != padded_width * h {
        return Err(TerminalRootError::Shape("AIR terminal message length"));
    }

    let layout = TableLayout::of(pesat);
    let mut tables = build_tables(pesat, message);
    let con_eq = Poly::<EF>::new_from_point(beta_con, EF::ONE).into_evals();
    // The round polynomial `eq1(beta_round, X) * sum_j con_eq[j] C_j` has
    // degree `d_row + 1` in the round variable, so it is determined by its
    // values at the nodes `0..=d_row + 1`, which must be distinct in `EF`.
    let nodes = pesat.row_degree() + 2;
    if (1..nodes).any(|k| EF::from_usize(k) == EF::ZERO) {
        return Err(TerminalRootError::Unsupported(
            "field characteristic too small for the row-sumcheck degree",
        ));
    }

    let mut proof = SumcheckProof::<EF>::new();
    let mut point = Vec::with_capacity(log_h);
    let mut prefix_eq = EF::ONE;
    let mut claim = eta;

    for round in 0..log_h {
        let half = 1usize << (log_h - round - 1);
        let suffix_eq = Poly::<EF>::new_from_point(&beta_row[round + 1..], prefix_eq).into_evals();
        let tasks = half.div_ceil(PAIRS_PER_TASK);

        let partials: Vec<Result<Vec<EF>, AirPesatError>> = (0..tasks)
            .into_par_iter()
            .map(|task| {
                let mut acc = vec![EF::ZERO; nodes];
                let mut cur = vec![EF::ZERO; layout.total()];
                let mut diff = vec![EF::ZERO; layout.total()];
                for pair in task * PAIRS_PER_TASK..((task + 1) * PAIRS_PER_TASK).min(half) {
                    for (k, table) in tables.iter().enumerate() {
                        cur[k] = table[pair];
                        diff[k] = table[pair + half] - table[pair];
                    }
                    let weight = suffix_eq[pair];
                    for slot in &mut acc {
                        let view = layout.view(&cur, public);
                        *slot += weight * pesat.fold_constraints(&con_eq, &view)?;
                        for (c, d) in cur.iter_mut().zip(&diff) {
                            *c += *d;
                        }
                    }
                }
                Ok(acc)
            })
            .collect();
        let mut node_evals = vec![EF::ZERO; nodes];
        for partial in partials {
            let partial = partial.map_err(|_| TerminalRootError::Shape("AIR row view"))?;
            for (total, value) in node_evals.iter_mut().zip(partial) {
                *total += value;
            }
        }

        // Multiply the accumulated inner values by `eq1(beta_round, k)` at
        // each node `k`, then interpolate the round polynomial.
        let eq_const = EF::ONE - beta_row[round];
        let eq_linear = beta_row[round].double() - EF::ONE;
        for (k, value) in node_evals.iter_mut().enumerate() {
            *value *= eq_const + eq_linear * EF::from_usize(k);
        }
        let mut coeffs = lagrange_interpolate_int_points(&node_evals);
        adjust(round, claim, &mut coeffs)?;

        let challenge = observe_and_sample::<F, EF, _>(&mut proof, challenger, coeffs.clone());
        claim = coeffs
            .iter()
            .rev()
            .fold(EF::ZERO, |acc, &c| acc * challenge + c);
        point.push(challenge);
        prefix_eq *=
            beta_row[round] * challenge + (EF::ONE - beta_row[round]) * (EF::ONE - challenge);

        tables.par_iter_mut().for_each(|table| {
            let (lo, hi) = table.split_at_mut(half);
            for (a, &b) in lo.iter_mut().zip(hi.iter()) {
                *a += challenge * (b - *a);
            }
            table.truncate(half);
        });
    }

    let mut column_evals = Vec::with_capacity(padded_width);
    let mut column_next_evals = Vec::with_capacity(padded_width);
    for col in 0..width {
        column_evals.push(tables[col][0]);
        column_next_evals.push(tables[width + col][0]);
    }
    if padded_width > width {
        // Padded columns never enter a constraint; send their true
        // multilinear values at `r` (zero for an honest trace).
        let eq_r = Poly::<EF>::new_from_point(&point, EF::ONE).into_evals();
        for col in width..padded_width {
            let column = &message[col * h..(col + 1) * h];
            column_evals.push(eq_r.iter().zip(column).map(|(&e, &v)| e * v).sum());
            column_next_evals.push(
                eq_r.iter()
                    .zip(column.iter().cycle().skip(1))
                    .map(|(&e, &v)| e * v)
                    .sum(),
            );
        }
    }

    Ok(RowSumcheckOutput {
        proof,
        point,
        column_evals,
        column_next_evals,
    })
}

/// `F~(r)`, `F~+(r)` of the preprocessed columns and `F~(r)` of the periodic
/// columns, in `O(H)` per column.
fn fixed_column_mles<F, EF, A>(pesat: &AirPesat<F, EF, A>, r: &[EF]) -> (Vec<EF>, Vec<EF>, Vec<EF>)
where
    F: Field,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
{
    let h = pesat.height();
    let eq_r = Poly::<EF>::new_from_point(r, EF::ONE).into_evals();
    let dot = |column: &[F], shift: usize| -> EF {
        eq_r.iter()
            .enumerate()
            .map(|(i, &e)| e * column[(i + shift) & (h - 1)])
            .sum()
    };
    let local: Vec<EF> = (0..pesat.preprocessed_width())
        .into_par_iter()
        .map(|col| dot(pesat.preprocessed_column(col), 0))
        .collect();
    let next: Vec<EF> = (0..pesat.preprocessed_width())
        .into_par_iter()
        .map(|col| dot(pesat.preprocessed_column(col), 1))
        .collect();
    let periodic: Vec<EF> = (0..pesat.num_periodic_columns())
        .into_par_iter()
        .map(|col| dot(pesat.periodic_column(col), 0))
        .collect();
    (local, next, periodic)
}

/// Absorb `v`, `v+`, sample `rho` and return the two message claims
/// `[MsgMle(rho || r), MsgNextRow { rho, r }]`.
///
/// `v` and `v+` must have the same power-of-two length.
pub(super) fn column_claims<F, EF, Challenger>(
    challenger: &mut Challenger,
    r: &[EF],
    column_evals: &[EF],
    column_next_evals: &[EF],
) -> Vec<RootClaim<EF>>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F>,
{
    challenger.observe_algebra_slice(column_evals);
    challenger.observe_algebra_slice(column_next_evals);
    let log_width = column_evals.len().trailing_zeros() as usize;
    let rho: Vec<EF> = (0..log_width)
        .map(|_| challenger.sample_algebra_element())
        .collect();
    let rho_eq = Poly::<EF>::new_from_point(&rho, EF::ONE).into_evals();
    let batch = |values: &[EF]| -> EF {
        rho_eq
            .iter()
            .zip(values)
            .map(|(&weight, &value)| weight * value)
            .sum()
    };
    let message_point: Vec<EF> = rho.iter().chain(r).copied().collect();
    vec![
        RootClaim {
            point: RootClaimPoint::MsgMle(message_point),
            value: batch(column_evals),
        },
        RootClaim {
            point: RootClaimPoint::MsgNextRow {
                prefix: rho,
                row: r.to_vec(),
            },
            value: batch(column_next_evals),
        },
    ]
}

/// Prove `P_b((beta_row, beta_con, public), message) = eta` down to two
/// linear claims on the message table.
///
/// Runs the row sumcheck, absorbs the column values, samples `rho` and
/// returns the proof parts together with the claims
/// `[MsgMle(rho || r), MsgNextRow { prefix: rho, row: r }]`. The caller must
/// already have absorbed everything that binds the statement (relation, fixed
/// columns, `beta`, `eta`, the oracle commitment), must add any further
/// claims it needs and prove the claim list, for example with
/// [`TerminalRootSystem::prove_claims`] or
/// [`prove_claim_reduction`](super::prove_claim_reduction).
///
/// `message` has length `Wp * H` in the layout `message[col * H + row]`; for
/// a fresh instance `beta_row = tau_row`, `beta_con = tau_con`, `eta = 0`.
///
/// # Errors
///
/// - [`TerminalRootError::Shape`] on a wrong input length.
/// - [`TerminalRootError::Unsupported`] for a one-row trace.
/// - [`TerminalRootError::UnsatisfiedClaim`] if the message does not satisfy
///   the claim `eta`.
pub fn air_row_reduction_prove<F, EF, A, Challenger>(
    pesat: &AirPesat<F, EF, A>,
    beta_row: &[EF],
    beta_con: &[EF],
    public: &[EF],
    eta: EF,
    message: &[EF],
    challenger: &mut Challenger,
) -> Result<AirRowReduction<EF>, TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    let sumcheck = row_sumcheck_prove::<F, EF, A, Challenger, _>(
        pesat,
        beta_row,
        beta_con,
        public,
        eta,
        message,
        challenger,
        enforce_round_sum,
    )?;
    let claims = column_claims::<F, EF, _>(
        challenger,
        &sumcheck.point,
        &sumcheck.column_evals,
        &sumcheck.column_next_evals,
    );
    Ok(AirRowReduction {
        row_sumcheck: sumcheck.proof,
        column_evals: sumcheck.column_evals,
        column_next_evals: sumcheck.column_next_evals,
        claims,
    })
}

/// Verifier of [`air_row_reduction_prove`].
///
/// Checks the row sumcheck, the final constraint equation (`O(H)` per fixed
/// column plus one constraint evaluation) and returns the two message claims
/// `[MsgMle(rho || r), MsgNextRow { prefix: rho, row: r }]` that the caller
/// must still have proved. Every length taken from the proof is validated
/// before use.
///
/// # Errors
///
/// - [`TerminalRootError::Shape`] on a wrong input or proof length.
/// - [`TerminalRootError::Unsupported`] for a one-row trace.
/// - [`TerminalRootError::FinalizerSumcheck`] on a rejected round.
/// - [`TerminalRootError::FinalizerFinalClaim`] if the last round claim does
///   not match the constraint equation at `r`.
#[allow(clippy::too_many_arguments)]
pub fn air_row_reduction_verify<F, EF, A, Challenger>(
    pesat: &AirPesat<F, EF, A>,
    beta_row: &[EF],
    beta_con: &[EF],
    public: &[EF],
    eta: EF,
    row_sumcheck: &SumcheckProof<EF>,
    column_evals: &[EF],
    column_next_evals: &[EF],
    challenger: &mut Challenger,
) -> Result<Vec<RootClaim<EF>>, TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    check_reduction_shape(pesat, beta_row, beta_con, public)?;
    let padded_width = pesat.padded_width();
    if column_evals.len() != padded_width || column_next_evals.len() != padded_width {
        return Err(TerminalRootError::Shape("AIR column evaluation count"));
    }

    let (r, final_claim) = verify_sumcheck::<F, EF, _>(
        row_sumcheck,
        challenger,
        eta,
        pesat.log_height(),
        pesat.row_degree() + 1,
        ROW_SUMCHECK_PHASE,
    )
    .map_err(TerminalRootError::FinalizerSumcheck)?;
    let r = r.as_slice();

    let (preprocessed, preprocessed_next, periodic) = fixed_column_mles(pesat, r);
    let width = pesat.width();
    let view = RowView {
        main_local: &column_evals[..width],
        main_next: &column_next_evals[..width],
        preprocessed_local: &preprocessed,
        preprocessed_next: &preprocessed_next,
        periodic: &periodic,
        public,
        selectors: Selectors::at_point(r),
    };
    let con_eq = Poly::<EF>::new_from_point(beta_con, EF::ONE).into_evals();
    let folded = pesat
        .fold_constraints(&con_eq, &view)
        .map_err(|_| TerminalRootError::Shape("AIR row view"))?;
    if Point::eval_eq(beta_row, r) * folded != final_claim {
        return Err(TerminalRootError::FinalizerFinalClaim);
    }

    Ok(column_claims::<F, EF, _>(
        challenger,
        r,
        column_evals,
        column_next_evals,
    ))
}

/// Integrated AIR-PESAT finalizer over a WHIR-layout accumulator.
///
/// Requires the [`WhirBoolean`](ReedSolomonEncoding::WhirBoolean) layout, so
/// that the PESAT witness is WHIR's table and message openings are native
/// WHIR queries.
#[derive(Debug)]
pub struct AirTerminalFinalizer<'a, F, EF, A, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
    root: TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>,
    pesat: &'a AirPesat<F, EF, A>,
}

impl<'a, F, EF, A, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    AirTerminalFinalizer<'a, F, EF, A, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField,
    A: PesatAir<F, EF>,
    MT: Mmcs<F>,
    MT::Commitment: Clone,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + CanSampleUniformBits<F>
        + CanObserve<MT::Commitment>,
    Dft: TwoAdicSubgroupDft<F>,
{
    /// Create the finalizer.
    ///
    /// # Panics
    ///
    /// - The PESAT witness length must equal the code's message length.
    /// - The code must use the WHIR Boolean layout.
    /// - The trace must have at least two rows.
    pub fn new(
        root: TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>,
        pesat: &'a AirPesat<F, EF, A>,
    ) -> Self {
        assert_eq!(
            pesat.shape().witness_len(),
            root.code().msg_len(),
            "AIR PESAT witness length must equal the RS message length",
        );
        assert!(
            matches!(
                root.code().encoding(),
                ReedSolomonEncoding::WhirBoolean { .. }
            ),
            "the AIR finalizer needs the WHIR Boolean layout",
        );
        assert!(
            pesat.log_height() >= 1,
            "the AIR finalizer needs at least two trace rows",
        );
        Self { root, pesat }
    }

    /// The underlying linear-opening proof system.
    pub const fn root(&self) -> &TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS> {
        &self.root
    }

    /// The AIR relation.
    pub const fn air_pesat(&self) -> &'a AirPesat<F, EF, A> {
        self.pesat
    }

    fn check_instance_shape(
        &self,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
    ) -> Result<(), TerminalRootError> {
        let code = self.root.code();
        if instance.alpha.len() != code.log_codeword_len() {
            return Err(TerminalRootError::Shape("terminal alpha dimension"));
        }
        if instance.beta.len() != self.pesat.shape().beta_len() {
            return Err(TerminalRootError::Shape("terminal beta dimension"));
        }
        Ok(())
    }

    /// Split `beta` into `(beta_row, beta_con, beta_x)`. The instance shape
    /// must have been checked.
    pub(super) fn split_beta<'b>(&self, beta: &'b [EF]) -> (&'b [EF], &'b [EF], &'b [EF]) {
        let (beta_row, rest) = beta.split_at(self.pesat.log_height());
        let (beta_con, public) = rest.split_at(self.pesat.log_constraints_per_row());
        (beta_row, beta_con, public)
    }

    /// Absorb the domain tag, the relation, the public shape, the fixed
    /// columns and the terminal instance.
    pub(super) fn observe_statement(
        &self,
        challenger: &mut Challenger,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
    ) {
        let code = self.root.code();
        challenger.observe(F::from_usize(TERMINAL_DOMAIN.len()));
        for &byte in TERMINAL_DOMAIN {
            challenger.observe(F::from_u8(byte));
        }
        let description = self.pesat.description();
        challenger.observe(F::from_usize(description.len()));
        for byte in description {
            challenger.observe(F::from_u8(byte));
        }
        challenger.observe(F::from_usize(code.log_msg_len()));
        challenger.observe(F::from_usize(code.log_inv_rate()));
        challenger.observe(F::from_usize(self.root.log_fold()));
        challenger.observe(F::from_usize(match code.encoding() {
            ReedSolomonEncoding::Coefficient => 0,
            ReedSolomonEncoding::Systematic => 1,
            ReedSolomonEncoding::WhirBoolean { .. } => 2,
        }));

        // The description does not cover the contents of the fixed columns.
        challenger.observe(F::from_usize(self.pesat.preprocessed_width()));
        challenger.observe_slice(self.pesat.preprocessed_columns());
        challenger.observe(F::from_usize(self.pesat.num_periodic_columns()));
        challenger.observe_slice(self.pesat.periodic_columns());

        challenger.observe(instance.rt.clone());
        challenger.observe_algebra_slice(&instance.alpha);
        challenger.observe_algebra_element(instance.mu);
        challenger.observe_algebra_slice(&instance.beta);
        challenger.observe_algebra_element(instance.eta);
    }

    /// The three terminal openings: `Mle(alpha) = mu` followed by the two
    /// message claims.
    pub(super) fn claims(
        instance: &AccumulatorInstance<EF, MT::Commitment>,
        message_claims: Vec<RootClaim<EF>>,
    ) -> Vec<RootClaim<EF>> {
        let mut claims = Vec::with_capacity(1 + message_claims.len());
        claims.push(RootClaim {
            point: RootClaimPoint::Mle(instance.alpha.clone()),
            value: instance.mu,
        });
        claims.extend(message_claims);
        claims
    }

    /// Prove the relaxed decider statement for a terminal accumulator.
    ///
    /// Consumes the accumulator: its commitment data moves into the WHIR
    /// prover.
    pub fn prove(
        &self,
        challenger: &mut Challenger,
        accumulator: Accumulator<
            EF,
            MT::Commitment,
            WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        >,
    ) -> Result<AirTerminalProof<F, EF, MT>, TerminalRootError> {
        let Accumulator { instance, witness } = accumulator;
        self.check_instance_shape(&instance)?;
        if witness.w.len() != self.root.code().msg_len() {
            return Err(TerminalRootError::Shape("terminal message length"));
        }

        self.observe_statement(challenger, &instance);
        let (beta_row, beta_con, public) = self.split_beta(&instance.beta);
        let reduction = air_row_reduction_prove::<F, EF, A, _>(
            self.pesat,
            beta_row,
            beta_con,
            public,
            instance.eta,
            &witness.w,
            challenger,
        )?;

        let claims = Self::claims(&instance, reduction.claims);
        let opening = self.root.prove_claims(challenger, witness.td, &claims)?;
        Ok(AirTerminalProof {
            row_sumcheck: reduction.row_sumcheck,
            column_evals: reduction.column_evals,
            column_next_evals: reduction.column_next_evals,
            opening,
        })
    }

    /// Verify the relaxed decider statement for a terminal accumulator
    /// instance.
    ///
    /// The public values the AIR is evaluated on are the last coordinates of
    /// `instance.beta`; binding them to the fresh instances is the job of the
    /// `V_ACC` replay.
    pub fn verify(
        &self,
        challenger: &mut Challenger,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
        proof: &AirTerminalProof<F, EF, MT>,
    ) -> Result<(), TerminalRootError> {
        self.check_instance_shape(instance)?;
        self.observe_statement(challenger, instance);

        let (beta_row, beta_con, public) = self.split_beta(&instance.beta);
        let message_claims = air_row_reduction_verify::<F, EF, A, _>(
            self.pesat,
            beta_row,
            beta_con,
            public,
            instance.eta,
            &proof.row_sumcheck,
            &proof.column_evals,
            &proof.column_next_evals,
            challenger,
        )?;

        let claims = Self::claims(instance, message_claims);
        self.root
            .verify_claims(challenger, &instance.rt, &claims, &proof.opening)
    }
}

impl<'a, F, EF, A, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    TerminalFinalizer<F, EF, MT, Challenger, DIGEST_ELEMS>
    for AirTerminalFinalizer<'a, F, EF, A, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField,
    A: PesatAir<F, EF>,
    MT: Mmcs<F>,
    MT::Commitment: Clone,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + CanSampleUniformBits<F>
        + CanObserve<MT::Commitment>,
    Dft: TwoAdicSubgroupDft<F>,
{
    type Pesat = AirPesat<F, EF, A>;
    type Proof = AirTerminalProof<F, EF, MT>;

    fn pesat(&self) -> &Self::Pesat {
        self.pesat
    }

    fn prove(
        &self,
        challenger: &mut Challenger,
        accumulator: Accumulator<
            EF,
            MT::Commitment,
            WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        >,
    ) -> Result<Self::Proof, TerminalRootError> {
        Self::prove(self, challenger, accumulator)
    }

    fn verify(
        &self,
        challenger: &mut Challenger,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
        proof: &Self::Proof,
    ) -> Result<(), TerminalRootError> {
        Self::verify(self, challenger, instance, proof)
    }
}
