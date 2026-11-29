//! Linear-opening proof for claims on the terminal accumulator oracle.
//!
//! Given linear claims `<wt_c, P> = y_c` on the WHIR table `P` of the
//! terminal accumulator, the proof
//!
//! 1. batches them with a challenge `gamma` into `<wt, P> = target`,
//! 2. runs an `m`-round degree-two sumcheck for `sum_b wt(b) P(b)`, ending at
//!    a point `r` with claimed value `V`,
//!    If enabled, bind each delegated codeword-MLE residual coefficient and
//!    run its sumcheck now, in claim order and before sending `y`.
//! 3. sends the residual answer `y = MLE(P)(r)` and checks `Theta * y = V`
//!    with `Theta = MLE(wt)(r)`,
//! 4. has WHIR prove `MLE(P)(r) = y` against the accumulator root.
//!
//! WHIR therefore sees one residual constraint with weight `eq(r, .)` plus
//! its own out-of-domain constraints, independently of the number of claims
//! and of the length of the accumulation chain.

use alloc::vec;
use alloc::vec::Vec;

use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_whir::pcs::proof::WhirProof;
use p3_whir::pcs::{
    WhirBatchedDeferredProverOracle, WhirBatchedDeferredVerifierOracle,
    WhirExtensionDeferredProverData, WhirPcs,
};
use p3_whir::sumcheck::SumcheckData;
use p3_whir::sumcheck::lagrange::extrapolate_01inf;
use p3_whir::sumcheck::strategy::VariableOrder;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::TerminalRootError;
use super::mle_delegation::{MleWeightDelegation, prove_mle_weight, verify_mle_weight};
use crate::code::ReedSolomonCode;

/// Point of a linear claim on the terminal accumulator oracle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "EF: Serialize + DeserializeOwned")]
pub enum RootClaimPoint<EF> {
    /// `MLE(codeword)(z)`: the multilinear extension of the length-`n`
    /// codeword table at `z` in `log n` variables.
    ///
    /// Lowered to the table through the encoder adjoint. Its residual
    /// coefficient is a sum over the code positions.
    Mle(Vec<EF>),
    /// `MLE(P)(s)`: the multilinear extension of the WHIR table at `s` in
    /// `m` variables.
    ///
    /// Its weight is `eq(s, .)` with no lowering, and its residual
    /// coefficient is `eq(s, r)`.
    MsgMle(Vec<EF>),
    /// `sum_{col, i} eq(prefix, col) eq(row, i) P[col * H + (i + 1) mod H]`
    /// with `H = 2^row.len()`: the table read one row later, cyclically.
    ///
    /// Needs `prefix.len() + row.len() == m` and `row.len() >= 1`. Its weight
    /// is `eq(prefix, col) * eq(row, (y - 1) mod H)` and its residual
    /// coefficient is `eq(prefix, r_col) * succ(row, r_row)`, in `O(m)`.
    MsgNextRow {
        /// Column selector, the high variables of the table index.
        prefix: Vec<EF>,
        /// Row point, the low variables of the table index.
        row: Vec<EF>,
    },
}

const fn claim_tag<EF>(point: &RootClaimPoint<EF>) -> usize {
    match point {
        RootClaimPoint::Mle(_) => 0,
        RootClaimPoint::MsgMle(_) => 1,
        RootClaimPoint::MsgNextRow { .. } => 2,
    }
}

/// `succ(x, y) = sum_i eq(x, i) eq(y, (i + 1) mod 2^h)` for `h = x.len()`.
///
/// This is the multilinear extension of the cyclic successor relation on
/// row indices, evaluated in `O(h)` with prefix and suffix products. `y`
/// must have the same length as `x`; surplus entries of either are ignored.
pub fn next_row_weight_eval<EF: Field>(row: &[EF], y: &[EF]) -> EF {
    let h = row.len().min(y.len());
    let (x, y) = (&row[..h], &y[..h]);
    // suffix[p] = prod_{t >= p} x_t (1 - y_t), so suffix[h] = 1.
    let mut suffix = vec![EF::ONE; h + 1];
    for t in (0..h).rev() {
        suffix[t] = suffix[t + 1] * x[t] * (EF::ONE - y[t]);
    }
    let mut prefix = EF::ONE;
    let mut total = suffix[0];
    for p in 0..h {
        total += prefix * (EF::ONE - x[p]) * y[p] * suffix[p + 1];
        prefix *= x[p] * y[p] + (EF::ONE - x[p]) * (EF::ONE - y[p]);
    }
    total
}

/// One linear claim on the terminal accumulator oracle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "EF: Serialize + DeserializeOwned")]
pub struct RootClaim<EF> {
    /// Claim type and point.
    pub point: RootClaimPoint<EF>,
    /// Claimed value.
    pub value: EF,
}

/// Proof that a list of [`RootClaim`]s holds for the codeword WHIR extracts
/// from the terminal accumulator root.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: Serialize + Send + Sync + Clone, EF: Serialize, MT::Commitment: Serialize, MT::Proof: Serialize",
    deserialize = "F: Deserialize<'de> + Send + Sync + Clone, EF: Deserialize<'de>, MT::Commitment: Deserialize<'de>, MT::Proof: Deserialize<'de>"
))]
pub struct RootLinearOpeningProof<F: Send + Sync + Clone, EF, MT: Mmcs<F>> {
    /// Round polynomials `(h(0), h(inf))` of the batching sumcheck.
    pub sumcheck: SumcheckData<F, EF>,
    /// Residual answer `y = MLE(P)(r)`.
    pub residual_eval: EF,
    /// WHIR proof of `MLE(P)(r) = y` against the accumulator root.
    pub whir: WhirProof<F, EF, MT>,
    /// Codeword-MLE residual coefficients and their sumchecks, in claim order.
    pub mle_delegations: Vec<MleWeightDelegation<EF>>,
}

/// Weights `eq(point, .)` of a message-MLE claim.
fn msg_mle_weights<EF: Field>(point: &[EF]) -> Vec<EF> {
    Poly::new_from_point(point, EF::ONE).into_evals()
}

/// Weights `eq(prefix, col) * eq(row, (y - 1) mod H)` of a next-row claim.
fn next_row_weights<EF: Field>(prefix: &[EF], row: &[EF]) -> Vec<EF> {
    // eq(prefix || row, .) is the tensor of both tables; rotating each row
    // block right by one gives eq(row, (y - 1) mod H).
    let joint: Vec<EF> = prefix.iter().chain(row).copied().collect();
    let mut out = Poly::new_from_point(&joint, EF::ONE).into_evals();
    out.par_chunks_mut(1 << row.len())
        .for_each(|block| block.rotate_right(1));
    out
}

/// Residual coefficient `eq(prefix, r_col) * succ(row, r_row)` of a next-row
/// claim.
fn next_row_residual<EF: Field>(prefix: &[EF], row: &[EF], r: &Point<EF>) -> EF {
    let (r_col, r_row) = r.as_slice().split_at(prefix.len().min(r.as_slice().len()));
    Point::eval_eq(prefix, r_col) * next_row_weight_eval(row, r_row)
}

/// Check that every claim point has the dimension its claim type requires.
///
/// `log_codeword_len` is `None` when no code is bound (stand-alone provers);
/// a [`RootClaimPoint::Mle`] claim is then unsupported. `log_msg_len` is the
/// number of variables of the message table.
pub fn check_claim_shapes<EF>(
    claims: &[RootClaim<EF>],
    log_codeword_len: Option<usize>,
    log_msg_len: usize,
) -> Result<(), TerminalRootError> {
    if claims.is_empty() {
        return Err(TerminalRootError::Shape("empty claim list"));
    }
    for claim in claims {
        let (len, expected) = match &claim.point {
            RootClaimPoint::Mle(point) => match log_codeword_len {
                Some(expected) => (point.len(), expected),
                None => {
                    return Err(TerminalRootError::Unsupported(
                        "codeword-MLE claim without a bound code",
                    ));
                }
            },
            RootClaimPoint::MsgMle(point) => (point.len(), log_msg_len),
            RootClaimPoint::MsgNextRow { prefix, row } => {
                if row.is_empty() {
                    return Err(TerminalRootError::Shape("next-row claim without row"));
                }
                (prefix.len().saturating_add(row.len()), log_msg_len)
            }
        };
        if len != expected {
            return Err(TerminalRootError::Shape("claim point dimension"));
        }
    }
    Ok(())
}

/// Absorb the claim list and sample the batching challenge `gamma`.
pub fn observe_claims_and_sample<F, EF, Challenger>(
    challenger: &mut Challenger,
    claims: &[RootClaim<EF>],
) -> EF
where
    F: Field,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F>,
{
    challenger.observe(F::from_usize(claims.len()));
    for claim in claims {
        challenger.observe(F::from_usize(claim_tag(&claim.point)));
        match &claim.point {
            RootClaimPoint::Mle(point) | RootClaimPoint::MsgMle(point) => {
                challenger.observe(F::from_usize(point.len()));
                challenger.observe_algebra_slice(point);
            }
            RootClaimPoint::MsgNextRow { prefix, row } => {
                challenger.observe(F::from_usize(prefix.len()));
                challenger.observe_algebra_slice(prefix);
                challenger.observe(F::from_usize(row.len()));
                challenger.observe_algebra_slice(row);
            }
        }
        challenger.observe_algebra_element(claim.value);
    }
    challenger.sample_algebra_element()
}

/// Weight table of a message claim over the message table, in `O(2^m)`.
///
/// `None` for [`RootClaimPoint::Mle`], whose weights depend on the code.
pub fn message_claim_weights<EF: Field>(point: &RootClaimPoint<EF>) -> Option<Vec<EF>> {
    match point {
        RootClaimPoint::Mle(_) => None,
        RootClaimPoint::MsgMle(point) => Some(msg_mle_weights(point)),
        RootClaimPoint::MsgNextRow { prefix, row } => Some(next_row_weights(prefix, row)),
    }
}

/// Residual coefficient `MLE(wt)(r)` of a message claim, in `O(m)`.
///
/// `None` for [`RootClaimPoint::Mle`]. The claim point must already have the
/// dimension checked by [`check_claim_shapes`].
pub fn message_claim_residual<EF: Field>(point: &RootClaimPoint<EF>, r: &Point<EF>) -> Option<EF> {
    match point {
        RootClaimPoint::Mle(_) => None,
        RootClaimPoint::MsgMle(point) => Some(Point::eval_eq(point, r.as_slice())),
        RootClaimPoint::MsgNextRow { prefix, row } => Some(next_row_residual(prefix, row, r)),
    }
}

/// Reduce linear claims on a message table to one evaluation claim
/// `MLE(table)(r) = y`.
///
/// Absorbs the claims and samples the batching challenge `gamma`, forms the
/// weight `wt = sum_c gamma^c wt_c` (`weights_of` returns the weight table of
/// one claim, of the table's length), and runs the `m`-round degree-two
/// sumcheck for `sum_b wt(b) table(b)`. Returns the sumcheck data, its
/// challenge point `r` and the residual answer `y = MLE(table)(r)`; the
/// residual answer is absorbed into the transcript before returning. The
/// caller proves `MLE(table)(r) = y` (for example by a WHIR opening).
///
/// `table.len()` must be a power of two. With `enforce_claims` the prover
/// refuses claims the table does not satisfy.
pub fn prove_claim_reduction<F, EF, Challenger, W>(
    challenger: &mut Challenger,
    table: &[EF],
    claims: &[RootClaim<EF>],
    log_codeword_len: Option<usize>,
    weights_of: W,
    enforce_claims: bool,
) -> Result<(SumcheckData<F, EF>, Vec<EF>, EF), TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
    W: Fn(&RootClaimPoint<EF>) -> Result<Vec<EF>, TerminalRootError>,
{
    let (sumcheck, point, residual_eval) = prove_claim_reduction_inner(
        challenger,
        table,
        claims,
        log_codeword_len,
        weights_of,
        enforce_claims,
    )?;
    challenger.observe_algebra_element(residual_eval);
    Ok((sumcheck, point, residual_eval))
}

fn prove_claim_reduction_inner<F, EF, Challenger, W>(
    challenger: &mut Challenger,
    table: &[EF],
    claims: &[RootClaim<EF>],
    log_codeword_len: Option<usize>,
    weights_of: W,
    enforce_claims: bool,
) -> Result<(SumcheckData<F, EF>, Vec<EF>, EF), TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
    W: Fn(&RootClaimPoint<EF>) -> Result<Vec<EF>, TerminalRootError>,
{
    if !table.len().is_power_of_two() {
        return Err(TerminalRootError::Shape("message table length"));
    }
    let log_msg_len = table.len().trailing_zeros() as usize;
    check_claim_shapes(claims, log_codeword_len, log_msg_len)?;
    let gamma = observe_claims_and_sample::<F, EF, _>(challenger, claims);

    let mut weights = EF::zero_vec(table.len());
    let mut target = EF::ZERO;
    let mut scale = EF::ONE;
    for claim in claims {
        let claim_weights = weights_of(&claim.point)?;
        if claim_weights.len() != table.len() {
            return Err(TerminalRootError::Shape("claim weight length"));
        }
        for (acc, weight) in weights.iter_mut().zip(claim_weights) {
            *acc += scale * weight;
        }
        target += scale * claim.value;
        scale *= gamma;
    }

    let actual: EF = weights
        .iter()
        .zip(table)
        .map(|(&weight, &value)| weight * value)
        .sum();
    if enforce_claims && actual != target {
        return Err(TerminalRootError::UnsatisfiedClaim);
    }

    let mut evals = Poly::new(table.to_vec());
    let mut weights = Poly::new(weights);
    let mut sumcheck = SumcheckData::default();
    let mut claimed_sum = target;
    let mut point = Vec::with_capacity(log_msg_len);
    for _ in 0..log_msg_len {
        let (c0, c_inf) =
            VariableOrder::Prefix.sumcheck_coefficients(evals.as_slice(), weights.as_slice());
        let r = sumcheck.observe_and_sample(challenger, c0, c_inf, 0);
        evals.fix_prefix_var_mut(r);
        weights.fix_prefix_var_mut(r);
        claimed_sum = extrapolate_01inf(c0, claimed_sum - c0, c_inf, r);
        point.push(r);
    }

    let residual_eval = evals.as_slice()[0];
    debug_assert!(!enforce_claims || weights.as_slice()[0] * residual_eval == claimed_sum);
    Ok((sumcheck, point, residual_eval))
}

/// Verifier of [`prove_claim_reduction`].
///
/// Replays the transcript, checks `Theta * y = V` with
/// `Theta = sum_c gamma^c residual_coefficient(wt_c, r)`, and returns the
/// point `r` at which the caller must still verify `MLE(table)(r) = y`.
/// `num_vars` is the number of variables of the message table.
pub fn verify_claim_reduction<F, EF, Challenger, R>(
    challenger: &mut Challenger,
    claims: &[RootClaim<EF>],
    log_codeword_len: Option<usize>,
    num_vars: usize,
    sumcheck: &SumcheckData<F, EF>,
    residual_eval: EF,
    residual_coefficient: R,
) -> Result<Point<EF>, TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
    R: Fn(&RootClaimPoint<EF>, &Point<EF>) -> Result<EF, TerminalRootError>,
{
    verify_claim_reduction_inner(
        challenger,
        claims,
        log_codeword_len,
        num_vars,
        sumcheck,
        residual_eval,
        |_, claim, r| residual_coefficient(claim, r),
    )
}

fn verify_claim_reduction_inner<F, EF, Challenger, R>(
    challenger: &mut Challenger,
    claims: &[RootClaim<EF>],
    log_codeword_len: Option<usize>,
    num_vars: usize,
    sumcheck: &SumcheckData<F, EF>,
    residual_eval: EF,
    mut residual_coefficient: R,
) -> Result<Point<EF>, TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
    R: FnMut(&mut Challenger, &RootClaimPoint<EF>, &Point<EF>) -> Result<EF, TerminalRootError>,
{
    check_claim_shapes(claims, log_codeword_len, num_vars)?;
    let gamma = observe_claims_and_sample::<F, EF, _>(challenger, claims);

    let mut claimed_sum = EF::ZERO;
    let mut scale = EF::ONE;
    for claim in claims {
        claimed_sum += scale * claim.value;
        scale *= gamma;
    }

    let point = sumcheck.verify_rounds(challenger, &mut claimed_sum, num_vars, 0)?;

    let mut theta = EF::ZERO;
    let mut scale = EF::ONE;
    for claim in claims {
        theta += scale * residual_coefficient(challenger, &claim.point, &point)?;
        scale *= gamma;
    }
    challenger.observe_algebra_element(residual_eval);
    if theta * residual_eval != claimed_sum {
        return Err(TerminalRootError::Residual);
    }
    Ok(point)
}

/// Prover and verifier of the terminal linear-opening proof.
#[derive(Debug)]
pub struct TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
    pcs: &'a WhirPcs<EF, F, MT, Challenger, Dft, DIGEST_ELEMS>,
    code: &'a ReedSolomonCode<F, Dft>,
    log_fold: usize,
    mle_delegation: bool,
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize> Clone
    for TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize> Copy
    for TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField,
    MT: Mmcs<F>,
    MT::Commitment: Clone,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + CanSampleUniformBits<F>
        + CanObserve<MT::Commitment>,
    Dft: TwoAdicSubgroupDft<F>,
{
    /// Bind a WARP code to the WHIR instance opening its accumulators.
    ///
    /// # Panics
    ///
    /// Same conditions as
    /// [`WhirLeafAccumulatorBackend::new`](super::WhirLeafAccumulatorBackend::new).
    pub fn new(
        pcs: &'a WhirPcs<EF, F, MT, Challenger, Dft, DIGEST_ELEMS>,
        code: &'a ReedSolomonCode<F, Dft>,
    ) -> Self {
        assert_eq!(
            pcs.num_variables(),
            code.log_msg_len(),
            "WHIR variable count must match the WARP message dimension",
        );
        assert_eq!(
            pcs.starting_log_inv_rate(),
            code.log_inv_rate(),
            "WHIR starting rate must match the WARP code rate",
        );
        let log_fold = pcs.initial_folding_factor();
        assert!(
            log_fold <= code.log_msg_len(),
            "WHIR first-round folding factor exceeds the message dimension",
        );
        if let Some(code_fold) = code.whir_log_fold() {
            assert_eq!(
                code_fold, log_fold,
                "WARP code was built for a different WHIR first-round folding factor",
            );
        }
        Self {
            pcs,
            code,
            log_fold,
            mle_delegation: code.whir_log_fold().is_some(),
        }
    }

    /// Enable codeword-MLE delegation (the default for WHIR Boolean layout).
    ///
    /// Other code layouts always keep it disabled.
    pub const fn with_mle_delegation(mut self, enabled: bool) -> Self {
        self.mle_delegation = enabled && self.code.whir_log_fold().is_some();
        self
    }

    /// Whether this root prover/verifier delegates codeword-MLE coefficients.
    pub const fn mle_delegation_enabled(&self) -> bool {
        self.mle_delegation
    }

    /// The WHIR instance.
    pub const fn pcs(&self) -> &'a WhirPcs<EF, F, MT, Challenger, Dft, DIGEST_ELEMS> {
        self.pcs
    }

    /// The WARP code.
    pub const fn code(&self) -> &'a ReedSolomonCode<F, Dft> {
        self.code
    }

    /// WHIR's first-round folding factor.
    pub const fn log_fold(&self) -> usize {
        self.log_fold
    }

    /// Number of constraints WHIR receives: the residual one and its own
    /// out-of-domain ones.
    pub const fn num_whir_constraints(&self) -> usize {
        1 + self.pcs.commitment_ood_samples()
    }

    /// Weight table of one claim over the WHIR table.
    fn claim_weights(&self, point: &RootClaimPoint<EF>) -> Vec<EF> {
        match point {
            RootClaimPoint::Mle(point) => self
                .code
                .whir_table_codeword_mle_weights(point, self.log_fold),
            RootClaimPoint::MsgMle(point) => msg_mle_weights(point),
            RootClaimPoint::MsgNextRow { prefix, row } => next_row_weights(prefix, row),
        }
    }

    /// Residual coefficient `MLE(wt_c)(r)` of one claim.
    ///
    /// A message-MLE claim costs `O(m)`. A codeword-MLE claim tabulates the
    /// adjoint weights in `O(n)` and evaluates their extension at `r`.
    pub fn residual_coefficient(&self, point: &RootClaimPoint<EF>, r: &Point<EF>) -> EF {
        match point {
            RootClaimPoint::Mle(point) => Poly::new(
                self.code
                    .whir_table_codeword_mle_weights(point, self.log_fold),
            )
            .eval_ext::<F>(r),
            RootClaimPoint::MsgMle(point) => Point::eval_eq(point, r.as_slice()),
            RootClaimPoint::MsgNextRow { prefix, row } => next_row_residual(prefix, row, r),
        }
    }

    /// Prove `claims` against the accumulator committed as `prover_data`.
    ///
    /// The caller must already have absorbed the accumulator root and every
    /// value the claims depend on.
    pub fn prove_claims(
        &self,
        challenger: &mut Challenger,
        prover_data: WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        claims: &[RootClaim<EF>],
    ) -> Result<RootLinearOpeningProof<F, EF, MT>, TerminalRootError> {
        self.prove_claims_inner(challenger, prover_data, claims, true)
    }

    /// Run the prover on claims the witness may not satisfy.
    ///
    /// Models a prover that follows the protocol on a false statement; the
    /// soundness tests check that the verifier rejects its output.
    #[cfg(test)]
    pub(super) fn prove_claims_unchecked(
        &self,
        challenger: &mut Challenger,
        prover_data: WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        claims: &[RootClaim<EF>],
    ) -> Result<RootLinearOpeningProof<F, EF, MT>, TerminalRootError> {
        self.prove_claims_inner(challenger, prover_data, claims, false)
    }

    fn prove_claims_inner(
        &self,
        challenger: &mut Challenger,
        prover_data: WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        claims: &[RootClaim<EF>],
        enforce_claims: bool,
    ) -> Result<RootLinearOpeningProof<F, EF, MT>, TerminalRootError> {
        let table = self.pcs.extension_message(&prover_data);
        let (sumcheck, point, residual_eval) = prove_claim_reduction_inner::<F, EF, _, _>(
            challenger,
            table,
            claims,
            Some(self.code.log_codeword_len()),
            |claim| Ok(self.claim_weights(claim)),
            enforce_claims,
        )?;
        let mut mle_delegations = Vec::new();
        if self.mle_delegation {
            for claim in claims {
                if let RootClaimPoint::Mle(alpha) = &claim.point {
                    let (theta, proof) = prove_mle_weight(self.code, alpha, &point, challenger)?;
                    mle_delegations.push(MleWeightDelegation { theta, proof });
                }
            }
        }
        challenger.observe_algebra_element(residual_eval);

        let whir = self.pcs.open_grouped_batched_deferred(
            vec![WhirBatchedDeferredProverOracle::Extension {
                coeff: EF::ONE,
                data: prover_data,
            }],
            Point::new(point),
            residual_eval,
            challenger,
        )?;

        Ok(RootLinearOpeningProof {
            sumcheck,
            residual_eval,
            whir,
            mle_delegations,
        })
    }

    /// Verify `claims` against the accumulator root `commitment`.
    ///
    /// The caller must already have absorbed the root and every value the
    /// claims depend on, in the same order as the prover.
    pub fn verify_claims(
        &self,
        challenger: &mut Challenger,
        commitment: &MT::Commitment,
        claims: &[RootClaim<EF>],
        proof: &RootLinearOpeningProof<F, EF, MT>,
    ) -> Result<(), TerminalRootError> {
        let expected = if self.mle_delegation {
            claims
                .iter()
                .filter(|claim| matches!(claim.point, RootClaimPoint::Mle(_)))
                .count()
        } else {
            0
        };
        if proof.mle_delegations.len() != expected {
            return Err(TerminalRootError::Shape("codeword-MLE delegation count"));
        }
        let mut mle_delegations = proof.mle_delegations.iter();
        let point = verify_claim_reduction_inner::<F, EF, _, _>(
            challenger,
            claims,
            Some(self.code.log_codeword_len()),
            self.code.log_msg_len(),
            &proof.sumcheck,
            proof.residual_eval,
            |challenger, claim, r| {
                if let RootClaimPoint::Mle(alpha) = claim
                    && self.mle_delegation
                {
                    let delegation = mle_delegations
                        .next()
                        .ok_or(TerminalRootError::Shape("missing codeword-MLE delegation"))?;
                    verify_mle_weight(
                        self.code,
                        alpha,
                        r.as_slice(),
                        delegation.theta,
                        &delegation.proof,
                        challenger,
                    )?;
                    return Ok(delegation.theta);
                }
                Ok(self.residual_coefficient(claim, r))
            },
        )?;

        self.pcs.verify_batched_deferred(
            &[WhirBatchedDeferredVerifierOracle::Extension {
                coeff: EF::ONE,
                commitment: commitment.clone(),
            }],
            point,
            proof.residual_eval,
            &proof.whir,
            challenger,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use p3_challenger::DuplexChallenger;
    use p3_dft::Radix2DFTSmallBatch;
    use p3_field::PrimeCharacteristicRing;
    use p3_field::extension::BinomialExtensionField;
    use p3_koala_bear::{KoalaBear, Poseidon2KoalaBear};
    use p3_merkle_tree::MerkleTreeMmcs;
    use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
    use p3_whir::parameters::{
        FoldingFactor, ProtocolParameters, SecurityAssumption, SumcheckStrategy,
    };
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::protocol::{AccumulatorCommitmentBackend, WarpParams};
    use crate::relation::BooleanPesat;
    use crate::terminal::{WarpTerminalConfig, WarpTerminalSystem};

    type F = p3_koala_bear::KoalaBear;
    type EF = BinomialExtensionField<KoalaBear, 4>;
    type Dft = Radix2DFTSmallBatch<F>;
    type Perm = Poseidon2KoalaBear<16>;
    type Chal = DuplexChallenger<F, Perm, 16, 8>;
    type Hash = PaddingFreeSponge<Perm, 16, 8, 8>;
    type Compress = TruncatedPermutation<Perm, 2, 8, 16>;
    type Packed = <F as Field>::Packing;
    type Mmcs = MerkleTreeMmcs<Packed, Packed, Hash, Compress, 2, 8>;
    type Pcs = WhirPcs<EF, F, Mmcs, Chal, Dft, 8>;

    fn challenger() -> Chal {
        DuplexChallenger::new(Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(2)))
    }

    fn mmcs() -> Mmcs {
        let perm = Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(3));
        Mmcs::new(Hash::new(perm.clone()), Compress::new(perm), 0)
    }

    fn rand_vec(rng: &mut SmallRng, n: usize) -> Vec<EF> {
        (0..n).map(|_| rng.random()).collect()
    }

    fn eq_at(x: &[EF], i: usize) -> EF {
        let h = x.len();
        x.iter()
            .enumerate()
            .map(|(t, &xt)| {
                if (i >> (h - 1 - t)) & 1 == 1 {
                    xt
                } else {
                    EF::ONE - xt
                }
            })
            .product()
    }

    #[test]
    fn next_row_weight_matches_brute_force_and_table_mle() {
        let mut rng = SmallRng::seed_from_u64(11);
        for h in [1usize, 2, 3, 6] {
            let height = 1 << h;
            let x = rand_vec(&mut rng, h);
            let y = rand_vec(&mut rng, h);
            let brute: EF = (0..height)
                .map(|i| eq_at(&x, i) * eq_at(&y, (i + 1) % height))
                .sum();
            assert_eq!(next_row_weight_eval(&x, &y), brute);

            // Table `a[y] = eq(x, (y - 1) mod H)` has the same extension.
            let table: Vec<EF> = (0..height)
                .map(|j| eq_at(&x, (j + height - 1) % height))
                .collect();
            let mle = Poly::new(table).eval_ext::<F>(&Point::new(y.clone()));
            assert_eq!(mle, brute);
        }
    }

    #[test]
    fn next_row_claim_end_to_end() {
        for (c, h) in [(0usize, 3usize), (2, 3), (0, 5), (2, 4)] {
            let mut rng = SmallRng::seed_from_u64(77 + (c * 10 + h) as u64);
            let log_msg = c + h;
            let params = ProtocolParameters {
                security_level: 24,
                pow_bits: 0,
                round_log_inv_rates: vec![],
                folding_factor: FoldingFactor::Constant(2),
                soundness_type: SecurityAssumption::UniqueDecoding,
                starting_log_inv_rate: 1,
            };
            let mmcs = mmcs();
            let pcs = Pcs::new(
                log_msg,
                params,
                Dft::default(),
                SumcheckStrategy::Classic,
                self::mmcs(),
            );
            let code = ReedSolomonCode::new_whir_boolean(
                log_msg,
                1,
                pcs.initial_folding_factor(),
                Dft::default(),
            );
            let pesat = BooleanPesat::<F, EF>::new(log_msg, b"root-next-row".to_vec());
            let sys = WarpTerminalSystem::new(
                &mmcs,
                &pcs,
                &code,
                &pesat,
                WarpTerminalConfig::new(WarpParams::new(1, 6), 0.25),
            );
            let root_system = *sys.finalizer().root();

            let table = rand_vec(&mut rng, 1 << log_msg);
            let height = 1usize << h;
            let prefix = rand_vec(&mut rng, c);
            let row = rand_vec(&mut rng, h);
            let point = rand_vec(&mut rng, log_msg);
            let mle_value = Poly::new(table.clone()).eval_ext::<F>(&Point::new(point.clone()));
            let next_value: EF = (0..1usize << c)
                .flat_map(|col| (0..height).map(move |i| (col, i)))
                .map(|(col, i)| {
                    eq_at(&prefix, col) * eq_at(&row, i) * table[col * height + (i + 1) % height]
                })
                .sum();
            let claims = |next: EF| {
                vec![
                    RootClaim {
                        point: RootClaimPoint::MsgMle(point.clone()),
                        value: mle_value,
                    },
                    RootClaim {
                        point: RootClaimPoint::MsgNextRow {
                            prefix: prefix.clone(),
                            row: row.clone(),
                        },
                        value: next,
                    },
                ]
            };
            let commit = || {
                let codeword = code.encode_algebra::<EF>(&table);
                AccumulatorCommitmentBackend::<F, EF, Chal>::commit_with_message(
                    sys.backend(),
                    codeword,
                    &table,
                )
                .expect("commit")
            };

            let good = claims(next_value);
            let (root, data) = commit();
            let mut pc = challenger();
            pc.observe(root.clone());
            let proof = root_system
                .prove_claims(&mut pc, data, &good)
                .expect("honest");
            let mut vc = challenger();
            vc.observe(root.clone());
            root_system
                .verify_claims(&mut vc, &root, &good, &proof)
                .expect("verifies");

            let bad = claims(next_value + EF::ONE);
            let (root, data) = commit();
            let mut pc = challenger();
            pc.observe(root.clone());
            assert!(matches!(
                root_system.prove_claims(&mut pc, data, &bad),
                Err(TerminalRootError::UnsatisfiedClaim)
            ));

            let (root, data) = commit();
            let mut pc = challenger();
            pc.observe(root.clone());
            let proof = root_system
                .prove_claims_unchecked(&mut pc, data, &bad)
                .expect("unchecked prover runs");
            let mut vc = challenger();
            vc.observe(root.clone());
            assert!(
                root_system
                    .verify_claims(&mut vc, &root, &bad, &proof)
                    .is_err()
            );

            // Malformed shapes are errors, not panics.
            let mut vc = challenger();
            vc.observe(root.clone());
            for (p, r) in [
                (prefix.clone(), Vec::new()),
                (prefix.clone(), rand_vec(&mut rng, h + 1)),
            ] {
                let shape = vec![RootClaim {
                    point: RootClaimPoint::MsgNextRow { prefix: p, row: r },
                    value: EF::ZERO,
                }];
                assert!(
                    root_system
                        .verify_claims(&mut vc, &root, &shape, &proof)
                        .is_err()
                );
            }
        }
    }
}
