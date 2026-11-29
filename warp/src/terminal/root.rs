//! Linear-opening proof for claims on the terminal accumulator oracle.
//!
//! Given linear claims `<wt_c, P> = y_c` on the WHIR table `P` of the
//! terminal accumulator, the proof
//!
//! 1. batches them with a challenge `gamma` into `<wt, P> = target`,
//! 2. runs an `m`-round degree-two sumcheck for `sum_b wt(b) P(b)`, ending at
//!    a point `r` with claimed value `V`,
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
use p3_field::{ExtensionField, TwoAdicField};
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
        }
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

    fn check_claim_shapes(&self, claims: &[RootClaim<EF>]) -> Result<(), TerminalRootError> {
        if claims.is_empty() {
            return Err(TerminalRootError::Shape("empty claim list"));
        }
        for claim in claims {
            let (len, expected) = match &claim.point {
                RootClaimPoint::Mle(point) => (point.len(), self.code.log_codeword_len()),
                RootClaimPoint::MsgMle(point) => (point.len(), self.code.log_msg_len()),
            };
            if len != expected {
                return Err(TerminalRootError::Shape("claim point dimension"));
            }
        }
        Ok(())
    }

    /// Absorb the claim list and sample the batching challenge `gamma`.
    fn observe_claims_and_sample(
        &self,
        challenger: &mut Challenger,
        claims: &[RootClaim<EF>],
    ) -> EF {
        challenger.observe(F::from_usize(claims.len()));
        for claim in claims {
            let (tag, point) = match &claim.point {
                RootClaimPoint::Mle(point) => (F::ZERO, point),
                RootClaimPoint::MsgMle(point) => (F::ONE, point),
            };
            challenger.observe(tag);
            challenger.observe(F::from_usize(point.len()));
            challenger.observe_algebra_slice(point);
            challenger.observe_algebra_element(claim.value);
        }
        challenger.sample_algebra_element()
    }

    /// Weight table of one claim over the WHIR table.
    fn claim_weights(&self, point: &RootClaimPoint<EF>) -> Vec<EF> {
        match point {
            RootClaimPoint::Mle(point) => self
                .code
                .whir_table_codeword_mle_weights(point, self.log_fold),
            RootClaimPoint::MsgMle(point) => Poly::new_from_point(point, EF::ONE).into_evals(),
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
        self.check_claim_shapes(claims)?;
        let gamma = self.observe_claims_and_sample(challenger, claims);

        let mut weights = EF::zero_vec(self.code.msg_len());
        let mut target = EF::ZERO;
        let mut scale = EF::ONE;
        for claim in claims {
            for (acc, weight) in weights.iter_mut().zip(self.claim_weights(&claim.point)) {
                *acc += scale * weight;
            }
            target += scale * claim.value;
            scale *= gamma;
        }

        let table = self.pcs.extension_message(&prover_data);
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
        let mut point = Vec::with_capacity(self.code.log_msg_len());
        for _ in 0..self.code.log_msg_len() {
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
        self.check_claim_shapes(claims)?;
        let gamma = self.observe_claims_and_sample(challenger, claims);

        let mut claimed_sum = EF::ZERO;
        let mut scale = EF::ONE;
        for claim in claims {
            claimed_sum += scale * claim.value;
            scale *= gamma;
        }

        let point = proof.sumcheck.verify_rounds(
            challenger,
            &mut claimed_sum,
            self.code.log_msg_len(),
            0,
        )?;
        challenger.observe_algebra_element(proof.residual_eval);

        let mut theta = EF::ZERO;
        let mut scale = EF::ONE;
        for claim in claims {
            theta += scale * self.residual_coefficient(&claim.point, &point);
            scale *= gamma;
        }
        if theta * proof.residual_eval != claimed_sum {
            return Err(TerminalRootError::Residual);
        }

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
