//! Compact finalizer for the Boolean PESAT family.
//!
//! The terminal equation `P_b(beta, msg) = eta` reads
//!
//! ```text
//!     sum_c eq(beta, c) * msg[c] * (msg[c] - 1) = eta.
//! ```
//!
//! A degree-three sumcheck reduces it to one value `v = MLE(msg)(r_FIN)`,
//! checked through `eq(beta, r_FIN) * v * (v - 1)`. Together with the
//! accumulator opening this leaves two linear claims on the terminal oracle,
//! which the root linear-opening proof authenticates:
//!
//! - `MLE(codeword)(alpha) = mu`, and
//! - the message opening at `r_FIN`.
//!
//! With the [`WhirBoolean`](crate::code::ReedSolomonEncoding::WhirBoolean)
//! encoder the message is WHIR's table, so the second claim is a
//! [`RootClaimPoint::MsgMle`] query. With the systematic encoder it is the
//! codeword-MLE claim at `(r_FIN, 0, ..., 0)`.
//!
//! The finalizer never ships or reads the terminal witness on the verifier
//! side. Its challenges are drawn from the root transcript, after the
//! terminal instance (root included) is absorbed and before the root
//! batching challenge.

use alloc::vec;
use alloc::vec::Vec;

use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, TwoAdicField};
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_whir::pcs::WhirExtensionDeferredProverData;
use serde::{Deserialize, Serialize};

use super::TerminalRootError;
use super::chain::TerminalFinalizer;
use super::root::{RootClaim, RootClaimPoint, RootLinearOpeningProof, TerminalRootSystem};
use crate::accumulator::{Accumulator, AccumulatorInstance};
use crate::code::ReedSolomonEncoding;
use crate::relation::{BooleanPesat, BundledPesat};
use crate::sumcheck::{SumcheckProof, observe_and_sample, verify_sumcheck};

/// Domain tag of the terminal transcript.
const TERMINAL_DOMAIN: &[u8] = b"p3-warp/terminal-root/boolean/v1";

/// Compact terminal proof for the Boolean PESAT family.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: Serialize + Send + Sync + Clone, EF: Serialize + serde::de::DeserializeOwned, MT::Commitment: Serialize, MT::Proof: Serialize",
    deserialize = "F: Deserialize<'de> + Send + Sync + Clone, EF: Serialize + serde::de::DeserializeOwned, MT::Commitment: Deserialize<'de>, MT::Proof: Deserialize<'de>"
))]
pub struct BooleanTerminalProof<F: Send + Sync + Clone, EF, MT: Mmcs<F>> {
    /// Degree-three sumcheck for the bundled Boolean constraint.
    pub pesat_sumcheck: SumcheckProof<EF>,
    /// Claimed message value `v = MLE(msg)(r_FIN)`.
    pub message_eval: EF,
    /// Root proof of the two terminal openings.
    pub opening: RootLinearOpeningProof<F, EF, MT>,
}

/// Integrated Boolean-PESAT finalizer over a WHIR-layout accumulator.
#[derive(Debug)]
pub struct BooleanTerminalFinalizer<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
    root: TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>,
    pesat: &'a BooleanPesat<F, EF>,
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    BooleanTerminalFinalizer<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>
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
    /// Create the finalizer.
    ///
    /// # Panics
    ///
    /// - The PESAT witness length must equal the code's message length.
    /// - The code must use the WHIR Boolean or the systematic layout.
    pub fn new(
        root: TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>,
        pesat: &'a BooleanPesat<F, EF>,
    ) -> Self {
        assert_eq!(
            pesat.witness_len(),
            root.code().msg_len(),
            "Boolean PESAT witness length must equal the RS message length",
        );
        assert!(
            !matches!(root.code().encoding(), ReedSolomonEncoding::Coefficient),
            "the Boolean finalizer needs the WHIR Boolean or the systematic layout",
        );
        Self { root, pesat }
    }

    /// The underlying linear-opening proof system.
    pub const fn root(&self) -> &TerminalRootSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS> {
        &self.root
    }

    fn check_instance_shape(
        &self,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
    ) -> Result<(), TerminalRootError> {
        let code = self.root.code();
        if instance.alpha.len() != code.log_codeword_len() {
            return Err(TerminalRootError::Shape("terminal alpha dimension"));
        }
        if instance.beta.len() != code.log_msg_len() {
            return Err(TerminalRootError::Shape("terminal beta dimension"));
        }
        Ok(())
    }

    /// Absorb the domain tag, the public shape, and the terminal instance.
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

        challenger.observe(instance.rt.clone());
        challenger.observe_algebra_slice(&instance.alpha);
        challenger.observe_algebra_element(instance.mu);
        challenger.observe_algebra_slice(&instance.beta);
        challenger.observe_algebra_element(instance.eta);
    }

    /// The two terminal openings requested by this finalizer.
    pub(super) fn claims(
        &self,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
        r_fin: &[EF],
        message_eval: EF,
    ) -> Vec<RootClaim<EF>> {
        let code = self.root.code();
        let message_point = if code.is_systematic() {
            RootClaimPoint::Mle(code.systematic_message_point(r_fin).as_slice().to_vec())
        } else {
            RootClaimPoint::MsgMle(r_fin.to_vec())
        };
        vec![
            RootClaim {
                point: RootClaimPoint::Mle(instance.alpha.clone()),
                value: instance.mu,
            },
            RootClaim {
                point: message_point,
                value: message_eval,
            },
        ]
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
    ) -> Result<BooleanTerminalProof<F, EF, MT>, TerminalRootError> {
        let Accumulator { instance, witness } = accumulator;
        self.check_instance_shape(&instance)?;
        if witness.w.len() != self.root.code().msg_len() {
            return Err(TerminalRootError::Shape("terminal message length"));
        }

        self.observe_statement(challenger, &instance);
        let (pesat_sumcheck, r_fin, final_claim, message_eval) =
            boolean_sumcheck::<F, EF, _>(&instance.beta, instance.eta, &witness.w, challenger)?;
        if Point::eval_eq(&instance.beta, &r_fin) * message_eval * (message_eval - EF::ONE)
            != final_claim
        {
            return Err(TerminalRootError::UnsatisfiedClaim);
        }
        challenger.observe_algebra_element(message_eval);

        let claims = self.claims(&instance, &r_fin, message_eval);
        let opening = self.root.prove_claims(challenger, witness.td, &claims)?;
        Ok(BooleanTerminalProof {
            pesat_sumcheck,
            message_eval,
            opening,
        })
    }

    /// Verify the relaxed decider statement for a terminal accumulator
    /// instance.
    pub fn verify(
        &self,
        challenger: &mut Challenger,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
        proof: &BooleanTerminalProof<F, EF, MT>,
    ) -> Result<(), TerminalRootError> {
        self.check_instance_shape(instance)?;
        self.observe_statement(challenger, instance);

        let (r_fin, final_claim) = verify_sumcheck::<F, EF, _>(
            &proof.pesat_sumcheck,
            challenger,
            instance.eta,
            instance.beta.len(),
            3,
            "boolean-pesat",
        )
        .map_err(TerminalRootError::FinalizerSumcheck)?;
        let v = proof.message_eval;
        if Point::eval_eq(&instance.beta, r_fin.as_slice()) * v * (v - EF::ONE) != final_claim {
            return Err(TerminalRootError::FinalizerFinalClaim);
        }
        challenger.observe_algebra_element(v);

        let claims = self.claims(instance, r_fin.as_slice(), v);
        self.root
            .verify_claims(challenger, &instance.rt, &claims, &proof.opening)
    }
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    TerminalFinalizer<F, EF, MT, Challenger, DIGEST_ELEMS>
    for BooleanTerminalFinalizer<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>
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
    type Pesat = BooleanPesat<F, EF>;
    type Proof = BooleanTerminalProof<F, EF, MT>;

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

/// Prover of the degree-three sumcheck
/// `sum_c eq(beta, c) * msg[c] * (msg[c] - 1) = eta`.
///
/// Returns the proof, the challenge point `r_FIN`, the last round claim, and
/// `MLE(msg)(r_FIN)`. Fails if the sum over the message does not equal `eta`.
///
/// Public so that stand-alone Boolean-relation provers (for example the
/// independent-WHIR benchmark lane) reuse exactly the finalizer's sumcheck.
pub fn boolean_sumcheck<F, EF, Challenger>(
    beta: &[EF],
    eta: EF,
    message: &[EF],
    challenger: &mut Challenger,
) -> Result<(SumcheckProof<EF>, Vec<EF>, EF, EF), TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    let rounds = beta.len();
    let mut proof = SumcheckProof::<EF>::new();
    let mut point = Vec::with_capacity(rounds);
    let mut prefix_eq = EF::ONE;
    let mut folded = message.to_vec();
    let mut claim = eta;

    for round in 0..rounds {
        let half_len = 1usize << (rounds - round - 1);
        let suffix_eq = Poly::<EF>::new_from_point(&beta[round + 1..], prefix_eq);
        let eq_const = EF::ONE - beta[round];
        let eq_linear = beta[round].double() - EF::ONE;
        let mut coeffs = vec![EF::ZERO; 4];

        for suffix in 0..half_len {
            let lo = folded[suffix];
            let diff = folded[suffix + half_len] - lo;
            // msg(X) * (msg(X) - 1) along the round variable.
            let q0 = lo * (lo - EF::ONE);
            let q1 = diff * (lo.double() - EF::ONE);
            let q2 = diff.square();
            let weight = suffix_eq.as_slice()[suffix];
            coeffs[0] += weight * eq_const * q0;
            coeffs[1] += weight * (eq_const * q1 + eq_linear * q0);
            coeffs[2] += weight * (eq_const * q2 + eq_linear * q1);
            coeffs[3] += weight * eq_linear * q2;
        }

        if coeffs[0] + coeffs.iter().copied().sum::<EF>() != claim {
            return Err(TerminalRootError::UnsatisfiedClaim);
        }
        let challenge = observe_and_sample::<F, EF, _>(&mut proof, challenger, coeffs.clone());
        claim = coeffs
            .iter()
            .rev()
            .fold(EF::ZERO, |acc, &c| acc * challenge + c);
        point.push(challenge);
        prefix_eq *= beta[round] * challenge + (EF::ONE - beta[round]) * (EF::ONE - challenge);

        for suffix in 0..half_len {
            let lo = folded[suffix];
            folded[suffix] = lo + challenge * (folded[suffix + half_len] - lo);
        }
        folded.truncate(half_len);
    }

    Ok((proof, point, claim, folded[0]))
}
