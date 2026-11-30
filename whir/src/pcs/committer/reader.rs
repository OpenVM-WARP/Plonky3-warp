use alloc::format;
use core::fmt::Debug;
use core::ops::Deref;

use p3_challenger::{CanObserve, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_multilinear_util::point::Point;
use p3_sumcheck::constraints::statement::EqStatement;

use crate::parameters::WhirConfig;
use crate::pcs::proof::WhirProof;
use crate::pcs::verifier::errors::VerifierError;

/// Parsed commitment extracted from the verifier's transcript.
///
/// Contains the Merkle root and the OOD equality constraints
/// needed for verification.
#[derive(Debug, Clone)]
pub struct ParsedCommitment<F, D> {
    /// Merkle root of the committed evaluation table.
    pub root: D,
    /// OOD challenge points and their claimed evaluations.
    pub ood_statement: EqStatement<F>,
}

impl<F, D> ParsedCommitment<F, D>
where
    F: Field,
{
    /// Parse an initial commitment from the verifier-supplied root and transcript state.
    pub fn parse_initial<EF, MT, Challenger>(
        root: MT::Commitment,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        num_variables: usize,
        ood_samples: usize,
    ) -> Result<ParsedCommitment<EF, MT::Commitment>, VerifierError>
    where
        F: TwoAdicField,
        EF: ExtensionField<F> + TwoAdicField,
        MT: Mmcs<F>,
        Challenger:
            FieldChallenger<F> + GrindingChallenger<Witness = F> + CanObserve<MT::Commitment>,
    {
        if proof.initial_ood_answers.len() != ood_samples {
            return Err(VerifierError::InitialOodAnswerCountMismatch {
                expected: ood_samples,
                actual: proof.initial_ood_answers.len(),
            });
        }

        Self::parse_ood_answers(
            root,
            &proof.initial_ood_answers,
            challenger,
            num_variables,
            ood_samples,
        )
    }

    /// Parse a commitment for a specific round.
    ///
    /// # Errors
    ///
    /// - Round index is past the last round carried by the proof.
    /// - Round entry is present but its Merkle-root slot is empty.
    pub fn parse_with_round<EF, MT: Mmcs<F>, Challenger>(
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        num_variables: usize,
        ood_samples: usize,
        round_index: usize,
    ) -> Result<ParsedCommitment<EF, MT::Commitment>, VerifierError>
    where
        F: TwoAdicField,
        EF: ExtensionField<F> + TwoAdicField,
        Challenger:
            FieldChallenger<F> + GrindingChallenger<Witness = F> + CanObserve<MT::Commitment>,
    {
        let round_proof = proof
            .rounds
            .get(round_index)
            .ok_or(VerifierError::InvalidRoundIndex { index: round_index })?;
        let root = round_proof
            .commitment
            .clone()
            .ok_or(VerifierError::MissingRoundCommitment { round: round_index })?;
        let ood_answers = &round_proof.ood_answers;
        if ood_answers.len() != ood_samples {
            return Err(VerifierError::RoundOodAnswerCountMismatch {
                round: round_index,
                expected: ood_samples,
                actual: ood_answers.len(),
            });
        }

        Self::parse_ood_answers(root, ood_answers, challenger, num_variables, ood_samples)
    }

    fn parse_ood_answers<EF, Challenger, Comm>(
        root: Comm,
        ood_answers: &[EF],
        challenger: &mut Challenger,
        num_variables: usize,
        ood_samples: usize,
    ) -> Result<ParsedCommitment<EF, Comm>, VerifierError>
    where
        F: TwoAdicField,
        EF: ExtensionField<F> + TwoAdicField,
        Comm: Clone,
        Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F> + CanObserve<Comm>,
    {
        // Observe the Merkle root in the transcript.
        challenger.observe(root.clone());

        // Reconstruct equality constraints from OOD challenge points and answers.
        let mut ood_statement = EqStatement::initialize(num_variables);
        for i in 0..ood_samples {
            let point = challenger.sample_algebra_element();
            let point = Point::expand_from_univariate(point, num_variables);
            let eval =
                ood_answers
                    .get(i)
                    .copied()
                    .ok_or_else(|| VerifierError::MalformedProof {
                        details: format!("missing OOD answer {i} for commitment"),
                    })?;
            challenger.observe_algebra_element(eval);
            ood_statement.add_evaluated_constraint(point, eval);
        }

        Ok(ParsedCommitment {
            root,
            ood_statement,
        })
    }
}

/// Lightweight wrapper for parsing commitment data during verification.
#[derive(Debug)]
pub struct CommitmentReader<'a, EF, F, Challenger>(&'a WhirConfig<EF, F, Challenger>)
where
    F: Field,
    EF: ExtensionField<F>;

impl<'a, EF, F, Challenger> CommitmentReader<'a, EF, F, Challenger>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F>,
{
    pub const fn new(params: &'a WhirConfig<EF, F, Challenger>) -> Self {
        Self(params)
    }

    /// Parse the initial commitment from the proof and verifier transcript.
    pub fn parse_commitment<const DIGEST_ELEMS: usize, MT>(
        &self,
        commitment: &MT::Commitment,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
    ) -> Result<ParsedCommitment<EF, MT::Commitment>, VerifierError>
    where
        MT: Mmcs<F>,
        Challenger: CanObserve<MT::Commitment>,
    {
        let _ = DIGEST_ELEMS;
        ParsedCommitment::<_, MT::Commitment>::parse_initial::<EF, MT, Challenger>(
            commitment.clone(),
            proof,
            challenger,
            self.num_variables,
            self.commitment_ood_samples,
        )
    }
}

impl<EF, F, Challenger> Deref for CommitmentReader<'_, EF, F, Challenger>
where
    F: Field,
    EF: ExtensionField<F>,
{
    type Target = WhirConfig<EF, F, Challenger>;

    fn deref(&self) -> &Self::Target {
        self.0
    }
}
