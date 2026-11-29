use alloc::vec::Vec;
use alloc::{format, vec};
use core::fmt::Debug;
use core::ops::Deref;
use core::slice::from_ref;

use errors::VerifierError;
use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::{BatchOpeningRef, ExtensionMmcs, Mmcs};
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_matrix::Dimensions;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_sumcheck::constraints::statement::{EqStatement, SelectStatement};
use p3_sumcheck::constraints::{Constraint, Statements};
use p3_sumcheck::strategy::VariableOrder;
use p3_sumcheck::verify_final_sumcheck_rounds;
use tracing::instrument;

use super::committer::reader::ParsedCommitment;
use super::utils::get_challenge_stir_queries;
use crate::alloc::string::ToString;
use crate::parameters::{RoundConfig, WhirConfig};
use crate::pcs::proof::{QueryOpening, WhirProof};
use crate::pcs::prover::observe_initial_claims;

pub mod errors;

/// One independently committed initial oracle participating in a batched WHIR
/// proof for the virtual polynomial `sum_i coeff_i * f_i`.
#[derive(Clone, Debug)]
pub enum WhirBatchedInitialVerifierOracle<EF, D> {
    Base { coeff: EF, root: D },
    Extension { coeff: EF, root: D },
    SharedBase { coeffs: Vec<EF>, root: D },
    SharedExtension { coeffs: Vec<EF>, root: D },
}

/// Replays a WHIR opening proof against a public commitment and constraint.
#[derive(Debug)]
pub struct WhirVerifier<'a, EF, F, MT, Challenger>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    pub(crate) config: &'a WhirConfig<EF, F, Challenger>,
    pub(crate) mmcs: &'a MT,
    pub(crate) variable_order: VariableOrder,
}

impl<'a, EF, F, MT, Challenger> WhirVerifier<'a, EF, F, MT, Challenger>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    MT: Mmcs<F>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F> + CanSampleUniformBits<F>,
{
    pub const fn new(
        config: &'a WhirConfig<EF, F, Challenger>,
        mmcs: &'a MT,
        variable_order: VariableOrder,
    ) -> Self {
        Self {
            config,
            mmcs,
            variable_order,
        }
    }

    /// Verify a WHIR proof against an already-combined initial constraint.
    #[instrument(skip_all)]
    pub fn verify(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        parsed_commitment: &MT::Commitment,
        initial_constraint: Constraint<F, EF>,
        mut claimed_eval: EF,
    ) -> Result<Point<EF>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        self.verify_with_initial_constraint(
            proof,
            challenger,
            parsed_commitment.clone(),
            initial_constraint,
            &mut claimed_eval,
        )
    }

    /// Compatibility path for local deferred WHIR APIs that still build an equality statement.
    pub fn verify_eq_statement(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        parsed_commitment: &ParsedCommitment<EF, MT::Commitment>,
        mut statement: EqStatement<EF>,
    ) -> Result<Point<EF>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        statement.concatenate(&parsed_commitment.ood_statement);
        let initial_select = SelectStatement::initialize(self.num_variables);
        observe_initial_claims(challenger, &statement, &initial_select);
        let initial_constraint = Constraint::new(
            challenger.sample_algebra_element(),
            statement.num_variables(),
            vec![
                Statements::Eq(statement),
                Statements::Select(initial_select),
            ],
        );
        let mut claimed_eval = EF::ZERO;
        initial_constraint.combine_evals(&mut claimed_eval);
        self.verify_with_initial_constraint(
            proof,
            challenger,
            parsed_commitment.root.clone(),
            initial_constraint,
            &mut claimed_eval,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn verify_with_initial_constraint(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        mut prev_commitment: MT::Commitment,
        initial_constraint: Constraint<F, EF>,
        claimed_eval: &mut EF,
    ) -> Result<Point<EF>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        let expected_rounds = self.n_rounds();
        if proof.rounds.len() != expected_rounds {
            return Err(VerifierError::RoundCountMismatch {
                expected: expected_rounds,
                actual: proof.rounds.len(),
            });
        }

        let mut constraints = Vec::new();
        let mut round_folding_randomness = Vec::new();
        constraints.push(initial_constraint);

        let folding_randomness = proof.initial_sumcheck.verify_rounds(
            challenger,
            claimed_eval,
            self.round_folding_factor(0),
            self.starting_folding_pow_bits,
        )?;
        round_folding_randomness.push(folding_randomness);

        for round_index in 0..self.n_rounds() {
            let round_params = &self.round_parameters[round_index];
            let new_commitment = ParsedCommitment::<_, MT::Commitment>::parse_with_round(
                proof,
                challenger,
                round_params.num_variables,
                round_params.ood_samples,
                round_index,
            )?;

            let current_folding_randomness = round_folding_randomness
                .last()
                .ok_or(VerifierError::MissingFoldingRandomness { round: round_index })?;
            let stir_statement = self.verify_stir_challenges(
                proof,
                challenger,
                round_params,
                &prev_commitment,
                current_folding_randomness,
                round_index,
            )?;

            let constraint = Constraint::new(
                challenger.sample_algebra_element(),
                new_commitment.ood_statement.num_variables(),
                vec![
                    Statements::Eq(new_commitment.ood_statement.clone()),
                    Statements::Select(stir_statement),
                ],
            );
            constraint.combine_evals(claimed_eval);
            constraints.push(constraint);

            let folding_randomness = proof.rounds[round_index].sumcheck.verify_rounds(
                challenger,
                claimed_eval,
                self.round_folding_factor(round_index + 1),
                round_params.folding_pow_bits,
            )?;
            round_folding_randomness.push(folding_randomness);

            prev_commitment = new_commitment.root;
        }

        let final_evaluations = proof
            .final_poly
            .as_ref()
            .ok_or(VerifierError::MissingFinalPoly)?;
        let final_round_config = self.final_round_config();
        let expected_final_poly_len = 1usize << final_round_config.num_variables;
        let actual_final_poly_len = final_evaluations.num_evals();
        if actual_final_poly_len != expected_final_poly_len {
            return Err(VerifierError::FinalPolyLengthMismatch {
                expected: expected_final_poly_len,
                actual: actual_final_poly_len,
            });
        }
        challenger.observe_algebra_slice(final_evaluations.as_slice());

        let final_round_folding_randomness =
            round_folding_randomness
                .last()
                .ok_or(VerifierError::MissingFoldingRandomness {
                    round: self.n_rounds(),
                })?;
        let stir_statement = self.verify_stir_challenges(
            proof,
            challenger,
            &final_round_config,
            &prev_commitment,
            final_round_folding_randomness,
            self.n_rounds(),
        )?;

        stir_statement
            .verify(final_evaluations)
            .then_some(())
            .ok_or_else(|| VerifierError::StirChallengeFailed {
                challenge_id: 0,
                details: "STIR constraint verification failed on final polynomial".to_string(),
            })?;

        let final_sumcheck_randomness = verify_final_sumcheck_rounds(
            proof.final_sumcheck.as_ref(),
            challenger,
            claimed_eval,
            self.final_sumcheck_rounds,
            self.final_folding_pow_bits,
        )?;
        round_folding_randomness.push(final_sumcheck_randomness.clone());

        let folding_randomness = Point::new(
            round_folding_randomness
                .into_iter()
                .flat_map(IntoIterator::into_iter)
                .collect(),
        );

        let evaluation_of_weights = self
            .variable_order
            .eval_constraints_poly(&constraints, &folding_randomness);
        let final_value = match self.variable_order {
            VariableOrder::Prefix => final_evaluations.eval_ext::<F>(&final_sumcheck_randomness),
            VariableOrder::Suffix => {
                final_evaluations.eval_ext::<F>(&final_sumcheck_randomness.reversed())
            }
        };
        if *claimed_eval != evaluation_of_weights * final_value {
            return Err(VerifierError::SumcheckFailed {
                round: self.final_sumcheck_rounds,
                expected: (evaluation_of_weights * final_value).to_string(),
                actual: claimed_eval.to_string(),
            });
        }

        Ok(folding_randomness)
    }

    /// Verify a WHIR proof whose initial oracle is a virtual linear combination.
    #[instrument(skip_all)]
    pub fn verify_batched_initial(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        initial_oracles: &[WhirBatchedInitialVerifierOracle<EF, MT::Commitment>],
        statement: EqStatement<EF>,
    ) -> Result<Point<EF>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        let initial_select = SelectStatement::initialize(statement.num_variables());
        self.verify_batched_initial_with_select(
            proof,
            challenger,
            initial_oracles,
            statement,
            initial_select,
        )
    }

    /// Verify a batched initial oracle plus initial RS select claims.
    #[instrument(skip_all)]
    #[allow(clippy::too_many_lines)]
    pub fn verify_batched_initial_with_select(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        initial_oracles: &[WhirBatchedInitialVerifierOracle<EF, MT::Commitment>],
        mut statement: EqStatement<EF>,
        initial_select: SelectStatement<F, EF>,
    ) -> Result<Point<EF>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        if initial_oracles.is_empty() {
            return Err(VerifierError::MalformedProof {
                details: "batched initial oracle list is empty".to_string(),
            });
        }
        if statement.num_variables() != initial_select.num_variables() {
            return Err(VerifierError::MalformedProof {
                details: format!(
                    "initial select arity {} does not match eq statement arity {}",
                    initial_select.num_variables(),
                    statement.num_variables()
                ),
            });
        }

        if proof.initial_ood_answers.len() != self.commitment_ood_samples {
            return Err(VerifierError::InitialOodAnswerCountMismatch {
                expected: self.commitment_ood_samples,
                actual: proof.initial_ood_answers.len(),
            });
        }

        let mut initial_ood_statement = EqStatement::initialize(self.num_variables);
        for oracle in initial_oracles {
            match oracle {
                WhirBatchedInitialVerifierOracle::Base { root, .. }
                | WhirBatchedInitialVerifierOracle::Extension { root, .. }
                | WhirBatchedInitialVerifierOracle::SharedBase { root, .. }
                | WhirBatchedInitialVerifierOracle::SharedExtension { root, .. } => {
                    challenger.observe(root.clone());
                }
            }
        }
        for i in 0..self.commitment_ood_samples {
            let point = Point::expand_from_univariate(
                challenger.sample_algebra_element(),
                self.num_variables,
            );
            let eval = proof.initial_ood_answers[i];
            challenger.observe_algebra_element(eval);
            initial_ood_statement.add_evaluated_constraint(point, eval);
        }

        statement.concatenate(&initial_ood_statement);
        observe_initial_claims(challenger, &statement, &initial_select);
        let initial_constraint = Constraint::new(
            challenger.sample_algebra_element(),
            statement.num_variables(),
            vec![
                Statements::Eq(statement),
                Statements::Select(initial_select),
            ],
        );
        let mut claimed_eval = EF::ZERO;
        initial_constraint.combine_evals(&mut claimed_eval);

        self.verify_batched_with_initial_constraint(
            proof,
            challenger,
            initial_oracles,
            initial_constraint,
            &mut claimed_eval,
        )
    }

    #[allow(clippy::too_many_lines)]
    fn verify_batched_with_initial_constraint(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        initial_oracles: &[WhirBatchedInitialVerifierOracle<EF, MT::Commitment>],
        initial_constraint: Constraint<F, EF>,
        claimed_eval: &mut EF,
    ) -> Result<Point<EF>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        let expected_rounds = self.n_rounds();
        if proof.rounds.len() != expected_rounds {
            return Err(VerifierError::RoundCountMismatch {
                expected: expected_rounds,
                actual: proof.rounds.len(),
            });
        }

        let mut constraints = vec![initial_constraint];
        let mut round_folding_randomness = Vec::new();
        let folding_randomness = proof.initial_sumcheck.verify_rounds(
            challenger,
            claimed_eval,
            self.round_folding_factor(0),
            self.starting_folding_pow_bits,
        )?;
        round_folding_randomness.push(folding_randomness);

        let mut prev_commitment = None;
        for round_index in 0..self.n_rounds() {
            let round_params = &self.round_parameters[round_index];
            let new_commitment = ParsedCommitment::<_, MT::Commitment>::parse_with_round(
                proof,
                challenger,
                round_params.num_variables,
                round_params.ood_samples,
                round_index,
            )?;
            let folding_randomness = round_folding_randomness
                .last()
                .ok_or(VerifierError::MissingFoldingRandomness { round: round_index })?;

            let stir_statement = if round_index == 0 {
                self.verify_batched_stir_challenges(
                    proof,
                    challenger,
                    round_params,
                    initial_oracles,
                    folding_randomness,
                    round_index,
                )?
            } else {
                let prev_commitment =
                    prev_commitment
                        .as_ref()
                        .ok_or_else(|| VerifierError::MalformedProof {
                            details: "missing previous commitment for STIR round".to_string(),
                        })?;
                self.verify_stir_challenges(
                    proof,
                    challenger,
                    round_params,
                    prev_commitment,
                    folding_randomness,
                    round_index,
                )?
            };

            let constraint = Constraint::new(
                challenger.sample_algebra_element(),
                new_commitment.ood_statement.num_variables(),
                vec![
                    Statements::Eq(new_commitment.ood_statement.clone()),
                    Statements::Select(stir_statement),
                ],
            );
            constraint.combine_evals(claimed_eval);
            constraints.push(constraint);

            let folding_randomness = proof.rounds[round_index].sumcheck.verify_rounds(
                challenger,
                claimed_eval,
                self.round_folding_factor(round_index + 1),
                round_params.folding_pow_bits,
            )?;
            round_folding_randomness.push(folding_randomness);
            prev_commitment = Some(new_commitment.root);
        }

        let final_evaluations = proof
            .final_poly
            .as_ref()
            .ok_or(VerifierError::MissingFinalPoly)?;
        // Same bound as the single-root verifier: a longer final polynomial
        // would let extra high coefficients satisfy the final select
        // constraints while the sumcheck check reads only a prefix.
        let expected_final_poly_len = 1usize << self.final_round_config().num_variables;
        let actual_final_poly_len = final_evaluations.num_evals();
        if actual_final_poly_len != expected_final_poly_len {
            return Err(VerifierError::FinalPolyLengthMismatch {
                expected: expected_final_poly_len,
                actual: actual_final_poly_len,
            });
        }
        challenger.observe_algebra_slice(final_evaluations.as_slice());
        let folding_randomness =
            round_folding_randomness
                .last()
                .ok_or(VerifierError::MissingFoldingRandomness {
                    round: self.n_rounds(),
                })?;

        let stir_statement = if self.n_rounds() == 0 {
            self.verify_batched_stir_challenges(
                proof,
                challenger,
                &self.final_round_config(),
                initial_oracles,
                folding_randomness,
                self.n_rounds(),
            )?
        } else {
            let prev_commitment =
                prev_commitment
                    .as_ref()
                    .ok_or_else(|| VerifierError::MalformedProof {
                        details: "missing previous commitment for final STIR round".to_string(),
                    })?;
            self.verify_stir_challenges(
                proof,
                challenger,
                &self.final_round_config(),
                prev_commitment,
                folding_randomness,
                self.n_rounds(),
            )?
        };

        stir_statement
            .verify(final_evaluations)
            .then_some(())
            .ok_or_else(|| VerifierError::StirChallengeFailed {
                challenge_id: 0,
                details: "STIR constraint verification failed on final polynomial".to_string(),
            })?;

        let final_sumcheck_randomness = verify_final_sumcheck_rounds(
            proof.final_sumcheck.as_ref(),
            challenger,
            claimed_eval,
            self.final_sumcheck_rounds,
            self.final_folding_pow_bits,
        )?;
        round_folding_randomness.push(final_sumcheck_randomness.clone());

        let folding_randomness = Point::new(
            round_folding_randomness
                .into_iter()
                .flat_map(IntoIterator::into_iter)
                .collect(),
        );
        let evaluation_of_weights = self
            .variable_order
            .eval_constraints_poly(&constraints, &folding_randomness);
        let final_value = match self.variable_order {
            VariableOrder::Prefix => final_evaluations.eval_ext::<F>(&final_sumcheck_randomness),
            VariableOrder::Suffix => {
                final_evaluations.eval_ext::<F>(&final_sumcheck_randomness.reversed())
            }
        };
        if *claimed_eval != evaluation_of_weights * final_value {
            return Err(VerifierError::SumcheckFailed {
                round: self.final_sumcheck_rounds,
                expected: (evaluation_of_weights * final_value).to_string(),
                actual: claimed_eval.to_string(),
            });
        }

        Ok(folding_randomness)
    }

    fn verify_stir_challenges(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        params: &RoundConfig<F>,
        commitment: &MT::Commitment,
        folding_randomness: &Point<EF>,
        round_index: usize,
    ) -> Result<SelectStatement<F, EF>, VerifierError> {
        let pow_witness = if round_index < self.n_rounds() {
            proof
                .get_pow_after_commitment(round_index)
                .ok_or(VerifierError::InvalidRoundIndex { index: round_index })?
        } else {
            proof.final_pow_witness
        };
        if params.pow_bits > 0 && !challenger.check_witness(params.pow_bits, pow_witness) {
            return Err(VerifierError::InvalidPowWitness);
        }

        if round_index < self.n_rounds() {
            challenger.sample();
        }

        let stir_challenges_indexes = get_challenge_stir_queries::<Challenger, F>(
            params.domain_size,
            params.folding_factor,
            params.num_queries,
            challenger,
        );

        let dimensions = vec![Dimensions {
            height: params.domain_size >> params.folding_factor,
            width: 1 << params.folding_factor,
        }];
        let answers = self.verify_merkle_proof(
            proof,
            commitment,
            &stir_challenges_indexes,
            &dimensions,
            round_index,
        )?;
        let query_randomness = match self.variable_order {
            VariableOrder::Prefix => folding_randomness.clone(),
            VariableOrder::Suffix => folding_randomness.reversed(),
        };

        let folds = answers
            .into_iter()
            .map(|answer| {
                // Reject a malformed answer instead of letting `Poly` panic.
                if answer.len() != 1 << query_randomness.num_variables() {
                    return Err(VerifierError::MalformedProof {
                        details: "opened row width does not match the folding factor".to_string(),
                    });
                }
                Ok(Poly::new(answer).eval_ext::<F>(&query_randomness))
            })
            .collect::<Result<Vec<_>, VerifierError>>()?;
        let stir_constraints = stir_challenges_indexes
            .iter()
            .map(|&index| params.folded_domain_gen.exp_u64(index as u64))
            .collect();

        Ok(SelectStatement::new(
            params.num_variables,
            stir_constraints,
            folds,
        ))
    }

    fn verify_batched_stir_challenges(
        &self,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        params: &RoundConfig<F>,
        initial_oracles: &[WhirBatchedInitialVerifierOracle<EF, MT::Commitment>],
        folding_randomness: &Point<EF>,
        round_index: usize,
    ) -> Result<SelectStatement<F, EF>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        let pow_witness = if round_index < self.n_rounds() {
            proof
                .get_pow_after_commitment(round_index)
                .ok_or(VerifierError::InvalidRoundIndex { index: round_index })?
        } else {
            proof.final_pow_witness
        };
        if params.pow_bits > 0 && !challenger.check_witness(params.pow_bits, pow_witness) {
            return Err(VerifierError::InvalidPowWitness);
        }

        if round_index < self.n_rounds() {
            challenger.sample();
        }

        let stir_challenges_indexes = get_challenge_stir_queries::<Challenger, F>(
            params.domain_size,
            params.folding_factor,
            params.num_queries,
            challenger,
        );

        let dimensions = vec![Dimensions {
            height: params.domain_size >> params.folding_factor,
            width: 1 << params.folding_factor,
        }];
        let answers = self.verify_batched_merkle_proof(
            proof,
            initial_oracles,
            &stir_challenges_indexes,
            &dimensions,
            round_index,
        )?;
        let query_randomness = match self.variable_order {
            VariableOrder::Prefix => folding_randomness.clone(),
            VariableOrder::Suffix => folding_randomness.reversed(),
        };

        let folds = answers
            .into_iter()
            .map(|answer| {
                // Reject a malformed answer instead of letting `Poly` panic.
                if answer.len() != 1 << query_randomness.num_variables() {
                    return Err(VerifierError::MalformedProof {
                        details: "opened row width does not match the folding factor".to_string(),
                    });
                }
                Ok(Poly::new(answer).eval_ext::<F>(&query_randomness))
            })
            .collect::<Result<Vec<_>, VerifierError>>()?;
        let stir_constraints = stir_challenges_indexes
            .iter()
            .map(|&index| params.folded_domain_gen.exp_u64(index as u64))
            .collect();

        Ok(SelectStatement::new(
            params.num_variables,
            stir_constraints,
            folds,
        ))
    }

    fn verify_merkle_proof(
        &self,
        proof: &WhirProof<F, EF, MT>,
        root: &MT::Commitment,
        indices: &[usize],
        dimensions: &[Dimensions],
        round_index: usize,
    ) -> Result<Vec<Vec<EF>>, VerifierError> {
        let extension_mmcs = ExtensionMmcs::<F, EF, _>::new(self.mmcs);

        let queries = if round_index == self.n_rounds() {
            &proof.final_queries
        } else {
            &proof
                .rounds
                .get(round_index)
                .ok_or_else(|| VerifierError::MerkleProofInvalid {
                    position: 0,
                    reason: format!("Round {round_index} not found in proof"),
                })?
                .queries
        };

        if queries.len() != indices.len() {
            return Err(VerifierError::StirQueryCountMismatch {
                round_index,
                expected: indices.len(),
                actual: queries.len(),
            });
        }

        let mut results = Vec::with_capacity(indices.len());
        for (&index, query) in indices.iter().zip(queries.iter()) {
            let values_ef = match query {
                QueryOpening::Base { values, proof } => {
                    self.mmcs
                        .verify_batch(
                            root,
                            dimensions,
                            index,
                            BatchOpeningRef {
                                opened_values: from_ref(values),
                                opening_proof: proof,
                            },
                        )
                        .map_err(|_| VerifierError::MerkleProofInvalid {
                            position: index,
                            reason: "Base field Merkle proof verification failed".to_string(),
                        })?;
                    values.iter().map(|&f| f.into()).collect()
                }
                QueryOpening::Extension { values, proof } => {
                    extension_mmcs
                        .verify_batch(
                            root,
                            dimensions,
                            index,
                            BatchOpeningRef {
                                opened_values: from_ref(values),
                                opening_proof: proof,
                            },
                        )
                        .map_err(|_| VerifierError::MerkleProofInvalid {
                            position: index,
                            reason: "Extension field Merkle proof verification failed".to_string(),
                        })?;
                    values.clone()
                }
                QueryOpening::Batched { .. } => {
                    return Err(VerifierError::MerkleProofInvalid {
                        position: index,
                        reason: "unexpected batched Merkle opening for single-root verifier"
                            .to_string(),
                    });
                }
                QueryOpening::SharedBase { .. } => {
                    return Err(VerifierError::MerkleProofInvalid {
                        position: index,
                        reason: "unexpected shared-base Merkle opening for single-root verifier"
                            .to_string(),
                    });
                }
                QueryOpening::SharedExtension { .. } => {
                    return Err(VerifierError::MerkleProofInvalid {
                        position: index,
                        reason:
                            "unexpected shared-extension Merkle opening for single-root verifier"
                                .to_string(),
                    });
                }
            };
            results.push(values_ef);
        }

        Ok(results)
    }

    fn verify_batched_merkle_proof(
        &self,
        proof: &WhirProof<F, EF, MT>,
        initial_oracles: &[WhirBatchedInitialVerifierOracle<EF, MT::Commitment>],
        indices: &[usize],
        dimensions: &[Dimensions],
        round_index: usize,
    ) -> Result<Vec<Vec<EF>>, VerifierError> {
        let extension_mmcs = ExtensionMmcs::<F, EF, _>::new(self.mmcs);
        let queries = if round_index == self.n_rounds() {
            &proof.final_queries
        } else {
            &proof
                .rounds
                .get(round_index)
                .ok_or_else(|| VerifierError::MerkleProofInvalid {
                    position: 0,
                    reason: format!("Round {round_index} not found in proof"),
                })?
                .queries
        };

        if queries.len() != indices.len() {
            return Err(VerifierError::StirQueryCountMismatch {
                round_index,
                expected: indices.len(),
                actual: queries.len(),
            });
        }

        let mut results = Vec::with_capacity(indices.len());
        for (&index, query) in indices.iter().zip(queries.iter()) {
            let QueryOpening::Batched { openings } = query else {
                return Err(VerifierError::MerkleProofInvalid {
                    position: index,
                    reason: "expected batched initial Merkle opening".to_string(),
                });
            };
            if openings.len() != initial_oracles.len() {
                return Err(VerifierError::MerkleProofInvalid {
                    position: index,
                    reason: "batched opening arity mismatch".to_string(),
                });
            }

            let mut combined: Option<Vec<EF>> = None;
            for (oracle, opening) in initial_oracles.iter().zip(openings.iter()) {
                match (oracle, opening) {
                    (
                        WhirBatchedInitialVerifierOracle::Base { coeff, root },
                        QueryOpening::Base { values, proof },
                    ) => {
                        self.mmcs
                            .verify_batch(
                                root,
                                dimensions,
                                index,
                                BatchOpeningRef {
                                    opened_values: from_ref(values),
                                    opening_proof: proof,
                                },
                            )
                            .map_err(|_| VerifierError::MerkleProofInvalid {
                                position: index,
                                reason: "base batched Merkle proof failed".to_string(),
                            })?;
                        accumulate_scaled_base::<F, EF>(&mut combined, *coeff, values);
                    }
                    (
                        WhirBatchedInitialVerifierOracle::Extension { coeff, root },
                        QueryOpening::Extension { values, proof },
                    ) => {
                        extension_mmcs
                            .verify_batch(
                                root,
                                dimensions,
                                index,
                                BatchOpeningRef {
                                    opened_values: from_ref(values),
                                    opening_proof: proof,
                                },
                            )
                            .map_err(|_| VerifierError::MerkleProofInvalid {
                                position: index,
                                reason: "extension batched Merkle proof failed".to_string(),
                            })?;
                        accumulate_scaled(&mut combined, *coeff, values);
                    }
                    (
                        WhirBatchedInitialVerifierOracle::SharedBase { coeffs, root },
                        QueryOpening::SharedBase { values, proof },
                    ) => {
                        if values.len() != coeffs.len() {
                            return Err(VerifierError::MerkleProofInvalid {
                                position: index,
                                reason: "shared base opening arity mismatch".to_string(),
                            });
                        }
                        let shared_dimensions = vec![dimensions[0]; values.len()];
                        self.mmcs
                            .verify_batch(
                                root,
                                &shared_dimensions,
                                index,
                                BatchOpeningRef {
                                    opened_values: values,
                                    opening_proof: proof,
                                },
                            )
                            .map_err(|_| VerifierError::MerkleProofInvalid {
                                position: index,
                                reason: "shared base Merkle proof failed".to_string(),
                            })?;
                        for (coeff, values) in coeffs.iter().zip(values.iter()) {
                            accumulate_scaled_base::<F, EF>(&mut combined, *coeff, values);
                        }
                    }
                    (
                        WhirBatchedInitialVerifierOracle::SharedExtension { coeffs, root },
                        QueryOpening::SharedExtension { values, proof },
                    ) => {
                        if values.len() != coeffs.len() {
                            return Err(VerifierError::MerkleProofInvalid {
                                position: index,
                                reason: "shared extension opening arity mismatch".to_string(),
                            });
                        }
                        let shared_dimensions = vec![dimensions[0]; values.len()];
                        extension_mmcs
                            .verify_batch(
                                root,
                                &shared_dimensions,
                                index,
                                BatchOpeningRef {
                                    opened_values: values,
                                    opening_proof: proof,
                                },
                            )
                            .map_err(|_| VerifierError::MerkleProofInvalid {
                                position: index,
                                reason: "shared extension Merkle proof failed".to_string(),
                            })?;
                        for (coeff, values) in coeffs.iter().zip(values.iter()) {
                            accumulate_scaled(&mut combined, *coeff, values);
                        }
                    }
                    _ => {
                        return Err(VerifierError::MerkleProofInvalid {
                            position: index,
                            reason: "batched opening field mismatch".to_string(),
                        });
                    }
                }
            }
            results.push(combined.unwrap_or_default());
        }

        Ok(results)
    }
}

impl<EF, F, MT, Challenger> Deref for WhirVerifier<'_, EF, F, MT, Challenger>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    type Target = WhirConfig<EF, F, Challenger>;

    fn deref(&self) -> &Self::Target {
        self.config
    }
}

fn accumulate_scaled<EF: Field>(acc: &mut Option<Vec<EF>>, coeff: EF, values: &[EF]) {
    match acc {
        Some(acc) => {
            for (slot, &value) in acc.iter_mut().zip(values) {
                *slot += coeff * value;
            }
        }
        None => {
            *acc = Some(values.iter().map(|&value| coeff * value).collect());
        }
    }
}

fn accumulate_scaled_base<F, EF>(acc: &mut Option<Vec<EF>>, coeff: EF, values: &[F])
where
    F: Field,
    EF: ExtensionField<F>,
{
    match acc {
        Some(acc) => {
            for (slot, &value) in acc.iter_mut().zip(values) {
                *slot += coeff * EF::from(value);
            }
        }
        None => {
            *acc = Some(
                values
                    .iter()
                    .map(|&value| coeff * EF::from(value))
                    .collect(),
            );
        }
    }
}
