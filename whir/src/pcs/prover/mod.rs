use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Deref;

use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::{ExtensionMmcs, Mmcs};
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_matrix::dense::DenseMatrix;
use p3_matrix::extension::FlatMatrixView;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_sumcheck::constraints::statement::{EqStatement, SelectStatement};
use p3_sumcheck::constraints::{Constraint, Statements};
use p3_sumcheck::layout::Layout;
use p3_sumcheck::product_polynomial::ProductPolynomial;
use p3_sumcheck::strategy::{SumcheckProver, VariableOrder};
use p3_sumcheck::{SumcheckData, extrapolate_01inf};
use tracing::instrument;

use crate::fiat_shamir::domain_separator::DomainSeparator;
use crate::parameters::WhirConfig;
use crate::pcs::committer::writer::commit_extension;
use crate::pcs::proof::{QueryOpening, WhirProof};
use crate::pcs::utils::get_challenge_stir_queries_with_samples;

/// Absorb the initial equality and select claims into the transcript.
///
/// Called by prover and verifier at the same position, right before the
/// constraint-batching challenge is sampled, so that every claimed point and
/// value (and the number of claims) is bound before the challenge is known.
///
/// Order: `|eq|`, then for each eq claim its point and value, then `|select|`,
/// then for each select claim its variable and value.
pub(crate) fn observe_initial_claims<F, EF, Challenger>(
    challenger: &mut Challenger,
    statement: &EqStatement<EF>,
    initial_select: &SelectStatement<F, EF>,
) where
    F: Field,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F>,
{
    challenger.observe_algebra_element(EF::from_usize(statement.len()));
    for (point, value) in statement.iter() {
        challenger.observe_algebra_slice(point.as_slice());
        challenger.observe_algebra_element(*value);
    }
    challenger.observe_algebra_element(EF::from_usize(initial_select.len()));
    for (var, value) in initial_select.iter() {
        challenger.observe_algebra_element(EF::from(*var));
        challenger.observe_algebra_element(*value);
    }
}

/// Per-round prover state with the Merkle authentication shapes
/// baked in for the WHIR commitment scheme.
pub type WhirExtMerkleProverData<EF, F, MT> =
    <MT as Mmcs<F>>::ProverData<FlatMatrixView<F, EF, DenseMatrix<EF>>>;

/// One initial oracle, or one shared-root group of initial oracles, together
/// with the coefficient used in a batched WHIR virtual polynomial.
pub enum WhirBatchedInitialMerkleProverData<EF, F, MT>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    MT: Mmcs<F>,
{
    Base {
        coeff: EF,
        data: <MT as Mmcs<F>>::ProverData<DenseMatrix<F>>,
    },
    Extension {
        coeff: EF,
        data: WhirExtMerkleProverData<EF, F, MT>,
    },
    SharedBase {
        coeffs: Vec<EF>,
        data: Arc<<MT as Mmcs<F>>::ProverData<DenseMatrix<F>>>,
    },
    SharedExtension {
        coeffs: Vec<EF>,
        data: Arc<<ExtensionMmcs<F, EF, MT> as Mmcs<EF>>::ProverData<DenseMatrix<EF>>>,
    },
}

enum RoundData<EF, F, MT>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    MT: Mmcs<F>,
{
    Base(<MT as Mmcs<F>>::ProverData<DenseMatrix<F>>),
    InitialExtension(WhirExtMerkleProverData<EF, F, MT>),
    BatchedInitial(Vec<WhirBatchedInitialMerkleProverData<EF, F, MT>>),
    Ext(WhirExtMerkleProverData<EF, F, MT>),
}

struct RoundState<EF, F, MT>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    MT: Mmcs<F>,
{
    sumcheck_prover: SumcheckProver<F, EF>,
    folding_randomness: Point<EF>,
    round_data: RoundData<EF, F, MT>,
}

/// WHIR prover bundling the protocol config with its FFT and commitment backends.
#[derive(Debug)]
pub struct WhirProver<EF, F, Dft, MT, Challenger, Layout>
where
    F: Field,
    EF: ExtensionField<F>,
{
    /// Derived per-protocol parameters and per-round configuration.
    pub config: WhirConfig<EF, F, Challenger>,
    /// FFT engine used to encode polynomials before each commitment.
    pub dft: Dft,
    /// Base-field Merkle commitment scheme used in the initial round.
    pub mmcs: MT,
    /// Extension-field commitment scheme used in every folded round.
    pub extension_mmcs: ExtensionMmcs<F, EF, MT>,
    /// Marker tying the prover to a specific stacked-layout binding mode.
    _marker: PhantomData<Layout>,
}

impl<EF, F, Dft, MT, Challenger, Layout> Deref for WhirProver<EF, F, Dft, MT, Challenger, Layout>
where
    F: Field,
    EF: ExtensionField<F>,
{
    type Target = WhirConfig<EF, F, Challenger>;

    fn deref(&self) -> &Self::Target {
        &self.config
    }
}

impl<EF, F, Dft, MT, Challenger, L> WhirProver<EF, F, Dft, MT, Challenger, L>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField,
    Dft: TwoAdicSubgroupDft<F>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F> + CanSampleUniformBits<F>,
    MT: Mmcs<F>,
    L: Layout<F, EF>,
{
    /// Builds a prover from a derived config, an FFT engine, and a base-field MMCS.
    pub fn new(config: WhirConfig<EF, F, Challenger>, dft: Dft, mmcs: MT) -> Self {
        let extension_mmcs = ExtensionMmcs::new(mmcs.clone());
        Self {
            config,
            dft,
            mmcs,
            extension_mmcs,
            _marker: PhantomData,
        }
    }

    /// Build the Fiat-Shamir domain separator for this protocol instance.
    pub fn add_domain_separator<const DIGEST_ELEMS: usize>(&self, ds: &mut DomainSeparator<EF, F>)
    where
        EF: TwoAdicField,
    {
        ds.commit_statement::<Challenger, DIGEST_ELEMS>(&self.config);
        ds.add_whir_proof::<Challenger, DIGEST_ELEMS>(&self.config);
    }

    /// Execute the full WHIR proving protocol for an upstream sumcheck layout.
    #[instrument(skip_all)]
    pub fn prove(
        &self,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        layout: L,
        prover_data: MT::ProverData<DenseMatrix<F>>,
    ) where
        Challenger: CanObserve<MT::Commitment>,
    {
        assert_eq!(self.round_folding_factor(0), layout.folding());
        let variable_order = L::variable_order();
        let (sumcheck_prover, folding_randomness) = layout.into_sumcheck(
            &mut proof.initial_sumcheck,
            self.starting_folding_pow_bits,
            challenger,
        );

        let mut round_state = RoundState {
            sumcheck_prover,
            folding_randomness,
            round_data: RoundData::Base(prover_data),
        };

        for round in 0..=self.n_rounds() {
            self.round(round, proof, challenger, &mut round_state, variable_order);
        }
    }

    /// Execute WHIR when the initial committed oracle is extension-field valued.
    #[instrument(skip_all)]
    pub fn prove_extension_initial(
        &self,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        poly: &Poly<EF>,
        statement: &EqStatement<EF>,
        prover_data: WhirExtMerkleProverData<EF, F, MT>,
    ) where
        Challenger: CanObserve<MT::Commitment>,
    {
        let mut round_state = self.initialize_extension_first_round_state(
            proof,
            challenger,
            poly,
            statement,
            prover_data,
        );

        for round in 0..=self.n_rounds() {
            self.round(
                round,
                proof,
                challenger,
                &mut round_state,
                VariableOrder::Prefix,
            );
        }
    }

    /// Execute WHIR when the initial committed oracle is base-field valued and
    /// its constraints are ordinary equality/select statements.
    #[instrument(skip_all)]
    pub fn prove_base_initial_with_select(
        &self,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        poly: &Poly<F>,
        statement: &EqStatement<EF>,
        initial_select: &SelectStatement<F, EF>,
        prover_data: MT::ProverData<DenseMatrix<F>>,
    ) where
        Challenger: CanObserve<MT::Commitment>,
    {
        let poly_ext = Poly::new(poly.as_slice().iter().copied().map(EF::from).collect());
        let (sumcheck_prover, folding_randomness) = self.extension_initial_sumcheck_with_select(
            &mut proof.initial_sumcheck,
            challenger,
            &poly_ext,
            statement,
            initial_select,
            self.round_folding_factor(0),
            self.starting_folding_pow_bits,
        );
        let mut round_state = RoundState {
            sumcheck_prover,
            folding_randomness,
            round_data: RoundData::Base(prover_data),
        };

        for round in 0..=self.n_rounds() {
            self.round(
                round,
                proof,
                challenger,
                &mut round_state,
                VariableOrder::Prefix,
            );
        }
    }

    /// Execute WHIR for a virtual initial oracle `g = sum_i coeff_i * f_i`.
    #[instrument(skip_all)]
    pub fn prove_batched_initial(
        &self,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        virtual_poly: &Poly<EF>,
        statement: &EqStatement<EF>,
        prover_data: Vec<WhirBatchedInitialMerkleProverData<EF, F, MT>>,
    ) where
        Challenger: CanObserve<MT::Commitment>,
    {
        let initial_select = SelectStatement::initialize(statement.num_variables());
        self.prove_batched_initial_with_select(
            proof,
            challenger,
            virtual_poly,
            statement,
            &initial_select,
            prover_data,
        );
    }

    /// Execute WHIR for a virtual initial oracle plus initial RS select claims.
    #[instrument(skip_all)]
    pub fn prove_batched_initial_with_select(
        &self,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        virtual_poly: &Poly<EF>,
        statement: &EqStatement<EF>,
        initial_select: &SelectStatement<F, EF>,
        prover_data: Vec<WhirBatchedInitialMerkleProverData<EF, F, MT>>,
    ) where
        Challenger: CanObserve<MT::Commitment>,
    {
        assert_eq!(
            statement.num_variables(),
            initial_select.num_variables(),
            "initial WHIR eq/select arity mismatch"
        );

        let (sumcheck_prover, folding_randomness) = self.extension_initial_sumcheck_with_select(
            &mut proof.initial_sumcheck,
            challenger,
            virtual_poly,
            statement,
            initial_select,
            self.round_folding_factor(0),
            self.starting_folding_pow_bits,
        );
        let mut round_state = RoundState {
            sumcheck_prover,
            folding_randomness,
            round_data: RoundData::BatchedInitial(prover_data),
        };

        for round in 0..=self.n_rounds() {
            self.round(
                round,
                proof,
                challenger,
                &mut round_state,
                VariableOrder::Prefix,
            );
        }
    }

    fn initialize_extension_first_round_state(
        &self,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        poly: &Poly<EF>,
        statement: &EqStatement<EF>,
        prover_data: WhirExtMerkleProverData<EF, F, MT>,
    ) -> RoundState<EF, F, MT> {
        let (sumcheck_prover, folding_randomness) = self.extension_initial_sumcheck(
            &mut proof.initial_sumcheck,
            challenger,
            poly,
            statement,
            self.round_folding_factor(0),
            self.starting_folding_pow_bits,
        );

        RoundState {
            sumcheck_prover,
            folding_randomness,
            round_data: RoundData::InitialExtension(prover_data),
        }
    }

    fn extension_initial_sumcheck(
        &self,
        sumcheck_data: &mut SumcheckData<F, EF>,
        challenger: &mut Challenger,
        poly: &Poly<EF>,
        statement: &EqStatement<EF>,
        folding_factor: usize,
        pow_bits: usize,
    ) -> (SumcheckProver<F, EF>, Point<EF>) {
        let initial_select = SelectStatement::initialize(statement.num_variables());
        self.extension_initial_sumcheck_with_select(
            sumcheck_data,
            challenger,
            poly,
            statement,
            &initial_select,
            folding_factor,
            pow_bits,
        )
    }

    fn extension_initial_sumcheck_with_select(
        &self,
        sumcheck_data: &mut SumcheckData<F, EF>,
        challenger: &mut Challenger,
        poly: &Poly<EF>,
        statement: &EqStatement<EF>,
        initial_select: &SelectStatement<F, EF>,
        folding_factor: usize,
        pow_bits: usize,
    ) -> (SumcheckProver<F, EF>, Point<EF>) {
        observe_initial_claims(challenger, statement, initial_select);
        let constraint = Constraint::new(
            challenger.sample_algebra_element(),
            statement.num_variables(),
            vec![
                Statements::Eq(statement.clone()),
                Statements::Select(initial_select.clone()),
            ],
        );
        self.extension_initial_sumcheck_with_constraint(
            sumcheck_data,
            challenger,
            poly,
            constraint,
            folding_factor,
            pow_bits,
        )
    }

    fn extension_initial_sumcheck_with_constraint(
        &self,
        sumcheck_data: &mut SumcheckData<F, EF>,
        challenger: &mut Challenger,
        poly: &Poly<EF>,
        constraint: Constraint<F, EF>,
        folding_factor: usize,
        pow_bits: usize,
    ) -> (SumcheckProver<F, EF>, Point<EF>) {
        assert_ne!(folding_factor, 0);
        let mut weights = Poly::zero(poly.num_variables());
        let mut sum = EF::ZERO;
        constraint.combine(&mut weights, &mut sum);

        let (c0, c_inf) =
            VariableOrder::Prefix.sumcheck_coefficients(poly.as_slice(), weights.as_slice());
        let r = sumcheck_data.observe_and_sample::<_, F>(challenger, c0, c_inf, pow_bits);

        weights.fix_prefix_var_mut(r);
        let poly = poly.fix_prefix_var(r);
        sum = extrapolate_01inf(c0, sum - c0, c_inf, r);

        let mut product =
            ProductPolynomial::<F, EF>::new_unpacked(VariableOrder::Prefix, poly, weights);
        debug_assert_eq!(product.dot_product(), sum);

        let rs = core::iter::once(r)
            .chain(
                (1..folding_factor)
                    .map(|_| product.round(sumcheck_data, challenger, &mut sum, pow_bits)),
            )
            .collect();

        (SumcheckProver::new(product, sum), Point::new(rs))
    }

    #[instrument(skip_all, fields(round_number = round_index, log_size = self.num_variables - self.total_folded_through(round_index)))]
    #[allow(clippy::too_many_lines)]
    fn round(
        &self,
        round_index: usize,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        round_state: &mut RoundState<EF, F, MT>,
        variable_order: VariableOrder,
    ) where
        Challenger: CanObserve<MT::Commitment>,
    {
        let folded_evaluations = &round_state.sumcheck_prover.evals();
        let num_variables = self.num_variables - self.total_folded_through(round_index);
        assert_eq!(num_variables, folded_evaluations.num_variables());

        if round_index == self.n_rounds() {
            return self.final_round(round_index, proof, challenger, round_state, variable_order);
        }

        let round_params = &self.round_parameters[round_index];
        let folding_factor_next = self.round_folding_factor(round_index + 1);
        let inv_rate = self.inv_rate(round_index);

        let (root, prover_data) = commit_extension(
            variable_order,
            &self.dft,
            &self.extension_mmcs,
            folded_evaluations,
            folding_factor_next,
            inv_rate,
        );

        challenger.observe(root.clone());
        proof.rounds[round_index].commitment = Some(root);

        let mut ood_statement = EqStatement::initialize(num_variables);
        let mut ood_answers = Vec::with_capacity(round_params.ood_samples);
        for _ in 0..round_params.ood_samples {
            let point =
                Point::expand_from_univariate(challenger.sample_algebra_element(), num_variables);
            let eval = round_state.sumcheck_prover.eval(&point);
            challenger.observe_algebra_element(eval);
            ood_answers.push(eval);
            ood_statement.add_evaluated_constraint(point, eval);
        }
        proof.rounds[round_index].ood_answers = ood_answers;

        if round_params.pow_bits > 0 {
            proof.rounds[round_index].pow_witness = challenger.grind(round_params.pow_bits);
        }

        challenger.sample();

        let (stir_challenges_indexes, stir_challenge_sample_indexes) =
            get_challenge_stir_queries_with_samples::<Challenger, F>(
                round_params.domain_size,
                self.round_folding_factor(round_index),
                round_params.num_queries,
                challenger,
            );
        proof.rounds[round_index].query_sample_indices = stir_challenge_sample_indexes;

        let mut stir_statement = SelectStatement::initialize(num_variables);
        let mut queries = Vec::with_capacity(stir_challenges_indexes.len());
        let query_randomness = match variable_order {
            VariableOrder::Prefix => round_state.folding_randomness.clone(),
            VariableOrder::Suffix => round_state.folding_randomness.reversed(),
        };

        self.open_round_queries(
            &round_state.round_data,
            &stir_challenges_indexes,
            &query_randomness,
            round_params.folded_domain_gen,
            &mut stir_statement,
            &mut queries,
        );

        proof.rounds[round_index].query_indices = stir_challenges_indexes;
        proof.rounds[round_index].queries = queries;

        let constraint = Constraint::new(
            challenger.sample_algebra_element(),
            ood_statement.num_variables(),
            vec![
                Statements::Eq(ood_statement),
                Statements::Select(stir_statement),
            ],
        );

        let mut sumcheck_data: SumcheckData<F, EF> = SumcheckData::default();
        let folding_randomness = round_state.sumcheck_prover.compute_sumcheck_polynomials(
            &mut sumcheck_data,
            challenger,
            folding_factor_next,
            round_params.folding_pow_bits,
            Some(constraint),
        );
        proof.set_sumcheck_data_at(sumcheck_data, round_index);

        round_state.folding_randomness = folding_randomness;
        round_state.round_data = RoundData::Ext(prover_data);
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn open_round_queries(
        &self,
        round_data: &RoundData<EF, F, MT>,
        stir_challenges_indexes: &[usize],
        query_randomness: &Point<EF>,
        folded_domain_gen: F,
        stir_statement: &mut SelectStatement<F, EF>,
        queries: &mut Vec<QueryOpening<F, EF, MT::Proof>>,
    ) {
        match round_data {
            RoundData::Base(data) => {
                for &challenge in stir_challenges_indexes {
                    let opening = self.mmcs.open_batch(challenge, data);
                    let answer = opening
                        .opened_values
                        .into_iter()
                        .next()
                        .expect("a committed batch opens at least one matrix");
                    let poly = Poly::new(answer);
                    let eval = poly.eval_base(query_randomness);
                    stir_statement
                        .add_constraint(folded_domain_gen.exp_u64(challenge as u64), eval);
                    queries.push(QueryOpening::Base {
                        values: poly.into_evals(),
                        proof: opening.opening_proof,
                    });
                }
            }
            RoundData::InitialExtension(data) | RoundData::Ext(data) => {
                for &challenge in stir_challenges_indexes {
                    let opening = self.extension_mmcs.open_batch(challenge, data);
                    let answer = opening
                        .opened_values
                        .into_iter()
                        .next()
                        .expect("a committed batch opens at least one matrix");
                    let poly = Poly::new(answer);
                    let eval = poly.eval_ext::<F>(query_randomness);
                    stir_statement
                        .add_constraint(folded_domain_gen.exp_u64(challenge as u64), eval);
                    queries.push(QueryOpening::Extension {
                        values: poly.into_evals(),
                        proof: opening.opening_proof,
                    });
                }
            }
            RoundData::BatchedInitial(data) => {
                for &challenge in stir_challenges_indexes {
                    let mut combined: Option<Vec<EF>> = None;
                    let mut openings = Vec::with_capacity(data.len());
                    for oracle in data {
                        match oracle {
                            WhirBatchedInitialMerkleProverData::Base { coeff, data } => {
                                let opening = self.mmcs.open_batch(challenge, data);
                                let answer = opening
                                    .opened_values
                                    .into_iter()
                                    .next()
                                    .expect("a committed batch opens at least one matrix");
                                accumulate_scaled_base::<F, EF>(&mut combined, *coeff, &answer);
                                openings.push(QueryOpening::Base {
                                    values: answer,
                                    proof: opening.opening_proof,
                                });
                            }
                            WhirBatchedInitialMerkleProverData::Extension { coeff, data } => {
                                let opening = self.extension_mmcs.open_batch(challenge, data);
                                let answer = opening
                                    .opened_values
                                    .into_iter()
                                    .next()
                                    .expect("a committed batch opens at least one matrix");
                                accumulate_scaled(&mut combined, *coeff, &answer);
                                openings.push(QueryOpening::Extension {
                                    values: answer,
                                    proof: opening.opening_proof,
                                });
                            }
                            WhirBatchedInitialMerkleProverData::SharedBase { coeffs, data } => {
                                let opening = self.mmcs.open_batch(challenge, data.as_ref());
                                assert_eq!(
                                    opening.opened_values.len(),
                                    coeffs.len(),
                                    "shared base opening arity mismatch"
                                );
                                for (coeff, answer) in coeffs.iter().zip(&opening.opened_values) {
                                    accumulate_scaled_base::<F, EF>(&mut combined, *coeff, answer);
                                }
                                openings.push(QueryOpening::SharedBase {
                                    values: opening.opened_values,
                                    proof: opening.opening_proof,
                                });
                            }
                            WhirBatchedInitialMerkleProverData::SharedExtension {
                                coeffs,
                                data,
                            } => {
                                let opening =
                                    self.extension_mmcs.open_batch(challenge, data.as_ref());
                                assert_eq!(
                                    opening.opened_values.len(),
                                    coeffs.len(),
                                    "shared extension opening arity mismatch"
                                );
                                for (coeff, answer) in coeffs.iter().zip(&opening.opened_values) {
                                    accumulate_scaled(&mut combined, *coeff, answer);
                                }
                                openings.push(QueryOpening::SharedExtension {
                                    values: opening.opened_values,
                                    proof: opening.opening_proof,
                                });
                            }
                        }
                    }

                    let answer = combined.unwrap_or_default();
                    let eval = Poly::new(answer).eval_ext::<F>(query_randomness);
                    stir_statement
                        .add_constraint(folded_domain_gen.exp_u64(challenge as u64), eval);
                    queries.push(QueryOpening::Batched { openings });
                }
            }
        }
    }

    #[instrument(skip_all)]
    fn final_round(
        &self,
        round_index: usize,
        proof: &mut WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
        round_state: &mut RoundState<EF, F, MT>,
        variable_order: VariableOrder,
    ) {
        challenger.observe_algebra_slice(round_state.sumcheck_prover.evals().as_slice());
        proof.final_poly = Some(round_state.sumcheck_prover.evals());

        if self.final_pow_bits > 0 {
            proof.final_pow_witness = challenger.grind(self.final_pow_bits);
        }

        let (final_challenge_indexes, final_challenge_sample_indexes) =
            get_challenge_stir_queries_with_samples::<Challenger, F>(
                self.final_round_config().domain_size,
                self.round_folding_factor(round_index),
                self.final_queries,
                challenger,
            );
        proof.final_query_indices = final_challenge_indexes.clone();
        proof.final_query_sample_indices = final_challenge_sample_indexes;

        let query_randomness = match variable_order {
            VariableOrder::Prefix => round_state.folding_randomness.clone(),
            VariableOrder::Suffix => round_state.folding_randomness.reversed(),
        };
        let mut ignored_select =
            SelectStatement::initialize(self.final_round_config().num_variables);
        self.open_round_queries(
            &round_state.round_data,
            &final_challenge_indexes,
            &query_randomness,
            self.final_round_config().folded_domain_gen,
            &mut ignored_select,
            &mut proof.final_queries,
        );

        if self.final_sumcheck_rounds > 0 {
            let mut sumcheck_data: SumcheckData<F, EF> = SumcheckData::default();
            round_state.sumcheck_prover.compute_sumcheck_polynomials(
                &mut sumcheck_data,
                challenger,
                self.final_sumcheck_rounds,
                self.final_folding_pow_bits,
                None,
            );
            proof.set_final_sumcheck_data(sumcheck_data);
        }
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
