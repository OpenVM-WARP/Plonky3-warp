//! Adapter implementing the multilinear PCS trait for the WHIR protocol.

use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;

use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::{BatchOpeningRef, ExtensionMmcs, Mmcs, MultilinearOpenedValues, MultilinearPcs};
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_matrix::dense::{DenseMatrix, RowMajorMatrix, RowMajorMatrixView};
use p3_matrix::{Dimensions, Matrix};
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_sumcheck::OpeningProtocol;
use p3_sumcheck::constraints::statement::{
    EqStatement, LinearSigmaOpeningClaim, LinearSigmaReductionError, LinearSigmaReductionProof,
    LinearSigmaStatement, SelectStatement,
};
use p3_sumcheck::layout::{Layout, Verifier, Witness};
use p3_sumcheck::strategy::VariableOrder;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::committer::reader::{CommitmentReader, ParsedCommitment};
use super::proof::{PcsProof, WhirProof};
use super::prover::{WhirBatchedInitialMerkleProverData, WhirProver};
use super::verifier::errors::VerifierError;
use super::verifier::{WhirBatchedInitialVerifierOracle, WhirVerifier};
use crate::fiat_shamir::domain_separator::DomainSeparator;
use crate::parameters::{ProtocolParameters, SumcheckStrategy, WhirConfig};

/// WHIR-based multilinear polynomial commitment scheme retained for local WARP APIs.
#[derive(Debug)]
pub struct WhirPcs<EF, F, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    /// Full protocol configuration derived from the parameters.
    config: WhirConfig<EF, F, Challenger>,
    /// Raw parameters kept around for compatibility/debug display.
    protocol_params: ProtocolParameters,
    /// Base-field Merkle commitment scheme used by WHIR.
    mmcs: MT,
    /// DFT backend for Reed-Solomon encoding.
    dft: Dft,
    /// Legacy selector retained for local constructor compatibility.
    sumcheck_strategy: SumcheckStrategy,
    _marker: PhantomData<EF>,
}

#[derive(Clone)]
struct InitialStatement<F, EF>
where
    F: Field,
    EF: ExtensionField<F>,
{
    poly: Poly<F>,
    eq_statement: EqStatement<EF>,
}

impl<F, EF> InitialStatement<F, EF>
where
    F: Field,
    EF: ExtensionField<F>,
{
    fn new(poly: Poly<F>) -> Self {
        let eq_statement = EqStatement::initialize(poly.num_variables());
        Self { poly, eq_statement }
    }

    fn evaluate(&mut self, point: &Point<EF>) -> EF {
        let eval = self.poly.eval_base(point);
        self.eq_statement
            .add_evaluated_constraint(point.clone(), eval);
        eval
    }

    fn normalize(&self) -> EqStatement<EF> {
        self.eq_statement.clone()
    }
}

/// Prover-side handoff between the commit and open phases of the PCS.
///
/// # Lifecycle
///
/// - Built by the commit phase alongside the public commitment.
/// - Stored by the caller while the public transcript advances.
/// - Consumed by the opening phase; never reused afterwards.
pub struct WhirProverData<F, EF, MT, L>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    L: Layout<F, EF>,
{
    /// Layout-mode prover holding the per-table opening claims accumulator.
    pub layout: L,
    /// Merkle prover data behind the initial commitment; reused to open STIR queries.
    pub merkle_data: MT::ProverData<DenseMatrix<F>>,
    /// Marker tying the data to its extension field; carries no runtime state.
    _marker: PhantomData<EF>,
}

/// Prover-side data produced by commit, consumed by open.
pub struct WhirPcsProverData<F, EF, MT, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    /// Merkle tree produced during commitment; used to open query positions.
    merkle_data: MT::ProverData<DenseMatrix<F>>,
    /// Statement carrying the polynomial and all equality constraints
    /// (both user-supplied evaluation claims and OOD challenge points).
    statement: InitialStatement<F, EF>,
    /// Proof structure with the initial commitment and OOD answers filled in.
    /// The proving phase fills the remaining round data.
    proof: WhirProof<F, EF, MT>,
    /// Evaluation values computed during commit, indexed per polynomial.
    opened_values: MultilinearOpenedValues<EF>,
}

/// Prover-side data for a WHIR commitment whose opening points are not known
/// when the commitment is created.
///
/// This keeps the scalar WHIR commitment phase separate from the later
/// constrained-RS proving phase. Accumulation protocols use this shape when
/// Fiat-Shamir challenges determine openings after an oracle has already been
/// bound.
#[derive(Clone)]
pub struct WhirDeferredProverData<F, EF, MT, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    /// Merkle tree produced during commitment; reused by the opening proof.
    merkle_data: MT::ProverData<DenseMatrix<F>>,
    /// Public initial commitment root supplied separately from the rootless WHIR proof.
    commitment: MT::Commitment,
    /// Statement carrying the committed polynomial and OOD constraints.
    statement: InitialStatement<F, EF>,
    /// Proof structure with the initial OOD answers filled in.
    proof: WhirProof<F, EF, MT>,
}

/// Prover-side data for a deferred WHIR commitment to an extension-field
/// initial oracle.
pub struct WhirExtensionDeferredProverData<F, EF, MT, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    /// Merkle tree produced during commitment via `ExtensionMmcs`.
    merkle_data: <ExtensionMmcs<F, EF, MT> as Mmcs<EF>>::ProverData<DenseMatrix<EF>>,
    /// Public initial commitment root supplied separately from the rootless WHIR proof.
    commitment: MT::Commitment,
    /// Extension-field polynomial committed in the initial WHIR round.
    poly: Poly<EF>,
    /// OOD constraints sampled and bound during commitment.
    ood_statement: EqStatement<EF>,
    /// Proof structure with the initial commitment and OOD answers filled in.
    proof: WhirProof<F, EF, MT>,
}

/// Prover-side data for one shared base-field root that commits several
/// initial polynomials as an MMCS matrix batch.
pub struct WhirSharedBaseDeferredProverData<F, EF, MT, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    /// Merkle tree produced by committing all initial matrices under one root.
    merkle_data: Arc<MT::ProverData<DenseMatrix<F>>>,
    /// Polynomials committed under the shared root, in matrix-batch order.
    polys: Vec<Poly<F>>,
    /// Shared commitment root.
    commitment: MT::Commitment,
    _phantom: core::marker::PhantomData<EF>,
}

/// Prover-side data for one shared extension-field root that commits several
/// initial polynomials as an MMCS matrix batch.
pub struct WhirSharedExtensionDeferredProverData<F, EF, MT, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    /// Merkle tree produced by committing all extension initial matrices under one root.
    merkle_data: Arc<<ExtensionMmcs<F, EF, MT> as Mmcs<EF>>::ProverData<DenseMatrix<EF>>>,
    /// Extension polynomials committed under the shared root, in matrix-batch order.
    polys: Vec<Poly<EF>>,
    /// Shared commitment root.
    commitment: MT::Commitment,
}

impl<F, EF, MT, const DIGEST_ELEMS: usize> Clone
    for WhirSharedBaseDeferredProverData<F, EF, MT, DIGEST_ELEMS>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    fn clone(&self) -> Self {
        Self {
            merkle_data: self.merkle_data.clone(),
            polys: self.polys.clone(),
            commitment: self.commitment.clone(),
            _phantom: core::marker::PhantomData,
        }
    }
}

impl<F, EF, MT, const DIGEST_ELEMS: usize> Clone
    for WhirSharedExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    fn clone(&self) -> Self {
        Self {
            merkle_data: self.merkle_data.clone(),
            polys: self.polys.clone(),
            commitment: self.commitment.clone(),
        }
    }
}

impl<F, EF, MT, const DIGEST_ELEMS: usize> Clone
    for WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    <ExtensionMmcs<F, EF, MT> as Mmcs<EF>>::ProverData<DenseMatrix<EF>>: Clone,
{
    fn clone(&self) -> Self {
        Self {
            merkle_data: self.merkle_data.clone(),
            commitment: self.commitment.clone(),
            poly: self.poly.clone(),
            ood_statement: self.ood_statement.clone(),
            proof: self.proof.clone(),
        }
    }
}

/// A base-field initial WHIR oracle after applying WHIR's Reed-Solomon
/// encoding layout.
///
/// This object is intentionally opaque: it carries both the original
/// multilinear message polynomial and the encoded initial oracle matrix, and it
/// can only be constructed by [`WhirPcs`]. Consumers pass it back to WHIR
/// commitment methods to guarantee that the committed oracle is the exact RS
/// encoding of the polynomial used by the WHIR sumcheck statement.
pub struct WhirEncodedBaseOracle<F>
where
    F: Field,
{
    poly: Poly<F>,
    matrix: DenseMatrix<F>,
}

impl<F> WhirEncodedBaseOracle<F>
where
    F: Field,
{
    /// The original Boolean-hypercube evaluations before WHIR encoding.
    pub fn message_evaluations(&self) -> &[F] {
        self.poly.as_slice()
    }

    /// The initial Reed-Solomon oracle matrix committed by WHIR.
    pub fn encoded_matrix(&self) -> &DenseMatrix<F> {
        &self.matrix
    }
}

/// An extension-field initial WHIR oracle after applying WHIR's Reed-Solomon
/// encoding layout.
pub struct WhirEncodedExtensionOracle<EF>
where
    EF: Field,
{
    poly: Poly<EF>,
    matrix: DenseMatrix<EF>,
}

impl<EF> WhirEncodedExtensionOracle<EF>
where
    EF: Field,
{
    /// The original Boolean-hypercube evaluations before WHIR encoding.
    pub fn message_evaluations(&self) -> &[EF] {
        self.poly.as_slice()
    }

    /// The initial Reed-Solomon oracle matrix committed by WHIR.
    pub fn encoded_matrix(&self) -> &DenseMatrix<EF> {
        &self.matrix
    }
}

/// WHIR proof that a committed oracle satisfies a linear Sigma statement.
///
/// The reduction first turns the linear claim into the residual query of a
/// one-round linear-Sigma IOP. In the Construction 7.4 view, the residual
/// value is checked by the polynomial-IOP verifier through answer arrays, and
/// the WHIR proof binds those answers to the same Merkle commitment through
/// WHIR's ordinary virtual-combination and constrained-RS proximity checks.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: Serialize + Send + Sync + Clone, EF: Serialize, MT::Commitment: Serialize, MT::Proof: Serialize",
    deserialize = "F: Deserialize<'de> + Send + Sync + Clone, EF: Deserialize<'de>, MT::Commitment: Deserialize<'de>, MT::Proof: Deserialize<'de>"
))]
pub struct WhirLinearSigmaProof<F: Send + Sync + Clone, EF, MT: Mmcs<F>> {
    /// Linear Sigma sumcheck reducing the public statement to one residual
    /// query.
    pub reduction: LinearSigmaReductionProof<F, EF>,
    /// WHIR proof binding the residual query to the committed oracle.
    pub opening: WhirProof<F, EF, MT>,
}

/// Errors from the WHIR-backed linear Sigma proof.
#[derive(Error, Debug)]
pub enum WhirLinearSigmaError {
    /// The linear Sigma reduction failed.
    #[error(transparent)]
    Reduction(#[from] LinearSigmaReductionError),

    /// The residual WHIR opening failed.
    #[error(transparent)]
    Pcs(#[from] VerifierError),
}

/// Deferred prover data for one oracle participating in a batched WHIR
/// initial proof.
pub enum WhirBatchedDeferredProverData<F, EF, MT, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    Base(WhirDeferredProverData<F, EF, MT, DIGEST_ELEMS>),
    Extension(WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>),
}

/// One initial oracle, or one shared-root group of initial oracles, together
/// with the coefficient used in a batched WHIR virtual polynomial.
pub enum WhirBatchedDeferredProverOracle<F, EF, MT, const DIGEST_ELEMS: usize>
where
    F: Field,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    Base {
        coeff: EF,
        data: WhirDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    },
    Extension {
        coeff: EF,
        data: WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    },
    SharedBase {
        coeffs: Vec<EF>,
        data: Arc<WhirSharedBaseDeferredProverData<F, EF, MT, DIGEST_ELEMS>>,
    },
    SharedExtension {
        coeffs: Vec<EF>,
        data: Arc<WhirSharedExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>>,
    },
}

/// Verifier metadata for one oracle participating in a batched WHIR initial
/// proof.
#[derive(Clone, Debug)]
pub enum WhirBatchedDeferredVerifierOracle<EF, Comm> {
    Base { coeff: EF, commitment: Comm },
    Extension { coeff: EF, commitment: Comm },
    SharedBase { coeffs: Vec<EF>, commitment: Comm },
    SharedExtension { coeffs: Vec<EF>, commitment: Comm },
}

const VIRTUAL_POLY_PAR_THRESHOLD: usize = 1 << 15;

#[inline]
fn add_scaled_base_poly<F, EF>(virtual_values: &mut [EF], coeff: EF, values: &[F])
where
    F: Field,
    EF: ExtensionField<F>,
{
    if coeff.is_zero() {
        return;
    }

    if virtual_values.len() >= VIRTUAL_POLY_PAR_THRESHOLD {
        virtual_values
            .par_iter_mut()
            .zip(values.par_iter())
            .for_each(|(slot, &value)| {
                *slot += coeff * EF::from(value);
            });
    } else {
        for (slot, &value) in virtual_values.iter_mut().zip(values.iter()) {
            *slot += coeff * EF::from(value);
        }
    }
}

#[inline]
fn add_scaled_extension_poly<F, EF>(virtual_values: &mut [EF], coeff: EF, values: &[EF])
where
    F: Field,
    EF: ExtensionField<F>,
{
    if coeff.is_zero() {
        return;
    }

    if virtual_values.len() >= VIRTUAL_POLY_PAR_THRESHOLD {
        virtual_values
            .par_iter_mut()
            .zip(values.par_iter())
            .for_each(|(slot, &value)| {
                *slot += coeff * value;
            });
    } else {
        for (slot, &value) in virtual_values.iter_mut().zip(values.iter()) {
            *slot += coeff * value;
        }
    }
}

#[inline]
fn add_scaled_shared_base_polys<F, EF>(virtual_values: &mut [EF], coeffs: &[EF], polys: &[Poly<F>])
where
    F: Field,
    EF: ExtensionField<F>,
{
    let active = polys
        .iter()
        .zip(coeffs.iter().copied())
        .filter(|(_, coeff)| !coeff.is_zero())
        .collect::<Vec<_>>();
    if active.is_empty() {
        return;
    }

    if virtual_values.len() >= VIRTUAL_POLY_PAR_THRESHOLD && active.len() > 1 {
        virtual_values
            .par_iter_mut()
            .enumerate()
            .for_each(|(row, slot)| {
                let mut value = EF::ZERO;
                for (poly, coeff) in active.iter().copied() {
                    value += coeff * EF::from(poly.as_slice()[row]);
                }
                *slot += value;
            });
    } else {
        for (poly, coeff) in active {
            for (slot, &value) in virtual_values.iter_mut().zip(poly.as_slice().iter()) {
                *slot += coeff * EF::from(value);
            }
        }
    }
}

#[inline]
fn add_scaled_shared_extension_polys<F, EF>(
    virtual_values: &mut [EF],
    coeffs: &[EF],
    polys: &[Poly<EF>],
) where
    F: Field,
    EF: ExtensionField<F>,
{
    let active = polys
        .iter()
        .zip(coeffs.iter().copied())
        .filter(|(_, coeff)| !coeff.is_zero())
        .collect::<Vec<_>>();
    if active.is_empty() {
        return;
    }

    if virtual_values.len() >= VIRTUAL_POLY_PAR_THRESHOLD && active.len() > 1 {
        virtual_values
            .par_iter_mut()
            .enumerate()
            .for_each(|(row, slot)| {
                let mut value = EF::ZERO;
                for (poly, coeff) in active.iter().copied() {
                    value += coeff * poly.as_slice()[row];
                }
                *slot += value;
            });
    } else {
        for (poly, coeff) in active {
            for (slot, &value) in virtual_values.iter_mut().zip(poly.as_slice().iter()) {
                *slot += coeff * value;
            }
        }
    }
}

impl<EF, F, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    WhirPcs<EF, F, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField,
    MT: Mmcs<F>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F> + CanSampleUniformBits<F>,
{
    /// Create a new WHIR PCS for multilinear polynomials in `num_variables` variables.
    ///
    /// # Arguments
    ///
    /// - `num_variables`: dimension m (the polynomial has 2^m evaluations).
    /// - `protocol_params`: security level, folding factor, rate, Merkle tree, etc.
    /// - `dft`: the DFT backend used for Reed-Solomon encoding.
    /// - `sumcheck_strategy`: classic or split-value optimization.
    pub fn new(
        num_variables: usize,
        protocol_params: ProtocolParameters,
        dft: Dft,
        sumcheck_strategy: SumcheckStrategy,
        mmcs: MT,
    ) -> Self {
        // Derive the full round-by-round configuration from the raw parameters.
        let config = WhirConfig::new(num_variables, protocol_params.clone())
            .expect("invalid WHIR protocol parameters");
        Self {
            config,
            protocol_params,
            mmcs,
            dft,
            sumcheck_strategy,
            _marker: PhantomData,
        }
    }

    /// Number of variables in the initial multilinear polynomial committed by
    /// this PCS.
    pub fn num_variables(&self) -> usize {
        self.config.num_variables
    }

    /// Logarithmic inverse rate of the initial Reed-Solomon oracle committed
    /// by this PCS.
    pub fn starting_log_inv_rate(&self) -> usize {
        self.config.starting_log_inv_rate
    }

    /// Build the Fiat-Shamir domain separator for this protocol instance.
    ///
    /// The domain separator encodes all public protocol parameters into
    /// the transcript so the verifier's challenges are bound to this
    /// specific configuration (see Construction 5.1, step 1).
    fn build_domain_separator(&self) -> DomainSeparator<EF, F>
    where
        EF: TwoAdicField,
    {
        // Start with an empty pattern.
        let mut ds = DomainSeparator::new(vec![]);
        // Encode the public parameters (num_variables, security, rate, etc.).
        ds.commit_statement::<Challenger, DIGEST_ELEMS>(&self.config);
        // Encode the full proof structure (round counts, query counts, etc.).
        ds.add_whir_proof::<Challenger, DIGEST_ELEMS>(&self.config);
        ds
    }

    /// Encode a base-field multilinear message into WHIR's initial
    /// Reed-Solomon oracle matrix without committing it.
    ///
    /// This exposes the exact RS layout used by WHIR's commitment phase:
    /// split off the variables folded in round 0 as row entries, transpose the
    /// remaining variables into the DFT domain, zero-pad to the starting rate,
    /// then apply the configured DFT backend. The returned opaque object keeps
    /// the message polynomial and encoded matrix together so later commitment
    /// cannot accidentally mix different representations.
    pub fn encode_base_initial_oracle(
        &self,
        evaluations: RowMajorMatrix<F>,
    ) -> WhirEncodedBaseOracle<F>
    where
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        assert_eq!(
            evaluations.width(),
            1,
            "WHIR currently supports committing a single polynomial",
        );
        assert_eq!(
            evaluations.height(),
            1 << self.config.num_variables,
            "evaluation vector length must be 2^num_variables",
        );

        let poly = Poly::new(evaluations.values);
        let matrix = self.encode_base_initial_poly(&poly);
        WhirEncodedBaseOracle { poly, matrix }
    }

    /// Encode several base-field messages using the same WHIR RS layout.
    pub fn encode_base_batch_initial_oracles(
        &self,
        evaluations: Vec<RowMajorMatrix<F>>,
    ) -> Vec<WhirEncodedBaseOracle<F>>
    where
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        evaluations
            .into_iter()
            .map(|evaluations| self.encode_base_initial_oracle(evaluations))
            .collect()
    }

    /// Encode an extension-field multilinear message into WHIR's initial
    /// Reed-Solomon oracle matrix without committing it.
    pub fn encode_extension_initial_oracle(
        &self,
        evaluations: RowMajorMatrix<EF>,
    ) -> WhirEncodedExtensionOracle<EF>
    where
        Dft: TwoAdicSubgroupDft<F>,
    {
        assert_eq!(
            evaluations.width(),
            1,
            "WHIR currently supports committing a single polynomial",
        );
        assert_eq!(
            evaluations.height(),
            1 << self.config.num_variables,
            "evaluation vector length must be 2^num_variables",
        );

        let poly = Poly::new(evaluations.values);
        let matrix = self.encode_extension_initial_poly(&poly);
        WhirEncodedExtensionOracle { poly, matrix }
    }

    fn encode_base_initial_poly(&self, poly: &Poly<F>) -> DenseMatrix<F>
    where
        Dft: TwoAdicSubgroupDft<F>,
    {
        let num_vars = poly.num_variables();
        assert_eq!(
            num_vars, self.config.num_variables,
            "WHIR initial oracle arity mismatch"
        );
        let mut padded = RowMajorMatrixView::new(
            poly.as_slice(),
            1 << (num_vars - self.config.folding_factor.at_round(0)),
        )
        .transpose();
        padded.pad_to_height(
            1 << (num_vars + self.config.starting_log_inv_rate
                - self.config.folding_factor.at_round(0)),
            F::ZERO,
        );
        self.dft.dft_batch(padded).to_row_major_matrix()
    }

    fn encode_extension_initial_poly(&self, poly: &Poly<EF>) -> DenseMatrix<EF>
    where
        Dft: TwoAdicSubgroupDft<F>,
    {
        let num_vars = poly.num_variables();
        assert_eq!(
            num_vars, self.config.num_variables,
            "WHIR initial oracle arity mismatch"
        );
        let mut padded = RowMajorMatrixView::new(
            poly.as_slice(),
            1 << (num_vars - self.config.folding_factor.at_round(0)),
        )
        .transpose();
        padded.pad_to_height(
            1 << (num_vars + self.config.starting_log_inv_rate
                - self.config.folding_factor.at_round(0)),
            EF::ZERO,
        );
        self.dft.dft_algebra_batch(padded).to_row_major_matrix()
    }

    /// Commit to a polynomial before its user opening points are known.
    ///
    /// This runs the same initial WHIR commitment phase as
    /// [`MultilinearPcs::commit`], including DFT encoding, Merkle commitment,
    /// and OOD sampling. User equality constraints are added later by
    /// [`open_deferred`](Self::open_deferred).
    pub fn commit_deferred(
        &self,
        evaluations: RowMajorMatrix<F>,
        challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        WhirDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        let encoded = self.encode_base_initial_oracle(evaluations);
        self.commit_encoded_deferred(encoded, challenger)
    }

    /// Commit a base-field initial oracle that was already encoded through
    /// [`Self::encode_base_initial_oracle`].
    pub fn commit_encoded_deferred(
        &self,
        encoded: WhirEncodedBaseOracle<F>,
        challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        WhirDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
    {
        let mut statement = InitialStatement::new(encoded.poly);

        let ds = self.build_domain_separator();
        ds.observe_domain_separator(challenger);

        let mut proof: WhirProof<F, EF, MT> = self.config.empty_proof();

        let (commitment, merkle_data) = self.mmcs.commit_matrix(encoded.matrix);
        challenger.observe(commitment.clone());

        for _ in 0..self.config.commitment_ood_samples {
            let point = Point::expand_from_univariate(
                challenger.sample_algebra_element(),
                self.config.num_variables,
            );
            let eval = statement.evaluate(&point);
            proof.initial_ood_answers.push(eval);
            challenger.observe_algebra_element(eval);
        }

        (
            commitment.clone(),
            WhirDeferredProverData {
                merkle_data,
                commitment,
                statement,
                proof,
            },
        )
    }

    /// Commit several base-field initial polynomials under one MMCS root.
    ///
    /// The returned data can only be opened through
    /// [`open_grouped_batched_deferred`](Self::open_grouped_batched_deferred):
    /// the verifier authenticates one Merkle path per queried row and then
    /// recombines the opened matrix rows with Fiat-Shamir sampled
    /// coefficients. Unlike [`commit_deferred`](Self::commit_deferred), this
    /// does not sample OOD points or mutate the opening transcript; the virtual
    /// polynomial is not known until the grouped opening is requested.
    pub fn commit_base_batch_deferred(
        &self,
        evaluations: Vec<RowMajorMatrix<F>>,
        _challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        Arc<WhirSharedBaseDeferredProverData<F, EF, MT, DIGEST_ELEMS>>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        let encoded = self.encode_base_batch_initial_oracles(evaluations);
        self.commit_base_batch_encoded_deferred(encoded, _challenger)
    }

    /// Commit several base-field initial polynomials that were already encoded
    /// through [`Self::encode_base_batch_initial_oracles`].
    pub fn commit_base_batch_encoded_deferred(
        &self,
        encoded: Vec<WhirEncodedBaseOracle<F>>,
        _challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        Arc<WhirSharedBaseDeferredProverData<F, EF, MT, DIGEST_ELEMS>>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
    {
        assert!(
            !encoded.is_empty(),
            "shared WHIR commitment requires at least one polynomial",
        );

        let mut polys = Vec::with_capacity(encoded.len());
        let mut folded_matrices = Vec::with_capacity(encoded.len());
        for encoded in encoded {
            polys.push(encoded.poly);
            folded_matrices.push(encoded.matrix);
        }

        let (commitment, merkle_data) = self.mmcs.commit(folded_matrices);

        (
            commitment.clone(),
            Arc::new(WhirSharedBaseDeferredProverData {
                merkle_data: Arc::new(merkle_data),
                polys,
                commitment,
                _phantom: core::marker::PhantomData,
            }),
        )
    }

    /// Commit several extension-field initial polynomials under one MMCS root.
    ///
    /// This is the extension-field analogue of
    /// [`commit_base_batch_deferred`](Self::commit_base_batch_deferred). It is
    /// intended for table-column style batching where many extension-valued
    /// multilinear oracles share the same arity and WHIR RS layout.
    pub fn commit_extension_batch_deferred(
        &self,
        evaluations: Vec<RowMajorMatrix<EF>>,
        _challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        Arc<WhirSharedExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        let encoded = evaluations
            .into_iter()
            .map(|evaluations| self.encode_extension_initial_oracle(evaluations))
            .collect();
        self.commit_extension_batch_encoded_deferred(encoded, _challenger)
    }

    /// Commit several extension-field initial polynomials that were already
    /// encoded through [`Self::encode_extension_initial_oracle`].
    pub fn commit_extension_batch_encoded_deferred(
        &self,
        encoded: Vec<WhirEncodedExtensionOracle<EF>>,
        _challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        Arc<WhirSharedExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
    {
        assert!(
            !encoded.is_empty(),
            "shared extension WHIR commitment requires at least one polynomial",
        );

        let mut polys = Vec::with_capacity(encoded.len());
        let mut folded_matrices = Vec::with_capacity(encoded.len());
        for encoded in encoded {
            polys.push(encoded.poly);
            folded_matrices.push(encoded.matrix);
        }

        let extension_mmcs = ExtensionMmcs::new(self.mmcs.clone());
        let (commitment, merkle_data) = extension_mmcs.commit(folded_matrices);

        (
            commitment.clone(),
            Arc::new(WhirSharedExtensionDeferredProverData {
                merkle_data: Arc::new(merkle_data),
                polys,
                commitment,
            }),
        )
    }

    /// Commit to an extension-field polynomial before its opening points are
    /// known.
    ///
    /// The initial WHIR oracle is committed with [`ExtensionMmcs`], so one Merkle
    /// root and one WHIR proof bind all base-field limbs of each extension
    /// element. This is the same commitment shape WHIR already uses for folded
    /// rounds.
    pub fn commit_extension_deferred(
        &self,
        evaluations: RowMajorMatrix<EF>,
        challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        let encoded = self.encode_extension_initial_oracle(evaluations);
        self.commit_extension_encoded_deferred(encoded, challenger)
    }

    /// Commit an extension-field initial oracle that was already encoded
    /// through [`Self::encode_extension_initial_oracle`].
    pub fn commit_extension_encoded_deferred(
        &self,
        encoded: WhirEncodedExtensionOracle<EF>,
        challenger: &mut Challenger,
    ) -> (
        MT::Commitment,
        WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    )
    where
        MT::Commitment: Clone,
        Challenger: CanObserve<MT::Commitment> + Clone,
    {
        let poly = encoded.poly;
        let ds = self.build_domain_separator();
        ds.observe_domain_separator(challenger);

        let mut proof: WhirProof<F, EF, MT> = self.config.empty_proof();

        let extension_mmcs = ExtensionMmcs::new(self.mmcs.clone());
        let (commitment, merkle_data) = extension_mmcs.commit_matrix(encoded.matrix);

        challenger.observe(commitment.clone());

        let mut ood_statement = EqStatement::initialize(self.config.num_variables);
        for _ in 0..self.config.commitment_ood_samples {
            let point = Point::expand_from_univariate(
                challenger.sample_algebra_element(),
                self.config.num_variables,
            );
            let eval = poly.eval_ext::<F>(&point);
            proof.initial_ood_answers.push(eval);
            challenger.observe_algebra_element(eval);
            ood_statement.add_evaluated_constraint(point, eval);
        }

        (
            commitment.clone(),
            WhirExtensionDeferredProverData {
                merkle_data,
                commitment,
                poly,
                ood_statement,
                proof,
            },
        )
    }

    /// Folding factor of the first WHIR round.
    ///
    /// The initial oracle matrix has `2^initial_folding_factor` columns and
    /// `2^(num_variables + starting_log_inv_rate - initial_folding_factor)`
    /// rows; one row is one Merkle leaf and one first-round query symbol.
    pub fn initial_folding_factor(&self) -> usize {
        self.config.folding_factor.at_round(0)
    }

    /// Number of out-of-domain samples WHIR binds to an initial oracle.
    pub const fn commitment_ood_samples(&self) -> usize {
        self.config.commitment_ood_samples
    }

    /// Round-0 proximity parameter `delta_0` of this configuration, as a
    /// fraction of first-round leaves.
    ///
    /// This is the radius used to size the first-round query count: unique
    /// decoding `(1 - rho) / 2`, Johnson `1 - sqrt(rho) - eta`, or capacity
    /// `1 - rho - eta`.
    pub fn initial_proximity_delta(&self) -> f64 {
        1.0 - libm::pow(
            2.0,
            self.config
                .soundness_type
                .log_1_delta(self.config.starting_log_inv_rate),
        )
    }

    /// Dimensions `(height, width)` of the initial extension oracle matrix.
    fn initial_oracle_dimensions(&self) -> Dimensions {
        let folding = self.initial_folding_factor();
        Dimensions {
            height: 1 << (self.config.num_variables + self.config.starting_log_inv_rate - folding),
            width: 1 << folding,
        }
    }

    /// Assemble an encoded extension-field initial oracle from a message
    /// table and an oracle matrix computed by the caller.
    ///
    /// `matrix` must equal what [`Self::encode_extension_initial_oracle`]
    /// returns for `evaluations`. Accumulation provers obtain the matrix from
    /// an existing Reed-Solomon codeword by a leaf-local change of basis, so
    /// re-running the full-size DFT here would encode the same word twice.
    /// A mismatching matrix only makes later openings fail; it does not
    /// affect what a verifier accepts.
    ///
    /// # Panics
    ///
    /// - `evaluations.len()` must be `2^num_variables`.
    /// - `matrix` must have the initial oracle dimensions.
    pub fn extension_initial_oracle_from_parts(
        &self,
        evaluations: Vec<EF>,
        matrix: DenseMatrix<EF>,
    ) -> WhirEncodedExtensionOracle<EF> {
        assert_eq!(
            evaluations.len(),
            1 << self.config.num_variables,
            "evaluation vector length must be 2^num_variables",
        );
        let dims = self.initial_oracle_dimensions();
        assert_eq!(matrix.width(), dims.width, "initial oracle width mismatch");
        assert_eq!(
            matrix.height(),
            dims.height,
            "initial oracle height mismatch"
        );
        WhirEncodedExtensionOracle {
            poly: Poly::new(evaluations),
            matrix,
        }
    }

    /// Merkle-commit an encoded extension-field initial oracle without
    /// touching any transcript.
    ///
    /// The caller absorbs the returned root into its own transcript. No
    /// out-of-domain point is sampled here: the grouped openings
    /// ([`Self::open_grouped_batched_deferred`]) sample it when the oracle is
    /// opened, after the root is already bound.
    pub fn commit_extension_encoded_unbound(
        &self,
        encoded: WhirEncodedExtensionOracle<EF>,
    ) -> (
        MT::Commitment,
        WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    )
    where
        MT::Commitment: Clone,
    {
        let extension_mmcs = ExtensionMmcs::new(self.mmcs.clone());
        let (commitment, merkle_data) = extension_mmcs.commit_matrix(encoded.matrix);
        (
            commitment.clone(),
            WhirExtensionDeferredProverData {
                merkle_data,
                commitment,
                poly: encoded.poly,
                ood_statement: EqStatement::initialize(self.config.num_variables),
                proof: self.config.empty_proof(),
            },
        )
    }

    /// Open one row (one first-round leaf) of a committed extension-field
    /// initial oracle.
    ///
    /// # Panics
    ///
    /// - `row` must be below the initial oracle height.
    pub fn open_extension_initial_row(
        &self,
        prover_data: &WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        row: usize,
    ) -> (Vec<EF>, MT::Proof) {
        let extension_mmcs = ExtensionMmcs::<F, EF, MT>::new(self.mmcs.clone());
        let (mut opened, proof) = extension_mmcs
            .open_batch(row, &prover_data.merkle_data)
            .unpack();
        (opened.swap_remove(0), proof)
    }

    /// Verify one row opening of a committed extension-field initial oracle.
    pub fn verify_extension_initial_row(
        &self,
        commitment: &MT::Commitment,
        row: usize,
        values: &[EF],
        proof: &MT::Proof,
    ) -> Result<(), MT::Error> {
        let extension_mmcs = ExtensionMmcs::<F, EF, MT>::new(self.mmcs.clone());
        let opened = vec![values.to_vec()];
        extension_mmcs.verify_batch(
            commitment,
            &[self.initial_oracle_dimensions()],
            row,
            BatchOpeningRef::new(&opened, proof),
        )
    }

    /// The committed message table of a deferred extension-field oracle.
    pub fn extension_message<'d>(
        &self,
        prover_data: &'d WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
    ) -> &'d [EF] {
        prover_data.poly.as_slice()
    }

    /// Prove openings for a polynomial committed with
    /// [`commit_deferred`](Self::commit_deferred).
    pub fn open_deferred(
        &self,
        mut prover_data: WhirDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        opening_points: &[Vec<Point<EF>>],
        challenger: &mut Challenger,
    ) -> (MultilinearOpenedValues<EF>, WhirProof<F, EF, MT>)
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        assert_eq!(
            opening_points.len(),
            1,
            "WHIR currently supports opening a single polynomial",
        );

        let ood_statement = prover_data.statement.normalize();
        let mut statement = InitialStatement::new(prover_data.statement.poly.clone());

        let mut values = Vec::with_capacity(opening_points[0].len());
        for point in &opening_points[0] {
            values.push(statement.evaluate(point));
        }
        for (point, &expected) in ood_statement.iter() {
            let actual = statement.evaluate(point);
            debug_assert_eq!(actual, expected);
        }

        let prover =
            WhirProver::<EF, F, _, _, Challenger, p3_sumcheck::layout::PrefixProver<F, EF>>::new(
                self.config.clone(),
                self.dft.clone(),
                self.mmcs.clone(),
            );
        prover.prove_base_initial_with_select(
            &mut prover_data.proof,
            challenger,
            &statement.poly,
            &statement.eq_statement,
            &SelectStatement::initialize(self.config.num_variables),
            prover_data.merkle_data,
        );

        (vec![values], prover_data.proof)
    }

    /// Prove openings for an extension-field polynomial committed with
    /// [`commit_extension_deferred`](Self::commit_extension_deferred).
    pub fn open_extension_deferred(
        &self,
        mut prover_data: WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        opening_points: &[Vec<Point<EF>>],
        challenger: &mut Challenger,
    ) -> (MultilinearOpenedValues<EF>, WhirProof<F, EF, MT>)
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        assert_eq!(
            opening_points.len(),
            1,
            "WHIR currently supports opening a single polynomial",
        );

        let mut statement = EqStatement::initialize(self.config.num_variables);
        let mut values = Vec::with_capacity(opening_points[0].len());
        for point in &opening_points[0] {
            let eval = prover_data.poly.eval_ext::<F>(point);
            statement.add_evaluated_constraint(point.clone(), eval);
            values.push(eval);
        }
        statement.concatenate(&prover_data.ood_statement);

        let prover =
            WhirProver::<EF, F, _, _, Challenger, p3_sumcheck::layout::PrefixProver<F, EF>>::new(
                self.config.clone(),
                self.dft.clone(),
                self.mmcs.clone(),
            );
        prover.prove_extension_initial(
            &mut prover_data.proof,
            challenger,
            &prover_data.poly,
            &statement,
            prover_data.merkle_data,
        );

        (vec![values], prover_data.proof)
    }

    /// Prove one opening of a virtual initial oracle
    /// `g = sum_i coeff_i * f_i`, where each `f_i` has already been committed
    /// independently.
    ///
    /// The proof does not commit a new root for `g`. Its initial STIR queries
    /// open the original roots and recombine the answers with the supplied
    /// coefficients.
    pub fn open_batched_deferred(
        &self,
        oracles: Vec<WhirBatchedDeferredProverData<F, EF, MT, DIGEST_ELEMS>>,
        coeffs: &[EF],
        opening_point: Point<EF>,
        opening_value: EF,
        challenger: &mut Challenger,
    ) -> Result<WhirProof<F, EF, MT>, LinearSigmaReductionError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        if oracles.is_empty() || oracles.len() != coeffs.len() {
            return Err(LinearSigmaReductionError::ArityMismatch {
                expected: coeffs.len(),
                actual: oracles.len(),
            });
        }

        let oracles = oracles
            .into_iter()
            .zip(coeffs.iter().copied())
            .map(|(oracle, coeff)| match oracle {
                WhirBatchedDeferredProverData::Base(data) => {
                    WhirBatchedDeferredProverOracle::Base { coeff, data }
                }
                WhirBatchedDeferredProverData::Extension(data) => {
                    WhirBatchedDeferredProverOracle::Extension { coeff, data }
                }
            })
            .collect();
        self.open_grouped_batched_deferred(oracles, opening_point, opening_value, challenger)
    }

    /// Prove one opening of a virtual initial oracle where some terms may
    /// share one MMCS root.
    pub fn open_grouped_batched_deferred(
        &self,
        oracles: Vec<WhirBatchedDeferredProverOracle<F, EF, MT, DIGEST_ELEMS>>,
        opening_point: Point<EF>,
        opening_value: EF,
        challenger: &mut Challenger,
    ) -> Result<WhirProof<F, EF, MT>, LinearSigmaReductionError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F> + Clone,
    {
        let initial_select = SelectStatement::initialize(self.config.num_variables);
        self.open_grouped_batched_deferred_with_initial_select(
            oracles,
            opening_point,
            opening_value,
            &initial_select,
            challenger,
        )
    }

    /// Prove one opening of a virtual initial oracle with extra constrained-RS
    /// select claims on that same virtual oracle.
    ///
    /// This is the WHIR-native shape used by WARP when RS-codeword claims
    /// should remain constrained-RS obligations instead of being lowered to a
    /// verifier-side dense message-domain linear form.
    pub fn open_grouped_batched_deferred_with_initial_select(
        &self,
        oracles: Vec<WhirBatchedDeferredProverOracle<F, EF, MT, DIGEST_ELEMS>>,
        opening_point: Point<EF>,
        opening_value: EF,
        initial_select: &SelectStatement<F, EF>,
        challenger: &mut Challenger,
    ) -> Result<WhirProof<F, EF, MT>, LinearSigmaReductionError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F>,
    {
        if oracles.is_empty() {
            return Err(LinearSigmaReductionError::EmptyStatement);
        }
        if initial_select.num_variables() != self.config.num_variables {
            return Err(LinearSigmaReductionError::ArityMismatch {
                expected: self.config.num_variables,
                actual: initial_select.num_variables(),
            });
        }

        let ds = self.build_domain_separator();
        ds.observe_domain_separator(challenger);

        // Bind the virtual-oracle coefficients and the opening claim before
        // any WHIR challenge is drawn, so the batching challenge cannot be
        // known when they are chosen.
        for oracle in &oracles {
            match oracle {
                WhirBatchedDeferredProverOracle::Base { coeff, .. }
                | WhirBatchedDeferredProverOracle::Extension { coeff, .. } => {
                    challenger.observe_algebra_element(*coeff);
                }
                WhirBatchedDeferredProverOracle::SharedBase { coeffs, .. }
                | WhirBatchedDeferredProverOracle::SharedExtension { coeffs, .. } => {
                    challenger.observe_algebra_slice(coeffs);
                }
            }
        }
        challenger.observe_algebra_slice(opening_point.as_slice());
        challenger.observe_algebra_element(opening_value);

        let mut virtual_values = EF::zero_vec(1 << self.config.num_variables);
        let mut prover_data = Vec::with_capacity(oracles.len());
        for oracle in oracles {
            match oracle {
                WhirBatchedDeferredProverOracle::Base { coeff, data } => {
                    if data.statement.poly.num_variables() != self.config.num_variables {
                        return Err(LinearSigmaReductionError::ArityMismatch {
                            expected: self.config.num_variables,
                            actual: data.statement.poly.num_variables(),
                        });
                    }
                    add_scaled_base_poly::<F, EF>(
                        &mut virtual_values,
                        coeff,
                        data.statement.poly.as_slice(),
                    );
                    challenger.observe(data.commitment.clone());
                    prover_data.push(WhirBatchedInitialMerkleProverData::Base {
                        coeff,
                        data: data.merkle_data,
                    });
                }
                WhirBatchedDeferredProverOracle::Extension { coeff, data } => {
                    if data.poly.num_variables() != self.config.num_variables {
                        return Err(LinearSigmaReductionError::ArityMismatch {
                            expected: self.config.num_variables,
                            actual: data.poly.num_variables(),
                        });
                    }
                    add_scaled_extension_poly::<F, EF>(
                        &mut virtual_values,
                        coeff,
                        data.poly.as_slice(),
                    );
                    challenger.observe(data.commitment.clone());
                    prover_data.push(WhirBatchedInitialMerkleProverData::Extension {
                        coeff,
                        data: data.merkle_data,
                    });
                }
                WhirBatchedDeferredProverOracle::SharedBase { coeffs, data } => {
                    if data.polys.len() != coeffs.len() {
                        return Err(LinearSigmaReductionError::ArityMismatch {
                            expected: data.polys.len(),
                            actual: coeffs.len(),
                        });
                    }
                    for poly in data.polys.iter() {
                        if poly.num_variables() != self.config.num_variables {
                            return Err(LinearSigmaReductionError::ArityMismatch {
                                expected: self.config.num_variables,
                                actual: poly.num_variables(),
                            });
                        }
                    }
                    add_scaled_shared_base_polys::<F, EF>(
                        &mut virtual_values,
                        &coeffs,
                        &data.polys,
                    );
                    challenger.observe(data.commitment.clone());
                    prover_data.push(WhirBatchedInitialMerkleProverData::SharedBase {
                        coeffs,
                        data: data.merkle_data.clone(),
                    });
                }
                WhirBatchedDeferredProverOracle::SharedExtension { coeffs, data } => {
                    if data.polys.len() != coeffs.len() {
                        return Err(LinearSigmaReductionError::ArityMismatch {
                            expected: data.polys.len(),
                            actual: coeffs.len(),
                        });
                    }
                    for poly in data.polys.iter() {
                        if poly.num_variables() != self.config.num_variables {
                            return Err(LinearSigmaReductionError::ArityMismatch {
                                expected: self.config.num_variables,
                                actual: poly.num_variables(),
                            });
                        }
                    }
                    add_scaled_shared_extension_polys::<F, EF>(
                        &mut virtual_values,
                        &coeffs,
                        &data.polys,
                    );
                    challenger.observe(data.commitment.clone());
                    prover_data.push(WhirBatchedInitialMerkleProverData::SharedExtension {
                        coeffs,
                        data: data.merkle_data.clone(),
                    });
                }
            }
        }

        let virtual_poly = Poly::new(virtual_values);
        if virtual_poly.eval_ext::<F>(&opening_point) != opening_value {
            return Err(LinearSigmaReductionError::FinalCheckFailed);
        }

        let mut proof: WhirProof<F, EF, MT> = self.config.empty_proof();
        let mut statement = EqStatement::initialize(self.config.num_variables);
        statement.add_evaluated_constraint(opening_point, opening_value);
        for _ in 0..self.config.commitment_ood_samples {
            let point = Point::expand_from_univariate(
                challenger.sample_algebra_element(),
                self.config.num_variables,
            );
            let eval = virtual_poly.eval_ext::<F>(&point);
            proof.initial_ood_answers.push(eval);
            challenger.observe_algebra_element(eval);
            statement.add_evaluated_constraint(point, eval);
        }

        let prover =
            WhirProver::<EF, F, _, _, Challenger, p3_sumcheck::layout::PrefixProver<F, EF>>::new(
                self.config.clone(),
                self.dft.clone(),
                self.mmcs.clone(),
            );
        prover.prove_batched_initial_with_select(
            &mut proof,
            challenger,
            &virtual_poly,
            &statement,
            initial_select,
            prover_data,
        );

        Ok(proof)
    }

    /// Prove that a deferred commitment satisfies a linear Sigma statement.
    ///
    /// Transcript order:
    ///
    /// 1. [`commit_deferred`](Self::commit_deferred) has already observed the
    ///    WHIR domain separator, commitment, and OOD answers.
    /// 2. The linear Sigma reduction samples its batching/sumcheck challenges.
    /// 3. The residual point produced by that reduction is opened by the same
    ///    WHIR commitment.
    ///
    /// The returned residual claim is not trusted by itself; the proof includes
    /// the WHIR opening that binds it to the committed oracle.
    pub fn open_linear_sigma_deferred(
        &self,
        prover_data: WhirDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
        statement: &LinearSigmaStatement<EF>,
        challenger: &mut Challenger,
        reduction_pow_bits: usize,
    ) -> Result<
        (LinearSigmaOpeningClaim<EF>, WhirLinearSigmaProof<F, EF, MT>),
        LinearSigmaReductionError,
    >
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F>,
    {
        let (reduction, residual_claim) = statement.prove_reduction_base::<F, _>(
            &prover_data.statement.poly,
            challenger,
            reduction_pow_bits,
        )?;
        let (opened_values, opening) = self.open_deferred(
            prover_data,
            &[vec![residual_claim.point.clone()]],
            challenger,
        );
        if opened_values[0][0] != residual_claim.value {
            return Err(LinearSigmaReductionError::FinalCheckFailed);
        }

        Ok((residual_claim, WhirLinearSigmaProof { reduction, opening }))
    }

    /// Verify a deferred opening proof.
    pub fn verify_deferred(
        &self,
        commitment: &MT::Commitment,
        opening_claims: &[Vec<(Point<EF>, EF)>],
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
    ) -> Result<(), VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F>,
    {
        let parsed_commitment = self.parse_initial_commitment(commitment, proof, challenger)?;
        self.verify_deferred_after_commitment(&parsed_commitment, opening_claims, proof, challenger)
    }

    /// Verify a deferred opening after the commitment phase has already been
    /// replayed into the transcript.
    ///
    /// This is needed by composed protocols whose verifier must run additional
    /// Fiat-Shamir work between the commitment phase and the residual WHIR
    /// opening proof.
    pub fn verify_deferred_after_commitment(
        &self,
        parsed_commitment: &ParsedCommitment<EF, MT::Commitment>,
        opening_claims: &[Vec<(Point<EF>, EF)>],
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
    ) -> Result<(), VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        if opening_claims.len() != 1 {
            return Err(VerifierError::MalformedProof {
                details: "WHIR currently supports verifying a single polynomial".to_string(),
            });
        }
        if opening_claims[0]
            .iter()
            .any(|(point, _)| point.num_variables() != self.config.num_variables)
        {
            return Err(VerifierError::MalformedProof {
                details: "opening point arity does not match the committed polynomial".to_string(),
            });
        }

        let mut eq_statement = EqStatement::initialize(self.config.num_variables);
        for (point, value) in &opening_claims[0] {
            eq_statement.add_evaluated_constraint(point.clone(), *value);
        }

        let verifier = WhirVerifier::new(&self.config, &self.mmcs, VariableOrder::Prefix);
        verifier.verify_eq_statement(proof, challenger, parsed_commitment, eq_statement)?;

        Ok(())
    }

    /// Verify a deferred opening proof whose initial oracle was committed over
    /// the extension field.
    pub fn verify_extension_deferred(
        &self,
        commitment: &MT::Commitment,
        opening_claims: &[Vec<(Point<EF>, EF)>],
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
    ) -> Result<(), VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F>,
    {
        let parsed_commitment = self.parse_initial_commitment(commitment, proof, challenger)?;
        self.verify_deferred_after_commitment(&parsed_commitment, opening_claims, proof, challenger)
    }

    /// Verify one opening proof for a virtual initial oracle
    /// `g = sum_i coeff_i * f_i`, where every `f_i` has its own independently
    /// committed WHIR root.
    ///
    /// This verifier does not accept a commitment to `g`. It replays a WHIR
    /// proof whose first STIR layer opens all original roots and recombines the
    /// answers with the supplied coefficients. This keeps the batching
    /// transcript-bound without introducing an uncommitted virtual root.
    pub fn verify_batched_deferred(
        &self,
        oracles: &[WhirBatchedDeferredVerifierOracle<EF, MT::Commitment>],
        opening_point: Point<EF>,
        opening_value: EF,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
    ) -> Result<(), VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F>,
    {
        let initial_select = SelectStatement::initialize(self.config.num_variables);
        self.verify_batched_deferred_with_initial_select(
            oracles,
            opening_point,
            opening_value,
            initial_select,
            proof,
            challenger,
        )
    }

    /// Verify a virtual initial-oracle opening with extra constrained-RS select
    /// claims on that same virtual oracle.
    pub fn verify_batched_deferred_with_initial_select(
        &self,
        oracles: &[WhirBatchedDeferredVerifierOracle<EF, MT::Commitment>],
        opening_point: Point<EF>,
        opening_value: EF,
        initial_select: SelectStatement<F, EF>,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
    ) -> Result<(), VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F>,
    {
        if oracles.is_empty() {
            return Err(VerifierError::MalformedProof {
                details: "batched initial oracle list is empty".to_string(),
            });
        }
        if opening_point.num_variables() != self.config.num_variables {
            return Err(VerifierError::MalformedProof {
                details: "opening point arity does not match the committed polynomial".to_string(),
            });
        }

        let ds = self.build_domain_separator();
        ds.observe_domain_separator(challenger);

        // Mirror of the prover-side binding of coefficients and claim.
        for oracle in oracles {
            match oracle {
                WhirBatchedDeferredVerifierOracle::Base { coeff, .. }
                | WhirBatchedDeferredVerifierOracle::Extension { coeff, .. } => {
                    challenger.observe_algebra_element(*coeff);
                }
                WhirBatchedDeferredVerifierOracle::SharedBase { coeffs, .. }
                | WhirBatchedDeferredVerifierOracle::SharedExtension { coeffs, .. } => {
                    challenger.observe_algebra_slice(coeffs);
                }
            }
        }
        challenger.observe_algebra_slice(opening_point.as_slice());
        challenger.observe_algebra_element(opening_value);

        let initial_oracles = oracles
            .iter()
            .map(|oracle| match oracle {
                WhirBatchedDeferredVerifierOracle::Base { coeff, commitment } => {
                    WhirBatchedInitialVerifierOracle::Base {
                        coeff: *coeff,
                        root: commitment.clone(),
                    }
                }
                WhirBatchedDeferredVerifierOracle::Extension { coeff, commitment } => {
                    WhirBatchedInitialVerifierOracle::Extension {
                        coeff: *coeff,
                        root: commitment.clone(),
                    }
                }
                WhirBatchedDeferredVerifierOracle::SharedBase { coeffs, commitment } => {
                    WhirBatchedInitialVerifierOracle::SharedBase {
                        coeffs: coeffs.clone(),
                        root: commitment.clone(),
                    }
                }
                WhirBatchedDeferredVerifierOracle::SharedExtension { coeffs, commitment } => {
                    WhirBatchedInitialVerifierOracle::SharedExtension {
                        coeffs: coeffs.clone(),
                        root: commitment.clone(),
                    }
                }
            })
            .collect::<Vec<_>>();

        let mut statement = EqStatement::initialize(self.config.num_variables);
        statement.add_evaluated_constraint(opening_point, opening_value);

        let verifier = WhirVerifier::new(&self.config, &self.mmcs, VariableOrder::Prefix);
        verifier.verify_batched_initial_with_select(
            proof,
            challenger,
            &initial_oracles,
            statement,
            initial_select,
        )?;

        Ok(())
    }

    /// Verify a WHIR-backed linear Sigma proof for a deferred commitment.
    pub fn verify_linear_sigma_deferred(
        &self,
        commitment: &MT::Commitment,
        statement: &LinearSigmaStatement<EF>,
        proof: &WhirLinearSigmaProof<F, EF, MT>,
        challenger: &mut Challenger,
        reduction_pow_bits: usize,
    ) -> Result<LinearSigmaOpeningClaim<EF>, WhirLinearSigmaError>
    where
        Challenger: CanObserve<MT::Commitment>,
        Dft: TwoAdicSubgroupDft<F>,
    {
        let parsed_commitment =
            self.parse_initial_commitment(commitment, &proof.opening, challenger)?;
        let residual_claim =
            statement.verify_reduction::<F, _>(&proof.reduction, challenger, reduction_pow_bits)?;
        self.verify_deferred_after_commitment(
            &parsed_commitment,
            &[vec![(residual_claim.point.clone(), residual_claim.value)]],
            &proof.opening,
            challenger,
        )?;

        Ok(residual_claim)
    }

    /// Replay the initial WHIR commitment transcript and return the parsed
    /// commitment state.
    ///
    /// Composed protocols use this when they need to sample additional
    /// Fiat-Shamir challenges after the initial commitment but before verifying
    /// deferred opening claims.
    pub fn parse_initial_commitment(
        &self,
        commitment: &MT::Commitment,
        proof: &WhirProof<F, EF, MT>,
        challenger: &mut Challenger,
    ) -> Result<ParsedCommitment<EF, MT::Commitment>, VerifierError>
    where
        Challenger: CanObserve<MT::Commitment>,
    {
        let ds: DomainSeparator<EF, F> = self.build_domain_separator();
        ds.observe_domain_separator(challenger);

        let commitment_reader = CommitmentReader::new(&self.config);
        let parsed_commitment = commitment_reader
            .parse_commitment::<DIGEST_ELEMS, MT>(commitment, proof, challenger)?;
        Ok(parsed_commitment)
    }
}

impl<EF, F, Dft, MT, Challenger, L> MultilinearPcs<EF, Challenger>
    for WhirProver<EF, F, Dft, MT, Challenger, L>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField,
    Dft: TwoAdicSubgroupDft<F>,
    MT: Mmcs<F>,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + CanSampleUniformBits<F>
        + CanObserve<MT::Commitment>,
    L: Layout<F, EF>,
{
    type Commitment = MT::Commitment;
    type Val = F;
    type ProverData = WhirProverData<F, EF, MT, L>;
    type Proof = PcsProof<F, EF, MT>;
    type Error = VerifierError;
    type Witness = Witness<F>;
    type OpeningProtocol = OpeningProtocol;

    fn num_vars(&self) -> usize {
        self.config.num_variables
    }

    fn commit(
        &self,
        witness: Self::Witness,
        challenger: &mut Challenger,
    ) -> (Self::Commitment, Self::ProverData) {
        assert_eq!(witness.num_variables(), self.config.num_variables);
        let (layout, commitment, merkle_data) = L::commit(
            &self.dft,
            &self.mmcs,
            challenger,
            witness,
            self.config.round_folding_factor(0),
            self.config.starting_log_inv_rate,
        );
        (
            commitment,
            WhirProverData {
                layout,
                merkle_data,
                _marker: PhantomData,
            },
        )
    }

    fn open(
        &self,
        mut prover_data: Self::ProverData,
        protocol: Self::OpeningProtocol,
        challenger: &mut Challenger,
    ) -> Self::Proof {
        let mut whir_proof = self.config.empty_proof();
        tracing::info_span!("ood claims").in_scope(|| {
            whir_proof.initial_ood_answers = (0..self.commitment_ood_samples)
                .map(|_| prover_data.layout.add_virtual_eval(challenger))
                .collect::<Vec<_>>();
        });

        let evals = protocol
            .iter_openings()
            .map(|(table_idx, batch)| prover_data.layout.eval(table_idx, batch, challenger))
            .collect::<Vec<_>>();

        self.prove(
            &mut whir_proof,
            challenger,
            prover_data.layout,
            prover_data.merkle_data,
        );

        PcsProof {
            whir: whir_proof,
            evals,
        }
    }

    fn verify(
        &self,
        commitment: &Self::Commitment,
        proof: &Self::Proof,
        challenger: &mut Challenger,
        protocol: Self::OpeningProtocol,
    ) -> Result<(), Self::Error> {
        challenger.observe(commitment.clone());

        let mut layout_verifier = Verifier::<F, EF>::new(&protocol.table_shapes(), L::strategy());

        // The commitment fixes how many initial OOD answers exist.
        // Each one drives a transcript draw, so a wrong count desyncs Fiat-Shamir.
        // Reject it up front, matching the per-round OOD guard.
        if proof.whir.initial_ood_answers.len() != self.commitment_ood_samples {
            return Err(VerifierError::InitialOodAnswerCountMismatch {
                expected: self.commitment_ood_samples,
                actual: proof.whir.initial_ood_answers.len(),
            });
        }
        for &eval in &proof.whir.initial_ood_answers {
            layout_verifier.add_virtual_eval(eval, challenger);
        }
        if protocol.num_openings() != proof.evals.len() {
            return Err(VerifierError::OpeningBatchCountMismatch {
                expected: protocol.num_openings(),
                actual: proof.evals.len(),
            });
        }
        for ((table_idx, batch), evals) in protocol.iter_openings().zip(&proof.evals) {
            // The supplied evaluations must match the schedule entry on both counts:
            // the current-point list and the repeat-last successor list.
            if !batch.has_same_shape(evals) {
                return Err(VerifierError::OpeningBatchSizeMismatch {
                    table_idx,
                    expected: batch.len(),
                    actual: evals.len(),
                });
            }
            // The shape was pre-checked above, so this never errors in practice.
            // The inner check is defense in depth.
            // Its error maps into a verifier error if ever reached.
            layout_verifier.add_claim(table_idx, batch, evals, challenger)?;
        }

        let alpha = challenger.sample_algebra_element();
        let constraint = layout_verifier.constraint(alpha);
        let mut claimed_eval = EF::ZERO;
        constraint.combine_evals(&mut claimed_eval);

        let verifier = WhirVerifier::new(&self.config, &self.mmcs, L::variable_order());
        verifier.verify(
            &proof.whir,
            challenger,
            commitment,
            constraint,
            claimed_eval,
        )?;

        Ok(())
    }
}
