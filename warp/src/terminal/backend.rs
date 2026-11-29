//! Accumulator commitments in WHIR's first-round leaf layout.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Debug;

use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, TwoAdicField};
use p3_whir::pcs::{WhirExtensionDeferredProverData, WhirPcs};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::code::ReedSolomonCode;
use crate::protocol::AccumulatorCommitmentBackend;

/// Shift-query opening of an accumulator committed in WHIR's leaf layout.
///
/// The Merkle path authenticates the whole leaf row. The opened codeword
/// position is a public linear function of the row, recomputed by the
/// verifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "EF: Serialize + DeserializeOwned, Proof: Serialize + DeserializeOwned")]
pub struct WhirLeafOpening<EF, Proof> {
    /// The `2^log_fold` entries of the WHIR leaf containing the position.
    pub row: Vec<EF>,
    /// Merkle authentication path of that leaf.
    pub proof: Proof,
}

/// Errors of [`WhirLeafAccumulatorBackend`].
#[derive(Error, Debug)]
pub enum WhirLeafError {
    /// A length, index, or dimension is out of range.
    #[error("WHIR leaf opening shape mismatch: {0}")]
    Shape(&'static str),
    /// The Merkle path does not authenticate the row.
    #[error("WHIR leaf Merkle path rejected: {0}")]
    Merkle(String),
    /// The row does not evaluate to the claimed codeword entry.
    #[error("WHIR leaf row does not match the claimed codeword entry")]
    Value,
}

/// Commits WARP accumulator codewords as WHIR first-round oracles.
///
/// The Merkle tree is the one WHIR builds for the accumulator's table, so
/// any accumulator can later be opened by WHIR as the terminal oracle. A
/// shift query opens one leaf row and reads its position from it; see the
/// [module documentation](super) for why this is one commitment to one
/// Reed-Solomon codeword.
#[derive(Debug)]
pub struct WhirLeafAccumulatorBackend<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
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

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    WhirLeafAccumulatorBackend<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField,
    MT: Mmcs<F>,
    Challenger: FieldChallenger<F> + GrindingChallenger<Witness = F> + CanSampleUniformBits<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
    /// Bind a WARP code to the WHIR instance that will open its accumulators.
    ///
    /// # Panics
    ///
    /// - The WHIR variable count must equal the code's message dimension.
    /// - The WHIR starting rate must equal the code rate.
    /// - WHIR's first-round folding factor must not exceed the message
    ///   dimension, and must equal the one baked into a
    ///   [`WhirBoolean`](crate::code::ReedSolomonEncoding::WhirBoolean) code.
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

    /// The WHIR instance opening these commitments.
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
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    AccumulatorCommitmentBackend<F, EF, Challenger>
    for WhirLeafAccumulatorBackend<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField + Serialize + DeserializeOwned,
    MT: Mmcs<F>,
    MT::Commitment: Clone + Serialize + DeserializeOwned,
    MT::Proof: Clone + Serialize + DeserializeOwned,
    MT::Error: Debug,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + CanSampleUniformBits<F>
        + CanObserve<MT::Commitment>,
    Dft: TwoAdicSubgroupDft<F>,
{
    type Commitment = MT::Commitment;
    type ProverData = WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>;
    type Proof = WhirLeafOpening<EF, MT::Proof>;
    type Error = WhirLeafError;

    fn commit(
        &self,
        codeword: Vec<EF>,
    ) -> Result<(Self::Commitment, Self::ProverData), Self::Error> {
        if codeword.len() != self.code.codeword_len() {
            return Err(WhirLeafError::Shape("codeword length"));
        }
        let message = self.code.message_from_codeword(&codeword);
        self.commit_with_message(codeword, &message)
    }

    fn commit_with_message(
        &self,
        codeword: Vec<EF>,
        message: &[EF],
    ) -> Result<(Self::Commitment, Self::ProverData), Self::Error> {
        if codeword.len() != self.code.codeword_len() {
            return Err(WhirLeafError::Shape("codeword length"));
        }
        if message.len() != self.code.msg_len() {
            return Err(WhirLeafError::Shape("message length"));
        }
        // The table WHIR sums over, and its first-round oracle obtained from
        // the codeword by the leaf-local basis change. No second full-size
        // encoding of the message is performed.
        let table = self.code.whir_table_from_message(message, self.log_fold);
        let matrix = self.code.whir_leaf_matrix_owned(codeword, self.log_fold);
        let encoded = self.pcs.extension_initial_oracle_from_parts(table, matrix);
        Ok(self.pcs.commit_extension_encoded_unbound(encoded))
    }

    fn open(
        &self,
        prover_data: &Self::ProverData,
        index: usize,
    ) -> Result<(EF, Self::Proof), Self::Error> {
        if index >= self.code.codeword_len() {
            return Err(WhirLeafError::Shape("codeword index"));
        }
        let leaf = self.code.whir_leaf_row(index, self.log_fold);
        let (row, proof) = self.pcs.open_extension_initial_row(prover_data, leaf);
        let value = self.code.codeword_value_from_whir_leaf(index, &row);
        Ok((value, WhirLeafOpening { row, proof }))
    }

    fn observe_commitment(&self, challenger: &mut Challenger, commitment: &Self::Commitment) {
        challenger.observe(commitment.clone());
    }

    fn verify_opening(
        &self,
        commitment: &Self::Commitment,
        log_codeword_len: usize,
        index: usize,
        value: EF,
        proof: &Self::Proof,
    ) -> Result<(), Self::Error> {
        if log_codeword_len != self.code.log_codeword_len() {
            return Err(WhirLeafError::Shape("codeword dimension"));
        }
        if index >= self.code.codeword_len() {
            return Err(WhirLeafError::Shape("codeword index"));
        }
        if proof.row.len() != 1 << self.log_fold {
            return Err(WhirLeafError::Shape("leaf width"));
        }
        let leaf = self.code.whir_leaf_row(index, self.log_fold);
        self.pcs
            .verify_extension_initial_row(commitment, leaf, &proof.row, &proof.proof)
            .map_err(|err| WhirLeafError::Merkle(alloc::format!("{err:?}")))?;
        if self.code.codeword_value_from_whir_leaf(index, &proof.row) != value {
            return Err(WhirLeafError::Value);
        }
        Ok(())
    }
}
