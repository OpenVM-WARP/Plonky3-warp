//! WARP: linear-time accumulation scheme over Reed-Solomon codes.
//!
//! Reference: <https://eprint.iacr.org/2025/753>
//!
//! This crate implements the WARP accumulation scheme (Construction 10.4)
//! specialised to DFT Reed-Solomon codes and direct Boolean PESAT relations.
//! The protocol bundles `ℓ` PESAT instances into a
//! single accumulator carrying:
//!
//! ```text
//!     acc.x = (rt, α, µ, β, η)        — verifier-visible part
//!     acc.w = (td, f, w)              — prover-side witness
//! ```
//!
//! Each accumulation step runs the combined IOR of Construction 9.4
//! (twin-constraint pseudo-batching § 6.3 + codeword batching § 7.2 +
//! multilinear-constraint batching § 8.2). The
//! [`decider`](protocol::WarpDecider) re-checks `f̂(α) == µ`,
//! `Pb(β, w) == η`, and `f == C(w)`.
//!
//! Three finalizers turn the last accumulator into a verdict:
//! [`LocalDeciderFinalizer`] (local decider, no transmissible proof),
//! [`WitnessFinalizer`] (witness-carrying fallback), and the compact
//! [`terminal`] lane, whose Merkle-authenticated shift openings and
//! terminal-only WHIR root proof avoid shipping the witness.

#![no_std]

extern crate alloc;

pub mod accumulator;
pub mod code;
pub mod error;
pub mod finalize;
pub mod protocol;
pub mod relation;
pub mod root;
pub mod sumcheck;
pub mod terminal;
pub mod transcript;

pub use accumulator::{
    Accumulator, AccumulatorInstance, AccumulatorWitness, WarpProof, WarpProofCommitted,
    WarpProofExternal, WarpProofExternalBatched,
};
pub use code::{ReedSolomonCode, ReedSolomonEncoding};
pub use error::{DeciderError, FinalizerError, VerifierError, WarpError};
pub use finalize::{
    AccumulatorFinalizer, Finalizer, LocalDeciderFinalizer, WitnessFinalizer, WitnessProof,
};
pub use protocol::{
    AccumulatorBatchOpeningBackend, AccumulatorCommitmentBackend, CommittedCodeword,
    ExternalCodewordBatchOpeningProver, ExternalCodewordBatchOpeningVerifier,
    ExternalCodewordOpeningProver, ExternalCodewordOpeningVerifier, ExternalCommitmentObserver,
    ExternalCommittedCodeword, MmcsExternalOpeningVerifier, WarpDecider, WarpParams, WarpProver,
    WarpVerifier,
};
pub use relation::{AirPesat, AirPesatError, BooleanPesat, BundledPesat, PesatShape};
pub use root::{
    WarpExternalRootClaim, WarpExternalRootProof, WarpExternalRootProofBatched,
    WarpExternalRootReceipt, WarpExternalRootStep, WarpExternalRootStepBatched, WarpRootClaim,
    WarpRootProof, WarpRootProver, WarpRootReceipt, WarpRootStep, WarpRootVerifier,
    WitnessRootProof,
};
pub use terminal::{
    AirRowReduction, AirTerminalFinalizer, AirTerminalProof, BooleanTerminalFinalizer,
    BooleanTerminalProof, MleWeightDelegation, MleWeightProof, RootClaim, RootClaimPoint,
    RootLinearOpeningProof, TerminalAccumulator, TerminalFinalizer, TerminalRootError,
    TerminalRootSystem, WarpTerminalConfig, WarpTerminalProof, WarpTerminalStep,
    WarpTerminalSystem, WhirLeafAccumulatorBackend, WhirLeafError, WhirLeafOpening,
    air_row_reduction_prove, air_row_reduction_verify, eval_delegated_summand,
    next_row_weight_eval, prove_mle_weight, verify_mle_weight,
};
