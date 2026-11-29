//! WHIR-backed root proof for the terminal WARP accumulator.
//!
//! # What is proved
//!
//! A WARP chain is checked in two parts.
//!
//! 1. Every accumulation step is replayed by `V_ACC`
//!    ([`WarpVerifier`](crate::protocol::WarpVerifier)). Shift-query openings
//!    of the stacked fresh codewords and of prior accumulators are
//!    authenticated by Merkle paths inside that replay. No shift-query value
//!    is a root claim.
//! 2. The terminal accumulator `(rt, alpha, mu, beta, eta)` is decided in the
//!    relaxed sense: the table committed under `rt` is close to a codeword
//!    `C(msg)` with `MLE(C(msg))(alpha) = mu` and `P_b(beta, msg) = eta`.
//!    This module proves that statement with one WHIR proof over the single
//!    oracle `rt`.
//!
//! # One code, one table, one commitment
//!
//! This repository's WHIR commits a table `P : {0,1}^m -> K`, runs its
//! sumchecks over `P`, and Reed-Solomon encodes `P` by reading its entries as
//! univariate coefficients. Its first-round oracle is a matrix with one row
//! per element `z` of the folded domain; row `z` stores
//! `G_r(z) = sum_c P[r || c] z^c` for every assignment `r` of the `log_fold`
//! variables folded in round zero.
//!
//! WARP needs a linear code `C : K^k -> K^n` whose codeword table can be
//! opened position by position. The flat word
//!
//! ```text
//!     C(P)(y) = sum_r y^r G_r(y^{2^log_fold}) = sum_b P[b] y^{e(b)}
//! ```
//!
//! is a Reed-Solomon codeword on the size-`n` domain, and its `2^log_fold`
//! values on the coset `{y : y^{2^log_fold} = z}` are an invertible linear
//! image of WHIR's row `z`. So a single Merkle tree over WHIR's rows commits
//! both objects:
//!
//! - WHIR reads a row as one first-round query symbol, unchanged;
//! - a WARP shift query opens the row containing position `i` and evaluates
//!   `f[i] = sum_r omega_n^{i r} row[r]`.
//!
//! A table that is `delta`-close to a WHIR codeword in rows is `delta`-close
//! to `C(P)` in positions, because a position can only differ inside a
//! differing row.
//!
//! With [`ReedSolomonEncoding::WhirBoolean`](crate::code::ReedSolomonEncoding)
//! the PESAT witness is `P` itself. Then a message opening `MLE(w)(s) = v` is
//! the WHIR evaluation query with weight `eq(s, .)`, and the Boolean PESAT
//! constraint is pointwise in the table WHIR already sums over. The
//! systematic layout stays available: its message opening is a codeword-MLE
//! claim on the systematic subspace, lowered through the encoder adjoint.
//!
//! # Transcript
//!
//! The terminal proof uses one transcript, in this order: domain tag and
//! shape, terminal instance, finalizer sumcheck, the claimed message value,
//! root batching challenge, root sumcheck, optional codeword-MLE delegations in
//! claim order (each coefficient followed by its sumcheck), residual answer, WHIR. The AIR
//! finalizer additionally absorbs the fixed columns of the relation before
//! the terminal instance and the claimed column values after its sumcheck
//! (see [`AirTerminalFinalizer`]).

use alloc::string::String;

use p3_whir::constraints::statement::LinearSigmaReductionError;
use p3_whir::pcs::verifier::errors::VerifierError as WhirVerifierError;
use p3_whir::sumcheck::SumcheckError;
use thiserror::Error;

use crate::error::VerifierError;

mod air;
#[cfg(test)]
mod air_tests;
mod backend;
mod boolean;
mod chain;
mod mle_delegation;
mod root;
#[cfg(test)]
mod tests;

pub use air::{
    AirRowReduction, AirTerminalFinalizer, AirTerminalProof, air_row_reduction_prove,
    air_row_reduction_verify,
};
pub use backend::{WhirLeafAccumulatorBackend, WhirLeafError, WhirLeafOpening};
pub use boolean::{BooleanTerminalFinalizer, BooleanTerminalProof, boolean_sumcheck};
pub use chain::{
    TerminalAccumulator, TerminalFinalizer, WarpTerminalConfig, WarpTerminalProof,
    WarpTerminalStep, WarpTerminalSystem,
};
pub use mle_delegation::{
    MleWeightDelegation, MleWeightProof, eval_delegated_summand, prove_mle_weight,
    verify_mle_weight,
};
pub use root::{
    RootClaim, RootClaimPoint, RootLinearOpeningProof, TerminalRootSystem, check_claim_shapes,
    message_claim_residual, message_claim_weights, next_row_weight_eval, observe_claims_and_sample,
    prove_claim_reduction, verify_claim_reduction,
};

/// Errors of the terminal root proof.
#[derive(Error, Debug)]
pub enum TerminalRootError {
    /// A public object has the wrong shape.
    #[error("terminal root shape mismatch: {0}")]
    Shape(&'static str),

    /// The configuration cannot be proved by this system.
    #[error("terminal root configuration unsupported: {0}")]
    Unsupported(&'static str),

    /// The prover was asked to prove a false claim.
    #[error("terminal root claim is not satisfied by the witness")]
    UnsatisfiedClaim,

    /// A WARP accumulation step failed `V_ACC`.
    #[error("accumulation step {step} rejected: {source}")]
    Step {
        /// Index of the rejected step.
        step: usize,
        /// Reason reported by `V_ACC`.
        source: VerifierError,
    },

    /// The public values of a fresh instance differ from the expected ones.
    #[error("fresh explicit instances rejected: {0}")]
    ExplicitInstances(&'static str),

    /// The finalizer sumcheck was rejected.
    #[error("finalizer sumcheck rejected: {0}")]
    FinalizerSumcheck(VerifierError),

    /// The finalizer's last round claim does not match the constraint
    /// equation at the sumcheck point (`eq(beta, r) v (v - 1)` for Boolean
    /// witnesses).
    #[error("finalizer final claim mismatch")]
    FinalizerFinalClaim,

    /// The root batching sumcheck was rejected.
    #[error("root sumcheck rejected: {0}")]
    RootSumcheck(#[from] SumcheckError),

    /// The residual check `Theta * y = V` failed.
    #[error("root residual check failed")]
    Residual,

    /// A codeword-MLE coefficient delegation failed its sumcheck.
    #[error("codeword-MLE delegation rejected: {0}")]
    MleDelegation(&'static str),

    /// The WHIR proof for the residual query was rejected.
    #[error("WHIR residual proof rejected: {0}")]
    Whir(#[from] WhirVerifierError),

    /// The WHIR prover could not open the residual query.
    #[error("WHIR residual prover failed: {0}")]
    WhirProver(#[from] LinearSigmaReductionError),

    /// The witness-carrying fallback decider rejected.
    #[error("terminal decider rejected: {0}")]
    Decider(String),
}
