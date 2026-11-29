//! Linear WARP chain with a WHIR-backed terminal proof.

use alloc::format;
use alloc::vec::Vec;
use core::fmt::Debug;

use p3_challenger::{CanObserve, CanSampleUniformBits, FieldChallenger, GrindingChallenger};
use p3_commit::Mmcs;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, Field, TwoAdicField};
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_whir::pcs::{WhirExtensionDeferredProverData, WhirPcs};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::TerminalRootError;
use super::backend::{WhirLeafAccumulatorBackend, WhirLeafOpening};
use super::boolean::{BooleanTerminalFinalizer, BooleanTerminalProof};
use super::root::TerminalRootSystem;
use crate::accumulator::{Accumulator, AccumulatorInstance, WarpProof};
use crate::code::ReedSolomonCode;
use crate::protocol::{AccumulatorCommitmentBackend, WarpParams, WarpProver, WarpVerifier};
use crate::relation::{BooleanPesat, BundledPesat};

/// Parameters of a WARP chain decided by a WHIR-backed terminal proof.
#[derive(Clone, Copy, Debug)]
pub struct WarpTerminalConfig {
    /// Out-of-domain and shift-query counts of every accumulation step.
    pub params: WarpParams,
    /// Proximity bound `delta_ACC` of the WARP instantiation: the relative
    /// distance up to which a committed table is treated as a codeword. The
    /// shift-query error of one step is `(1 - delta_ACC)^t`.
    ///
    /// The caller must choose `t >= security_bits / -log2(1 - delta_ACC)`
    /// (see [`Self::min_shift_queries_for`]), and `delta_ACC` must lie within
    /// the proximity regime (unique decoding or Johnson) assumed for the
    /// code. [`WarpTerminalSystem::new`] only checks `delta_ACC < 1 - rate`.
    pub delta_acc: f64,
}

impl WarpTerminalConfig {
    /// Build a configuration.
    ///
    /// # Panics
    ///
    /// - `1 + s + t` must be a power of two.
    /// - `delta_acc` must lie strictly between zero and one.
    pub fn new(params: WarpParams, delta_acc: f64) -> Self {
        assert!(
            params.r().is_power_of_two(),
            "1 + s + t = {} must be a power of two",
            params.r()
        );
        assert!(
            delta_acc > 0.0 && delta_acc < 1.0,
            "delta_ACC = {delta_acc} must lie in (0, 1)"
        );
        Self { params, delta_acc }
    }

    /// Largest query count the helper searches; beyond it a target is
    /// reported as unreachable.
    const MAX_SEARCHED_QUERIES: usize = 1 << 24;

    /// Smallest `t` with `(1 - delta_acc)^t <= 2^-security_bits`.
    ///
    /// Computed by repeated multiplication with renormalisation by powers of
    /// two, so it needs no `log2` and cannot underflow. Returns `None` when
    /// `delta_acc` is not in `(0, 1)`, when `1 - delta_acc` rounds to `1.0`,
    /// or when more than `MAX_SEARCHED_QUERIES` queries would be needed.
    pub fn checked_min_shift_queries_for(security_bits: usize, delta_acc: f64) -> Option<usize> {
        if !(delta_acc > 0.0 && delta_acc < 1.0) {
            return None;
        }
        let q = 1.0 - delta_acc;
        if security_bits > 0 && q >= 1.0 {
            return None;
        }
        // Invariant: (1 - delta)^t = p * 2^-e with p in [0.5, 1].
        let (mut p, mut e, mut t) = (1.0_f64, 0_usize, 0_usize);
        loop {
            if e >= security_bits || (e + 1 == security_bits && p <= 0.5) {
                return Some(t);
            }
            if t >= Self::MAX_SEARCHED_QUERIES {
                return None;
            }
            p *= q;
            t += 1;
            while p < 0.5 {
                p *= 2.0;
                e += 1;
            }
        }
    }

    /// [`Self::checked_min_shift_queries_for`], saturating to `usize::MAX`
    /// for invalid or unreachable targets.
    pub fn min_shift_queries_for(security_bits: usize, delta_acc: f64) -> usize {
        Self::checked_min_shift_queries_for(security_bits, delta_acc).unwrap_or(usize::MAX)
    }

    /// Whether the configured `t` reaches `security_bits` of shift-query
    /// soundness at proximity bound `delta_ACC`.
    pub fn shift_query_bits_at_least(&self, security_bits: usize) -> bool {
        Self::checked_min_shift_queries_for(security_bits, self.delta_acc)
            .is_some_and(|min| self.params.num_shift_queries >= min)
    }
}

/// Accumulator whose codeword is committed in WHIR's first-round layout.
pub type TerminalAccumulator<F, EF, MT, const DIGEST_ELEMS: usize> = Accumulator<
    EF,
    <MT as Mmcs<F>>::Commitment,
    WhirExtensionDeferredProverData<F, EF, MT, DIGEST_ELEMS>,
>;

/// A compact terminal proof system for one PESAT relation, deciding the
/// last accumulator of a [`WarpTerminalSystem`] chain in the relaxed sense:
/// the table committed under `rt` is close to a codeword `C(msg)` with
/// `MLE(C(msg))(alpha) = mu` and `P_b(beta, msg) = eta`.
///
/// Implemented by [`BooleanTerminalFinalizer`] and
/// [`AirTerminalFinalizer`](super::AirTerminalFinalizer). A finalizer proves
/// and verifies against the terminal instance alone: the public values of the
/// fresh instances enter the instance through `beta`, and are bound to the
/// expected ones by the `V_ACC` replay of the chain.
pub trait TerminalFinalizer<F, EF, MT, Challenger, const DIGEST_ELEMS: usize>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
{
    /// The PESAT relation the chain accumulates.
    type Pesat: BundledPesat<F, EF>;

    /// The compact terminal proof.
    type Proof;

    /// The PESAT relation.
    fn pesat(&self) -> &Self::Pesat;

    /// Prove the relaxed decider statement for a terminal accumulator.
    ///
    /// Consumes the accumulator: its commitment data moves into the WHIR
    /// prover.
    fn prove(
        &self,
        challenger: &mut Challenger,
        accumulator: TerminalAccumulator<F, EF, MT, DIGEST_ELEMS>,
    ) -> Result<Self::Proof, TerminalRootError>;

    /// Verify the relaxed decider statement for a terminal instance.
    fn verify(
        &self,
        challenger: &mut Challenger,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
        proof: &Self::Proof,
    ) -> Result<(), TerminalRootError>;
}

/// One accumulation step of the chain, as replayed by `V_ACC`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "F: Serialize + DeserializeOwned,
                  EF: Serialize + DeserializeOwned,
                  MT::Commitment: Serialize + DeserializeOwned,
                  MT::Proof: Serialize + DeserializeOwned")]
pub struct WarpTerminalStep<F: Send + Sync + Clone, EF, MT: Mmcs<F>> {
    /// Number of fresh witnesses accumulated by this step.
    pub num_fresh: usize,
    /// Accumulator instance output by this step.
    pub instance: AccumulatorInstance<EF, MT::Commitment>,
    /// WARP proof of this step, with Merkle-authenticated shift openings.
    pub proof: WarpProof<F, EF, MT::Commitment, MT::Proof, WhirLeafOpening<EF, MT::Proof>>,
}

/// Proof of a linear WARP chain: every `V_ACC` transcript plus the compact
/// terminal proof `T` of the chain's [`TerminalFinalizer`].
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "F: Serialize + DeserializeOwned + Send + Sync + Clone,
                  EF: Serialize + DeserializeOwned,
                  MT::Commitment: Serialize + DeserializeOwned,
                  MT::Proof: Serialize + DeserializeOwned,
                  T: Serialize + DeserializeOwned")]
pub struct WarpTerminalProof<
    F: Send + Sync + Clone,
    EF,
    MT: Mmcs<F>,
    T = BooleanTerminalProof<F, EF, MT>,
> {
    /// Accumulation steps in order.
    pub steps: Vec<WarpTerminalStep<F, EF, MT>>,
    /// Compact proof of the relaxed decider for the last accumulator.
    pub terminal: T,
}

/// Prover and verifier of a linear WARP chain over the PESAT relation of
/// its finalizer `Fin` (Boolean witnesses by default), decided by one WHIR
/// proof on the terminal accumulator.
#[derive(Debug)]
pub struct WarpTerminalSystem<
    'a,
    F,
    EF,
    MT,
    Challenger,
    Dft,
    const DIGEST_ELEMS: usize,
    Fin = BooleanTerminalFinalizer<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>,
> where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    MT: Mmcs<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
    mmcs: &'a MT,
    code: &'a ReedSolomonCode<F, Dft>,
    config: WarpTerminalConfig,
    backend: WhirLeafAccumulatorBackend<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>,
    finalizer: Fin,
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize>
    WarpTerminalSystem<
        'a,
        F,
        EF,
        MT,
        Challenger,
        Dft,
        DIGEST_ELEMS,
        BooleanTerminalFinalizer<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS>,
    >
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField + Serialize + DeserializeOwned,
    MT: Mmcs<F> + Sync,
    MT::Commitment: Clone + PartialEq + Serialize + DeserializeOwned,
    MT::Proof: Clone + Serialize + DeserializeOwned,
    MT::Error: Debug,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + CanSampleUniformBits<F>
        + CanObserve<MT::Commitment>
        + Clone,
    Dft: TwoAdicSubgroupDft<F>,
{
    /// Assemble the system for the Boolean PESAT relation.
    ///
    /// `mmcs` commits the stacked fresh codewords of each step. `pcs` is the
    /// WHIR instance that commits accumulators and proves the terminal
    /// openings.
    ///
    /// # Panics
    ///
    /// The conditions of [`Self::with_finalizer`] and
    /// [`BooleanTerminalFinalizer::new`].
    pub fn new(
        mmcs: &'a MT,
        pcs: &'a WhirPcs<EF, F, MT, Challenger, Dft, DIGEST_ELEMS>,
        code: &'a ReedSolomonCode<F, Dft>,
        pesat: &'a BooleanPesat<F, EF>,
        config: WarpTerminalConfig,
    ) -> Self {
        let finalizer = BooleanTerminalFinalizer::new(TerminalRootSystem::new(pcs, code), pesat);
        Self::with_finalizer(mmcs, pcs, code, finalizer, config)
    }
}

/// Check that the public values a proof carries for the fresh instances of a
/// step equal the expected ones.
///
/// With `explicit_len == 0` the proof must carry none and `expected` may be
/// absent; otherwise `expected` must hold one list of `explicit_len` values
/// per fresh instance, equal to the proof's.
fn check_explicit_instances<F, EF>(
    explicit_len: usize,
    num_fresh: usize,
    expected: Option<&[Vec<F>]>,
    proof: &[Vec<EF>],
) -> Result<(), TerminalRootError>
where
    F: Field,
    EF: ExtensionField<F>,
{
    if explicit_len == 0 {
        if !proof.is_empty() {
            return Err(TerminalRootError::ExplicitInstances(
                "the proof carries public values for a relation without any",
            ));
        }
        if expected.is_some_and(|e| e.iter().any(|x| !x.is_empty())) {
            return Err(TerminalRootError::ExplicitInstances(
                "public values expected for a relation without any",
            ));
        }
        return Ok(());
    }
    let expected = expected.ok_or(TerminalRootError::ExplicitInstances(
        "no expected public values for the step",
    ))?;
    if expected.len() != num_fresh || proof.len() != num_fresh {
        return Err(TerminalRootError::ExplicitInstances(
            "public-value instance count differs from the number of fresh inputs",
        ));
    }
    for (expected, proved) in expected.iter().zip(proof) {
        if expected.len() != explicit_len || proved.len() != explicit_len {
            return Err(TerminalRootError::ExplicitInstances(
                "public-value count differs from the relation's",
            ));
        }
        if expected
            .iter()
            .zip(proved)
            .any(|(&want, &got)| EF::from(want) != got)
        {
            return Err(TerminalRootError::ExplicitInstances(
                "public values differ from the expected ones",
            ));
        }
    }
    Ok(())
}

impl<'a, F, EF, MT, Challenger, Dft, const DIGEST_ELEMS: usize, Fin>
    WarpTerminalSystem<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS, Fin>
where
    F: TwoAdicField + Ord,
    EF: ExtensionField<F> + TwoAdicField + Serialize + DeserializeOwned,
    MT: Mmcs<F> + Sync,
    MT::Commitment: Clone + PartialEq + Serialize + DeserializeOwned,
    MT::Proof: Clone + Serialize + DeserializeOwned,
    MT::Error: Debug,
    Challenger: FieldChallenger<F>
        + GrindingChallenger<Witness = F>
        + CanSampleUniformBits<F>
        + CanObserve<MT::Commitment>
        + Clone,
    Dft: TwoAdicSubgroupDft<F>,
    Fin: TerminalFinalizer<F, EF, MT, Challenger, DIGEST_ELEMS>,
{
    /// Assemble the system around a finalizer.
    ///
    /// `mmcs` commits the stacked fresh codewords of each step. `pcs` is the
    /// WHIR instance that commits accumulators and proves the terminal
    /// openings; `finalizer` must have been built on the same `pcs` and
    /// `code`.
    ///
    /// # Panics
    ///
    /// - WHIR's round-zero proximity radius must not exceed `delta_ACC`:
    ///   the codeword WHIR extracts for the terminal table must be one the
    ///   relaxed WARP decider accepts.
    /// - The conditions of [`WhirLeafAccumulatorBackend::new`].
    pub fn with_finalizer(
        mmcs: &'a MT,
        pcs: &'a WhirPcs<EF, F, MT, Challenger, Dft, DIGEST_ELEMS>,
        code: &'a ReedSolomonCode<F, Dft>,
        finalizer: Fin,
        config: WarpTerminalConfig,
    ) -> Self {
        let delta_whir = pcs.initial_proximity_delta();
        assert!(
            // Tolerate the rounding of `1 - 2^{log2(1 - delta)}`.
            delta_whir <= config.delta_acc + 1e-9,
            "WHIR proximity radius {delta_whir} exceeds the WARP proximity bound {}",
            config.delta_acc
        );
        let mut rate = 1.0_f64;
        for _ in 0..code.log_inv_rate() {
            rate *= 0.5;
        }
        assert!(
            config.delta_acc < 1.0 - rate,
            "delta_ACC = {} must be below the capacity radius 1 - rate = {}",
            config.delta_acc,
            1.0 - rate
        );
        Self {
            mmcs,
            code,
            config,
            backend: WhirLeafAccumulatorBackend::new(pcs, code),
            finalizer,
        }
    }

    /// The accumulator commitment backend.
    pub const fn backend(
        &self,
    ) -> &WhirLeafAccumulatorBackend<'a, F, EF, MT, Challenger, Dft, DIGEST_ELEMS> {
        &self.backend
    }

    /// The compact terminal finalizer.
    pub const fn finalizer(&self) -> &Fin {
        &self.finalizer
    }

    /// The chain parameters.
    pub const fn config(&self) -> WarpTerminalConfig {
        self.config
    }

    /// Length `kappa` of the explicit instance (public values) of the relation.
    fn explicit_len(&self) -> usize {
        self.finalizer.pesat().shape().explicit_len
    }

    fn check_arity(num_fresh: usize, has_prior: bool) -> Result<(), TerminalRootError> {
        match num_fresh.checked_add(usize::from(has_prior)) {
            Some(total) if total >= 2 && total.is_power_of_two() => Ok(()),
            _ => Err(TerminalRootError::Shape(
                "each step needs a power-of-two number of inputs, at least two",
            )),
        }
    }

    /// The public values of step `index`; empty lists when the relation has
    /// none and `step_explicit` is empty.
    fn step_explicit(
        explicit_len: usize,
        step_explicit: &[Vec<Vec<F>>],
        index: usize,
    ) -> Result<&[Vec<F>], TerminalRootError> {
        if explicit_len == 0 && step_explicit.is_empty() {
            return Ok(&[]);
        }
        step_explicit
            .get(index)
            .map(Vec::as_slice)
            .ok_or(TerminalRootError::Shape("one public-value list per step"))
    }

    /// Prove one accumulation step.
    ///
    /// `fresh_explicit[i]` holds the public values (explicit instance) of
    /// `fresh[i]`; it must be empty, or hold empty lists, for a relation
    /// without public values. `prior` is the accumulator of the previous
    /// step, absent for the first step. Every step starts from a clone of
    /// `base_challenger`.
    pub fn accumulate(
        &self,
        base_challenger: &Challenger,
        fresh: &[Vec<F>],
        fresh_explicit: &[Vec<F>],
        prior: Option<TerminalAccumulator<F, EF, MT, DIGEST_ELEMS>>,
    ) -> Result<
        (
            TerminalAccumulator<F, EF, MT, DIGEST_ELEMS>,
            WarpTerminalStep<F, EF, MT>,
        ),
        TerminalRootError,
    > {
        Self::check_arity(fresh.len(), prior.is_some())?;
        if fresh.iter().any(|w| w.len() != self.code.msg_len()) {
            return Err(TerminalRootError::Shape("fresh witness length"));
        }
        let explicit_len = self.explicit_len();
        let explicit_ok = if explicit_len == 0 {
            fresh_explicit.iter().all(Vec::is_empty)
        } else {
            fresh_explicit.len() == fresh.len()
                && fresh_explicit.iter().all(|x| x.len() == explicit_len)
        };
        if !explicit_ok {
            return Err(TerminalRootError::Shape(
                "one explicit instance of the relation's length per fresh witness",
            ));
        }
        let priors: Vec<_> = prior.into_iter().collect();
        let prover = WarpProver::new(
            self.mmcs,
            self.code,
            self.finalizer.pesat(),
            self.config.params,
        );
        let mut challenger = base_challenger.clone();
        let (next, proof) = prover.prove_with_accumulator_backend(
            &mut challenger,
            &self.backend,
            fresh,
            fresh_explicit,
            &priors,
        );
        let step = WarpTerminalStep {
            num_fresh: fresh.len(),
            instance: next.instance.clone(),
            proof,
        };
        Ok((next, step))
    }

    /// Prove a whole chain. `step_witnesses[k]` holds the fresh witnesses of
    /// step `k` and `step_explicit[k]` their public values (pass `&[]` for a
    /// relation without public values).
    pub fn prove(
        &self,
        base_challenger: &Challenger,
        step_witnesses: &[Vec<Vec<F>>],
        step_explicit: &[Vec<Vec<F>>],
    ) -> Result<
        (
            AccumulatorInstance<EF, MT::Commitment>,
            WarpTerminalProof<F, EF, MT, Fin::Proof>,
        ),
        TerminalRootError,
    > {
        if step_witnesses.is_empty() {
            return Err(TerminalRootError::Shape("a chain needs at least one step"));
        }
        if self.explicit_len() != 0 && step_explicit.len() != step_witnesses.len() {
            return Err(TerminalRootError::Shape("one public-value list per step"));
        }
        let mut current = None;
        let mut steps = Vec::with_capacity(step_witnesses.len());
        for (index, fresh) in step_witnesses.iter().enumerate() {
            let explicit = Self::step_explicit(self.explicit_len(), step_explicit, index)?;
            let (next, step) = self.accumulate(base_challenger, fresh, explicit, current.take())?;
            steps.push(step);
            current = Some(next);
        }
        let last = current.ok_or(TerminalRootError::Shape("a chain needs at least one step"))?;
        let instance = last.instance.clone();
        let mut challenger = base_challenger.clone();
        let terminal = self.finalizer.prove(&mut challenger, last)?;
        Ok((instance, WarpTerminalProof { steps, terminal }))
    }

    /// Replay `V_ACC` for every step and return the terminal instance.
    ///
    /// `expected_explicit[k][i]` are the public values the verifier expects
    /// for fresh instance `i` of step `k`; the proof's values must equal them
    /// in count, length and value. Pass `&[]` for a relation without public
    /// values.
    ///
    /// Every shift-query opening is checked here, by Merkle path, against
    /// the root of the oracle it opens.
    pub fn verify_steps(
        &self,
        base_challenger: &Challenger,
        steps: &[WarpTerminalStep<F, EF, MT>],
        expected_explicit: &[Vec<Vec<F>>],
    ) -> Result<AccumulatorInstance<EF, MT::Commitment>, TerminalRootError> {
        if steps.is_empty() {
            return Err(TerminalRootError::Shape("a chain needs at least one step"));
        }
        let explicit_len = self.explicit_len();
        if explicit_len != 0 && expected_explicit.len() != steps.len() {
            return Err(TerminalRootError::ExplicitInstances(
                "one expected public-value list per step",
            ));
        }
        let verifier = WarpVerifier::new(
            self.mmcs,
            self.code,
            self.finalizer.pesat(),
            self.config.params,
        );
        let mut previous: Option<&AccumulatorInstance<EF, MT::Commitment>> = None;
        for (index, step) in steps.iter().enumerate() {
            Self::check_arity(step.num_fresh, previous.is_some())?;
            check_explicit_instances(
                explicit_len,
                step.num_fresh,
                expected_explicit.get(index).map(Vec::as_slice),
                &step.proof.fresh_explicit_instances,
            )?;
            let priors = previous.map_or(&[][..], core::slice::from_ref);
            let mut challenger = base_challenger.clone();
            verifier
                .verify_with_accumulator_backend(
                    &mut challenger,
                    &self.backend,
                    step.num_fresh,
                    priors,
                    &step.instance,
                    &step.proof,
                )
                .map_err(|source| TerminalRootError::Step {
                    step: index,
                    source,
                })?;
            previous = Some(&step.instance);
        }
        previous
            .cloned()
            .ok_or(TerminalRootError::Shape("a chain needs at least one step"))
    }

    /// Verify a whole chain: `V_ACC` for every step, then the terminal proof.
    ///
    /// `expected_explicit` is as for [`Self::verify_steps`].
    pub fn verify(
        &self,
        base_challenger: &Challenger,
        proof: &WarpTerminalProof<F, EF, MT, Fin::Proof>,
        expected_explicit: &[Vec<Vec<F>>],
    ) -> Result<AccumulatorInstance<EF, MT::Commitment>, TerminalRootError> {
        let instance = self.verify_steps(base_challenger, &proof.steps, expected_explicit)?;
        let mut challenger = base_challenger.clone();
        self.finalizer
            .verify(&mut challenger, &instance, &proof.terminal)?;
        Ok(instance)
    }

    /// Witness-carrying exact decider `D_ACC` for an accumulator in this
    /// commitment layout.
    ///
    /// Recomputes the commitment from the codeword and checks `f = C(w)`,
    /// `MLE(f)(alpha) = mu` and `P_b(beta, w) = eta`, with `beta = (tau, x)`
    /// split as in the accumulator. Linear in the witness; kept as the
    /// non-succinct fallback and as the test oracle for the compact terminal
    /// proof.
    pub fn decide(
        &self,
        instance: &AccumulatorInstance<EF, MT::Commitment>,
        codeword: &[EF],
        message: &[EF],
    ) -> Result<(), TerminalRootError> {
        let shape = self.finalizer.pesat().shape();
        if codeword.len() != self.code.codeword_len()
            || message.len() != self.code.msg_len()
            || instance.alpha.len() != self.code.log_codeword_len()
            || instance.beta.len() != shape.beta_len()
        {
            return Err(TerminalRootError::Shape("decider witness"));
        }
        let (root, _) = AccumulatorCommitmentBackend::<F, EF, Challenger>::commit_with_message(
            &self.backend,
            codeword.to_vec(),
            message,
        )
        .map_err(|err| TerminalRootError::Decider(format!("{err}")))?;
        if root != instance.rt {
            return Err(TerminalRootError::Decider("commitment mismatch".into()));
        }
        if self.code.encode_algebra::<EF>(message) != codeword {
            return Err(TerminalRootError::Decider(
                "codeword is not C(message)".into(),
            ));
        }
        let mu = Poly::eval_ext_slice::<F>(codeword, &Point::new(instance.alpha.clone()));
        if mu != instance.mu {
            return Err(TerminalRootError::Decider("codeword MLE at alpha".into()));
        }
        let (tau, explicit) = instance.beta.split_at(shape.log_constraints);
        let tau_eq = Poly::<EF>::new_from_point(tau, EF::ONE);
        let z: Vec<EF>;
        let z = if explicit.is_empty() {
            message
        } else {
            z = explicit.iter().chain(message).copied().collect();
            &z
        };
        if self
            .finalizer
            .pesat()
            .evaluate_bundled(tau_eq.as_slice(), z)
            != instance.eta
        {
            return Err(TerminalRootError::Decider("bundled PESAT value".into()));
        }
        Ok(())
    }
}
