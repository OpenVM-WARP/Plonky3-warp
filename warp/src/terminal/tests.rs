use alloc::vec;
use alloc::vec::Vec;

use p3_challenger::{CanObserve, DuplexChallenger, FieldChallenger};
use p3_dft::Radix2DFTSmallBatch;
use p3_field::extension::BinomialExtensionField;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_koala_bear::{KoalaBear, Poseidon2KoalaBear};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use p3_whir::parameters::{
    FoldingFactor, ProtocolParameters, SecurityAssumption, SumcheckStrategy,
};
use p3_whir::pcs::WhirBatchedDeferredProverOracle;
use p3_whir::pcs::WhirPcs;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::*;
use crate::accumulator::{Accumulator, AccumulatorInstance};
use crate::code::ReedSolomonCode;
use crate::protocol::{AccumulatorCommitmentBackend, WarpParams};
use crate::relation::BooleanPesat;

type F = KoalaBear;
type EF = BinomialExtensionField<F, 4>;
pub(super) type Dft = Radix2DFTSmallBatch<F>;
type Perm = Poseidon2KoalaBear<16>;
pub(super) type TestChallenger = DuplexChallenger<F, Perm, 16, 8>;
type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;
type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;
type PackedF = <F as Field>::Packing;
pub(super) type MyMmcs = MerkleTreeMmcs<PackedF, PackedF, MyHash, MyCompress, 2, 8>;
pub(super) type TestWhirPcs = WhirPcs<EF, F, MyMmcs, TestChallenger, Dft, 8>;
type TestSystem<'a> = WarpTerminalSystem<'a, F, EF, MyMmcs, TestChallenger, Dft, 8>;
type TestProof = WarpTerminalProof<F, EF, MyMmcs>;
type TestInstance = AccumulatorInstance<EF, <MyMmcs as p3_commit::Mmcs<F>>::Commitment>;

/// Unique-decoding radius at rate 1/2.
pub(super) const DELTA_UD_HALF: f64 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    WhirBoolean,
    Systematic,
}

struct Fixture {
    mmcs: MyMmcs,
    pcs: TestWhirPcs,
    code: ReedSolomonCode<F, Dft>,
    pesat: BooleanPesat<F, EF>,
}

pub(super) fn challenger() -> TestChallenger {
    let perm = Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(2));
    DuplexChallenger::new(perm)
}

pub(super) fn mmcs() -> MyMmcs {
    let perm = Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(3));
    MyMmcs::new(MyHash::new(perm.clone()), MyCompress::new(perm), 0)
}

pub(super) fn pcs(
    num_variables: usize,
    log_inv_rate: usize,
    folding: usize,
    soundness_type: SecurityAssumption,
) -> TestWhirPcs {
    let params = ProtocolParameters {
        security_level: 24,
        pow_bits: 0,
        round_log_inv_rates: vec![],
        folding_factor: FoldingFactor::Constant(folding),
        soundness_type,
        starting_log_inv_rate: log_inv_rate,
    };
    TestWhirPcs::new(
        num_variables,
        params,
        Dft::default(),
        SumcheckStrategy::Classic,
        mmcs(),
    )
}

fn fixture(log_msg: usize, log_inv_rate: usize, folding: usize, layout: Layout) -> Fixture {
    let pcs = pcs(
        log_msg,
        log_inv_rate,
        folding,
        SecurityAssumption::UniqueDecoding,
    );
    let code = match layout {
        Layout::WhirBoolean => ReedSolomonCode::new_whir_boolean(
            log_msg,
            log_inv_rate,
            pcs.initial_folding_factor(),
            Dft::default(),
        ),
        Layout::Systematic => {
            ReedSolomonCode::new_systematic(log_msg, log_inv_rate, Dft::default())
        }
    };
    Fixture {
        mmcs: mmcs(),
        pcs,
        code,
        pesat: BooleanPesat::new(log_msg, b"BooleanPesat/terminal-tests".to_vec()),
    }
}

fn system(fx: &Fixture) -> TestSystem<'_> {
    system_with_delegation(fx, true)
}

fn system_with_delegation(fx: &Fixture, enabled: bool) -> TestSystem<'_> {
    let root = TerminalRootSystem::new(&fx.pcs, &fx.code).with_mle_delegation(enabled);
    assert_eq!(
        root.mle_delegation_enabled(),
        enabled && fx.code.whir_log_fold().is_some()
    );
    WarpTerminalSystem::with_finalizer(
        &fx.mmcs,
        &fx.pcs,
        &fx.code,
        BooleanTerminalFinalizer::new(root, &fx.pesat),
        WarpTerminalConfig::new(WarpParams::new(1, 6), DELTA_UD_HALF),
    )
}

fn boolean_witness(rng: &mut SmallRng, len: usize) -> Vec<F> {
    (0..len).map(|_| F::from_bool(rng.random())).collect()
}

/// Fresh witnesses for a chain of `steps` steps with fan-in `arity`.
fn chain_witnesses(rng: &mut SmallRng, len: usize, arity: usize, steps: usize) -> Vec<Vec<Vec<F>>> {
    (0..steps)
        .map(|step| {
            let fresh = if step == 0 { arity } else { arity - 1 };
            (0..fresh).map(|_| boolean_witness(rng, len)).collect()
        })
        .collect()
}

fn prove_chain(fx: &Fixture, arity: usize, steps: usize, seed: u64) -> (TestInstance, TestProof) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let witnesses = chain_witnesses(&mut rng, fx.code.msg_len(), arity, steps);
    system(fx)
        .prove(&challenger(), &witnesses, &[])
        .expect("honest chain proves")
}

#[test]
fn whir_leaf_matrix_is_whir_initial_oracle() {
    let mut rng = SmallRng::seed_from_u64(0x7e51);
    for (log_msg, log_inv_rate, folding) in [(4, 1, 1), (5, 1, 2), (6, 2, 3), (6, 1, 4)] {
        for layout in [Layout::WhirBoolean, Layout::Systematic] {
            let fx = fixture(log_msg, log_inv_rate, folding, layout);
            let log_fold = fx.pcs.initial_folding_factor();
            let message: Vec<EF> = (0..fx.code.msg_len()).map(|_| rng.random()).collect();
            let codeword = fx.code.encode_algebra::<EF>(&message);

            // WHIR's own encoder, applied to the table WHIR commits.
            let table = fx.code.whir_table_from_message(&message, log_fold);
            let expected = fx
                .pcs
                .encode_extension_initial_oracle(RowMajorMatrix::new(table, 1));
            // The leaf-local basis change, applied to WARP's codeword.
            let actual = fx.code.whir_leaf_matrix(&codeword, log_fold);
            assert_eq!(
                &actual,
                expected.encoded_matrix(),
                "layout {layout:?}, m = {log_msg}, rate = {log_inv_rate}, fold = {log_fold}"
            );
        }
    }
}

#[test]
fn shift_opening_authenticates_every_codeword_position() {
    let mut rng = SmallRng::seed_from_u64(0x7e52);
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let sys = system(&fx);
    let backend = sys.backend();
    let message: Vec<EF> = (0..fx.code.msg_len()).map(|_| rng.random()).collect();
    let codeword = fx.code.encode_algebra::<EF>(&message);
    let (root, data) = AccumulatorCommitmentBackend::<F, EF, TestChallenger>::commit_with_message(
        backend,
        codeword.clone(),
        &message,
    )
    .expect("commit");

    for (index, &expected) in codeword.iter().enumerate() {
        let (value, opening) =
            AccumulatorCommitmentBackend::<F, EF, TestChallenger>::open(backend, &data, index)
                .expect("open");
        assert_eq!(value, expected);
        let verify = |index: usize, value: EF, opening: &WhirLeafOpening<EF, _>| {
            AccumulatorCommitmentBackend::<F, EF, TestChallenger>::verify_opening(
                backend,
                &root,
                fx.code.log_codeword_len(),
                index,
                value,
                opening,
            )
        };
        verify(index, value, &opening).expect("honest opening verifies");
        assert!(verify(index, value + EF::ONE, &opening).is_err());
        // The same row cannot authenticate a position in another leaf.
        let other = (index + 1) % codeword.len();
        if fx.code.whir_leaf_row(other, backend.log_fold())
            != fx.code.whir_leaf_row(index, backend.log_fold())
        {
            assert!(verify(other, value, &opening).is_err());
        }
        let mut tampered = opening.clone();
        tampered.row[0] += EF::ONE;
        assert!(verify(index, value, &tampered).is_err());
    }
}

#[test]
fn whir_opening_equals_witness_mle_at_random_point() {
    let mut rng = SmallRng::seed_from_u64(0x7e53);
    let fx = fixture(6, 1, 2, Layout::WhirBoolean);
    let sys = system(&fx);
    let root_system = *sys.finalizer().root();
    let witness: Vec<EF> = (0..fx.code.msg_len()).map(|_| rng.random()).collect();
    let codeword = fx.code.encode_algebra::<EF>(&witness);
    let (root, data) = AccumulatorCommitmentBackend::<F, EF, TestChallenger>::commit_with_message(
        sys.backend(),
        codeword,
        &witness,
    )
    .expect("commit");

    let point = Point::<EF>::rand(&mut rng, fx.code.log_msg_len());
    let value = Poly::new(witness).eval_ext::<F>(&point);
    let claims = vec![RootClaim {
        point: RootClaimPoint::MsgMle(point.as_slice().to_vec()),
        value,
    }];

    let mut prover_challenger = challenger();
    prover_challenger.observe(root.clone());
    let proof = root_system
        .prove_claims(&mut prover_challenger, data, &claims)
        .expect("honest opening");
    // WHIR receives the residual constraint and its own out-of-domain ones.
    assert_eq!(
        root_system.num_whir_constraints(),
        1 + fx.pcs.commitment_ood_samples()
    );

    let mut verifier_challenger = challenger();
    verifier_challenger.observe(root.clone());
    root_system
        .verify_claims(&mut verifier_challenger, &root, &claims, &proof)
        .expect("opening equals MLE of the witness");

    let wrong = vec![RootClaim {
        point: claims[0].point.clone(),
        value: value + EF::ONE,
    }];
    let mut verifier_challenger = challenger();
    verifier_challenger.observe(root.clone());
    assert!(
        root_system
            .verify_claims(&mut verifier_challenger, &root, &wrong, &proof)
            .is_err()
    );
}

#[test]
fn chain_completeness_across_layouts_arities_and_lengths() {
    for layout in [Layout::WhirBoolean, Layout::Systematic] {
        for (arity, steps) in [(2, 1), (2, 3), (4, 1), (4, 2), (8, 1), (8, 3)] {
            let fx = fixture(5, 1, 2, layout);
            let witnesses = chain_witnesses(
                &mut SmallRng::seed_from_u64(0xc0de + arity as u64),
                fx.code.msg_len(),
                arity,
                steps,
            );
            for &enabled in if layout == Layout::WhirBoolean {
                &[true, false][..]
            } else {
                &[true]
            } {
                let sys = system_with_delegation(&fx, enabled);
                let (instance, proof) = sys
                    .prove(&challenger(), &witnesses, &[])
                    .expect("honest chain proves");
                assert_eq!(proof.steps.len(), steps);
                assert_eq!(
                    proof.terminal.opening.mle_delegations.len(),
                    usize::from(sys.finalizer().root().mle_delegation_enabled())
                );
                let verified = sys
                    .verify(&challenger(), &proof, &[])
                    .unwrap_or_else(|err| panic!("{layout:?} arity {arity} steps {steps}: {err}"));
                assert_eq!(verified, instance);
            }
        }
    }
}

#[test]
fn root_delegation_off_preserves_legacy_transcript_and_prefix() {
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let sys = system_with_delegation(&fx, false);
    let root_system = sys.finalizer().root();
    let mut rng = SmallRng::seed_from_u64(0x763a);
    let witness: Vec<EF> = (0..fx.code.msg_len()).map(|_| rng.random()).collect();
    let codeword = fx.code.encode_algebra::<EF>(&witness);
    let alpha = Point::rand(&mut rng, fx.code.log_codeword_len());
    let codeword_poly = Poly::new(codeword.clone());
    let alpha_b = Point::rand(&mut rng, fx.code.log_codeword_len());
    let message_point = Point::rand(&mut rng, fx.code.log_msg_len());
    let claims = [
        RootClaim {
            point: RootClaimPoint::Mle(alpha.as_slice().to_vec()),
            value: codeword_poly.eval_ext::<F>(&alpha),
        },
        RootClaim {
            point: RootClaimPoint::MsgMle(message_point.as_slice().to_vec()),
            value: Poly::new(witness.clone()).eval_ext::<F>(&message_point),
        },
        RootClaim {
            point: RootClaimPoint::Mle(alpha_b.as_slice().to_vec()),
            value: codeword_poly.eval_ext::<F>(&alpha_b),
        },
    ];
    let commit = || {
        AccumulatorCommitmentBackend::<F, EF, TestChallenger>::commit_with_message(
            sys.backend(),
            codeword.clone(),
            &witness,
        )
        .expect("commit")
    };
    let (root, data) = commit();
    let mut legacy_challenger = challenger();
    legacy_challenger.observe(root.clone());
    let (sumcheck, point, residual_eval) = prove_claim_reduction(
        &mut legacy_challenger,
        fx.pcs.extension_message(&data),
        &claims,
        Some(fx.code.log_codeword_len()),
        |claim| {
            Ok(match claim {
                RootClaimPoint::Mle(point) => fx
                    .code
                    .whir_table_codeword_mle_weights(point, root_system.log_fold()),
                _ => message_claim_weights(claim).expect("message claim"),
            })
        },
        true,
    )
    .expect("legacy root reduction");
    let whir = fx
        .pcs
        .open_grouped_batched_deferred(
            vec![WhirBatchedDeferredProverOracle::Extension {
                coeff: EF::ONE,
                data,
            }],
            Point::new(point),
            residual_eval,
            &mut legacy_challenger,
        )
        .expect("legacy opening");
    let legacy =
        postcard::to_allocvec(&(sumcheck, residual_eval, whir)).expect("legacy root bytes");

    let mut off_challenger = challenger();
    off_challenger.observe(root.clone());
    let proof = root_system
        .prove_claims(&mut off_challenger, commit().1, &claims)
        .expect("OFF opening");
    assert_eq!(
        off_challenger.sample_algebra_element::<EF>(),
        legacy_challenger.sample_algebra_element::<EF>()
    );
    let mut expected = legacy;
    expected.push(0);
    assert_eq!(
        postcard::to_allocvec(&proof).expect("OFF root bytes"),
        expected
    );

    let on_system = root_system.with_mle_delegation(true);
    let verifier = |root_system: &TerminalRootSystem<'_, F, EF, MyMmcs, TestChallenger, Dft, 8>,
                    proof: &RootLinearOpeningProof<F, EF, MyMmcs>| {
        let mut verifier_challenger = challenger();
        verifier_challenger.observe(root.clone());
        root_system.verify_claims(&mut verifier_challenger, &root, &claims, proof)
    };
    verifier(root_system, &proof).expect("OFF opening verifies");
    assert!(matches!(
        verifier(&on_system, &proof),
        Err(TerminalRootError::Shape("codeword-MLE delegation count"))
    ));
    let mut on_challenger = challenger();
    on_challenger.observe(root.clone());
    let mut on_proof = on_system
        .prove_claims(&mut on_challenger, commit().1, &claims)
        .expect("ON opening");
    assert!(matches!(
        verifier(root_system, &on_proof),
        Err(TerminalRootError::Shape("codeword-MLE delegation count"))
    ));
    assert_eq!(on_proof.mle_delegations.len(), 2);
    verifier(&on_system, &on_proof).expect("ON opening verifies");
    on_proof.mle_delegations.swap(0, 1);
    assert!(matches!(
        verifier(&on_system, &on_proof),
        Err(TerminalRootError::MleDelegation(_))
    ));
}

#[test]
fn compact_terminal_proof_agrees_with_witness_decider() {
    for layout in [Layout::WhirBoolean, Layout::Systematic] {
        let fx = fixture(5, 1, 2, layout);
        let sys = system(&fx);
        let mut rng = SmallRng::seed_from_u64(0xdec1);
        let witnesses = chain_witnesses(&mut rng, fx.code.msg_len(), 4, 2);
        let mut current = None;
        for fresh in &witnesses {
            let (next, _) = sys
                .accumulate(&challenger(), fresh, &[], current.take())
                .expect("step");
            current = Some(next);
        }
        let last = current.expect("accumulator");
        let instance = last.instance.clone();
        let (codeword, message) = (last.witness.f.clone(), last.witness.w.clone());

        sys.decide(&instance, &codeword, &message)
            .expect("exact decider accepts the honest terminal witness");
        let proof = sys
            .finalizer()
            .prove(&mut challenger(), last)
            .expect("compact terminal proof");
        sys.finalizer()
            .verify(&mut challenger(), &instance, &proof)
            .expect("compact terminal proof verifies");

        // Both reject the same false statements.
        let tampers: [fn(&mut TestInstance); 4] = [
            |i| i.mu += EF::ONE,
            |i| i.eta += EF::ONE,
            |i| i.alpha[0] += EF::ONE,
            |i| i.beta[0] += EF::ONE,
        ];
        for tamper in tampers {
            let mut wrong = instance.clone();
            tamper(&mut wrong);
            assert!(sys.decide(&wrong, &codeword, &message).is_err());
            assert!(
                sys.finalizer()
                    .verify(&mut challenger(), &wrong, &proof)
                    .is_err()
            );
        }
    }
}

#[test]
fn terminal_prover_refuses_false_mu_and_eta() {
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let sys = system(&fx);
    let mut rng = SmallRng::seed_from_u64(0xdec2);
    let tampers: [fn(&mut TestInstance); 2] = [|i| i.mu += EF::ONE, |i| i.eta += EF::ONE];
    for tamper in tampers {
        let witnesses = chain_witnesses(&mut rng, fx.code.msg_len(), 2, 1);
        let (mut last, _) = sys
            .accumulate(&challenger(), &witnesses[0], &[], None)
            .expect("step");
        tamper(&mut last.instance);
        assert!(matches!(
            sys.finalizer().prove(&mut challenger(), last),
            Err(TerminalRootError::UnsatisfiedClaim)
        ));
    }
}

#[test]
fn chain_rejects_non_boolean_witness() {
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let sys = system(&fx);
    let mut rng = SmallRng::seed_from_u64(0xb001);
    let mut witnesses = chain_witnesses(&mut rng, fx.code.msg_len(), 4, 2);
    witnesses[1][0][3] = F::TWO;
    let (_, proof) = sys
        .prove(&challenger(), &witnesses, &[])
        .expect("the prover still emits a transcript");
    match sys.verify(&challenger(), &proof, &[]) {
        Err(TerminalRootError::Step { step: 1, .. }) => {}
        other => panic!(
            "expected V_ACC to reject step 1, got {other:?}",
            other = other.err()
        ),
    }
}

#[test]
fn chain_rejects_tampered_shift_openings() {
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let sys = system(&fx);
    let (_, proof) = prove_chain(&fx, 4, 2, 0x5417);

    let rejects_step_one = |proof: &TestProof| {
        matches!(
            sys.verify(&challenger(), proof, &[]),
            Err(TerminalRootError::Step { step: 1, .. })
        )
    };

    // Accumulator leaf row.
    let mut tampered = proof.clone();
    tampered.steps[1].proof.acc_merkle_proofs[0][0].row[0] += EF::ONE;
    assert!(rejects_step_one(&tampered));

    // Accumulator shift answer.
    let mut tampered = proof.clone();
    tampered.steps[1].proof.acc_shift_answers[0][0][0] += EF::ONE;
    assert!(rejects_step_one(&tampered));

    // Fresh shift answer under the stacked root rt_0.
    let mut tampered = proof.clone();
    tampered.steps[1].proof.fresh_shift_answers[0][0] += F::ONE;
    assert!(rejects_step_one(&tampered));

    // A different accumulator root: its openings no longer authenticate.
    let mut tampered = proof.clone();
    tampered.steps[0].instance.rt = proof.steps[1].instance.rt.clone();
    assert!(sys.verify(&challenger(), &tampered, &[]).is_err());
}

#[test]
fn terminal_rejects_tampered_proof_values() {
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let sys = system(&fx);
    let (_, proof) = prove_chain(&fx, 2, 2, 0x7a3b);

    let mut tampered = proof.clone();
    tampered.terminal.message_eval += EF::ONE;
    assert!(sys.verify(&challenger(), &tampered, &[]).is_err());

    let mut tampered = proof.clone();
    tampered.terminal.opening.residual_eval += EF::ONE;
    assert!(sys.verify(&challenger(), &tampered, &[]).is_err());

    let mut tampered = proof.clone();
    tampered.terminal.pesat_sumcheck.round_polys[0][0] += EF::ONE;
    assert!(sys.verify(&challenger(), &tampered, &[]).is_err());

    let mut tampered = proof.clone();
    tampered.terminal.pesat_sumcheck.round_polys.pop();
    assert!(sys.verify(&challenger(), &tampered, &[]).is_err());

    let mut tampered = proof;
    tampered.terminal.opening.sumcheck.polynomial_evaluations[0][0] += EF::ONE;
    assert!(sys.verify(&challenger(), &tampered, &[]).is_err());
}

#[test]
fn terminal_proof_size_does_not_grow_with_chain_length() {
    let fx = fixture(6, 1, 2, Layout::WhirBoolean);
    let size = |steps: usize| {
        let (_, proof) = prove_chain(&fx, 4, steps, 0x51e + steps as u64);
        let terminal = postcard::to_allocvec(&proof.terminal).expect("serialize");
        let chain = postcard::to_allocvec(&proof.steps).expect("serialize");
        (
            terminal.len(),
            chain.len(),
            proof.terminal.opening.whir.rounds.len(),
            proof.terminal.opening.sumcheck.num_rounds(),
        )
    };
    let (short_terminal, short_chain, short_rounds, short_sumcheck) = size(1);
    let (long_terminal, long_chain, long_rounds, long_sumcheck) = size(6);

    // Same WHIR shape: one oracle, the same number of rounds and of
    // sumcheck messages.
    assert_eq!(short_rounds, long_rounds);
    assert_eq!(short_sumcheck, long_sumcheck);
    assert_eq!(short_sumcheck, fx.code.log_msg_len());
    // Byte sizes differ only by deduplicated query openings.
    let (lo, hi) = (
        short_terminal.min(long_terminal),
        short_terminal.max(long_terminal),
    );
    assert!(
        hi * 10 <= lo * 12,
        "terminal proof size moved from {short_terminal} to {long_terminal} bytes"
    );
    // The V_ACC transcripts, by contrast, grow with the chain.
    assert!(long_chain > 4 * short_chain);
}

#[test]
#[should_panic(expected = "exceeds the WARP proximity bound")]
fn config_rejects_whir_radius_above_warp_bound() {
    let pcs = pcs(5, 1, 2, SecurityAssumption::JohnsonBound);
    let code =
        ReedSolomonCode::new_whir_boolean(5, 1, pcs.initial_folding_factor(), Dft::default());
    let pesat = BooleanPesat::<F, EF>::new(5, b"BooleanPesat/terminal-tests".to_vec());
    let mmcs = mmcs();
    let _: TestSystem<'_> = WarpTerminalSystem::new(
        &mmcs,
        &pcs,
        &code,
        &pesat,
        WarpTerminalConfig::new(WarpParams::new(1, 6), DELTA_UD_HALF),
    );
}

#[test]
fn verify_rejects_overflowing_num_fresh() {
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let sys = system(&fx);
    let (_, mut proof) = prove_chain(&fx, 2, 2, 0x0f10);
    proof.steps[1].num_fresh = usize::MAX;
    assert!(matches!(
        sys.verify(&challenger(), &proof, &[]),
        Err(TerminalRootError::Shape(_))
    ));
}

#[test]
#[should_panic(expected = "capacity radius")]
fn config_rejects_delta_acc_at_capacity() {
    let fx = fixture(5, 1, 2, Layout::WhirBoolean);
    let _: TestSystem<'_> = WarpTerminalSystem::new(
        &fx.mmcs,
        &fx.pcs,
        &fx.code,
        &fx.pesat,
        WarpTerminalConfig::new(WarpParams::new(1, 6), 0.5),
    );
}

#[test]
fn min_shift_queries_matches_hand_computed_table() {
    for (bits, delta, expected) in [
        (32, 0.25, 78),
        (100, 0.25, 241),
        (32, 0.2575, 75),
        (0, 0.25, 0),
        (1, 0.5, 1),
    ] {
        assert_eq!(
            WarpTerminalConfig::min_shift_queries_for(bits, delta),
            expected,
            "bits {bits} delta {delta}"
        );
    }
    let cfg = WarpTerminalConfig::new(WarpParams::new(1, 6), 0.25);
    assert!(cfg.shift_query_bits_at_least(2));
    assert!(!cfg.shift_query_bits_at_least(3));
}

#[test]
fn shift_query_helper_handles_invalid_and_unrepresentable_deltas() {
    let params = WarpParams::new(1, 6);
    for delta in [
        f64::NAN,
        -0.1,
        0.0,
        1.0,
        2.0,
        f64::INFINITY,
        f64::EPSILON / 8.0,
        1e-300,
    ] {
        let cfg = WarpTerminalConfig {
            params,
            delta_acc: delta,
        };
        assert_eq!(
            WarpTerminalConfig::checked_min_shift_queries_for(8, delta),
            None,
            "delta {delta}"
        );
        assert_eq!(
            WarpTerminalConfig::min_shift_queries_for(8, delta),
            usize::MAX
        );
        assert!(!cfg.shift_query_bits_at_least(8), "delta {delta}");
    }
}

/// How the test-local finalizer prover treats round polynomials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sumcheck {
    /// Send the round polynomials of the real message unchanged.
    Honest,
    /// Shift `c0` by `d / 2` whenever `h(0) + h(1)` misses the running claim,
    /// so every round check passes.
    ConsistentLiar,
}

/// Degree-three sumcheck for `sum_c eq(beta, c) msg[c] (msg[c] - 1) = claim`.
///
/// Unlike the production prover this one never refuses a false sum. Returns
/// the proof, `r_FIN`, and `MLE(msg)(r_FIN)`.
fn local_boolean_sumcheck(
    beta: &[EF],
    claim: EF,
    message: &[EF],
    mode: Sumcheck,
    challenger: &mut TestChallenger,
) -> (crate::sumcheck::SumcheckProof<EF>, Vec<EF>, EF) {
    let rounds = beta.len();
    let mut proof = crate::sumcheck::SumcheckProof::<EF>::new();
    let mut point = Vec::with_capacity(rounds);
    let mut prefix_eq = EF::ONE;
    let mut folded = message.to_vec();
    let mut claim = claim;

    for round in 0..rounds {
        let half_len = 1usize << (rounds - round - 1);
        let suffix_eq = Poly::<EF>::new_from_point(&beta[round + 1..], prefix_eq);
        let eq_const = EF::ONE - beta[round];
        let eq_linear = beta[round].double() - EF::ONE;
        let mut coeffs = vec![EF::ZERO; 4];
        for suffix in 0..half_len {
            let lo = folded[suffix];
            let diff = folded[suffix + half_len] - lo;
            let q0 = lo * (lo - EF::ONE);
            let q1 = diff * (lo.double() - EF::ONE);
            let q2 = diff.square();
            let weight = suffix_eq.as_slice()[suffix];
            coeffs[0] += weight * eq_const * q0;
            coeffs[1] += weight * (eq_const * q1 + eq_linear * q0);
            coeffs[2] += weight * (eq_const * q2 + eq_linear * q1);
            coeffs[3] += weight * eq_linear * q2;
        }
        if mode == Sumcheck::ConsistentLiar {
            let d = claim - (coeffs[0] + coeffs.iter().copied().sum::<EF>());
            coeffs[0] += d * EF::TWO.inverse();
        }
        let challenge =
            crate::sumcheck::observe_and_sample::<F, EF, _>(&mut proof, challenger, coeffs.clone());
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
    (proof, point, folded[0])
}

/// What a lying terminal prover deviates in.
struct Lie {
    /// Added to the stated `mu`.
    mu_shift: EF,
    /// Added to the stated `eta`.
    eta_shift: EF,
    sumcheck: Sumcheck,
    /// Send `1 - v` instead of `v`.
    flip_message_value: bool,
}

impl Lie {
    const NONE: Self = Self {
        mu_shift: EF::ZERO,
        eta_shift: EF::ZERO,
        sumcheck: Sumcheck::Honest,
        flip_message_value: false,
    };
}

/// Run the terminal protocol with the test-local prover from an honest
/// terminal accumulator, then verify with the production verifier.
fn lying_terminal_run(layout: Layout, lie: &Lie) -> Result<(), TerminalRootError> {
    let fx = fixture(5, 1, 2, layout);
    let sys = system(&fx);
    let mut rng = SmallRng::seed_from_u64(0x11e5);
    let witnesses = chain_witnesses(&mut rng, fx.code.msg_len(), 2, 1);
    let (accumulator, _) = sys
        .accumulate(&challenger(), &witnesses[0], &[], None)
        .expect("honest terminal accumulator");
    let Accumulator {
        mut instance,
        witness,
    } = accumulator;
    instance.mu += lie.mu_shift;
    instance.eta += lie.eta_shift;

    let finalizer = sys.finalizer();
    let mut prover_challenger = challenger();
    finalizer.observe_statement(&mut prover_challenger, &instance);
    let (pesat_sumcheck, r_fin, v) = local_boolean_sumcheck(
        &instance.beta,
        instance.eta,
        &witness.w,
        lie.sumcheck,
        &mut prover_challenger,
    );
    let message_eval = if lie.flip_message_value {
        EF::ONE - v
    } else {
        v
    };
    prover_challenger.observe_algebra_element(message_eval);
    let claims = finalizer.claims(&instance, &r_fin, message_eval);
    let opening = finalizer
        .root()
        .prove_claims_unchecked(&mut prover_challenger, witness.td, &claims)
        .expect("root prover runs on unsatisfied claims");
    let proof = BooleanTerminalProof {
        pesat_sumcheck,
        message_eval,
        opening,
    };
    finalizer.verify(&mut challenger(), &instance, &proof)
}

#[test]
fn honest_run_of_the_test_local_prover_verifies() {
    for layout in [Layout::WhirBoolean, Layout::Systematic] {
        for sumcheck in [Sumcheck::Honest, Sumcheck::ConsistentLiar] {
            let lie = Lie {
                sumcheck,
                ..Lie::NONE
            };
            lying_terminal_run(layout, &lie)
                .unwrap_or_else(|err| panic!("{layout:?} {sumcheck:?}: {err}"));
        }
    }
}

#[test]
fn lying_prover_false_mu_is_caught_by_residual_check() {
    for layout in [Layout::WhirBoolean, Layout::Systematic] {
        let lie = Lie {
            mu_shift: EF::ONE,
            ..Lie::NONE
        };
        assert!(
            matches!(
                lying_terminal_run(layout, &lie),
                Err(TerminalRootError::Residual)
            ),
            "{layout:?}"
        );
    }
}

#[test]
fn lying_prover_flipped_message_value_is_caught_by_residual_check() {
    for layout in [Layout::WhirBoolean, Layout::Systematic] {
        let lie = Lie {
            flip_message_value: true,
            ..Lie::NONE
        };
        assert!(
            matches!(
                lying_terminal_run(layout, &lie),
                Err(TerminalRootError::Residual)
            ),
            "{layout:?}"
        );
    }
}

#[test]
fn lying_prover_false_eta_with_consistent_round_polys_is_caught_by_final_claim_check() {
    for layout in [Layout::WhirBoolean, Layout::Systematic] {
        let lie = Lie {
            eta_shift: EF::ONE,
            sumcheck: Sumcheck::ConsistentLiar,
            ..Lie::NONE
        };
        assert!(
            matches!(
                lying_terminal_run(layout, &lie),
                Err(TerminalRootError::FinalizerFinalClaim)
            ),
            "{layout:?}"
        );
    }
}

#[test]
fn lying_prover_false_eta_with_honest_round_polys_is_caught_in_round_zero() {
    for layout in [Layout::WhirBoolean, Layout::Systematic] {
        let lie = Lie {
            eta_shift: EF::ONE,
            ..Lie::NONE
        };
        assert!(
            matches!(
                lying_terminal_run(layout, &lie),
                Err(TerminalRootError::FinalizerSumcheck(
                    crate::error::VerifierError::SumcheckConsistency {
                        phase: "boolean-pesat",
                        round: 0,
                    }
                ))
            ),
            "{layout:?}"
        );
    }
}
