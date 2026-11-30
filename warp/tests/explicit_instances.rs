//! Explicit-instance (`κ > 0`) support of the accumulator-backend step.
//!
//! Relation: witness length 4, one public value `x`, constraints
//! `w[c] · (w[c] − x) = 0` for every `c`.

use p3_baby_bear::{BabyBear, Poseidon2BabyBear, default_babybear_poseidon2_16};
use p3_challenger::DuplexChallenger;
use p3_commit::ExtensionMmcs;
use p3_dft::Radix2DFTSmallBatch;
use p3_field::extension::BinomialExtensionField;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use p3_warp::{
    BundledPesat, PesatShape, ReedSolomonCode, WarpDecider, WarpParams, WarpProver, WarpVerifier,
};

type F = BabyBear;
type EF = BinomialExtensionField<F, 4>;
type Perm = Poseidon2BabyBear<16>;
type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;
type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;
type PackedF = <F as Field>::Packing;
type MyMmcs = MerkleTreeMmcs<PackedF, PackedF, MyHash, MyCompress, 2, 8>;
type MyChallenger = DuplexChallenger<F, Perm, 16, 8>;
type MyDft = Radix2DFTSmallBatch<F>;

const LOG_WITNESS: usize = 2;
const K: usize = 1 << LOG_WITNESS;
const NUM_FRESH: usize = 3;

/// `p_c(x, w) = w[c] · (w[c] − x)`, one constraint per witness cell.
struct CellEqualsPublicOrZero;

impl BundledPesat<F, EF> for CellEqualsPublicOrZero {
    fn shape(&self) -> PesatShape {
        PesatShape {
            log_constraints: LOG_WITNESS,
            log_witness: LOG_WITNESS,
            explicit_len: 1,
            max_degree: 2,
        }
    }

    fn evaluate_bundled(&self, tau_eq: &[EF], z: &[EF]) -> EF {
        let x = z[0];
        (0..K).map(|c| tau_eq[c] * z[1 + c] * (z[1 + c] - x)).sum()
    }

    fn iter_constraint_polys_at_lerp(
        &self,
        b_x_lo: &[EF],
        b_x_hi: &[EF],
        w_lo: &[EF],
        w_hi: &[EF],
    ) -> Vec<Vec<EF>> {
        (0..K)
            .map(|c| {
                let lo_e = w_lo[c] - b_x_lo[0];
                let hi_e = w_hi[c] - b_x_hi[0];
                let dw = w_hi[c] - w_lo[c];
                let de = hi_e - lo_e;
                vec![w_lo[c] * lo_e, w_lo[c] * de + dw * lo_e, dw * de]
            })
            .collect()
    }

    fn description(&self) -> Vec<u8> {
        b"CellEqualsPublicOrZero/v1".to_vec()
    }
}

fn witness_for(x: u64, seed: u64) -> Vec<F> {
    (0..K as u64)
        .map(|c| {
            if (seed >> c) & 1 == 1 {
                F::from_u64(x)
            } else {
                F::ZERO
            }
        })
        .collect()
}

#[test]
fn explicit_instances_accumulator_backend() {
    let perm = default_babybear_poseidon2_16();
    let mmcs = MyMmcs::new(MyHash::new(perm.clone()), MyCompress::new(perm.clone()), 0);
    let ext_mmcs = ExtensionMmcs::<F, EF, MyMmcs>::new(mmcs.clone());
    let code = ReedSolomonCode::<F, MyDft>::new_systematic(
        LOG_WITNESS,
        1,
        Radix2DFTSmallBatch::<F>::default(),
    );
    let pesat = CellEqualsPublicOrZero;
    let params = WarpParams::new(1, 2);
    let challenger = MyChallenger::new(perm);

    let prover = WarpProver::new(&mmcs, &code, &pesat, params);
    let verifier = WarpVerifier::new(&mmcs, &code, &pesat, params);
    let decider = WarpDecider::new(&mmcs, &code, &pesat);

    // Fixture: one honest prior accumulator from a 4-fresh step (4 + 0).
    let prior_xs = [2u64, 4, 6, 8];
    let prior_w: Vec<Vec<F>> = prior_xs
        .iter()
        .enumerate()
        .map(|(i, &x)| witness_for(x, 0b0110 + i as u64))
        .collect();
    let prior_x: Vec<Vec<F>> = prior_xs.iter().map(|&x| vec![F::from_u64(x)]).collect();
    let (prior, prior_proof) = prover.prove_with_accumulator_backend(
        &mut challenger.clone(),
        &ext_mmcs,
        &prior_w,
        &prior_x,
        &[],
    );
    verifier
        .verify_with_accumulator_backend(
            &mut challenger.clone(),
            &ext_mmcs,
            4,
            &[],
            &prior.instance,
            &prior_proof,
        )
        .expect("prior step verifies");
    let prior_inst = prior.instance.clone();
    let priors = [prior];

    // Step under test: exactly 3 fresh instances with distinct x, plus the prior.
    let xs = [3u64, 5, 7];
    let witnesses: Vec<Vec<F>> = xs
        .iter()
        .enumerate()
        .map(|(i, &x)| witness_for(x, 0b1010 + i as u64))
        .collect();
    let explicit: Vec<Vec<F>> = xs.iter().map(|&x| vec![F::from_u64(x)]).collect();

    let verify = |proof: &_, inst: &_| {
        verifier.verify_with_accumulator_backend(
            &mut challenger.clone(),
            &ext_mmcs,
            NUM_FRESH,
            core::slice::from_ref(&prior_inst),
            inst,
            proof,
        )
    };

    let (acc, proof) = prover.prove_with_accumulator_backend(
        &mut challenger.clone(),
        &ext_mmcs,
        &witnesses,
        &explicit,
        &priors,
    );
    let expected: Vec<Vec<EF>> = xs.iter().map(|&x| vec![EF::from_u64(x)]).collect();
    assert_eq!(proof.fresh_explicit_instances, expected);
    verify(&proof, &acc.instance).expect("honest proof verifies");
    decider
        .decide(&acc.instance, &acc.witness)
        .expect("honest accumulator decides");

    // Tampered explicit instance.
    let mut bad = proof.clone();
    bad.fresh_explicit_instances[1][0] += EF::ONE;
    assert!(verify(&bad, &acc.instance).is_err());
    // Wrong count / width: errors, not panics.
    let mut bad = proof.clone();
    bad.fresh_explicit_instances.pop();
    assert!(verify(&bad, &acc.instance).is_err());
    let mut bad = proof.clone();
    bad.fresh_explicit_instances[0].push(EF::ONE);
    assert!(verify(&bad, &acc.instance).is_err());

    // A witness violating the relation for its x: the accumulator is
    // self-consistent (η is recomputed from the merged witness), but the
    // twin-constraint claim cannot hold, so the verifier rejects.
    let mut bad_witnesses = witnesses.clone();
    bad_witnesses[2][0] = F::from_u64(9);
    let (bad_acc, bad_proof) = prover.prove_with_accumulator_backend(
        &mut challenger.clone(),
        &ext_mmcs,
        &bad_witnesses,
        &explicit,
        &priors,
    );
    assert!(verify(&bad_proof, &bad_acc.instance).is_err());
}
