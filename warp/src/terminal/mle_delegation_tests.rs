use alloc::vec;

use p3_field::PrimeCharacteristicRing;
use p3_field::extension::BinomialExtensionField;
use p3_koala_bear::KoalaBear;
use p3_multilinear_util::point::Point;
use p3_whir::parameters::SecurityAssumption;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::*;
use crate::code::whir_table_exponent;
use crate::terminal::tests::{Dft, challenger, pcs};
use crate::terminal::{RootClaimPoint, TerminalRootSystem};

type F = KoalaBear;
type EF = BinomialExtensionField<F, 4>;

fn brute_summand(code: &ReedSolomonCode<F, Dft>, alpha: &[EF], r: &[EF], i: usize) -> EF {
    let eq_at_index = |point: &[EF], index: usize| -> EF {
        point
            .iter()
            .enumerate()
            .map(|(j, &x)| {
                if (index >> (point.len() - 1 - j)) & 1 == 0 {
                    EF::ONE - x
                } else {
                    x
                }
            })
            .product()
    };
    let fold = code.whir_log_fold().unwrap();
    let omega_i = F::two_adic_generator(alpha.len()).exp_u64(i as u64);
    let weight: EF = (0..code.msg_len())
        .map(|b| eq_at_index(r, b) * omega_i.exp_u64(whir_table_exponent(b, r.len(), fold) as u64))
        .sum();
    eq_at_index(alpha, i) * weight
}

#[test]
fn delegation_matches_encoder_adjoint_and_cube_oracle() {
    let mut rng = SmallRng::seed_from_u64(0x75d42);
    for (m, log_inv_rate, fold) in [
        (3, 1, 1),
        (5, 2, 1),
        (4, 1, 2),
        (4, 2, 2),
        (6, 1, 4),
        (5, 2, 4),
    ] {
        let code = ReedSolomonCode::new_whir_boolean(m, log_inv_rate, fold, Dft::default());
        let pcs = pcs(m, log_inv_rate, fold, SecurityAssumption::UniqueDecoding);
        let sys = TerminalRootSystem::new(&pcs, &code);
        let l = code.log_codeword_len();
        for _ in 0..3 {
            let alpha: Vec<EF> = (0..l).map(|_| rng.random()).collect();
            let r: Vec<EF> = (0..m).map(|_| rng.random()).collect();
            let (theta, proof) = prove_mle_weight(&code, &alpha, &r, &mut challenger()).unwrap();
            verify_mle_weight(&code, &alpha, &r, theta, &proof, &mut challenger()).unwrap();
            assert_eq!(
                theta,
                sys.residual_coefficient(
                    &RootClaimPoint::Mle(alpha.clone()),
                    &Point::new(r.clone())
                )
            );
            let mut sum = EF::ZERO;
            for i in 0..code.codeword_len() {
                let rho: Vec<EF> = (0..l)
                    .rev()
                    .map(|j| EF::from_bool((i >> j) & 1 == 1))
                    .collect();
                let g = eval_delegated_summand(&code, &alpha, &r, &rho).unwrap();
                assert_eq!(g, brute_summand(&code, &alpha, &r, i));
                sum += g;
            }
            assert_eq!(theta, sum);
            for (index, coefficients) in proof.rounds.iter().enumerate() {
                let degree = 1 + (index + 1).min(m);
                assert_eq!(coefficients.len(), degree + 1);
                assert_ne!(
                    coefficients[degree],
                    EF::ZERO,
                    "random point attained degree {degree}"
                );
            }
        }
    }
}

#[test]
fn delegation_rejects_false_theta_with_consistent_rounds() {
    let code = ReedSolomonCode::new_whir_boolean(3, 2, 2, Dft::default());
    let mut rng = SmallRng::seed_from_u64(0x88f0);
    let alpha: Vec<EF> = (0..5).map(|_| rng.random()).collect();
    let r: Vec<EF> = (0..3).map(|_| rng.random()).collect();
    let (theta, _) = prove_mle_weight(&code, &alpha, &r, &mut challenger()).unwrap();
    let (false_theta, proof) =
        prove_inner(&code, &alpha, &r, &mut challenger(), Some(EF::ONE)).unwrap();
    assert_eq!(false_theta, theta + EF::ONE);
    assert!(matches!(
        verify_mle_weight(&code, &alpha, &r, false_theta, &proof, &mut challenger()),
        Err(TerminalRootError::MleDelegation("final evaluation"))
    ));
}

#[test]
fn delegation_rejects_wrong_lengths_and_tampering() {
    let code = ReedSolomonCode::new_whir_boolean(3, 1, 1, Dft::default());
    let mut rng = SmallRng::seed_from_u64(0x5c3d);
    let alpha: Vec<EF> = (0..4).map(|_| rng.random()).collect();
    let r: Vec<EF> = (0..3).map(|_| rng.random()).collect();
    let (theta, proof) = prove_mle_weight(&code, &alpha, &r, &mut challenger()).unwrap();
    let verify = |theta, proof: &MleWeightProof<EF>| {
        verify_mle_weight(&code, &alpha, &r, theta, proof, &mut challenger())
    };
    let bytes = postcard::to_allocvec(&proof).unwrap();
    let round_trip = postcard::from_bytes(&bytes).unwrap();
    verify(theta, &round_trip).unwrap();
    assert!(matches!(
        verify(theta + EF::ONE, &proof),
        Err(TerminalRootError::MleDelegation("round sum"))
    ));
    let mut wrong = proof.clone();
    wrong.rounds.pop();
    assert!(matches!(
        verify(theta, &wrong),
        Err(TerminalRootError::MleDelegation("round count"))
    ));
    for (i, round) in proof.rounds.iter().enumerate() {
        for j in 0..round.len() {
            let mut wrong = proof.clone();
            wrong.rounds[i][j] += EF::ONE;
            assert!(matches!(
                verify(theta, &wrong),
                Err(TerminalRootError::MleDelegation("round sum"))
            ));
        }
        for short in [true, false] {
            let mut wrong = proof.clone();
            if short {
                wrong.rounds[i].pop();
            } else {
                wrong.rounds[i].push(EF::ZERO);
            }
            assert!(matches!(
                verify(theta, &wrong),
                Err(TerminalRootError::MleDelegation("round coefficient count"))
            ));
        }
    }
    assert!(verify_mle_weight(&code, &alpha[1..], &r, theta, &proof, &mut challenger()).is_err());
    assert!(verify_mle_weight(&code, &alpha, &r[1..], theta, &proof, &mut challenger()).is_err());
    assert!(eval_delegated_summand(&code, &alpha, &r, &[]).is_err());
}

#[test]
fn delegation_supports_constant_message() {
    for log_inv_rate in [0, 1, 2] {
        let code = ReedSolomonCode::new_whir_boolean(0, log_inv_rate, 0, Dft::default());
        let alpha = vec![EF::from_u64(17); log_inv_rate];
        let (theta, proof) = prove_mle_weight(&code, &alpha, &[], &mut challenger()).unwrap();
        assert_eq!(theta, EF::ONE);
        verify_mle_weight(&code, &alpha, &[], theta, &proof, &mut challenger()).unwrap();
    }
}

#[test]
fn delegation_matches_adjoint_with_parallel_slices() {
    let m = 14;
    let code = ReedSolomonCode::new_whir_boolean(m, 1, 4, Dft::default());
    let mut rng = SmallRng::seed_from_u64(0x528a);
    let alpha: Vec<EF> = (0..m + 1).map(|_| rng.random()).collect();
    let r: Vec<EF> = (0..m).map(|_| rng.random()).collect();
    let expected = Poly::new(code.whir_table_codeword_mle_weights(&alpha, 4))
        .eval_ext::<F>(&Point::new(r.clone()));
    let (theta, proof) = prove_mle_weight(&code, &alpha, &r, &mut challenger()).unwrap();
    assert_eq!(theta, expected);
    verify_mle_weight(&code, &alpha, &r, theta, &proof, &mut challenger()).unwrap();
}
