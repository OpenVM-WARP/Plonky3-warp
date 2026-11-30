//! End-to-end test of the in-circuit native WHIR verifier.
//!
//! A native WHIR proof is produced through the deferred PCS entry points the
//! WARP/WHIR benchmark uses (`commit_deferred` + `open_deferred`), checked with
//! `verify_deferred`, and then replayed by `verify_native_whir_proof_circuit`.
//! The circuit run must succeed on the honest proof and fail when a claimed
//! opening value or a query answer is changed.
//!
//! The parameter shape mirrors `warp/benches/sumcheck.rs`: quartic extension,
//! Poseidon2 MMCS (digest 8), Johnson-bound soundness, security level 32, no PoW,
//! starting log-inverse-rate 1 and folding factor 4 clamped to the number of
//! variables, with four opening claims.

use p3_challenger::DuplexChallenger;
use p3_circuit::ops::{Poseidon2Config, generate_poseidon2_trace, generate_recompose_trace};
use p3_circuit::{CircuitBuilder, Traces};
use p3_dft::Radix2DFTSmallBatch;
use p3_field::extension::BinomialExtensionField;
use p3_field::{Field, PrimeCharacteristicRing, TwoAdicField};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_recursion::CircuitChallenger;
use p3_recursion::pcs::fri::{MerkleCapTargets, RecValMmcs};
use p3_recursion::pcs::set_whir_mmcs_private_data;
use p3_recursion::pcs::whir::{
    WhirProofVerificationInput, WhirProofVerificationTargets, verify_native_whir_proof_circuit,
};
use p3_symmetric::{MerkleCap, PaddingFreeSponge, TruncatedPermutation};
use p3_whir::parameters::{
    FoldingFactor, ProtocolParameters, SecurityAssumption, SumcheckStrategy, WhirConfig,
};
use p3_whir::pcs::WhirPcs;
use p3_whir::pcs::proof::{QueryOpening, WhirProof};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

const DIGEST_ELEMS: usize = 8;
const LOG_INV_RATE: usize = 1;
const SECURITY_LEVEL: usize = 32;
const WHIR_FOLDING_FACTOR: usize = 4;
const NUM_CLAIMS: usize = 4;

/// Little-endian bits of `index` as field elements, the form the circuit reads them in.
fn query_index_bits<EF: PrimeCharacteristicRing>(index: usize, bits: usize) -> Vec<EF> {
    (0..bits)
        .map(|bit| EF::from_bool((index >> bit) & 1 == 1))
        .collect()
}

/// Instantiate the whole suite for one 31-bit field.
macro_rules! whir_recursive_suite {
    (
        $module:ident,
        field: $field:ty,
        perm: $perm:ty,
        default_perm: $default_perm:path,
        air: $air:ty,
        challenger_ctor: $challenger_ctor:ident,
        config: $config:expr $(,)?
    ) => {
        mod $module {
            use super::*;

            type F = $field;
            type EF = BinomialExtensionField<F, 4>;
            type Perm = $perm;
            type MyHash = PaddingFreeSponge<Perm, 16, 8, DIGEST_ELEMS>;
            type MyCompress = TruncatedPermutation<Perm, 2, DIGEST_ELEMS, 16>;
            type MyMmcs = MerkleTreeMmcs<
                <F as Field>::Packing,
                <F as Field>::Packing,
                MyHash,
                MyCompress,
                2,
                DIGEST_ELEMS,
            >;
            type MyChallenger = DuplexChallenger<F, Perm, 16, 8>;
            type MyDft = Radix2DFTSmallBatch<F>;
            type MyCommitment = MerkleCap<F, [F; DIGEST_ELEMS]>;
            type MyWhirConfig = WhirConfig<EF, F, MyChallenger>;
            type MyWhirProof = WhirProof<F, EF, MyMmcs>;
            type MyWhirPcs = WhirPcs<EF, F, MyMmcs, MyChallenger, MyDft, DIGEST_ELEMS>;
            type RecMmcs = RecValMmcs<F, DIGEST_ELEMS, MyHash, MyCompress>;
            type RecCommitment = MerkleCapTargets<F, DIGEST_ELEMS>;
            type Input = WhirProofVerificationInput<F, EF, MyMmcs, MyCommitment>;
            type Targets = WhirProofVerificationTargets<F, EF, RecCommitment, RecMmcs>;

            fn make_perm() -> Perm {
                $default_perm()
            }

            fn make_challenger() -> MyChallenger {
                MyChallenger::new(make_perm())
            }

            fn make_mmcs() -> MyMmcs {
                MyMmcs::new(MyHash::new(make_perm()), MyCompress::new(make_perm()), 0)
            }

            /// Folding strategy exactly as the benchmark clamps it.
            fn folding_strategy(num_variables: usize) -> FoldingFactor {
                let configured = WHIR_FOLDING_FACTOR.min(num_variables.max(1));
                let first = configured
                    .max((num_variables + LOG_INV_RATE).saturating_sub(F::TWO_ADICITY))
                    .min(num_variables.max(1));
                let rest = configured
                    .max((num_variables + LOG_INV_RATE).saturating_sub(F::TWO_ADICITY + 1))
                    .min(num_variables.max(1));
                if first == rest {
                    FoldingFactor::Constant(rest)
                } else {
                    FoldingFactor::ConstantFromSecondRound(first, rest)
                }
            }

            fn protocol_params(num_variables: usize) -> ProtocolParameters {
                ProtocolParameters {
                    security_level: SECURITY_LEVEL,
                    pow_bits: 0,
                    round_log_inv_rates: vec![],
                    folding_factor: folding_strategy(num_variables),
                    soundness_type: SecurityAssumption::JohnsonBound,
                    starting_log_inv_rate: LOG_INV_RATE,
                }
            }

            fn whir_config(num_variables: usize) -> MyWhirConfig {
                WhirConfig::new(num_variables, protocol_params(num_variables))
                    .expect("valid WHIR config")
            }

            fn whir_pcs(num_variables: usize) -> MyWhirPcs {
                WhirPcs::new(
                    num_variables,
                    protocol_params(num_variables),
                    MyDft::default(),
                    SumcheckStrategy::Svo,
                    make_mmcs(),
                )
            }

            struct NativeCase {
                commitment: MyCommitment,
                claims: Vec<(Point<EF>, EF)>,
                proof: MyWhirProof,
            }

            /// Commit and open through the deferred entry points used by the benchmark.
            fn build_native_case(num_variables: usize, seed: u64) -> NativeCase {
                let pcs = whir_pcs(num_variables);
                let mut rng = SmallRng::seed_from_u64(seed);
                let witness: Vec<F> = (0..1usize << num_variables).map(|_| rng.random()).collect();
                let opening_points: Vec<Point<EF>> = (0..NUM_CLAIMS)
                    .map(|_| Point::expand_from_univariate(rng.random(), num_variables))
                    .collect();

                let mut challenger = make_challenger();
                let (commitment, prover_data) =
                    pcs.commit_deferred(RowMajorMatrix::new(witness, 1), &mut challenger);
                let (opened_values, proof) = pcs.open_deferred(
                    prover_data,
                    core::slice::from_ref(&opening_points),
                    &mut challenger,
                );
                let claims = opening_points
                    .into_iter()
                    .zip(opened_values[0].iter().copied())
                    .collect();
                NativeCase {
                    commitment,
                    claims,
                    proof,
                }
            }

            fn verify_native(
                num_variables: usize,
                commitment: &MyCommitment,
                claims: &[(Point<EF>, EF)],
                proof: &MyWhirProof,
            ) -> Result<(), p3_whir::pcs::verifier::errors::VerifierError> {
                whir_pcs(num_variables).verify_deferred(
                    commitment,
                    core::slice::from_ref(&claims.to_vec()),
                    proof,
                    &mut make_challenger(),
                )
            }

            /// Same recomputation of the query-index witness bits as the benchmark.
            fn recursive_input(case: NativeCase, config: &MyWhirConfig) -> Input {
                let NativeCase {
                    commitment,
                    claims,
                    proof,
                } = case;
                let index_bits = |domain_size: usize, folding_factor: usize, idx: &[usize]| {
                    let bits = (domain_size >> folding_factor).ilog2() as usize;
                    idx.iter()
                        .map(|&index| query_index_bits::<EF>(index, bits))
                        .collect::<Vec<_>>()
                };
                let round_query_index_bits = proof
                    .rounds
                    .iter()
                    .zip(&config.round_parameters)
                    .map(|(round, p)| {
                        index_bits(p.domain_size, p.folding_factor, &round.query_indices)
                    })
                    .collect();
                let round_query_sample_index_bits = proof
                    .rounds
                    .iter()
                    .zip(&config.round_parameters)
                    .map(|(round, p)| {
                        index_bits(p.domain_size, p.folding_factor, &round.query_sample_indices)
                    })
                    .collect();
                let fin = config.final_round_config();
                let final_query_index_bits = index_bits(
                    fin.domain_size,
                    fin.folding_factor,
                    &proof.final_query_indices,
                );
                let final_query_sample_index_bits = index_bits(
                    fin.domain_size,
                    fin.folding_factor,
                    &proof.final_query_sample_indices,
                );
                WhirProofVerificationInput {
                    commitment,
                    opening_claims: vec![claims],
                    proof,
                    round_query_index_bits,
                    round_query_sample_index_bits,
                    final_query_index_bits,
                    final_query_sample_index_bits,
                }
            }

            struct VerifierCircuit {
                circuit: p3_circuit::Circuit<EF>,
                op_ids: Vec<p3_circuit::NonPrimitiveOpId>,
            }

            fn build_verifier_circuit(input: &Input, config: &MyWhirConfig) -> VerifierCircuit {
                let mut builder = CircuitBuilder::<EF>::new();
                builder.enable_poseidon2_perm::<$air, _>(
                    generate_poseidon2_trace::<EF, $air>,
                    make_perm(),
                );
                builder.enable_recompose::<F>(generate_recompose_trace::<F, EF>);

                let targets = Targets::new_private_proof(&mut builder, input);
                let mut challenger =
                    CircuitChallenger::<16, 8, Poseidon2Config>::$challenger_ctor();
                challenger.init::<F, EF>(&mut builder);
                let op_ids = verify_native_whir_proof_circuit::<
                    F,
                    EF,
                    _,
                    RecMmcs,
                    MyChallenger,
                    DIGEST_ELEMS,
                >(&mut builder, &mut challenger, $config, config, &targets)
                .expect("build WHIR verifier circuit");
                VerifierCircuit {
                    circuit: builder.build().expect("finalize WHIR verifier circuit"),
                    op_ids,
                }
            }

            /// Run the verifier circuit on `input`; `Err` carries the runner's message.
            fn run_circuit(vc: &VerifierCircuit, input: &Input) -> Result<Traces<EF>, String> {
                let public_inputs = Targets::public_values_for_private_proof(input);
                let private_inputs = Targets::private_values_for_private_proof(input);
                assert_eq!(public_inputs.len(), vc.circuit.public_flat_len);
                assert_eq!(private_inputs.len(), vc.circuit.private_flat_len);

                let mut runner = vc.circuit.runner();
                runner
                    .set_public_inputs(&public_inputs)
                    .map_err(|e| format!("set_public_inputs: {e}"))?;
                runner
                    .set_private_inputs(&private_inputs)
                    .map_err(|e| format!("set_private_inputs: {e}"))?;
                set_whir_mmcs_private_data::<F, EF, MyMmcs, MyHash, MyCompress, DIGEST_ELEMS>(
                    &mut runner,
                    &vc.op_ids,
                    &input.proof,
                )
                .map_err(|e| format!("set_whir_mmcs_private_data: {e}"))?;
                runner.run().map_err(|e| format!("run: {e}"))
            }

            /// Add one to the first opened value of a query (base or extension rows).
            fn tamper_query_answer(query: &mut QueryOpening<F, EF, Vec<[F; DIGEST_ELEMS]>>) {
                match query {
                    QueryOpening::Base { values, .. } => values[0] += F::ONE,
                    QueryOpening::Extension { values, .. } => values[0] += EF::ONE,
                    _ => panic!("single-root query shape expected"),
                }
            }

            fn check_num_variables(num_variables: usize, min_rounds: usize) {
                let config = whir_config(num_variables);
                assert!(
                    config.n_rounds() >= min_rounds,
                    "{num_variables} variables give {} WHIR rounds, expected at least {min_rounds}",
                    config.n_rounds()
                );

                let case = build_native_case(num_variables, 0x5750_0000 ^ num_variables as u64);
                verify_native(num_variables, &case.commitment, &case.claims, &case.proof)
                    .expect("honest native WHIR proof verifies");
                assert!(case.claims.len() >= 2);

                let honest = recursive_input(case, &config);
                let vc = build_verifier_circuit(&honest, &config);
                run_circuit(&vc, &honest).expect("circuit accepts the honest native proof");

                // (a) A different claimed opening value in the public input.
                let mut bad_claim = recursive_input(
                    build_native_case(num_variables, 0x5750_0000 ^ num_variables as u64),
                    &config,
                );
                bad_claim.opening_claims[0][0].1 += EF::ONE;
                assert!(
                    verify_native(
                        num_variables,
                        &bad_claim.commitment,
                        &bad_claim.opening_claims[0],
                        &bad_claim.proof,
                    )
                    .is_err(),
                    "native verifier must reject the changed claim"
                );
                let err = run_circuit(&vc, &bad_claim)
                    .err()
                    .expect("circuit must reject a changed opening value");
                assert!(err.starts_with("run:"), "unexpected failure stage: {err}");

                // (b) A changed query answer, in each intermediate round and in the final phase.
                for target_round in 0..=config.n_rounds() {
                    let mut bad_answer = recursive_input(
                        build_native_case(num_variables, 0x5750_0000 ^ num_variables as u64),
                        &config,
                    );
                    let queries = if target_round < config.n_rounds() {
                        &mut bad_answer.proof.rounds[target_round].queries
                    } else {
                        &mut bad_answer.proof.final_queries
                    };
                    tamper_query_answer(&mut queries[0]);
                    assert!(
                        verify_native(
                            num_variables,
                            &bad_answer.commitment,
                            &bad_answer.opening_claims[0],
                            &bad_answer.proof,
                        )
                        .is_err(),
                        "native verifier must reject the changed answer (round {target_round})"
                    );
                    let err = run_circuit(&vc, &bad_answer).err().unwrap_or_else(|| {
                        panic!("circuit must reject a changed query answer (round {target_round})")
                    });
                    assert!(err.starts_with("run:"), "unexpected failure stage: {err}");
                }
            }

            #[test]
            fn whir_8_variables_final_round_only() {
                check_num_variables(8, 0);
            }

            #[test]
            fn whir_11_variables_one_intermediate_round() {
                check_num_variables(11, 1);
            }

            #[test]
            fn whir_15_variables_two_intermediate_rounds() {
                check_num_variables(15, 2);
            }
        }
    };
}

whir_recursive_suite!(
    baby_bear,
    field: p3_baby_bear::BabyBear,
    perm: p3_baby_bear::Poseidon2BabyBear<16>,
    default_perm: p3_baby_bear::default_babybear_poseidon2_16,
    air: p3_poseidon2_circuit_air::BabyBearD4Width16,
    challenger_ctor: new_babybear,
    config: Poseidon2Config::BabyBearD4Width16,
);

whir_recursive_suite!(
    koala_bear,
    field: p3_koala_bear::KoalaBear,
    perm: p3_koala_bear::Poseidon2KoalaBear<16>,
    default_perm: p3_koala_bear::default_koalabear_poseidon2_16,
    air: p3_poseidon2_circuit_air::KoalaBearD4Width16,
    challenger_ctor: new_koalabear,
    config: Poseidon2Config::KoalaBearD4Width16,
);
