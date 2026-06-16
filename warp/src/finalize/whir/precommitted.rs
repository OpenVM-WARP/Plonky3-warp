use super::*;

pub trait AccumulatorPointOpeningBackend<F, EF, Challenger>:
    AccumulatorCommitmentBackend<F, EF, Challenger>
where
    F: Field,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F>,
{
    /// Proof for arbitrary MLE point openings.
    type PointProof: Clone + Serialize + serde::de::DeserializeOwned;
    /// Verification/proving error from the opening backend.
    type PointError: core::fmt::Debug;

    /// Number of variables in the committed accumulator codeword MLE.
    fn num_vars(&self) -> usize;

    /// Prove openings against an existing accumulator commitment/prover data.
    fn prove_points(
        &self,
        prover_data: &Self::ProverData,
        opening_points: &[Vec<Point<EF>>],
    ) -> Result<(MultilinearOpenedValues<EF>, Self::PointProof), Self::PointError>;

    /// Verify openings against an existing accumulator commitment.
    fn verify_points(
        &self,
        commitment: &Self::Commitment,
        opening_claims: &[Vec<(Point<EF>, EF)>],
        proof: &Self::PointProof,
    ) -> Result<(), Self::PointError>;
}

#[derive(Clone, Debug)]
pub struct PrecommittedAccumulatorPcs<'a, F, EF, Backend, Challenger>
where
    F: Field,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F>,
    Backend: AccumulatorPointOpeningBackend<F, EF, Challenger>,
{
    backend: &'a Backend,
    commitment: Option<&'a Backend::Commitment>,
    prover_data: Option<&'a Backend::ProverData>,
    _ph: PhantomData<(F, EF, Challenger)>,
}

impl<'a, F, EF, Backend, Challenger> PrecommittedAccumulatorPcs<'a, F, EF, Backend, Challenger>
where
    F: Field,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F>,
    Backend: AccumulatorPointOpeningBackend<F, EF, Challenger>,
{
    pub const fn prover(
        backend: &'a Backend,
        commitment: &'a Backend::Commitment,
        prover_data: &'a Backend::ProverData,
    ) -> Self {
        Self {
            backend,
            commitment: Some(commitment),
            prover_data: Some(prover_data),
            _ph: PhantomData,
        }
    }

    pub const fn verifier(backend: &'a Backend) -> Self {
        Self {
            backend,
            commitment: None,
            prover_data: None,
            _ph: PhantomData,
        }
    }
}

#[derive(Clone)]
pub struct PrecommittedAccumulatorPcsProverData<'a, ProverData> {
    prover_data: &'a ProverData,
}

impl<'a, F, EF, Backend, Challenger> MultilinearPcs<EF, Challenger>
    for PrecommittedAccumulatorPcs<'a, F, EF, Backend, Challenger>
where
    F: Field,
    EF: ExtensionField<F>,
    Challenger: FieldChallenger<F>,
    Backend: AccumulatorPointOpeningBackend<F, EF, Challenger>,
{
    type Val = EF;
    type Commitment = Backend::Commitment;
    type ProverData = PrecommittedAccumulatorPcsProverData<'a, Backend::ProverData>;
    type Proof = Backend::PointProof;
    type Error = Backend::PointError;
    type Witness = RowMajorMatrix<EF>;
    type OpeningProtocol = AccumulatorOpeningProtocol<EF>;

    fn num_vars(&self) -> usize {
        self.backend.num_vars()
    }

    fn commit(
        &self,
        evaluations: Self::Witness,
        _challenger: &mut Challenger,
    ) -> (Self::Commitment, Self::ProverData) {
        assert_eq!(
            evaluations.width(),
            1,
            "precommitted accumulator finalizer opens one accumulator polynomial"
        );
        assert_eq!(
            evaluations.height(),
            1 << self.backend.num_vars(),
            "precommitted accumulator length must match backend variable count"
        );
        let commitment = self
            .commitment
            .expect("precommitted accumulator PCS prover missing commitment")
            .clone();
        let prover_data = self
            .prover_data
            .expect("precommitted accumulator PCS prover missing prover data");
        (
            commitment,
            PrecommittedAccumulatorPcsProverData { prover_data },
        )
    }

    fn open(
        &self,
        prover_data: Self::ProverData,
        protocol: Self::OpeningProtocol,
        _challenger: &mut Challenger,
    ) -> Self::Proof {
        let opening_points = protocol
            .iter()
            .map(|batch| {
                batch
                    .iter()
                    .map(|(point, _value)| point.clone())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let (opened_values, proof) = self
            .backend
            .prove_points(prover_data.prover_data, &opening_points)
            .unwrap_or_else(|err| panic!("precommitted accumulator opening failed: {err:?}"));

        assert_eq!(
            opened_values.len(),
            protocol.len(),
            "precommitted accumulator opening batch count mismatch"
        );
        for (opened_batch, expected_batch) in opened_values.iter().zip(&protocol) {
            assert_eq!(
                opened_batch.len(),
                expected_batch.len(),
                "precommitted accumulator opening value count mismatch"
            );
            for (&opened, (_point, expected)) in opened_batch.iter().zip(expected_batch) {
                assert_eq!(
                    opened, *expected,
                    "precommitted accumulator opening value mismatch"
                );
            }
        }

        proof
    }

    fn verify(
        &self,
        commitment: &Self::Commitment,
        proof: &Self::Proof,
        _challenger: &mut Challenger,
        protocol: Self::OpeningProtocol,
    ) -> Result<(), Self::Error> {
        self.backend.verify_points(commitment, &protocol, proof)
    }
}
