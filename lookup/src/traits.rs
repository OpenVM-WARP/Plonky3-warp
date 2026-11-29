use alloc::string::String;
use alloc::vec::Vec;

use p3_air::SymbolicExpression;
use p3_air::{AirBuilder, ExtensionBuilder, PermutationAirBuilder, RowWindow};
use p3_field::Field;
use p3_field::PrimeCharacteristicRing;
use p3_matrix::stack::ViewPair;
use p3_uni_stark::{StarkGenericConfig, Val};
use serde::{Deserialize, Serialize};

use crate::LookupProtocol;
pub use crate::types::{Kind, Lookup, LookupError, LookupTerminal};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LookupData<T> {
    pub name: String,
    pub aux_idx: usize,
    pub expected_cumulated: T,
}

pub trait LookupGadget: LookupProtocol {}

impl<T: LookupProtocol> LookupGadget for T {}

/// Legacy send/receive direction for compatibility with local AIRs that
/// predate the bus-oriented interaction builder.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Direction {
    /// This AIR contributes a positive multiset element.
    Send,
    /// This AIR consumes a multiset element.
    Receive,
}

/// Legacy lookup tuple: key fields, signed multiplicity before direction,
/// and send/receive polarity.
pub type LookupInput<F> = (Vec<SymbolicExpression<F>>, SymbolicExpression<F>, Direction);

/// Legacy lookup AIR facade retained for local recursive prover crates.
///
/// Upstream lookup construction now flows through [`crate::InteractionBuilder`].
/// Local AIRs still build symbolic lookup descriptions directly, so this trait
/// converts their old `(key, multiplicity, direction)` tuples into the current
/// [`Lookup`] representation.
pub trait LookupAir<F: Field> {
    /// Allocate lookup columns and return their indices.
    fn add_lookup_columns(&mut self) -> Vec<usize> {
        Vec::new()
    }

    /// Return all symbolic lookups emitted by this AIR.
    fn get_lookups(&mut self) -> Vec<Lookup<F>> {
        Vec::new()
    }

    /// Register one legacy lookup column.
    fn register_lookup(&mut self, kind: Kind, entries: &[LookupInput<F>]) -> Lookup<F> {
        let columns = self.add_lookup_columns();
        let column = columns
            .first()
            .copied()
            .expect("legacy lookup registration must allocate one column");
        let mut elements = Vec::with_capacity(entries.len());
        let mut multiplicities = Vec::with_capacity(entries.len());
        for (fields, multiplicity, direction) in entries {
            elements.push(fields.clone());
            let signed_multiplicity = match direction {
                Direction::Send => multiplicity.clone(),
                Direction::Receive => -multiplicity.clone(),
            };
            multiplicities.push(signed_multiplicity);
        }

        let count_weight = match kind {
            Kind::Local => 0,
            Kind::Global(_) => 1,
        };

        Lookup {
            kind,
            elements,
            multiplicities,
            count_weight,
            column,
        }
    }
}

/// A builder to generate the lookup traces, given the main trace, public values and permutation challenges.
pub struct LookupTraceBuilder<'a, SC: StarkGenericConfig> {
    main: ViewPair<'a, Val<SC>>,
    preprocessed: RowWindow<'a, Val<SC>>,
    public_values: &'a [Val<SC>],
    permutation_challenges: &'a [SC::Challenge],
    height: usize,
    row: usize,
}

impl<'a, SC: StarkGenericConfig> LookupTraceBuilder<'a, SC> {
    pub fn new(
        main: ViewPair<'a, Val<SC>>,
        preprocessed: ViewPair<'a, Val<SC>>,
        public_values: &'a [Val<SC>],
        permutation_challenges: &'a [SC::Challenge],
        height: usize,
        row: usize,
    ) -> Self {
        Self {
            main,
            preprocessed: RowWindow::from_two_rows(
                preprocessed.top.values,
                preprocessed.bottom.values,
            ),
            public_values,
            permutation_challenges,
            height,
            row,
        }
    }
}

impl<'a, SC: StarkGenericConfig> AirBuilder for LookupTraceBuilder<'a, SC> {
    type F = Val<SC>;
    type Expr = Val<SC>;
    type Var = Val<SC>;
    type M = RowWindow<'a, Val<SC>>;
    type PreprocessedWindow = RowWindow<'a, Val<SC>>;
    type MainWindow = RowWindow<'a, Val<SC>>;
    type PublicVar = Val<SC>;
    type PeriodicVar = Val<SC>;

    #[inline]
    fn main(&self) -> Self::MainWindow {
        RowWindow::from_two_rows(self.main.top.values, self.main.bottom.values)
    }

    fn preprocessed(&self) -> Self::PreprocessedWindow {
        self.preprocessed
    }

    #[inline]
    fn is_first_row(&self) -> Self::Expr {
        Self::F::from_bool(self.row == 0)
    }

    #[inline]
    fn is_last_row(&self) -> Self::Expr {
        Self::F::from_bool(self.row + 1 == self.height)
    }

    #[inline]
    fn is_transition(&self) -> Self::Expr {
        Self::F::from_bool(self.row + 1 < self.height)
    }

    #[inline]
    fn assert_zero<I: Into<Self::Expr>>(&mut self, x: I) {
        assert!(x.into() == Self::F::ZERO);
    }

    #[inline]
    fn assert_zeros<const N: usize, I: Into<Self::Expr>>(&mut self, array: [I; N]) {
        for item in array {
            assert!(item.into() == Self::F::ZERO);
        }
    }

    #[inline]
    fn public_values(&self) -> &[Self::PublicVar] {
        self.public_values
    }
}

impl<SC: StarkGenericConfig> ExtensionBuilder for LookupTraceBuilder<'_, SC> {
    type EF = SC::Challenge;
    type ExprEF = SC::Challenge;
    type VarEF = SC::Challenge;

    fn assert_zero_ext<I: Into<Self::ExprEF>>(&mut self, x: I) {
        assert!(x.into() == SC::Challenge::ZERO);
    }
}

impl<'a, SC: StarkGenericConfig> PermutationAirBuilder for LookupTraceBuilder<'a, SC> {
    type MP = RowWindow<'a, SC::Challenge>;
    type RandomVar = SC::Challenge;

    type PermutationVar = SC::Challenge;

    fn permutation(&self) -> Self::MP {
        panic!("we should not be accessing the permutation matrix while building it");
    }

    fn permutation_randomness(&self) -> &[SC::Challenge] {
        self.permutation_challenges
    }

    fn permutation_values(&self) -> &[SC::Challenge] {
        &[]
    }
}
