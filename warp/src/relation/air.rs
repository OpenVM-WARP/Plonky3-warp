//! PESAT relation "a trace satisfies a Plonky3 AIR".
//!
//! [`AirPesat`] turns any [`p3_air::Air`] that uses the main trace (current
//! and next row), public values, preprocessed columns and periodic columns
//! into a [`BundledPesat`] relation, so that WARP can accumulate AIR
//! instances.
//!
//! # Layout
//!
//! - `H = 2^h` rows, `W` main columns, `c = ceil(log2 W)` (`c = 0` when
//!   `W = 1`), `Wp = 2^c`.
//! - The PESAT witness `w` has length `2^(c + h)` with
//!   `w[col * H + row] = T[row][col]` for `col < W` and `0` for padded
//!   columns. Variables are `(X_col in E^c, X_row in E^h)`, big-endian.
//! - Fixed public columns, part of the relation and never committed: the
//!   preprocessed trace and the periodic columns (each expanded to height `H`
//!   by repetition). Selectors are `is_first(i) = [i == 0]`,
//!   `is_last(i) = [i == H - 1]`, `is_transition(i) = 1 - is_last(i)`.
//! - The "next row" of row `i` is row `(i + 1) mod H` for main and
//!   preprocessed columns (cyclic, as on a STARK trace domain). Only two-row
//!   windows exist in [`p3_air::AirBuilder`], so no larger window can be
//!   requested. [`p3_air::AirBuilder::periodic_values`] exposes the periodic
//!   values of the current row only.
//!
//! # PESAT
//!
//! - The AIR issues `J` base-field constraints `C_0 .. C_{J-1}` through
//!   `assert_zero`, in a fixed order. `Jp = 2^cJ` is `J` rounded up to a power
//!   of two; padded constraints are identically zero.
//! - Constraint `(i, j)` has index `i * Jp + j` (row bits high), so
//!   `tau = (tau_row in E^h, tau_con in E^cJ)`.
//! - The explicit instance `x` is the vector of public values (length
//!   `kappa`), and `z = (x, w)` with `x` **first**.
//! - `P_b(beta, w) = sum_i eq(beta_row, i) sum_j eq(beta_con, j)
//!   C_j(T[i], T[i + 1]; fixed[i], fixed[i + 1]; sel(i); beta_x)`.
//!
//! # Degrees
//!
//! - [`AirPesat::witness_degree`] (`d_z`): maximum total degree of a `C_j` in
//!   the main-trace variables and public values together; selectors,
//!   preprocessed and periodic values are constants of the row and count `0`.
//! - [`AirPesat::row_degree`] (`d_row`): maximum degree of a `C_j` when
//!   main-trace, preprocessed and periodic variables and selectors each count
//!   `1` and public values count `0`.
//!
//! Both are clamped to at least `1`.

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;

use p3_air::{
    Air, AirBuilder, AirLayout, BaseAir, BaseEntry, BaseLeaf, RowWindow, SymbolicAirBuilder,
    SymbolicExpr, SymbolicExpression,
};
use p3_field::{
    Algebra, ExtensionField, Field, PackedFieldExtension, PackedValue, PrimeCharacteristicRing,
};
use p3_matrix::Matrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_util::log2_ceil_usize;
use thiserror::Error;

use super::claim_6_5::{Claim65Scratch, fold_claim_6_5_packed_round, fold_claim_6_5_scalar_round};
use super::{BundledPesat, PesatShape, lagrange_interpolate_int_points};

/// Domain tag opening [`AirPesat::description`].
const DESCRIPTION_TAG: &[u8] = b"p3-warp/air-pesat/v1";

/// Rows handled by one parallel task of [`AirPesat::evaluate_bundled`].
const ROWS_PER_TASK: usize = 64;

/// Errors raised when building or using an [`AirPesat`].
#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum AirPesatError {
    /// The AIR has no main column.
    #[error("AIR has no main columns")]
    EmptyWidth,
    /// The AIR issues no constraint.
    #[error("AIR issues no constraints")]
    NoConstraints,
    /// The AIR issues extension-field constraints.
    #[error("AIR issues extension-field constraints, which are not supported")]
    ExtensionConstraints,
    /// Trace height and width or constraint count are too large to index.
    #[error("AIR dimensions are too large")]
    TooLarge,
    /// The base field has too small a characteristic for the constraint degree.
    #[error("field characteristic is too small for witness degree {0}")]
    FieldTooSmall(usize),
    /// The preprocessed trace does not match `preprocessed_width` or the height.
    #[error(
        "preprocessed trace shape mismatch: expected width {expected_width} and height {expected_height}"
    )]
    PreprocessedShape {
        expected_width: usize,
        expected_height: usize,
    },
    /// The number of periodic columns differs from `num_periodic_columns`.
    #[error("AIR returned {got} periodic columns but declares {expected}")]
    PeriodicCount { expected: usize, got: usize },
    /// A periodic column is empty or its period does not divide the height.
    #[error("periodic column {column} has period {period}, which does not divide height {height}")]
    PeriodicPeriod {
        column: usize,
        period: usize,
        height: usize,
    },
    /// A trace passed to [`AirPesat::witness_from_trace`] has the wrong shape.
    #[error("trace is {got_width} x {got_height}, expected {expected_width} x {expected_height}")]
    TraceShape {
        expected_width: usize,
        expected_height: usize,
        got_width: usize,
        got_height: usize,
    },
    /// A [`RowView`] or constraint-weight slice has the wrong length.
    #[error("row inputs have the wrong shape: {0}")]
    RowShape(&'static str),
}

/// Row selectors, passed explicitly so that they can take arbitrary values
/// (for example multilinear-extension values at a sumcheck point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selectors<EF> {
    /// Value of `is_first`.
    pub is_first: EF,
    /// Value of `is_last`.
    pub is_last: EF,
    /// Value of `is_transition` (`1 - is_last` on the Boolean cube).
    pub is_transition: EF,
}

impl<EF: PrimeCharacteristicRing + Copy> Selectors<EF> {
    /// Selectors at the Boolean row `row` of a trace with `2^log_height` rows.
    #[inline]
    pub fn at_row(row: usize, log_height: usize) -> Self {
        let last = (1usize << log_height) - 1;
        let is_first = EF::from_bool(row == 0);
        let is_last = EF::from_bool(row == last);
        Self {
            is_first,
            is_last,
            is_transition: EF::ONE - is_last,
        }
    }

    /// Multilinear selectors at `r in EF^h`:
    /// `is_first~(r) = prod (1 - r_t)`, `is_last~(r) = prod r_t`,
    /// `is_transition~ = 1 - is_last~`.
    pub fn at_point(r: &[EF]) -> Self {
        let is_first = r.iter().map(|&x| EF::ONE - x).product::<EF>();
        let is_last = r.iter().copied().product::<EF>();
        Self {
            is_first,
            is_last,
            is_transition: EF::ONE - is_last,
        }
    }
}

/// All inputs of one constraint evaluation. Nothing is derived from a row
/// index: every entry is an arbitrary `EF` value.
#[derive(Clone, Copy, Debug)]
pub struct RowView<'a, EF> {
    /// Main columns of the current row, length `W` (the unpadded width).
    pub main_local: &'a [EF],
    /// Main columns of the next row, length `W`.
    pub main_next: &'a [EF],
    /// Preprocessed columns of the current row, length `Wpre`.
    pub preprocessed_local: &'a [EF],
    /// Preprocessed columns of the next row, length `Wpre`.
    pub preprocessed_next: &'a [EF],
    /// Periodic columns of the current row, one value per periodic column.
    pub periodic: &'a [EF],
    /// Public values, length `kappa`.
    pub public: &'a [EF],
    /// Selector values.
    pub selectors: Selectors<EF>,
}

enum Sink<'a, EF> {
    /// Push every constraint value.
    Collect(&'a mut Vec<EF>),
    /// Accumulate `sum_j weights[j] * C_j`.
    Fold {
        weights: &'a [EF],
        acc: EF,
        next: usize,
    },
}

/// [`AirBuilder`] evaluating constraints on arbitrary `EF` values.
///
/// Only named in the bound of [`PesatAir`]; it is built internally by
/// [`AirPesat`].
pub struct RowFolder<'a, F, EF> {
    main: RowWindow<'a, EF>,
    preprocessed: RowWindow<'a, EF>,
    periodic: &'a [EF],
    public: &'a [EF],
    selectors: Selectors<EF>,
    sink: Sink<'a, EF>,
    _field: PhantomData<fn() -> F>,
}

impl<'a, F, EF: Copy> RowFolder<'a, F, EF> {
    #[inline]
    fn new(view: &RowView<'a, EF>, sink: Sink<'a, EF>) -> Self {
        Self {
            main: RowWindow::from_two_rows(view.main_local, view.main_next),
            preprocessed: RowWindow::from_two_rows(view.preprocessed_local, view.preprocessed_next),
            periodic: view.periodic,
            public: view.public,
            selectors: view.selectors,
            sink,
            _field: PhantomData,
        }
    }
}

impl<'a, F, EF> AirBuilder for RowFolder<'a, F, EF>
where
    F: Field,
    EF: Algebra<F> + Copy + Send + Sync,
{
    type F = F;
    type Expr = EF;
    type Var = EF;
    type M = RowWindow<'a, EF>;
    type PreprocessedWindow = RowWindow<'a, EF>;
    type MainWindow = RowWindow<'a, EF>;
    type PublicVar = EF;
    type PeriodicVar = EF;

    #[inline]
    fn main(&self) -> Self::M {
        self.main
    }

    #[inline]
    fn preprocessed(&self) -> Self::PreprocessedWindow {
        self.preprocessed
    }

    #[inline]
    fn is_first_row(&self) -> Self::Expr {
        self.selectors.is_first
    }

    #[inline]
    fn is_last_row(&self) -> Self::Expr {
        self.selectors.is_last
    }

    #[inline]
    fn is_transition(&self) -> Self::Expr {
        self.selectors.is_transition
    }

    #[inline]
    fn assert_zero<I: Into<Self::Expr>>(&mut self, x: I) {
        let x: EF = x.into();
        match &mut self.sink {
            Sink::Collect(out) => out.push(x),
            Sink::Fold { weights, acc, next } => {
                *acc += weights[*next] * x;
                *next += 1;
            }
        }
    }

    #[inline]
    fn public_values(&self) -> &[Self::PublicVar] {
        self.public
    }

    #[inline]
    fn periodic_values(&self) -> &[Self::PeriodicVar] {
        self.periodic
    }
}

/// An AIR usable by [`AirPesat`]: it can be evaluated symbolically and
/// on concrete base and extension field values.
pub trait PesatAir<F: Field, EF: ExtensionField<F>>:
    BaseAir<F>
    + Air<SymbolicAirBuilder<F>>
    + for<'a> Air<RowFolder<'a, F, EF>>
    + for<'a> Air<RowFolder<'a, F, F>>
    + Send
{
}

impl<F, EF, T> PesatAir<F, EF> for T
where
    F: Field,
    EF: ExtensionField<F>,
    T: BaseAir<F>
        + Air<SymbolicAirBuilder<F>>
        + for<'a> Air<RowFolder<'a, F, EF>>
        + for<'a> Air<RowFolder<'a, F, F>>
        + Send,
{
}

/// The relation "the trace `T` of height `2^log_height` satisfies the AIR on
/// public values `x`". See the [module documentation](self).
pub struct AirPesat<F, EF, A> {
    air: A,
    log_height: usize,
    width: usize,
    log_width: usize,
    num_public_values: usize,
    num_constraints: usize,
    log_constraints: usize,
    witness_degree: usize,
    row_degree: usize,
    /// Preprocessed columns, column-major, height `H` each.
    preprocessed: Vec<F>,
    preprocessed_width: usize,
    /// Periodic columns expanded to height `H`, column-major.
    periodic: Vec<F>,
    num_periodic: usize,
    /// `interp[m * (d_z + 1) + k]`: coefficient `m` of the Lagrange basis
    /// polynomial of the node `k`, for nodes `0..=d_z`.
    interp: Vec<F>,
    description: Vec<u8>,
    _ext: PhantomData<fn() -> EF>,
}

impl<F, EF, A: core::fmt::Debug> core::fmt::Debug for AirPesat<F, EF, A> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AirPesat")
            .field("air", &self.air)
            .field("log_height", &self.log_height)
            .field("width", &self.width)
            .field("num_public_values", &self.num_public_values)
            .field("num_constraints", &self.num_constraints)
            .field("witness_degree", &self.witness_degree)
            .field("row_degree", &self.row_degree)
            .finish_non_exhaustive()
    }
}

/// `(d_z, d_row)` of an expression: see the module documentation.
fn degrees<F: Field>(
    expr: &SymbolicExpression<F>,
    cache: &mut BTreeMap<*const SymbolicExpression<F>, (usize, usize)>,
) -> (usize, usize) {
    fn child<F: Field>(
        node: &Arc<SymbolicExpression<F>>,
        cache: &mut BTreeMap<*const SymbolicExpression<F>, (usize, usize)>,
    ) -> (usize, usize) {
        let key = Arc::as_ptr(node);
        if let Some(&d) = cache.get(&key) {
            return d;
        }
        let d = degrees(node, cache);
        cache.insert(key, d);
        d
    }

    match expr {
        SymbolicExpr::Leaf(leaf) => match leaf {
            BaseLeaf::Variable(v) => match v.entry {
                BaseEntry::Main { .. } => (1, 1),
                BaseEntry::Public => (1, 0),
                BaseEntry::Preprocessed { .. } | BaseEntry::Periodic => (0, 1),
            },
            BaseLeaf::IsFirstRow | BaseLeaf::IsLastRow | BaseLeaf::IsTransition => (0, 1),
            BaseLeaf::Constant(_) => (0, 0),
        },
        SymbolicExpr::Add { x, y, .. } | SymbolicExpr::Sub { x, y, .. } => {
            let a = child(x, cache);
            let b = child(y, cache);
            (a.0.max(b.0), a.1.max(b.1))
        }
        SymbolicExpr::Neg { x, .. } => child(x, cache),
        SymbolicExpr::Mul { x, y, .. } => {
            let a = child(x, cache);
            let b = child(y, cache);
            (a.0 + b.0, a.1 + b.1)
        }
    }
}

impl<F, EF, A> AirPesat<F, EF, A>
where
    F: Field,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
{
    /// Build the relation for `air` on traces of `2^log_height` rows and
    /// `num_public_values` public values.
    ///
    /// `description` must identify the AIR and its fixed columns (the
    /// preprocessed and periodic contents are not hashed into
    /// [`description`](BundledPesat::description)); the shape parameters are
    /// bound in addition.
    ///
    /// # Errors
    ///
    /// See [`AirPesatError`]: no column, no constraint, extension-field
    /// constraints, oversized dimensions, preprocessed or periodic columns
    /// that do not fit height `2^log_height`, or a field too small for the
    /// constraint degree.
    pub fn new(
        air: A,
        log_height: usize,
        num_public_values: usize,
        description: Vec<u8>,
    ) -> Result<Self, AirPesatError> {
        let width = BaseAir::<F>::width(&air);
        if width == 0 {
            return Err(AirPesatError::EmptyWidth);
        }
        let log_width = log2_ceil_usize(width);
        let preprocessed_width = BaseAir::<F>::preprocessed_width(&air);
        let num_periodic = BaseAir::<F>::num_periodic_columns(&air);

        // Symbolic evaluation: constraints and degrees.
        let layout = AirLayout {
            preprocessed_width,
            main_width: width,
            num_public_values,
            permutation_width: 0,
            num_permutation_challenges: 0,
            num_permutation_values: 0,
            num_periodic_columns: num_periodic,
        };
        let mut symbolic = SymbolicAirBuilder::<F>::new(layout);
        <A as Air<SymbolicAirBuilder<F>>>::eval(&air, &mut symbolic);
        if !symbolic.extension_constraints().is_empty() {
            return Err(AirPesatError::ExtensionConstraints);
        }
        let constraints = symbolic.base_constraints();
        let num_constraints = constraints.len();
        if num_constraints == 0 {
            return Err(AirPesatError::NoConstraints);
        }
        let log_constraints = log2_ceil_usize(num_constraints);

        let limit = (usize::BITS - 2) as usize;
        if log_height + log_width.max(log_constraints) >= limit {
            return Err(AirPesatError::TooLarge);
        }
        let height = 1usize << log_height;

        let mut cache = BTreeMap::new();
        let (mut witness_degree, mut row_degree) = (0, 0);
        for constraint in &constraints {
            let (dz, dr) = degrees(constraint, &mut cache);
            witness_degree = witness_degree.max(dz);
            row_degree = row_degree.max(dr);
        }
        let witness_degree = witness_degree.max(1);
        let row_degree = row_degree.max(1);
        if (1..=witness_degree).any(|i| F::from_usize(i) == F::ZERO) {
            return Err(AirPesatError::FieldTooSmall(witness_degree));
        }

        // Preprocessed columns, column-major.
        let shape_err = AirPesatError::PreprocessedShape {
            expected_width: preprocessed_width,
            expected_height: height,
        };
        let preprocessed = match BaseAir::<F>::preprocessed_trace(&air) {
            Some(m) if m.width() > 0 => {
                if m.width() != preprocessed_width || m.height() != height {
                    return Err(shape_err);
                }
                let mut cols = Vec::with_capacity(preprocessed_width * height);
                for col in 0..preprocessed_width {
                    cols.extend((0..height).map(|row| m.values[row * preprocessed_width + col]));
                }
                cols
            }
            _ => {
                if preprocessed_width != 0 {
                    return Err(shape_err);
                }
                Vec::new()
            }
        };

        // Periodic columns expanded to height H, column-major.
        let periodic_cols = BaseAir::<F>::periodic_columns(&air);
        if periodic_cols.len() != num_periodic {
            return Err(AirPesatError::PeriodicCount {
                expected: num_periodic,
                got: periodic_cols.len(),
            });
        }
        let mut periodic = Vec::with_capacity(num_periodic * height);
        let mut periods = Vec::with_capacity(num_periodic);
        for (column, values) in periodic_cols.iter().enumerate() {
            let period = values.len();
            if period == 0 || !height.is_multiple_of(period) {
                return Err(AirPesatError::PeriodicPeriod {
                    column,
                    period,
                    height,
                });
            }
            periods.push(period);
            periodic.extend((0..height).map(|row| values[row % period]));
        }

        // Value -> coefficient transform on the nodes 0..=d_z.
        let nodes = witness_degree + 1;
        let mut interp = vec![F::ZERO; nodes * nodes];
        for k in 0..nodes {
            let mut unit = vec![F::ZERO; nodes];
            unit[k] = F::ONE;
            for (m, coeff) in lagrange_interpolate_int_points(&unit)
                .into_iter()
                .enumerate()
            {
                interp[m * nodes + k] = coeff;
            }
        }

        let mut bound = Vec::new();
        bound.extend_from_slice(DESCRIPTION_TAG);
        bound.extend_from_slice(&(description.len() as u64).to_le_bytes());
        bound.extend_from_slice(&description);
        let shape_words = [
            log_height,
            width,
            num_constraints,
            num_public_values,
            witness_degree,
            row_degree,
            preprocessed_width,
            num_periodic,
        ];
        for v in shape_words.into_iter().chain(periods) {
            bound.extend_from_slice(&(v as u64).to_le_bytes());
        }

        Ok(Self {
            air,
            log_height,
            width,
            log_width,
            num_public_values,
            num_constraints,
            log_constraints,
            witness_degree,
            row_degree,
            preprocessed,
            preprocessed_width,
            periodic,
            num_periodic,
            interp,
            description: bound,
            _ext: PhantomData,
        })
    }

    /// The wrapped AIR.
    #[inline]
    pub const fn air(&self) -> &A {
        &self.air
    }

    /// `h = log2 H`.
    #[inline]
    pub const fn log_height(&self) -> usize {
        self.log_height
    }

    /// `H = 2^h`.
    #[inline]
    pub const fn height(&self) -> usize {
        1 << self.log_height
    }

    /// `W`, the number of main columns (not padded).
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// `c = ceil(log2 W)`.
    #[inline]
    pub const fn log_width(&self) -> usize {
        self.log_width
    }

    /// `Wp = 2^c`, the padded number of main columns.
    #[inline]
    pub const fn padded_width(&self) -> usize {
        1 << self.log_width
    }

    /// `J`, the number of AIR constraints per row.
    #[inline]
    pub const fn num_constraints(&self) -> usize {
        self.num_constraints
    }

    /// `cJ = ceil(log2 J)`.
    #[inline]
    pub const fn log_constraints_per_row(&self) -> usize {
        self.log_constraints
    }

    /// `Jp = 2^cJ`.
    #[inline]
    pub const fn padded_constraints(&self) -> usize {
        1 << self.log_constraints
    }

    /// `d_row`: constraint degree with every trace-like variable and selector
    /// counting `1` and public values `0`.
    #[inline]
    pub const fn row_degree(&self) -> usize {
        self.row_degree
    }

    /// `d_z`: constraint degree in main-trace variables and public values.
    #[inline]
    pub const fn witness_degree(&self) -> usize {
        self.witness_degree
    }

    /// `kappa`, the number of public values.
    #[inline]
    pub const fn num_public_values(&self) -> usize {
        self.num_public_values
    }

    /// Number of preprocessed columns.
    #[inline]
    pub const fn preprocessed_width(&self) -> usize {
        self.preprocessed_width
    }

    /// Number of periodic columns.
    #[inline]
    pub const fn num_periodic_columns(&self) -> usize {
        self.num_periodic
    }

    /// Preprocessed columns, column-major: `[col * H + row]`.
    #[inline]
    pub fn preprocessed_columns(&self) -> &[F] {
        &self.preprocessed
    }

    /// Periodic columns expanded to height `H`, column-major: `[col * H + row]`.
    #[inline]
    pub fn periodic_columns(&self) -> &[F] {
        &self.periodic
    }

    /// One preprocessed column, length `H`.
    #[inline]
    pub fn preprocessed_column(&self, col: usize) -> &[F] {
        let h = self.height();
        &self.preprocessed[col * h..(col + 1) * h]
    }

    /// One expanded periodic column, length `H`.
    #[inline]
    pub fn periodic_column(&self, col: usize) -> &[F] {
        let h = self.height();
        &self.periodic[col * h..(col + 1) * h]
    }

    /// `(preprocessed, periodic)` values of row `row mod H`.
    pub fn fixed_columns_at_row(&self, row: usize) -> (Vec<F>, Vec<F>) {
        let h = self.height();
        let row = row & (h - 1);
        (
            (0..self.preprocessed_width)
                .map(|c| self.preprocessed[c * h + row])
                .collect(),
            (0..self.num_periodic)
                .map(|c| self.periodic[c * h + row])
                .collect(),
        )
    }

    /// Transposed, column-padded PESAT witness of a trace:
    /// `w[col * H + row] = trace[row][col]`, zero for padded columns.
    ///
    /// # Errors
    ///
    /// [`AirPesatError::TraceShape`] unless the trace is `H` rows by `W`
    /// columns.
    pub fn witness_from_trace(&self, trace: &RowMajorMatrix<F>) -> Result<Vec<F>, AirPesatError> {
        let h = self.height();
        if trace.width() != self.width || trace.height() != h {
            return Err(AirPesatError::TraceShape {
                expected_width: self.width,
                expected_height: h,
                got_width: trace.width(),
                got_height: trace.height(),
            });
        }
        let mut w = F::zero_vec(self.padded_width() * h);
        p3_util::transpose::transpose(&trace.values, &mut w[..self.width * h], self.width, h);
        Ok(w)
    }

    /// Check that `row` and a weight slice of length `weights` fit this AIR.
    fn check_row(&self, row: &RowView<'_, EF>) -> Result<(), AirPesatError> {
        if row.main_local.len() != self.width || row.main_next.len() != self.width {
            return Err(AirPesatError::RowShape("main row length"));
        }
        if row.preprocessed_local.len() != self.preprocessed_width
            || row.preprocessed_next.len() != self.preprocessed_width
        {
            return Err(AirPesatError::RowShape("preprocessed row length"));
        }
        if row.periodic.len() != self.num_periodic {
            return Err(AirPesatError::RowShape("periodic row length"));
        }
        if row.public.len() != self.num_public_values {
            return Err(AirPesatError::RowShape("public values length"));
        }
        Ok(())
    }

    /// Evaluate the `J` constraints on `row`, in `assert_zero` order. `out`
    /// is cleared first.
    ///
    /// # Errors
    ///
    /// [`AirPesatError::RowShape`] if a slice of `row` has the wrong length.
    pub fn eval_constraints(
        &self,
        row: &RowView<'_, EF>,
        out: &mut Vec<EF>,
    ) -> Result<(), AirPesatError> {
        self.check_row(row)?;
        self.eval_constraints_unchecked(row, out);
        Ok(())
    }

    /// `sum_{j < J} con_eq[j] * C_j(row)`.
    ///
    /// `con_eq` must have at least `J` entries (typically the eq table of
    /// `tau_con`, of length `Jp`); entries `>= J` are ignored.
    ///
    /// # Errors
    ///
    /// [`AirPesatError::RowShape`] if a slice of `row` has the wrong length or
    /// `con_eq` is shorter than `J`.
    pub fn fold_constraints(
        &self,
        con_eq: &[EF],
        row: &RowView<'_, EF>,
    ) -> Result<EF, AirPesatError> {
        self.check_row(row)?;
        if con_eq.len() < self.num_constraints {
            return Err(AirPesatError::RowShape("constraint weights length"));
        }
        Ok(self.fold_constraints_unchecked(con_eq, row))
    }

    #[inline]
    fn eval_constraints_unchecked<V>(&self, row: &RowView<'_, V>, out: &mut Vec<V>)
    where
        V: Algebra<F> + Copy + Send + Sync,
        A: for<'a> Air<RowFolder<'a, F, V>>,
    {
        out.clear();
        let mut builder = RowFolder::<F, V>::new(row, Sink::Collect(out));
        <A as Air<RowFolder<'_, F, V>>>::eval(&self.air, &mut builder);
        debug_assert_eq!(out.len(), self.num_constraints);
    }

    #[inline]
    fn fold_constraints_unchecked(&self, con_eq: &[EF], row: &RowView<'_, EF>) -> EF {
        let mut builder = RowFolder::<F, EF>::new(
            row,
            Sink::Fold {
                weights: con_eq,
                acc: EF::ZERO,
                next: 0,
            },
        );
        <A as Air<RowFolder<'_, F, EF>>>::eval(&self.air, &mut builder);
        match builder.sink {
            Sink::Fold { acc, next, .. } => {
                debug_assert_eq!(next, self.num_constraints);
                acc
            }
            Sink::Collect(_) => EF::ZERO,
        }
    }

    /// Lift the fixed columns of `row` and `row + 1` into the given buffers.
    #[inline]
    fn load_fixed<V: Algebra<F>>(
        &self,
        row: usize,
        prep_local: &mut [V],
        prep_next: &mut [V],
        periodic: &mut [V],
    ) {
        let h = self.height();
        let next = (row + 1) & (h - 1);
        for (c, (l, n)) in prep_local.iter_mut().zip(prep_next.iter_mut()).enumerate() {
            *l = V::from(self.preprocessed[c * h + row]);
            *n = V::from(self.preprocessed[c * h + next]);
        }
        for (c, p) in periodic.iter_mut().enumerate() {
            *p = V::from(self.periodic[c * h + row]);
        }
    }

    /// Coefficients in `alpha` of every `C_j` of `row` on the lerped
    /// `(b_x(alpha), w(alpha))`, written to `out[j * (d_z + 1) + m]`
    /// (`out.len() == Jp * (d_z + 1)`; padded constraints are zero).
    #[allow(clippy::too_many_arguments)]
    fn row_polys(
        &self,
        row: usize,
        b_x_lo: &[EF],
        b_x_hi: &[EF],
        w_lo: &[EF],
        w_hi: &[EF],
        ws: &mut RowWorkspace<EF>,
        out: &mut [EF],
    ) {
        let nodes = self.witness_degree + 1;
        let jn = self.num_constraints;
        debug_assert_eq!(out.len(), self.padded_constraints() * nodes);
        self.row_node_evals(row, b_x_lo, b_x_hi, w_lo, w_hi, ws);
        for j in 0..jn {
            for m in 0..nodes {
                let mut acc = EF::ZERO;
                for k in 0..nodes {
                    acc += ws.evals[k * jn + j] * self.interp[m * nodes + k];
                }
                out[j * nodes + m] = acc;
            }
        }
        out[jn * nodes..].fill(EF::ZERO);
    }

    fn row_node_evals<V>(
        &self,
        row: usize,
        b_x_lo: &[V],
        b_x_hi: &[V],
        w_lo: &[V],
        w_hi: &[V],
        ws: &mut RowWorkspace<V>,
    ) where
        V: Algebra<F> + Copy + Send + Sync,
        A: for<'a> Air<RowFolder<'a, F, V>>,
    {
        let h = self.height();
        let next = (row + 1) & (h - 1);
        let nodes = self.witness_degree + 1;
        for col in 0..self.width {
            let (lo, hi) = (w_lo[col * h + row], w_hi[col * h + row]);
            ws.cur_local[col] = lo;
            ws.diff_local[col] = hi - lo;
            let (lo, hi) = (w_lo[col * h + next], w_hi[col * h + next]);
            ws.cur_next[col] = lo;
            ws.diff_next[col] = hi - lo;
        }
        for (t, (&lo, &hi)) in b_x_lo.iter().zip(b_x_hi).enumerate() {
            ws.cur_public[t] = lo;
            ws.diff_public[t] = hi - lo;
        }
        self.load_fixed(row, &mut ws.prep_local, &mut ws.prep_next, &mut ws.periodic);
        let selectors = Selectors::at_row(row, self.log_height);

        ws.evals.clear();
        for node in 0..nodes {
            let view = RowView {
                main_local: &ws.cur_local,
                main_next: &ws.cur_next,
                preprocessed_local: &ws.prep_local,
                preprocessed_next: &ws.prep_next,
                periodic: &ws.periodic,
                public: &ws.cur_public,
                selectors,
            };
            self.eval_constraints_unchecked(&view, &mut ws.vals);
            ws.evals.extend_from_slice(&ws.vals);
            if node + 1 < nodes {
                for (c, d) in ws.cur_local.iter_mut().zip(&ws.diff_local) {
                    *c += *d;
                }
                for (c, d) in ws.cur_next.iter_mut().zip(&ws.diff_next) {
                    *c += *d;
                }
                for (c, d) in ws.cur_public.iter_mut().zip(&ws.diff_public) {
                    *c += *d;
                }
            }
        }
    }

    fn workspace<V: Algebra<F>>(&self) -> RowWorkspace<V> {
        RowWorkspace {
            cur_local: V::zero_vec(self.width),
            diff_local: V::zero_vec(self.width),
            cur_next: V::zero_vec(self.width),
            diff_next: V::zero_vec(self.width),
            cur_public: V::zero_vec(self.num_public_values),
            diff_public: V::zero_vec(self.num_public_values),
            prep_local: V::zero_vec(self.preprocessed_width),
            prep_next: V::zero_vec(self.preprocessed_width),
            periodic: V::zero_vec(self.num_periodic),
            vals: Vec::with_capacity(self.num_constraints),
            evals: Vec::with_capacity(self.num_constraints * (self.witness_degree + 1)),
        }
    }

    fn check_round_inputs<V>(&self, b_lo: &[EF], b_hi: &[EF], w_lo: &[V], w_hi: &[V]) {
        let shape = self.shape();
        assert_eq!(b_lo.len(), shape.beta_len(), "b_lo length");
        assert_eq!(b_hi.len(), shape.beta_len(), "b_hi length");
        assert_eq!(w_lo.len(), shape.witness_len(), "w_lo length");
        assert_eq!(w_hi.len(), shape.witness_len(), "w_hi length");
    }

    /// Evaluate AIR nodes in `V`, interpolate with SIMD lanes indexing
    /// constraints, and lift only the resulting coefficients into `EF`.
    #[allow(clippy::too_many_arguments)]
    fn round_poly<V, P>(
        &self,
        b_lo: &[EF],
        b_hi: &[EF],
        x_lo: &[V],
        x_hi: &[V],
        w_lo: &[V],
        w_hi: &[V],
        pack: impl Fn(&[V], usize) -> P + Sync,
        out: &mut Vec<EF>,
        scratch: &mut Claim65Scratch<F, EF>,
    ) where
        V: Algebra<F> + Copy + Send + Sync,
        P: Algebra<F::Packing> + Copy,
        EF::ExtensionPacking: From<P>,
        A: for<'a> Air<RowFolder<'a, F, V>>,
    {
        self.check_round_inputs(b_lo, b_hi, w_lo, w_hi);
        let h = self.height();
        let jp = self.padded_constraints();
        let nodes = self.witness_degree + 1;
        let log_h = self.log_height;
        let log_j = self.log_constraints;
        let tau_len = log_h + log_j;
        let row_width = log_j + nodes;
        let lanes = F::Packing::WIDTH;
        let packed_rounds = log_j.saturating_sub(lanes.ilog2() as usize);
        let con_lerps: Vec<_> = b_lo[log_h..tau_len]
            .iter()
            .zip(&b_hi[log_h..tau_len])
            .map(|(&c0, &hi)| (c0, hi - c0))
            .collect();
        let packed_lerps: Vec<_> = con_lerps[..packed_rounds]
            .iter()
            .map(|&(c0, c1)| (c0.into(), c1.into()))
            .collect();
        let interp: Vec<_> = self
            .interp
            .iter()
            .copied()
            .map(F::Packing::broadcast)
            .collect();
        let (current, next) = (&mut scratch.scalar_current, &mut scratch.scalar_next);
        current.resize(h * row_width, EF::ZERO);
        let rows_per_task = ((1 << 14) / jp).clamp(1, ROWS_PER_TASK);
        current
            .par_chunks_mut(rows_per_task * row_width)
            .enumerate()
            .for_each(|(task, rows)| {
                let mut ws = self.workspace::<V>();
                let mut node_evals = P::zero_vec(nodes);
                let mut packed = Vec::new();
                let mut packed_next = Vec::new();
                let mut scalar = Vec::new();
                let mut scalar_next = Vec::new();
                for (row, row_out) in rows.chunks_exact_mut(row_width).enumerate() {
                    self.row_node_evals(
                        task * rows_per_task + row,
                        x_lo,
                        x_hi,
                        w_lo,
                        w_hi,
                        &mut ws,
                    );

                    let (mut len, mut width) = (jp.div_ceil(lanes), nodes);
                    packed.resize(len * width, EF::ExtensionPacking::ZERO);
                    let active = self.num_constraints.div_ceil(lanes) * nodes;
                    for (group, coeffs) in packed[..active].chunks_exact_mut(nodes).enumerate() {
                        for (slot, evals) in node_evals
                            .iter_mut()
                            .zip(ws.evals.chunks_exact(self.num_constraints))
                        {
                            *slot = pack(evals, group * lanes);
                        }
                        for (slot, weights) in coeffs.iter_mut().zip(interp.chunks_exact(nodes)) {
                            *slot = node_evals
                                .iter()
                                .zip(weights)
                                .map(|(&eval, &weight)| eval * weight)
                                .sum::<P>()
                                .into();
                        }
                    }
                    packed[active..].fill(EF::ExtensionPacking::ZERO);
                    for &(c0, c1) in &packed_lerps {
                        packed_next.resize((len / 2) * (width + 1), EF::ExtensionPacking::ZERO);
                        fold_claim_6_5_packed_round::<F, EF>(
                            &packed,
                            width,
                            len,
                            c0,
                            c1,
                            &mut packed_next,
                        );
                        core::mem::swap(&mut packed, &mut packed_next);
                        len /= 2;
                        width += 1;
                    }
                    len = lanes.min(jp);
                    scalar.resize(len * width, EF::ZERO);
                    for (coeff, pack) in packed.iter().enumerate() {
                        for (lane, poly) in scalar.chunks_exact_mut(width).enumerate() {
                            poly[coeff] = pack.extract(lane);
                        }
                    }
                    for &(c0, c1) in &con_lerps[packed_rounds..] {
                        scalar_next.resize((len / 2) * (width + 1), EF::ZERO);
                        fold_claim_6_5_scalar_round(&scalar, width, len, c0, c1, &mut scalar_next);
                        core::mem::swap(&mut scalar, &mut scalar_next);
                        len /= 2;
                        width += 1;
                    }
                    row_out.copy_from_slice(&scalar);
                }
            });
        let (mut len, mut width) = (h, row_width);
        for (&c0, &hi) in b_lo.iter().zip(b_hi).take(log_h) {
            next.resize((len / 2) * (width + 1), EF::ZERO);
            fold_claim_6_5_scalar_round(current, width, len, c0, hi - c0, next);
            core::mem::swap(current, next);
            len /= 2;
            width += 1;
        }
        out.clear();
        out.extend_from_slice(current);
    }
}

/// Reusable per-row buffers of [`AirPesat::row_polys`].
struct RowWorkspace<EF> {
    cur_local: Vec<EF>,
    diff_local: Vec<EF>,
    cur_next: Vec<EF>,
    diff_next: Vec<EF>,
    cur_public: Vec<EF>,
    diff_public: Vec<EF>,
    prep_local: Vec<EF>,
    prep_next: Vec<EF>,
    periodic: Vec<EF>,
    vals: Vec<EF>,
    evals: Vec<EF>,
}

impl<F, EF, A> BundledPesat<F, EF> for AirPesat<F, EF, A>
where
    F: Field,
    EF: ExtensionField<F>,
    A: PesatAir<F, EF>,
{
    fn shape(&self) -> PesatShape {
        PesatShape {
            log_constraints: self.log_height + self.log_constraints,
            log_witness: self.log_width + self.log_height,
            explicit_len: self.num_public_values,
            max_degree: self.witness_degree,
        }
    }

    /// `z = (x, w)`: the public values first, then the transposed witness.
    fn evaluate_bundled(&self, tau_eq: &[EF], z: &[EF]) -> EF {
        let shape = self.shape();
        assert_eq!(tau_eq.len(), shape.num_constraints(), "tau_eq length");
        assert_eq!(z.len(), shape.total_vars(), "z length");
        let (x, w) = z.split_at(self.num_public_values);
        let h = self.height();
        let jp = self.padded_constraints();
        let tasks = h.div_ceil(ROWS_PER_TASK);

        (0..tasks)
            .into_par_iter()
            .map(|task| {
                let mut main_local = vec![EF::ZERO; self.width];
                let mut main_next = vec![EF::ZERO; self.width];
                let mut prep_local = vec![EF::ZERO; self.preprocessed_width];
                let mut prep_next = vec![EF::ZERO; self.preprocessed_width];
                let mut periodic = vec![EF::ZERO; self.num_periodic];
                let mut acc = EF::ZERO;
                for row in task * ROWS_PER_TASK..((task + 1) * ROWS_PER_TASK).min(h) {
                    let next = (row + 1) & (h - 1);
                    for col in 0..self.width {
                        main_local[col] = w[col * h + row];
                        main_next[col] = w[col * h + next];
                    }
                    self.load_fixed(row, &mut prep_local, &mut prep_next, &mut periodic);
                    let view = RowView {
                        main_local: &main_local,
                        main_next: &main_next,
                        preprocessed_local: &prep_local,
                        preprocessed_next: &prep_next,
                        periodic: &periodic,
                        public: x,
                        selectors: Selectors::at_row(row, self.log_height),
                    };
                    acc +=
                        self.fold_constraints_unchecked(&tau_eq[row * jp..(row + 1) * jp], &view);
                }
                acc
            })
            .sum()
    }

    fn iter_constraint_polys_at_lerp(
        &self,
        b_x_lo: &[EF],
        b_x_hi: &[EF],
        w_lo: &[EF],
        w_hi: &[EF],
    ) -> Vec<Vec<EF>> {
        let shape = self.shape();
        assert_eq!(b_x_lo.len(), self.num_public_values, "b_x_lo length");
        assert_eq!(b_x_hi.len(), self.num_public_values, "b_x_hi length");
        assert_eq!(w_lo.len(), shape.witness_len(), "w_lo length");
        assert_eq!(w_hi.len(), shape.witness_len(), "w_hi length");
        let h = self.height();
        let jp = self.padded_constraints();
        let nodes = self.witness_degree + 1;
        let tasks = h.div_ceil(ROWS_PER_TASK);

        let chunks: Vec<Vec<Vec<EF>>> = (0..tasks)
            .into_par_iter()
            .map(|task| {
                let mut ws = self.workspace();
                let mut buf = vec![EF::ZERO; jp * nodes];
                let mut polys = Vec::new();
                for row in task * ROWS_PER_TASK..((task + 1) * ROWS_PER_TASK).min(h) {
                    self.row_polys(row, b_x_lo, b_x_hi, w_lo, w_hi, &mut ws, &mut buf);
                    polys.extend(buf.chunks_exact(nodes).map(<[EF]>::to_vec));
                }
                polys
            })
            .collect();
        chunks.into_iter().flatten().collect()
    }

    fn bundled_round_poly(&self, b_lo: &[EF], b_hi: &[EF], w_lo: &[EF], w_hi: &[EF]) -> Vec<EF> {
        let mut out = Vec::new();
        let mut scratch = Claim65Scratch::<F, EF>::new();
        self.bundled_round_poly_into(b_lo, b_hi, w_lo, w_hi, &mut out, &mut scratch);
        out
    }

    /// Two-stage Claim 6.5 fold from flat buffers: each row folds its `Jp`
    /// constraint polynomials over the `tau_con` variables into one
    /// polynomial of width `cJ + d_z + 1`; the `H` row polynomials are then
    /// folded over the `tau_row` variables. Same polynomial as the default
    /// implementation, without `H * Jp` separate vectors.
    fn bundled_round_poly_into(
        &self,
        b_lo: &[EF],
        b_hi: &[EF],
        w_lo: &[EF],
        w_hi: &[EF],
        out: &mut Vec<EF>,
        scratch: &mut Claim65Scratch<F, EF>,
    ) {
        let tau_len = self.log_height + self.log_constraints;
        self.round_poly(
            b_lo,
            b_hi,
            &b_lo[tau_len..],
            &b_hi[tau_len..],
            w_lo,
            w_hi,
            |evals, i| {
                EF::ExtensionPacking::from_ext_fn(|lane| {
                    evals.get(i + lane).copied().unwrap_or(EF::ZERO)
                })
            },
            out,
            scratch,
        );
    }

    fn bundled_round_poly_base_into(
        &self,
        b_lo: &[EF],
        b_hi: &[EF],
        w_lo: &[F],
        w_hi: &[F],
        out: &mut Vec<EF>,
        scratch: &mut Claim65Scratch<F, EF>,
    ) {
        let tau_len = self.log_height + self.log_constraints;
        let get_public = |b: &[EF]| {
            b[tau_len..]
                .iter()
                .map(|x| x.as_base().expect("fresh public value must be in F"))
                .collect::<Vec<_>>()
        };
        let (x_lo, x_hi) = (get_public(b_lo), get_public(b_hi));
        self.round_poly(
            b_lo,
            b_hi,
            &x_lo,
            &x_hi,
            w_lo,
            w_hi,
            |evals, i| F::Packing::from_fn(|lane| evals.get(i + lane).copied().unwrap_or(F::ZERO)),
            out,
            scratch,
        );
    }

    fn description(&self) -> Vec<u8> {
        self.description.clone()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use p3_air::{
        Air, AirBuilder, AirLayout, BaseAir, BaseEntry, BaseLeaf, SymbolicExpr, SymbolicExpression,
        WindowAccess, get_symbolic_constraints,
    };
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{PrimeCharacteristicRing, PrimeField64};
    use p3_koala_bear::KoalaBear;
    use p3_matrix::dense::RowMajorMatrix;
    use p3_multilinear_util::poly::Poly;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::relation::default_round_poly_via_claim_6_5;

    type F = KoalaBear;
    type EF = BinomialExtensionField<F, 4>;

    // ---------------------------------------------------------------- AIRs

    /// `x * (x - 1) = 0` on one column.
    struct BooleanAir;

    impl<T> BaseAir<T> for BooleanAir {
        fn width(&self) -> usize {
            1
        }
    }

    impl<AB: AirBuilder> Air<AB> for BooleanAir {
        fn eval(&self, builder: &mut AB) {
            let main = builder.main();
            let x = main.current_slice()[0];
            builder.assert_bool(x);
        }
    }

    /// Two columns, public values `(a, b, x)`.
    struct FibAir;

    impl<T> BaseAir<T> for FibAir {
        fn width(&self) -> usize {
            2
        }

        fn num_public_values(&self) -> usize {
            3
        }
    }

    impl<AB: AirBuilder> Air<AB> for FibAir {
        fn eval(&self, builder: &mut AB) {
            let main = builder.main();
            let (a, b, x) = {
                let pis = builder.public_values();
                (pis[0], pis[1], pis[2])
            };
            let local = main.current_slice();
            let next = main.next_slice();
            let (l0, l1) = (local[0], local[1]);
            let (n0, n1) = (next[0], next[1]);

            let mut first = builder.when_first_row();
            first.assert_eq(l0, a);
            first.assert_eq(l1, b);

            let mut transition = builder.when_transition();
            transition.assert_eq(l1, n0);
            transition.assert_eq(l0 + l1, n1);

            builder.when_last_row().assert_eq(l1, x);
        }
    }

    /// Columns `(a, b, c)` and a preprocessed selector: `sel * (a * b - c) = 0`.
    struct SelectorAir<T> {
        selector: Vec<T>,
    }

    impl<T: Field> BaseAir<T> for SelectorAir<T> {
        fn width(&self) -> usize {
            3
        }

        fn preprocessed_width(&self) -> usize {
            1
        }

        fn preprocessed_trace(&self) -> Option<RowMajorMatrix<T>> {
            Some(RowMajorMatrix::new(self.selector.clone(), 1))
        }
    }

    impl<AB: AirBuilder> Air<AB> for SelectorAir<AB::F>
    where
        AB::F: Field,
    {
        fn eval(&self, builder: &mut AB) {
            let main = builder.main();
            let sel = builder.preprocessed().current_slice()[0];
            let local = main.current_slice();
            let (a, b, c) = (local[0], local[1], local[2]);
            builder.assert_zero(sel * (a * b - c));
        }
    }

    /// Columns follow two periodic columns of periods 4 and 2; the second
    /// constraint couples the rows through the main window.
    struct PeriodicAir<T> {
        periodic: Vec<Vec<T>>,
    }

    impl<T: Field> PeriodicAir<T> {
        fn new() -> Self {
            Self {
                periodic: vec![
                    (1..=4).map(T::from_u64).collect(),
                    vec![T::from_u64(10), T::from_u64(20)],
                ],
            }
        }
    }

    impl<T: Field> BaseAir<T> for PeriodicAir<T> {
        fn width(&self) -> usize {
            2
        }

        fn num_periodic_columns(&self) -> usize {
            2
        }

        fn periodic_columns(&self) -> Vec<Vec<T>> {
            self.periodic.clone()
        }
    }

    impl<AB: AirBuilder> Air<AB> for PeriodicAir<AB::F>
    where
        AB::F: Field,
    {
        fn eval(&self, builder: &mut AB) {
            let main = builder.main();
            let p0: AB::Expr = builder.periodic_values()[0].into();
            let p1: AB::Expr = builder.periodic_values()[1].into();
            let local = main.current_slice();
            let next = main.next_slice();
            builder.assert_eq(local[0], p0);
            builder.assert_eq(local[1], p1.clone());
            // next[0] * local[1] = next[0] * p1 holds when both rows follow the columns.
            builder.assert_eq(next[0] * local[1], next[0] * p1);
        }
    }

    // ------------------------------------------------------------- helpers

    fn rng(seed: u64) -> SmallRng {
        SmallRng::seed_from_u64(seed)
    }

    fn random_ef(rng: &mut SmallRng, n: usize) -> Vec<EF> {
        (0..n).map(|_| rng.random::<EF>()).collect()
    }

    fn fib_trace(a: u64, b: u64, rows: usize) -> (RowMajorMatrix<F>, Vec<F>) {
        let mut values = Vec::with_capacity(rows * 2);
        let (mut l, mut r) = (F::from_u64(a), F::from_u64(b));
        for _ in 0..rows {
            values.extend([l, r]);
            (l, r) = (r, l + r);
        }
        let last = values[2 * rows - 1];
        (
            RowMajorMatrix::new(values, 2),
            vec![F::from_u64(a), F::from_u64(b), last],
        )
    }

    fn selector_trace(rng: &mut SmallRng, rows: usize) -> (SelectorAir<F>, RowMajorMatrix<F>) {
        let mut selector: Vec<F> = (0..rows).map(|_| F::from_bool(rng.random())).collect();
        selector[0] = F::ONE;
        let mut values = Vec::with_capacity(rows * 3);
        for &s in &selector {
            let a = rng.random::<F>();
            let b = rng.random::<F>();
            let c = if s == F::ONE { a * b } else { rng.random() };
            values.extend([a, b, c]);
        }
        (SelectorAir { selector }, RowMajorMatrix::new(values, 3))
    }

    fn periodic_trace(air: &PeriodicAir<F>, rows: usize) -> RowMajorMatrix<F> {
        let mut values = Vec::with_capacity(rows * 2);
        for i in 0..rows {
            values.push(air.periodic[0][i % 4]);
            values.push(air.periodic[1][i % 2]);
        }
        RowMajorMatrix::new(values, 2)
    }

    fn lift(v: &[F]) -> Vec<EF> {
        v.iter().map(|&x| EF::from(x)).collect()
    }

    fn z_of<A: PesatAir<F, EF>>(
        pesat: &AirPesat<F, EF, A>,
        public: &[F],
        trace: &RowMajorMatrix<F>,
    ) -> Vec<EF> {
        let mut z = lift(public);
        z.extend(lift(&pesat.witness_from_trace(trace).unwrap()));
        z
    }

    fn tau_eq(tau: &[EF]) -> Vec<EF> {
        Poly::<EF>::new_from_point(tau, EF::ONE).as_slice().to_vec()
    }

    fn poly_eval(coeffs: &[EF], x: EF) -> EF {
        coeffs.iter().rev().fold(EF::ZERO, |acc, &c| acc * x + c)
    }

    /// Independent interpreter of the symbolic constraint trees.
    fn eval_symbolic(e: &SymbolicExpression<F>, row: &RowView<'_, EF>) -> EF {
        match e {
            SymbolicExpr::Leaf(leaf) => match leaf {
                BaseLeaf::Variable(v) => match v.entry {
                    BaseEntry::Main { offset: 0 } => row.main_local[v.index],
                    BaseEntry::Main { offset: 1 } => row.main_next[v.index],
                    BaseEntry::Preprocessed { offset: 0 } => row.preprocessed_local[v.index],
                    BaseEntry::Preprocessed { offset: 1 } => row.preprocessed_next[v.index],
                    BaseEntry::Public => row.public[v.index],
                    BaseEntry::Periodic => row.periodic[v.index],
                    other => panic!("unexpected entry {other:?}"),
                },
                BaseLeaf::IsFirstRow => row.selectors.is_first,
                BaseLeaf::IsLastRow => row.selectors.is_last,
                BaseLeaf::IsTransition => row.selectors.is_transition,
                BaseLeaf::Constant(c) => EF::from(*c),
            },
            SymbolicExpr::Add { x, y, .. } => eval_symbolic(x, row) + eval_symbolic(y, row),
            SymbolicExpr::Sub { x, y, .. } => eval_symbolic(x, row) - eval_symbolic(y, row),
            SymbolicExpr::Neg { x, .. } => -eval_symbolic(x, row),
            SymbolicExpr::Mul { x, y, .. } => eval_symbolic(x, row) * eval_symbolic(y, row),
        }
    }

    /// The brief's double sum, with Boolean selectors, a row loop and the
    /// symbolic constraints interpreted independently of `RowFolder`.
    fn naive_bundled<A: PesatAir<F, EF>>(pesat: &AirPesat<F, EF, A>, tau: &[EF], z: &[EF]) -> EF {
        let layout = AirLayout {
            preprocessed_width: pesat.preprocessed_width(),
            main_width: pesat.width(),
            num_public_values: pesat.num_public_values(),
            permutation_width: 0,
            num_permutation_challenges: 0,
            num_permutation_values: 0,
            num_periodic_columns: pesat.num_periodic_columns(),
        };
        let constraints = get_symbolic_constraints::<F, A>(pesat.air(), layout);
        assert_eq!(constraints.len(), pesat.num_constraints());
        let h = pesat.height();
        let (tau_row, tau_con) = tau.split_at(pesat.log_height());
        let eq_row = tau_eq(tau_row);
        let eq_con = tau_eq(tau_con);
        let (x, w) = z.split_at(pesat.num_public_values());
        let mut total = EF::ZERO;
        for i in 0..h {
            let n = (i + 1) % h;
            let main_local: Vec<EF> = (0..pesat.width()).map(|c| w[c * h + i]).collect();
            let main_next: Vec<EF> = (0..pesat.width()).map(|c| w[c * h + n]).collect();
            let (pre_l, per_l) = pesat.fixed_columns_at_row(i);
            let (pre_n, _) = pesat.fixed_columns_at_row(n);
            let (pre_l, per_l, pre_n) = (lift(&pre_l), lift(&per_l), lift(&pre_n));
            let view = RowView {
                main_local: &main_local,
                main_next: &main_next,
                preprocessed_local: &pre_l,
                preprocessed_next: &pre_n,
                periodic: &per_l,
                public: x,
                selectors: Selectors {
                    is_first: EF::from_bool(i == 0),
                    is_last: EF::from_bool(i == h - 1),
                    is_transition: EF::from_bool(i != h - 1),
                },
            };
            for (j, c) in constraints.iter().enumerate() {
                total += eq_row[i] * eq_con[j] * eval_symbolic(c, &view);
            }
        }
        total
    }

    /// Satisfying trace -> zero; corrupted cell or public value -> nonzero;
    /// value equals the naive double sum for arbitrary (non-satisfying) data.
    fn check_relation<A: PesatAir<F, EF>>(
        pesat: &AirPesat<F, EF, A>,
        public: &[F],
        trace: &RowMajorMatrix<F>,
        corrupt_cell: usize,
        seed: u64,
    ) {
        let mut rng = rng(seed);
        let shape = pesat.shape();
        let tau = random_ef(&mut rng, shape.log_constraints);
        let eq = tau_eq(&tau);

        let z = z_of(pesat, public, trace);
        assert_eq!(
            pesat.evaluate_bundled(&eq, &z),
            EF::ZERO,
            "satisfying trace"
        );
        assert_eq!(naive_bundled(pesat, &tau, &z), EF::ZERO);

        // Corrupt one cell.
        let mut bad = trace.clone();
        bad.values[corrupt_cell] += F::TWO;
        let z_bad = z_of(pesat, public, &bad);
        let got = pesat.evaluate_bundled(&eq, &z_bad);
        assert_ne!(got, EF::ZERO, "corrupted cell");
        assert_eq!(got, naive_bundled(pesat, &tau, &z_bad));

        // Corrupt one public value.
        if !public.is_empty() {
            let mut bad_public = public.to_vec();
            let k = rng.random_range(0..bad_public.len());
            bad_public[k] += F::ONE;
            let z_bad = z_of(pesat, &bad_public, trace);
            let got = pesat.evaluate_bundled(&eq, &z_bad);
            assert_ne!(got, EF::ZERO, "corrupted public value");
            assert_eq!(got, naive_bundled(pesat, &tau, &z_bad));
        }

        // Fully random E-valued z (non-Boolean data).
        let z_rand = random_ef(&mut rng, shape.total_vars());
        assert_eq!(
            pesat.evaluate_bundled(&eq, &z_rand),
            naive_bundled(pesat, &tau, &z_rand)
        );
    }

    /// Override == default Claim 6.5 path; endpoints == `evaluate_bundled`.
    fn check_round_poly<A: PesatAir<F, EF>>(pesat: &AirPesat<F, EF, A>, seed: u64) {
        let mut rng = rng(seed);
        let shape = pesat.shape();
        let b_lo = random_ef(&mut rng, shape.beta_len());
        let b_hi = random_ef(&mut rng, shape.beta_len());
        let w_lo = random_ef(&mut rng, shape.witness_len());
        let w_hi = random_ef(&mut rng, shape.witness_len());

        let fast = pesat.bundled_round_poly(&b_lo, &b_hi, &w_lo, &w_hi);
        let slow = default_round_poly_via_claim_6_5(pesat, &b_lo, &b_hi, &w_lo, &w_hi);
        assert_eq!(fast.len(), pesat.round_poly_degree() + 1);
        assert_eq!(fast, slow);

        // `_into` with reused scratch gives the same result twice.
        let mut out = Vec::new();
        let mut scratch = Claim65Scratch::<F, EF>::new();
        for _ in 0..2 {
            pesat.bundled_round_poly_into(&b_lo, &b_hi, &w_lo, &w_hi, &mut out, &mut scratch);
            assert_eq!(out, fast);
        }
        // First rounds evaluate AIR at base-field nodes, with extension
        // bundling challenges and base-field public values.
        let mut base_beta = |template: &[EF]| {
            template[..shape.log_constraints]
                .iter()
                .copied()
                .chain((0..shape.explicit_len).map(|_| EF::from(rng.random::<F>())))
                .collect::<Vec<_>>()
        };
        let (b_base_lo, b_base_hi) = (base_beta(&b_lo), base_beta(&b_hi));
        let mut base_witness = || {
            (0..shape.witness_len())
                .map(|_| rng.random::<F>())
                .collect::<Vec<_>>()
        };
        let (w_base_lo, w_base_hi) = (base_witness(), base_witness());
        pesat.bundled_round_poly_base_into(
            &b_base_lo,
            &b_base_hi,
            &w_base_lo,
            &w_base_hi,
            &mut out,
            &mut scratch,
        );
        assert_eq!(
            out,
            default_round_poly_via_claim_6_5(
                pesat,
                &b_base_lo,
                &b_base_hi,
                &lift(&w_base_lo),
                &lift(&w_base_hi),
            )
        );

        let value_at = |b: &[EF], w: &[EF]| {
            let (tau, x) = b.split_at(shape.log_constraints);
            let mut z = x.to_vec();
            z.extend_from_slice(w);
            pesat.evaluate_bundled(&tau_eq(tau), &z)
        };
        assert_eq!(poly_eval(&fast, EF::ZERO), value_at(&b_lo, &w_lo));
        assert_eq!(poly_eval(&fast, EF::ONE), value_at(&b_hi, &w_hi));

        // The per-constraint polynomials evaluate to the constraints on lerps.
        let (_, x_lo) = b_lo.split_at(shape.log_constraints);
        let (_, x_hi) = b_hi.split_at(shape.log_constraints);
        let polys = pesat.iter_constraint_polys_at_lerp(x_lo, x_hi, &w_lo, &w_hi);
        assert_eq!(polys.len(), shape.num_constraints());
        let (h, jp) = (pesat.height(), pesat.padded_constraints());
        let alpha = rng.random::<EF>();
        let lerp = |lo: EF, hi: EF| lo + (hi - lo) * alpha;
        let row = rng.random_range(0..h);
        let next = (row + 1) % h;
        let main_local: Vec<EF> = (0..pesat.width())
            .map(|c| lerp(w_lo[c * h + row], w_hi[c * h + row]))
            .collect();
        let main_next: Vec<EF> = (0..pesat.width())
            .map(|c| lerp(w_lo[c * h + next], w_hi[c * h + next]))
            .collect();
        let public: Vec<EF> = x_lo.iter().zip(x_hi).map(|(&l, &r)| lerp(l, r)).collect();
        let (pre_l, per_l) = pesat.fixed_columns_at_row(row);
        let (pre_n, _) = pesat.fixed_columns_at_row(next);
        let (pre_l, per_l, pre_n) = (lift(&pre_l), lift(&per_l), lift(&pre_n));
        let view = RowView {
            main_local: &main_local,
            main_next: &main_next,
            preprocessed_local: &pre_l,
            preprocessed_next: &pre_n,
            periodic: &per_l,
            public: &public,
            selectors: Selectors::at_row(row, pesat.log_height()),
        };
        let mut values = Vec::new();
        pesat.eval_constraints(&view, &mut values).unwrap();
        for j in 0..jp {
            let poly = &polys[row * jp + j];
            assert_eq!(poly.len(), pesat.witness_degree() + 1);
            let expected = values.get(j).copied().unwrap_or(EF::ZERO);
            assert_eq!(poly_eval(poly, alpha), expected, "row {row} constraint {j}");
        }
    }

    // --------------------------------------------------------------- tests

    #[test]
    fn boolean_air() {
        let log_h = 3;
        let pesat = AirPesat::<F, EF, _>::new(BooleanAir, log_h, 0, b"bool".to_vec()).unwrap();
        assert_eq!(pesat.witness_degree(), 2);
        assert_eq!(pesat.row_degree(), 2);
        assert_eq!(pesat.num_constraints(), 1);
        assert_eq!(pesat.log_constraints_per_row(), 0);
        assert_eq!(pesat.width(), 1);
        assert_eq!(pesat.log_width(), 0);
        assert_eq!(
            pesat.shape(),
            PesatShape {
                log_constraints: log_h,
                log_witness: log_h,
                explicit_len: 0,
                max_degree: 2,
            }
        );
        let mut rng = rng(1);
        let values: Vec<F> = (0..1 << log_h)
            .map(|_| F::from_bool(rng.random()))
            .collect();
        let trace = RowMajorMatrix::new(values, 1);
        check_relation(&pesat, &[], &trace, 3, 11);
        check_round_poly(&pesat, 12);
    }

    #[test]
    fn fibonacci_air() {
        let log_h = 3;
        let pesat = AirPesat::<F, EF, _>::new(FibAir, log_h, 3, b"fib".to_vec()).unwrap();
        // Selector-guarded differences of degree-1 variables.
        assert_eq!(pesat.witness_degree(), 1);
        assert_eq!(pesat.row_degree(), 2);
        assert_eq!(pesat.num_constraints(), 5);
        assert_eq!(pesat.log_constraints_per_row(), 3);
        assert_eq!(pesat.padded_constraints(), 8);
        assert_eq!(pesat.width(), 2);
        assert_eq!(pesat.log_width(), 1);
        assert_eq!(pesat.num_public_values(), 3);
        assert_eq!(
            pesat.shape(),
            PesatShape {
                log_constraints: 6,
                log_witness: 4,
                explicit_len: 3,
                max_degree: 1,
            }
        );
        let (trace, public) = fib_trace(0, 1, 1 << log_h);
        check_relation(&pesat, &public, &trace, 5, 21);
        check_round_poly(&pesat, 22);
    }

    #[test]
    fn fibonacci_air_height_one() {
        // h = 0: every row is both first and last, and `next` is the row itself.
        let pesat = AirPesat::<F, EF, _>::new(FibAir, 0, 3, b"fib".to_vec()).unwrap();
        let trace = RowMajorMatrix::new(vec![F::from_u64(2), F::from_u64(5)], 2);
        let public = [F::from_u64(2), F::from_u64(5), F::from_u64(5)];
        check_relation(&pesat, &public, &trace, 1, 23);
        check_round_poly(&pesat, 24);
    }

    #[test]
    fn selector_air_with_preprocessed_column() {
        let mut rng = rng(3);
        let log_h = 3;
        let (air, trace) = selector_trace(&mut rng, 1 << log_h);
        let pesat = AirPesat::<F, EF, _>::new(air, log_h, 0, b"sel".to_vec()).unwrap();
        assert_eq!(pesat.witness_degree(), 2);
        assert_eq!(pesat.row_degree(), 3);
        assert_eq!(pesat.num_constraints(), 1);
        assert_eq!(pesat.width(), 3);
        assert_eq!(pesat.log_width(), 2);
        assert_eq!(pesat.padded_width(), 4);
        assert_eq!(pesat.preprocessed_width(), 1);
        assert_eq!(pesat.preprocessed_columns().len(), 1 << log_h);
        // The padded column of the witness is zero.
        let w = pesat.witness_from_trace(&trace).unwrap();
        assert_eq!(w.len(), 4 << log_h);
        assert!(w[3 << log_h..].iter().all(|&v| v == F::ZERO));
        assert_eq!(w[(1 << log_h) + 5], trace.values[5 * 3 + 1]);
        check_relation(&pesat, &[], &trace, 2, 31);
        check_round_poly(&pesat, 32);
    }

    #[test]
    fn periodic_air() {
        let air = PeriodicAir::new();
        let log_h = 3;
        let trace = periodic_trace(&air, 1 << log_h);
        let pesat = AirPesat::<F, EF, _>::new(air, log_h, 0, b"per".to_vec()).unwrap();
        assert_eq!(pesat.num_periodic_columns(), 2);
        assert_eq!(pesat.periodic_columns().len(), 2 << log_h);
        assert_eq!(pesat.periodic_column(0)[5], F::from_u64(2));
        assert_eq!(pesat.periodic_column(1)[5], F::from_u64(20));
        // `next[0] * local[1]`: degree 2 in main variables; period columns are constants.
        assert_eq!(pesat.witness_degree(), 2);
        assert_eq!(pesat.row_degree(), 2);
        assert_eq!(pesat.num_constraints(), 3);
        check_relation(&pesat, &[], &trace, 4, 41);
        check_round_poly(&pesat, 42);
    }

    #[test]
    fn fold_constraints_matches_eval_at_arbitrary_points() {
        let mut rng = rng(5);
        let (air, _) = selector_trace(&mut rng, 8);
        let pesat = AirPesat::<F, EF, _>::new(air, 3, 0, Vec::new()).unwrap();
        let main_local = random_ef(&mut rng, 3);
        let main_next = random_ef(&mut rng, 3);
        let pre_l = random_ef(&mut rng, 1);
        let pre_n = random_ef(&mut rng, 1);
        let view = RowView {
            main_local: &main_local,
            main_next: &main_next,
            preprocessed_local: &pre_l,
            preprocessed_next: &pre_n,
            periodic: &[],
            public: &[],
            selectors: Selectors::at_point(&random_ef(&mut rng, 3)),
        };
        let mut values = Vec::new();
        pesat.eval_constraints(&view, &mut values).unwrap();
        assert_eq!(values.len(), 1);
        let weights = random_ef(&mut rng, 1);
        assert_eq!(
            pesat.fold_constraints(&weights, &view).unwrap(),
            weights[0] * values[0]
        );
        assert_eq!(
            values[0],
            pre_l[0] * (main_local[0] * main_local[1] - main_local[2])
        );

        // Fibonacci with non-Boolean selectors: guarded constraints scale with them.
        let fib = AirPesat::<F, EF, _>::new(FibAir, 3, 3, Vec::new()).unwrap();
        let ml = random_ef(&mut rng, 2);
        let mn = random_ef(&mut rng, 2);
        let public = random_ef(&mut rng, 3);
        let sel = Selectors {
            is_first: rng.random::<EF>(),
            is_last: rng.random::<EF>(),
            is_transition: rng.random::<EF>(),
        };
        let view = RowView {
            main_local: &ml,
            main_next: &mn,
            preprocessed_local: &[],
            preprocessed_next: &[],
            periodic: &[],
            public: &public,
            selectors: sel,
        };
        fib.eval_constraints(&view, &mut values).unwrap();
        assert_eq!(
            values,
            vec![
                sel.is_first * (ml[0] - public[0]),
                sel.is_first * (ml[1] - public[1]),
                sel.is_transition * (ml[1] - mn[0]),
                sel.is_transition * (ml[0] + ml[1] - mn[1]),
                sel.is_last * (ml[1] - public[2]),
            ]
        );
    }

    #[test]
    fn selectors_at_point_match_boolean_rows() {
        let h = 3;
        for row in 0..1usize << h {
            let bits: Vec<EF> = (0..h)
                .map(|t| EF::from_bool((row >> (h - 1 - t)) & 1 == 1))
                .collect();
            assert_eq!(
                Selectors::<EF>::at_point(&bits),
                Selectors::<EF>::at_row(row, h)
            );
        }
    }

    #[test]
    fn row_shape_errors() {
        let pesat = AirPesat::<F, EF, _>::new(FibAir, 3, 3, Vec::new()).unwrap();
        let ok = vec![EF::ZERO; 2];
        let public = vec![EF::ZERO; 3];
        let sel = Selectors::<EF>::at_row(0, 3);
        let mut view = RowView {
            main_local: &ok,
            main_next: &ok,
            preprocessed_local: &[],
            preprocessed_next: &[],
            periodic: &[],
            public: &public,
            selectors: sel,
        };
        let mut out = Vec::new();
        pesat.eval_constraints(&view, &mut out).unwrap();
        assert!(pesat.fold_constraints(&[EF::ZERO; 4], &view).is_err());
        view.main_local = &ok[..1];
        assert!(pesat.eval_constraints(&view, &mut out).is_err());
        let trace = RowMajorMatrix::new(vec![F::ZERO; 6], 2);
        assert!(matches!(
            pesat.witness_from_trace(&trace),
            Err(AirPesatError::TraceShape { .. })
        ));
    }

    #[test]
    fn rejects_bad_fixed_columns() {
        // Preprocessed height does not match.
        let air = SelectorAir {
            selector: vec![F::ONE; 4],
        };
        assert!(matches!(
            AirPesat::<F, EF, _>::new(air, 3, 0, Vec::new()),
            Err(AirPesatError::PreprocessedShape { .. })
        ));
        // Period not dividing the height.
        let mut air = PeriodicAir::new();
        air.periodic[0].push(F::ONE);
        assert!(matches!(
            AirPesat::<F, EF, _>::new(air, 3, 0, Vec::new()),
            Err(AirPesatError::PeriodicPeriod { column: 0, .. })
        ));
    }

    #[test]
    fn description_binds_shape() {
        let desc = |log_h: usize, public: usize, user: &[u8]| {
            AirPesat::<F, EF, _>::new(FibAir, log_h, public, user.to_vec())
                .unwrap()
                .description()
        };
        let base = desc(3, 3, b"a");
        assert_eq!(base, desc(3, 3, b"a"));
        assert_ne!(base, desc(4, 3, b"a"));
        assert_ne!(base, desc(3, 3, b"b"));
        assert_ne!(base, desc(3, 3, b"ab"));
        assert_ne!(base, desc(3, 4, b"a"));
        assert_ne!(
            AirPesat::<F, EF, _>::new(BooleanAir, 3, 0, b"a".to_vec())
                .unwrap()
                .description(),
            base
        );
    }

    #[test]
    fn fib_trace_values_are_field_elements() {
        // Sanity of the test helper itself: last right value is F_{n+1}.
        let (trace, public) = fib_trace(0, 1, 8);
        assert_eq!(public[2].as_canonical_u64(), 21);
        assert_eq!(trace.values.len(), 16);
    }
}
