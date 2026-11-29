//! Reed-Solomon code for WARP.
//!
//! WARP is generic over any linear code, but for this implementation we only
//! support smooth Reed-Solomon codes evaluated on a multiplicative subgroup of
//! `F^*` of order `n`.
//!
//! Two layouts are supported:
//!
//! - [`ReedSolomonEncoding::Coefficient`]: treat the witness `w` as the
//!   coefficient vector of a degree-`<k` polynomial, zero-pad it to length `n`,
//!   and DFT it.
//! - [`ReedSolomonEncoding::Systematic`]: treat `w` as evaluations on the
//!   canonical subgroup of size `k`, and compute its low-degree extension to
//!   the canonical subgroup of size `n`.
//!
//! The systematic layout is the one needed by WARP's efficient §6.3
//! twin-constraint prover: the paper notes that, for systematic codes, the
//! folded witness `ŵ` is equivalent to a fixed subset of the folded codeword
//! `F̂`. It is also the natural layout for a WHIR-native finalizer, because the
//! final PESAT check can be reduced to openings of the same Reed-Solomon
//! oracle instead of proving a separate coefficient/codeword consistency proof.
//! The subset and Boolean-coordinate embedding are Plonky3 layout facts, not
//! source-paper assumptions; generic WARP/WHIR soundness uses the adjoint
//! identity `<C^T q, eq_r> = <q, C(eq_r)>`.
//!
//! The corresponding multilinear extension `f̂` of the codeword is then the
//! standard MLE of the evaluation vector — exactly what
//! [`p3_multilinear_util::poly::Poly`] handles.

use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;

use p3_dft::TwoAdicSubgroupDft;
use p3_field::{BasedVectorSpace, ExtensionField, Field, TwoAdicField};
use p3_matrix::Matrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;

/// Encoding layout for the WARP Reed-Solomon code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReedSolomonEncoding {
    /// Message entries are polynomial coefficients.
    Coefficient,
    /// Message entries are evaluations on the size-`k` subgroup and are
    /// embedded in the size-`n` codeword at indices `i * (n / k)`.
    Systematic,
    /// Message entries are the Boolean-hypercube table of the multilinear
    /// polynomial that WHIR commits and constrains.
    ///
    /// This repository's WHIR runs its sumchecks over a table
    /// `P : {0,1}^m -> K` and Reed-Solomon encodes that same table by
    /// reading its entries as univariate coefficients, with the `log_fold`
    /// variables folded in the first WHIR round placed in the low exponent
    /// bits (see [`whir_table_exponent`]):
    ///
    /// ```text
    ///     C(P)(x) = sum_b P[b] * x^{e(b)}.
    /// ```
    ///
    /// No values-to-coefficients transform is involved, so the codeword of a
    /// PESAT witness `w` is exactly the word WHIR proves proximity to when it
    /// commits `w`, and `MLE(w)(s)` is a native WHIR evaluation query.
    WhirBoolean {
        /// Folding factor of the first WHIR round.
        log_fold: usize,
    },
}

/// A smooth Reed-Solomon code with message length `2^log_msg` and codeword
/// length `2^(log_msg + log_inv_rate)`.
///
/// This is intentionally a thin wrapper around a Plonky3 DFT implementation.
/// See [`ReedSolomonEncoding`] for the available message layouts.
///
/// # Layout
///
/// - The codeword is the evaluation of the message-as-polynomial on the
///   smooth domain `L = {ω^i : i ∈ [n]}` for the codeword-length-th root of
///   unity ω.
/// - As a multilinear polynomial in `log n` variables, the evaluation vector
///   is interpreted via the Plonky3 hypercube indexing convention used by
///   [`Poly::new_from_point`](p3_multilinear_util::poly::Poly::new_from_point).
#[derive(Clone, Debug)]
pub struct ReedSolomonCode<F, Dft>
where
    F: TwoAdicField,
    Dft: TwoAdicSubgroupDft<F>,
{
    log_msg: usize,
    log_inv_rate: usize,
    encoding: ReedSolomonEncoding,
    dft: Dft,
    _ph: PhantomData<F>,
}

impl<F, Dft> ReedSolomonCode<F, Dft>
where
    F: TwoAdicField,
    Dft: TwoAdicSubgroupDft<F>,
{
    /// Create a Reed-Solomon code with the given log message length and log
    /// inverse rate, using coefficient-form encoding.
    ///
    /// # Panics
    ///
    /// - `log_msg + log_inv_rate` must not exceed `F::TWO_ADICITY` (the
    ///   smooth-domain root of unity must exist in `F`).
    pub fn new(log_msg: usize, log_inv_rate: usize, dft: Dft) -> Self {
        Self::new_with_encoding(log_msg, log_inv_rate, dft, ReedSolomonEncoding::Coefficient)
    }

    /// Create a Reed-Solomon code with coefficient-form encoding.
    pub fn new_coefficient(log_msg: usize, log_inv_rate: usize, dft: Dft) -> Self {
        Self::new_with_encoding(log_msg, log_inv_rate, dft, ReedSolomonEncoding::Coefficient)
    }

    /// Create a Reed-Solomon code with systematic encoding.
    pub fn new_systematic(log_msg: usize, log_inv_rate: usize, dft: Dft) -> Self {
        Self::new_with_encoding(log_msg, log_inv_rate, dft, ReedSolomonEncoding::Systematic)
    }

    /// Create a Reed-Solomon code whose message is WHIR's Boolean table.
    ///
    /// # Panics
    ///
    /// - `log_fold` must not exceed `log_msg`.
    pub fn new_whir_boolean(
        log_msg: usize,
        log_inv_rate: usize,
        log_fold: usize,
        dft: Dft,
    ) -> Self {
        assert!(
            log_fold <= log_msg,
            "WHIR first-round folding factor {log_fold} exceeds message dimension {log_msg}"
        );
        Self::new_with_encoding(
            log_msg,
            log_inv_rate,
            dft,
            ReedSolomonEncoding::WhirBoolean { log_fold },
        )
    }

    /// Create a Reed-Solomon code with an explicit encoding layout.
    pub fn new_with_encoding(
        log_msg: usize,
        log_inv_rate: usize,
        dft: Dft,
        encoding: ReedSolomonEncoding,
    ) -> Self {
        assert!(
            log_msg + log_inv_rate <= F::TWO_ADICITY,
            "RS domain size 2^{} exceeds field 2-adicity {}",
            log_msg + log_inv_rate,
            F::TWO_ADICITY,
        );
        Self {
            log_msg,
            log_inv_rate,
            encoding,
            dft,
            _ph: PhantomData,
        }
    }

    /// Returns the log message length `log k`.
    #[inline]
    pub const fn log_msg_len(&self) -> usize {
        self.log_msg
    }

    /// Returns the log codeword length `log n = log k + log(1/ρ)`.
    #[inline]
    pub const fn log_codeword_len(&self) -> usize {
        self.log_msg + self.log_inv_rate
    }

    /// Returns the message length `k = 2^log_msg`.
    #[inline]
    pub const fn msg_len(&self) -> usize {
        1 << self.log_msg
    }

    /// Returns the codeword length `n = 2^log_codeword_len`.
    #[inline]
    pub const fn codeword_len(&self) -> usize {
        1 << (self.log_msg + self.log_inv_rate)
    }

    /// Returns the log inverse rate `log(1/ρ)`.
    #[inline]
    pub const fn log_inv_rate(&self) -> usize {
        self.log_inv_rate
    }

    /// Returns the encoding layout.
    #[inline]
    pub const fn encoding(&self) -> ReedSolomonEncoding {
        self.encoding
    }

    /// Returns true when this code uses systematic encoding.
    #[inline]
    pub const fn is_systematic(&self) -> bool {
        matches!(self.encoding, ReedSolomonEncoding::Systematic)
    }

    /// Exponent of the monomial carried by message entry `message_index`, for
    /// the layouts whose message entries are univariate coefficients.
    ///
    /// # Panics
    ///
    /// - This code must not use [`ReedSolomonEncoding::Systematic`].
    fn coefficient_exponent(&self, message_index: usize) -> usize {
        match self.encoding {
            ReedSolomonEncoding::Coefficient => message_index,
            ReedSolomonEncoding::WhirBoolean { log_fold } => {
                whir_table_exponent(message_index, self.log_msg, log_fold)
            }
            ReedSolomonEncoding::Systematic => {
                panic!("systematic messages are not coefficient vectors")
            }
        }
    }

    /// Return the codeword index containing message symbol `message_index` in
    /// systematic mode.
    ///
    /// For the canonical nested two-adic domains used by Plonky3, the size-`k`
    /// subgroup is embedded in the size-`n` subgroup at stride `n / k`.
    ///
    /// # Panics
    ///
    /// - This code must use [`ReedSolomonEncoding::Systematic`].
    /// - `message_index < msg_len()`.
    pub fn systematic_codeword_index(&self, message_index: usize) -> usize {
        assert!(
            self.is_systematic(),
            "systematic_codeword_index requires systematic encoding"
        );
        assert!(message_index < self.msg_len(), "message index out of range");
        message_index << self.log_inv_rate
    }

    /// Lift a point in the message MLE domain to the codeword MLE subspace
    /// carrying the systematic symbols.
    ///
    /// In systematic mode, the message entry at index `i` is stored at
    /// codeword index `i << log_inv_rate`. With Plonky3's big-endian Boolean
    /// hypercube indexing this means the message variables are the prefix
    /// variables and the added inverse-rate variables are fixed to zero:
    ///
    /// ```text
    ///     W_hat(y) = F_hat(y, 0, ..., 0).
    /// ```
    ///
    /// This is the bridge between WARP's systematic twin-constraint statement
    /// (Construction 6.3) and WHIR's constrained-RS opening statements
    /// `Z * eq(z, .)`: any terminal witness opening can be expressed as an
    /// opening of the same RS codeword oracle.
    ///
    /// # Panics
    ///
    /// - This code must use [`ReedSolomonEncoding::Systematic`].
    /// - `message_point.len() == log_msg_len()`.
    pub fn systematic_message_point<EF: Field>(&self, message_point: &[EF]) -> Point<EF> {
        assert!(
            self.is_systematic(),
            "systematic_message_point requires systematic encoding"
        );
        assert_eq!(
            message_point.len(),
            self.log_msg_len(),
            "message point dimension"
        );
        let mut codeword_point = Vec::with_capacity(self.log_codeword_len());
        codeword_point.extend_from_slice(message_point);
        codeword_point.extend(EF::zero_vec(self.log_inv_rate()));
        Point::new(codeword_point)
    }

    /// Return the Boolean codeword point containing `message_index` in
    /// systematic mode.
    ///
    /// This is equivalent to
    /// `Point::hypercube(systematic_codeword_index(message_index), log_n)`,
    /// but documents the RS layout boundary used by WARP/WHIR integration.
    pub fn systematic_message_index_point<EF: Field>(&self, message_index: usize) -> Point<EF> {
        let message_point = Point::<EF>::hypercube(message_index, self.log_msg_len());
        self.systematic_message_point(message_point.as_slice())
    }

    /// Return the linear weights expressing one systematic-codeword entry as
    /// a weighted sum of the message evaluations.
    ///
    /// In systematic mode the message `w` is interpreted as evaluations of a
    /// degree-`< k` polynomial on the size-`k` two-adic subgroup, and the
    /// codeword is its low-degree extension to the size-`n` subgroup. For a
    /// codeword-domain point `x = omega_n^index`, this returns Lagrange
    /// weights `lambda_i(x)` such that:
    ///
    /// ```text
    ///     C(w)[index] = sum_i lambda_i(x) * w[i].
    /// ```
    ///
    /// This is the algebraic bridge used by the WHIR-backed WARP root proof to
    /// avoid committing the already RS-encoded WARP codeword as a second WHIR
    /// message. The WHIR commitment is to `w`; WARP's shift query is compiled
    /// into this linear Sigma claim over `w`.
    ///
    /// # Panics
    ///
    /// - This code must use [`ReedSolomonEncoding::Systematic`].
    /// - `codeword_index < codeword_len()`.
    pub fn systematic_codeword_index_weights<EF: ExtensionField<F>>(
        &self,
        codeword_index: usize,
    ) -> Vec<EF> {
        assert!(
            self.is_systematic(),
            "systematic_codeword_index_weights requires systematic encoding"
        );
        assert!(
            codeword_index < self.codeword_len(),
            "codeword index out of range"
        );

        let stride = 1 << self.log_inv_rate();
        if codeword_index.is_multiple_of(stride) {
            let message_index = codeword_index / stride;
            let mut weights = EF::zero_vec(self.msg_len());
            weights[message_index] = EF::ONE;
            return weights;
        }

        let x = F::two_adic_generator(self.log_codeword_len()).exp_u64(codeword_index as u64);
        let x_ext = EF::from(x);
        let vanish = EF::from(x.exp_power_of_2(self.log_msg_len()) - F::ONE);
        let inv_k = EF::from(F::from_usize(self.msg_len()).inverse());
        let message_generator = F::two_adic_generator(self.log_msg_len());

        let mut weights = Vec::with_capacity(self.msg_len());
        let mut domain_point = F::ONE;
        for _ in 0..self.msg_len() {
            let denominator = x_ext - EF::from(domain_point);
            weights.push(vanish * EF::from(domain_point) * inv_k * denominator.inverse());
            domain_point *= message_generator;
        }
        weights
    }

    /// Return the RS-domain point used at a codeword index.
    ///
    /// The WHIR paper's smooth Reed-Solomon code evaluates one degree-`< k`
    /// polynomial on the size-`n` two-adic domain. WARP's RS-specialized code
    /// uses the same object for its codeword oracle. This helper exposes the
    /// shared domain point `omega_n^index` so WARP codeword openings can be
    /// compiled as constrained-RS claims, not as claims against a second code.
    ///
    /// # Panics
    ///
    /// - `codeword_index < codeword_len()`.
    pub fn rs_domain_point(&self, codeword_index: usize) -> F {
        assert!(
            codeword_index < self.codeword_len(),
            "codeword index out of range"
        );
        F::two_adic_generator(self.log_codeword_len()).exp_u64(codeword_index as u64)
    }

    /// Return the coefficient-form RS weights for one codeword entry.
    ///
    /// In coefficient layout, the message is the coefficient vector
    /// `w = (w_0, ..., w_{k-1})` and the codeword entry at
    /// `x = omega_n^index` is
    ///
    /// ```text
    ///     C(w)[index] = sum_{j=0}^{k-1} w_j x^j.
    /// ```
    ///
    /// These are exactly WHIR's select weights for the initial RS polynomial.
    ///
    /// # Panics
    ///
    /// - This code must use [`ReedSolomonEncoding::Coefficient`].
    /// - `codeword_index < codeword_len()`.
    pub fn coefficient_codeword_index_weights<EF: ExtensionField<F>>(
        &self,
        codeword_index: usize,
    ) -> Vec<EF> {
        assert!(
            matches!(self.encoding, ReedSolomonEncoding::Coefficient),
            "coefficient_codeword_index_weights requires coefficient encoding"
        );
        let x = EF::from(self.rs_domain_point(codeword_index));
        x.powers().take(self.msg_len()).collect()
    }

    /// Return the RS-message weights for one codeword entry.
    ///
    /// This is the layout-polymorphic WARP/WHIR boundary:
    ///
    /// - coefficient RS uses WHIR select/monomial weights `x^j`;
    /// - systematic RS uses the Lagrange basis on the size-`k` subgroup.
    ///
    /// Both cases are the same single RS code `C`; only the chosen coordinates
    /// for `C^{-1}` differ.
    pub fn codeword_index_weights<EF: ExtensionField<F>>(&self, codeword_index: usize) -> Vec<EF> {
        match self.encoding {
            ReedSolomonEncoding::Coefficient => {
                self.coefficient_codeword_index_weights(codeword_index)
            }
            ReedSolomonEncoding::Systematic => {
                self.systematic_codeword_index_weights(codeword_index)
            }
            ReedSolomonEncoding::WhirBoolean { .. } => {
                let x = EF::from(self.rs_domain_point(codeword_index));
                let powers: Vec<EF> = x.powers().take(self.msg_len()).collect();
                (0..self.msg_len())
                    .map(|b| powers[self.coefficient_exponent(b)])
                    .collect()
            }
        }
    }

    /// Return the linear weights expressing an arbitrary codeword-MLE opening
    /// as a weighted sum of the systematic message evaluations.
    ///
    /// For systematic RS encoding, the codeword vector is
    ///
    /// ```text
    ///     f = DFT_n(pad(IDFT_k(w))).
    /// ```
    ///
    /// A codeword-MLE claim at point `z` is an inner product
    /// `eq_z · f`. The adjoint map is therefore
    /// `IDFT_k(DFT_n(eq_z)[..k])`, which avoids materializing the dense
    /// `n x k` LDE matrix. This is the general version of
    /// [`Self::systematic_codeword_index_weights`] used for WARP's final
    /// accumulator claim `f_hat(alpha) = mu`.
    ///
    /// # Panics
    ///
    /// - This code must use [`ReedSolomonEncoding::Systematic`].
    /// - `codeword_point.len() == log_codeword_len()`.
    pub fn systematic_codeword_mle_weights<EF>(&self, codeword_point: &[EF]) -> Vec<EF>
    where
        EF: ExtensionField<F> + Send + Sync,
    {
        assert!(
            self.is_systematic(),
            "systematic_codeword_mle_weights requires systematic encoding"
        );
        assert_eq!(
            codeword_point.len(),
            self.log_codeword_len(),
            "codeword MLE point dimension"
        );

        let eq = Poly::<EF>::new_from_point(codeword_point, EF::ONE);
        self.systematic_codeword_query_weights(eq.as_slice())
    }

    /// Return the RS-message weights for an arbitrary codeword-MLE query.
    ///
    /// For a codeword-domain query vector `q`, this computes the adjoint
    /// `C^T q` in the coordinates selected by [`ReedSolomonEncoding`]. This is
    /// still one RS code: the operation is only the verifier-side way to
    /// express WARP's `u in C` and `u_hat(alpha)=mu` obligations over the WHIR
    /// initial polynomial committed to `C^{-1}(u)`.
    pub fn codeword_mle_weights<EF>(&self, codeword_point: &[EF]) -> Vec<EF>
    where
        EF: ExtensionField<F> + Send + Sync,
    {
        assert_eq!(
            codeword_point.len(),
            self.log_codeword_len(),
            "codeword MLE point dimension"
        );
        let eq = Poly::<EF>::new_from_point(codeword_point, EF::ONE);
        self.codeword_query_weights(eq.as_slice())
    }

    /// Apply the adjoint of the systematic RS encoder to a codeword-domain
    /// linear query.
    ///
    /// If `A` is the systematic encoder from message evaluations to codeword
    /// evaluations, this returns `A^T q` for `q` over the codeword domain. It
    /// is the reusable primitive behind the terminal root proof: many codeword
    /// openings can first be batched into one sparse/dense query `q`, then
    /// lowered to a single linear-Sigma claim over the committed message.
    ///
    /// Algebraically, for systematic encoding
    ///
    /// ```text
    ///     A = DFT_n · pad · IDFT_k,
    ///     A^T q = IDFT_k(DFT_n(q)[..k]).
    /// ```
    ///
    /// # Panics
    ///
    /// - This code must use [`ReedSolomonEncoding::Systematic`].
    /// - `codeword_query.len() == codeword_len()`.
    pub fn systematic_codeword_query_weights<EF>(&self, codeword_query: &[EF]) -> Vec<EF>
    where
        EF: ExtensionField<F> + Send + Sync,
    {
        assert!(
            self.is_systematic(),
            "systematic_codeword_query_weights requires systematic encoding"
        );
        assert_eq!(
            codeword_query.len(),
            self.codeword_len(),
            "codeword query length mismatch"
        );

        let mut spectral = self.dft.dft_algebra(codeword_query.to_vec());
        spectral.truncate(self.msg_len());
        self.dft.idft_algebra(spectral)
    }

    /// Apply the adjoint of this RS encoder to a codeword-domain query.
    ///
    /// This generalizes [`Self::systematic_codeword_query_weights`] to both RS
    /// coordinate layouts:
    ///
    /// - coefficient RS: `C = DFT_n · pad`, hence `C^T q = DFT_n(q)[..k]`;
    /// - systematic RS: `C = DFT_n · pad · IDFT_k`, hence
    ///   `C^T q = IDFT_k(DFT_n(q)[..k])`.
    pub fn codeword_query_weights<EF>(&self, codeword_query: &[EF]) -> Vec<EF>
    where
        EF: ExtensionField<F> + Send + Sync,
    {
        assert_eq!(
            codeword_query.len(),
            self.codeword_len(),
            "codeword query length mismatch"
        );
        let mut spectral = self.dft.dft_algebra(codeword_query.to_vec());
        spectral.truncate(self.msg_len());
        match self.encoding {
            ReedSolomonEncoding::Coefficient => spectral,
            ReedSolomonEncoding::Systematic => self.dft.idft_algebra(spectral),
            ReedSolomonEncoding::WhirBoolean { .. } => (0..self.msg_len())
                .map(|b| spectral[self.coefficient_exponent(b)])
                .collect(),
        }
    }

    /// Batched version of [`Self::systematic_codeword_query_weights`].
    ///
    /// The input matrix has one codeword-domain query per column. The output
    /// matrix has one message-domain adjoint query per corresponding column.
    pub fn systematic_codeword_query_weights_batch<EF>(
        &self,
        codeword_queries: RowMajorMatrix<EF>,
    ) -> RowMajorMatrix<EF>
    where
        EF: ExtensionField<F> + Send + Sync,
    {
        assert!(
            self.is_systematic(),
            "systematic_codeword_query_weights_batch requires systematic encoding"
        );
        assert_eq!(
            codeword_queries.height(),
            self.codeword_len(),
            "codeword query height mismatch"
        );

        let width = codeword_queries.width();
        let mut spectral = self.dft.dft_algebra_batch(codeword_queries);
        spectral.values.truncate(self.msg_len() * width);
        self.dft
            .idft_algebra_batch(RowMajorMatrix::new(spectral.values, width))
    }

    /// Batched version of [`Self::codeword_query_weights`].
    pub fn codeword_query_weights_batch<EF>(
        &self,
        codeword_queries: RowMajorMatrix<EF>,
    ) -> RowMajorMatrix<EF>
    where
        EF: ExtensionField<F> + Send + Sync,
    {
        assert_eq!(
            codeword_queries.height(),
            self.codeword_len(),
            "codeword query height mismatch"
        );
        let width = codeword_queries.width();
        let mut spectral = self.dft.dft_algebra_batch(codeword_queries);
        spectral.values.truncate(self.msg_len() * width);
        match self.encoding {
            ReedSolomonEncoding::Coefficient => RowMajorMatrix::new(spectral.values, width),
            ReedSolomonEncoding::Systematic => self
                .dft
                .idft_algebra_batch(RowMajorMatrix::new(spectral.values, width)),
            ReedSolomonEncoding::WhirBoolean { .. } => {
                let mut out = Vec::with_capacity(self.msg_len() * width);
                for b in 0..self.msg_len() {
                    let e = self.coefficient_exponent(b);
                    out.extend_from_slice(&spectral.values[e * width..(e + 1) * width]);
                }
                RowMajorMatrix::new(out, width)
            }
        }
    }

    /// Extract the systematic message from a codeword.
    ///
    /// This is valid for systematic encoding because message entry `i` is stored
    /// at codeword index `i << log_inv_rate`.
    pub fn systematic_message_from_codeword<T: Clone>(&self, codeword: &[T]) -> Vec<T> {
        assert!(
            self.is_systematic(),
            "systematic_message_from_codeword requires systematic encoding"
        );
        assert_eq!(
            codeword.len(),
            self.codeword_len(),
            "codeword length mismatch"
        );
        (0..self.msg_len())
            .map(|i| codeword[self.systematic_codeword_index(i)].clone())
            .collect()
    }

    /// Recover the RS message coordinates from a codeword.
    ///
    /// For systematic RS this extracts the embedded subgroup evaluations. For
    /// coefficient RS this performs one inverse DFT over the size-`n` domain
    /// and truncates to the degree-`< k` coefficient vector. This is used by
    /// the WHIR-backed WARP root proof to make the accumulator oracle and WHIR
    /// oracle share one RS code instead of committing an already encoded
    /// codeword as a fresh WHIR message.
    pub fn message_from_codeword<V>(&self, codeword: &[V]) -> Vec<V>
    where
        V: BasedVectorSpace<F> + Clone + Send + Sync,
    {
        assert_eq!(
            codeword.len(),
            self.codeword_len(),
            "codeword length mismatch"
        );
        match self.encoding {
            ReedSolomonEncoding::Systematic => (0..self.msg_len())
                .map(|i| codeword[self.systematic_codeword_index(i)].clone())
                .collect(),
            ReedSolomonEncoding::Coefficient => {
                let mut message = self.dft.idft_algebra(codeword.to_vec());
                message.truncate(self.msg_len());
                message
            }
            ReedSolomonEncoding::WhirBoolean { .. } => {
                let coefficients = self.dft.idft_algebra(codeword.to_vec());
                (0..self.msg_len())
                    .map(|b| coefficients[self.coefficient_exponent(b)].clone())
                    .collect()
            }
        }
    }

    /// Encode a base-field message `w ∈ F^k` into a codeword `f ∈ F^n`.
    ///
    /// # Panics
    ///
    /// - `w.len()` must equal `msg_len()`.
    pub fn encode(&self, w: &[F]) -> Vec<F> {
        assert_eq!(w.len(), self.msg_len(), "message length mismatch");
        self.encode_batch_matrix(RowMajorMatrix::new_col(w.to_vec()))
            .values
    }

    /// Encode a batch of base-field messages arranged as matrix columns.
    ///
    /// The input matrix has height `k` and width equal to the batch size; the
    /// returned matrix has height `n` and the same width. This is the reusable
    /// primitive used by WARP's stacked fresh-codeword commitment and mirrors
    /// the column-batched DFT style used by WHIR's committer.
    ///
    /// # Panics
    ///
    /// - `messages.height()` must equal `msg_len()`.
    pub fn encode_batch_matrix(&self, messages: RowMajorMatrix<F>) -> RowMajorMatrix<F> {
        assert_eq!(messages.height(), self.msg_len(), "message height mismatch");
        let width = messages.width();
        let out = match self.encoding {
            ReedSolomonEncoding::Coefficient | ReedSolomonEncoding::WhirBoolean { .. } => {
                // Place each message entry at its monomial exponent, zero-pad
                // to codeword length, and DFT.
                let mut padded = F::zero_vec(self.codeword_len() * width);
                for row in 0..self.msg_len() {
                    let exponent = self.coefficient_exponent(row);
                    let src = &messages.values[row * width..(row + 1) * width];
                    let dst = &mut padded[exponent * width..(exponent + 1) * width];
                    dst.copy_from_slice(src);
                }
                self.dft
                    .dft_batch(RowMajorMatrix::new(padded, width))
                    .to_row_major_matrix()
            }
            ReedSolomonEncoding::Systematic => {
                // Low-degree extend evaluations on H_k to evaluations on H_n.
                self.dft
                    .lde_batch(messages, self.log_inv_rate)
                    .to_row_major_matrix()
            }
        };
        debug_assert_eq!(out.height(), self.codeword_len());
        debug_assert_eq!(out.width(), width);
        out
    }

    /// Encode a batch of base-field messages supplied as separate vectors.
    ///
    /// The output rows are codeword positions and columns are input messages.
    pub fn encode_batch(&self, messages: &[Vec<F>]) -> RowMajorMatrix<F> {
        assert!(!messages.is_empty(), "empty RS batch");
        let width = messages.len();
        let mut values = F::zero_vec(self.msg_len() * width);
        for message in messages {
            assert_eq!(message.len(), self.msg_len(), "message length mismatch");
        }
        // Block the transpose to keep a tile of the row-major destination
        // in cache while copying contiguous ranges from the source columns.
        const TILE_ROWS: usize = 256;
        values
            .par_chunks_mut(TILE_ROWS * width)
            .enumerate()
            .for_each(|(tile, dst)| {
                let start = tile * TILE_ROWS;
                let end = start + dst.len() / width;
                for (col, message) in messages.iter().enumerate() {
                    for (row, &value) in dst.chunks_exact_mut(width).zip(&message[start..end]) {
                        row[col] = value;
                    }
                }
            });
        self.encode_batch_matrix(RowMajorMatrix::new(values, width))
    }

    /// Encode an extension-field message `w ∈ EF^k` into a codeword `f ∈ EF^n`.
    pub fn encode_algebra<EF: ExtensionField<F>>(&self, w: &[EF]) -> Vec<EF> {
        assert_eq!(w.len(), self.msg_len(), "message length mismatch");
        self.encode_algebra_batch_matrix(RowMajorMatrix::new_col(w.to_vec()))
            .values
    }

    /// Evaluate a systematic message on one codeword coset only.
    ///
    /// For systematic encoding, the length-`n` domain decomposes into
    /// `n / k` cosets of the message subgroup:
    ///
    /// ```text
    ///     H_n = ⋃_{r=0}^{n/k-1} ω_n^r H_k.
    /// ```
    ///
    /// Full encoding computes every coset. Verifier reductions often need only
    /// a few non-systematic codeword indices, so this helper reuses the same
    /// Plonky3 coset-LDE primitive as the full encoder but returns only the
    /// requested coset. Coset `0` is the systematic message itself.
    ///
    /// # Panics
    ///
    /// - This code must use [`ReedSolomonEncoding::Systematic`].
    /// - `w.len() == msg_len()`.
    /// - `coset_index < 2^log_inv_rate`.
    pub fn encode_algebra_systematic_coset<EF>(&self, w: &[EF], coset_index: usize) -> Vec<EF>
    where
        EF: ExtensionField<F> + Send + Sync,
    {
        assert!(
            self.is_systematic(),
            "encode_algebra_systematic_coset requires systematic encoding"
        );
        assert_eq!(w.len(), self.msg_len(), "message length mismatch");
        let stride = 1 << self.log_inv_rate();
        assert!(coset_index < stride, "coset index out of range");

        if coset_index == 0 {
            return w.to_vec();
        }

        let shift = F::two_adic_generator(self.log_codeword_len()).exp_u64(coset_index as u64);
        self.dft.coset_lde_algebra(w.to_vec(), 0, shift)
    }

    /// Encode a batch of extension-field messages arranged as matrix columns.
    ///
    /// This is the extension-field analogue of [`Self::encode_batch_matrix`],
    /// used by final decider/root code when the accumulated witness lives over
    /// `F̂`.
    pub fn encode_algebra_batch_matrix<EF: ExtensionField<F>>(
        &self,
        messages: RowMajorMatrix<EF>,
    ) -> RowMajorMatrix<EF> {
        assert_eq!(messages.height(), self.msg_len(), "message height mismatch");
        let width = messages.width();
        let out = match self.encoding {
            ReedSolomonEncoding::Coefficient | ReedSolomonEncoding::WhirBoolean { .. } => {
                let mut padded = EF::zero_vec(self.codeword_len() * width);
                for row in 0..self.msg_len() {
                    let exponent = self.coefficient_exponent(row);
                    let src = &messages.values[row * width..(row + 1) * width];
                    let dst = &mut padded[exponent * width..(exponent + 1) * width];
                    dst.copy_from_slice(src);
                }
                self.dft
                    .dft_algebra_batch(RowMajorMatrix::new(padded, width))
                    .to_row_major_matrix()
            }
            ReedSolomonEncoding::Systematic => self
                .dft
                .lde_algebra_batch(messages, self.log_inv_rate)
                .to_row_major_matrix(),
        };
        debug_assert_eq!(out.height(), self.codeword_len());
        debug_assert_eq!(out.width(), width);
        out
    }

    /// Encode a batch of extension-field messages supplied as separate vectors.
    pub fn encode_algebra_batch<EF: ExtensionField<F>>(
        &self,
        messages: &[Vec<EF>],
    ) -> RowMajorMatrix<EF> {
        assert!(!messages.is_empty(), "empty RS batch");
        let width = messages.len();
        let mut values = EF::zero_vec(self.msg_len() * width);
        for (col, message) in messages.iter().enumerate() {
            assert_eq!(message.len(), self.msg_len(), "message length mismatch");
            for row in 0..self.msg_len() {
                values[row * width + col] = message[row];
            }
        }
        self.encode_algebra_batch_matrix(RowMajorMatrix::new(values, width))
    }

    /// Returns the first-round folding factor baked into the encoder, if this
    /// code uses [`ReedSolomonEncoding::WhirBoolean`].
    #[inline]
    pub const fn whir_log_fold(&self) -> Option<usize> {
        match self.encoding {
            ReedSolomonEncoding::WhirBoolean { log_fold } => Some(log_fold),
            _ => None,
        }
    }

    /// Return the table `P` that WHIR commits for the codeword `C(message)`.
    ///
    /// `P` is the unique table with
    /// `C(message)(x) = sum_b P[b] * x^{e(b)}` for the WHIR exponent map with
    /// first-round folding factor `log_fold`. For
    /// [`ReedSolomonEncoding::WhirBoolean`] with the same folding factor this
    /// is the message itself; the other layouts are a fixed invertible linear
    /// change of coordinates.
    ///
    /// # Panics
    ///
    /// - `message.len() == msg_len()` and `log_fold <= log_msg_len()`.
    pub fn whir_table_from_message<V>(&self, message: &[V], log_fold: usize) -> Vec<V>
    where
        V: BasedVectorSpace<F> + Clone + Send + Sync,
    {
        assert_eq!(message.len(), self.msg_len(), "message length mismatch");
        assert!(log_fold <= self.log_msg, "folding factor exceeds dimension");
        let coefficients = match self.encoding {
            ReedSolomonEncoding::WhirBoolean { log_fold: own } if own == log_fold => {
                return message.to_vec();
            }
            ReedSolomonEncoding::WhirBoolean { log_fold: own } => (0..self.msg_len())
                .map(|e| message[whir_table_index(e, self.log_msg, own)].clone())
                .collect(),
            ReedSolomonEncoding::Coefficient => message.to_vec(),
            ReedSolomonEncoding::Systematic => self.dft.idft_algebra(message.to_vec()),
        };
        (0..self.msg_len())
            .map(|b| coefficients[whir_table_exponent(b, self.log_msg, log_fold)].clone())
            .collect()
    }

    /// Convert a codeword into the leaf matrix of WHIR's initial oracle.
    ///
    /// WHIR's first-round oracle for a table `P` has `n / 2^log_fold` rows.
    /// Row `j` holds, for each assignment `r` of the folded variables,
    /// `G_r(z_j) = sum_c P[r || c] * z_j^c` with `z_j = omega_n^{2^log_fold * j}`.
    /// Since `C(P)(y) = sum_r y^r * G_r(y^{2^log_fold})`, the `2^log_fold`
    /// codeword entries `f[j + t * n / 2^log_fold]` are the size-`2^log_fold`
    /// DFT of `r -> omega_n^{j r} * G_r(z_j)`. Inverting that leaf-local map
    /// yields the matrix WHIR would compute from `P`, at `O(n * log_fold)`
    /// cost and without a second full-size encoding.
    ///
    /// A Merkle tree over these rows therefore serves both protocols: WHIR
    /// reads a row as one query symbol, and a WARP shift query reads one
    /// codeword position through
    /// [`Self::codeword_value_from_whir_leaf`].
    ///
    /// # Panics
    ///
    /// - `codeword.len() == codeword_len()` and `log_fold <= log_msg_len()`.
    pub fn whir_leaf_matrix<EF>(&self, codeword: &[EF], log_fold: usize) -> RowMajorMatrix<EF>
    where
        EF: ExtensionField<F>,
    {
        self.whir_leaf_matrix_owned(codeword.to_vec(), log_fold)
    }

    /// Like [`Self::whir_leaf_matrix`], consuming the codeword so the
    /// inverse transform can reuse its buffer.
    ///
    /// # Panics
    ///
    /// The codeword length must equal `codeword_len()` and `log_fold` must
    /// not exceed `log_msg_len()`.
    pub fn whir_leaf_matrix_owned<EF>(
        &self,
        codeword: Vec<EF>,
        log_fold: usize,
    ) -> RowMajorMatrix<EF>
    where
        EF: ExtensionField<F>,
    {
        assert_eq!(
            codeword.len(),
            self.codeword_len(),
            "codeword length mismatch"
        );
        assert!(log_fold <= self.log_msg, "folding factor exceeds dimension");
        let rows = self.codeword_len() >> log_fold;
        let width = 1usize << log_fold;

        // Entry `[t][j]` of this matrix is `f[j + t * rows]`.
        let local = self
            .dft
            .idft_algebra_batch(RowMajorMatrix::new(codeword, rows));
        let omega_inv = F::two_adic_generator(self.log_codeword_len()).inverse();
        let twists: Vec<F> = omega_inv.powers().take(rows).collect();

        let mut values = EF::zero_vec(self.codeword_len());
        values
            .par_chunks_mut(width)
            .zip(twists.par_iter())
            .enumerate()
            .for_each(|(j, (row, &twist))| {
                let mut power = F::ONE;
                for (r, entry) in row.iter_mut().enumerate() {
                    *entry = local.values[r * rows + j] * power;
                    power *= twist;
                }
            });
        RowMajorMatrix::new(values, width)
    }

    /// Row of the WHIR leaf matrix that contains codeword position
    /// `codeword_index`.
    #[inline]
    pub const fn whir_leaf_row(&self, codeword_index: usize, log_fold: usize) -> usize {
        codeword_index & ((self.codeword_len() >> log_fold) - 1)
    }

    /// Read the codeword entry at `codeword_index` out of its WHIR leaf row.
    ///
    /// Evaluates `f[i] = sum_r omega_n^{i r} * row[r]`. This is the verifier
    /// side of [`Self::whir_leaf_matrix`]; it never panics on its inputs.
    pub fn codeword_value_from_whir_leaf<EF>(&self, codeword_index: usize, row: &[EF]) -> EF
    where
        EF: ExtensionField<F>,
    {
        let y = F::two_adic_generator(self.log_codeword_len()).exp_u64(codeword_index as u64);
        row.iter()
            .rev()
            .fold(EF::ZERO, |acc, &entry| acc * y + entry)
    }

    /// `A[e] = sum_i eq(z, bin(i)) * omega_n^{i e}` for `e < k`.
    ///
    /// This is the adjoint of the coefficient-form encoder applied to the
    /// equality vector of a codeword-MLE point, indexed by monomial exponent.
    /// The equality vector is a tensor product over the bits of `i`, so
    ///
    /// ```text
    ///     A[e] = prod_j ((1 - z_j) + z_j * omega_{2^{j+1}}^e),
    /// ```
    ///
    /// and the `j`-th factor has period `2^{j+1}` in `e`. Building the product
    /// from the shortest period upwards costs `(2 + log_inv_rate) * k`
    /// extension multiplications instead of a size-`n` DFT.
    fn codeword_mle_spectrum<EF>(&self, codeword_point: &[EF]) -> Vec<EF>
    where
        EF: ExtensionField<F>,
    {
        assert_eq!(
            codeword_point.len(),
            self.log_codeword_len(),
            "codeword MLE point dimension"
        );
        let k = self.msg_len();
        let mut table = vec![EF::ONE];
        for (j, &z) in codeword_point.iter().enumerate() {
            let previous = table.len();
            let next_len = k.min(1usize << (j + 1));
            let generator = F::two_adic_generator(j + 1);
            let one_minus_z = EF::ONE - z;
            let mut power = F::ONE;
            let mut next = Vec::with_capacity(next_len);
            for e in 0..next_len {
                next.push(table[e & (previous - 1)] * (one_minus_z + z * power));
                power *= generator;
            }
            table = next;
        }
        table
    }

    /// Weights `a` over WHIR's table with `<a, P> = MLE(C(P))(z)`.
    ///
    /// `P` is the WHIR table of the codeword for first-round folding factor
    /// `log_fold` (see [`Self::whir_table_from_message`]). The result is
    /// independent of this code's own message layout: it only depends on the
    /// Reed-Solomon domain and on WHIR's exponent map.
    ///
    /// # Panics
    ///
    /// - `codeword_point.len() == log_codeword_len()` and
    ///   `log_fold <= log_msg_len()`.
    pub fn whir_table_codeword_mle_weights<EF>(
        &self,
        codeword_point: &[EF],
        log_fold: usize,
    ) -> Vec<EF>
    where
        EF: ExtensionField<F>,
    {
        assert!(log_fold <= self.log_msg, "folding factor exceeds dimension");
        let spectrum = self.codeword_mle_spectrum(codeword_point);
        (0..self.msg_len())
            .map(|b| spectrum[whir_table_exponent(b, self.log_msg, log_fold)])
            .collect()
    }
}

/// Exponent of the univariate monomial that WHIR attaches to entry
/// `table_index` of a committed table.
///
/// Table indices are big-endian in the variables. WHIR folds the first
/// `log_fold` variables in its first round and stores, per leaf, one value for
/// each assignment `r` of those variables; the remaining index bits `c` are
/// the coefficient index of the degree-`< 2^(log_msg - log_fold)` polynomial
/// evaluated at the leaf's domain point. Flattening `sum_r y^r * G_r(y^{2^log_fold})`
/// gives
///
/// ```text
///     e(r || c) = c * 2^log_fold + r.
/// ```
#[inline]
pub const fn whir_table_exponent(table_index: usize, log_msg: usize, log_fold: usize) -> usize {
    let low_bits = log_msg - log_fold;
    ((table_index & ((1 << low_bits) - 1)) << log_fold) | (table_index >> low_bits)
}

/// Exponent-bit position of the given big-endian variable of WHIR's table.
pub(crate) fn whir_table_exponent_bit(variable: usize, log_msg: usize, log_fold: usize) -> usize {
    whir_table_exponent(1 << (log_msg - 1 - variable), log_msg, log_fold).trailing_zeros() as usize
}

/// Inverse of [`whir_table_exponent`].
#[inline]
pub const fn whir_table_index(exponent: usize, log_msg: usize, log_fold: usize) -> usize {
    let low_bits = log_msg - log_fold;
    ((exponent & ((1 << log_fold) - 1)) << low_bits) | (exponent >> log_fold)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use p3_baby_bear::BabyBear;
    use p3_dft::Radix2DFTSmallBatch;
    use p3_field::PrimeCharacteristicRing;
    use p3_field::extension::BinomialExtensionField;
    use p3_multilinear_util::poly::Poly;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    use super::*;

    type F = BabyBear;
    type EF = BinomialExtensionField<F, 4>;

    fn rs<const LOG_K: usize, const LOG_INV_RATE: usize>()
    -> ReedSolomonCode<F, Radix2DFTSmallBatch<F>> {
        ReedSolomonCode::new(LOG_K, LOG_INV_RATE, Radix2DFTSmallBatch::<F>::default())
    }

    fn systematic_rs<const LOG_K: usize, const LOG_INV_RATE: usize>()
    -> ReedSolomonCode<F, Radix2DFTSmallBatch<F>> {
        ReedSolomonCode::new_systematic(LOG_K, LOG_INV_RATE, Radix2DFTSmallBatch::<F>::default())
    }

    #[test]
    fn tiled_encode_batch_matches_column_traversal() {
        use rand::RngExt;

        let mut rng = SmallRng::seed_from_u64(0x624a);
        for code in [
            rs::<10, 1>(),
            systematic_rs::<10, 1>(),
            ReedSolomonCode::new_whir_boolean(10, 1, 4, Radix2DFTSmallBatch::default()),
        ] {
            for width in [1, 7, 64] {
                let messages = (0..width)
                    .map(|_| (0..code.msg_len()).map(|_| rng.random::<F>()).collect())
                    .collect::<Vec<Vec<_>>>();
                let mut original = vec![F::ZERO; code.msg_len() * width];
                for (col, message) in messages.iter().enumerate() {
                    for row in 0..code.msg_len() {
                        original[row * width + col] = message[row];
                    }
                }
                let expected = code.encode_batch_matrix(RowMajorMatrix::new(original, width));
                let actual = code.encode_batch(&messages);
                assert_eq!(actual.values, expected.values);
            }
        }
    }

    #[test]
    fn encode_zero_message_yields_zero_codeword() {
        let code = rs::<4, 2>();
        let w = vec![F::ZERO; code.msg_len()];
        let f = code.encode(&w);
        assert_eq!(f.len(), code.codeword_len());
        assert!(f.iter().all(|&x| x == F::ZERO));
    }

    #[test]
    fn encode_constant_message_polynomial_evaluates_constant() {
        // w = [c, 0, 0, ...] is the polynomial p(X) = c, which evaluates to c
        // everywhere on the smooth coset. Hence the codeword is all c.
        let code = rs::<4, 1>();
        let mut w = F::zero_vec(code.msg_len());
        w[0] = F::from_u64(7);
        let f = code.encode(&w);
        assert!(f.iter().all(|&x| x == F::from_u64(7)));
    }

    #[test]
    fn encode_extension_matches_lift_of_base_encode() {
        // For w in F (lifted to EF via embedding), encode_algebra and encode
        // should agree.
        let code = rs::<5, 2>();
        let w_base: Vec<F> = (0..code.msg_len())
            .map(|i| F::from_u64(i as u64 + 1))
            .collect();
        let w_ext: Vec<EF> = w_base.iter().map(|&x| EF::from(x)).collect();

        let f_base = code.encode(&w_base);
        let f_ext = code.encode_algebra(&w_ext);

        assert_eq!(f_base.len(), f_ext.len());
        for (b, e) in f_base.iter().zip(&f_ext) {
            assert_eq!(EF::from(*b), *e);
        }
    }

    #[test]
    fn batch_encode_matches_individual_encode() {
        let code = rs::<4, 2>();
        let messages: Vec<Vec<F>> = (0..3)
            .map(|j| {
                (0..code.msg_len())
                    .map(|i| F::from_u64((10 * j + i) as u64 + 1))
                    .collect()
            })
            .collect();

        let batched = code.encode_batch(&messages);
        assert_eq!(batched.height(), code.codeword_len());
        assert_eq!(batched.width(), messages.len());
        for (col, message) in messages.iter().enumerate() {
            let expected = code.encode(message);
            for row in 0..code.codeword_len() {
                assert_eq!(batched.values[row * messages.len() + col], expected[row]);
            }
        }
    }

    #[test]
    fn systematic_encode_embeds_message_at_subgroup_stride() {
        let code = systematic_rs::<4, 2>();
        let w: Vec<F> = (0..code.msg_len())
            .map(|i| F::from_u64(i as u64 + 11))
            .collect();

        let f = code.encode(&w);

        assert!(code.is_systematic());
        assert_eq!(f.len(), code.codeword_len());
        for (i, &expected) in w.iter().enumerate() {
            assert_eq!(f[code.systematic_codeword_index(i)], expected);
            let codeword_point =
                Point::<F>::hypercube(code.systematic_codeword_index(i), code.log_codeword_len());
            assert_eq!(
                code.systematic_message_index_point::<F>(i),
                codeword_point,
                "systematic Boolean point must match codeword index"
            );
        }
    }

    #[test]
    fn systematic_codeword_index_weights_match_lde() {
        let code = systematic_rs::<4, 2>();
        let w: Vec<F> = (0..code.msg_len())
            .map(|i| F::from_u64(7 * i as u64 + 3))
            .collect();
        let codeword = code.encode(&w);

        for (index, &expected) in codeword.iter().enumerate() {
            let weights = code.systematic_codeword_index_weights::<EF>(index);
            let actual: EF = weights
                .iter()
                .zip(&w)
                .map(|(&weight, &value)| weight * EF::from(value))
                .sum();
            assert_eq!(
                actual,
                EF::from(expected),
                "systematic Lagrange weights must reproduce codeword index {index}"
            );
        }
    }

    #[test]
    fn systematic_coset_encoding_matches_full_encoding() {
        let code = systematic_rs::<5, 2>();
        let w: Vec<EF> = (0..code.msg_len())
            .map(|i| EF::from(F::from_u64(19 * i as u64 + 5)))
            .collect();
        let full = code.encode_algebra(&w);
        let stride = 1 << code.log_inv_rate();

        for residue in 0..stride {
            let coset = code.encode_algebra_systematic_coset(&w, residue);
            assert_eq!(coset.len(), code.msg_len());
            for row in 0..code.msg_len() {
                assert_eq!(
                    coset[row],
                    full[residue + row * stride],
                    "coset {residue}, row {row}"
                );
            }
        }
    }

    #[test]
    fn coefficient_codeword_index_weights_match_dft() {
        let code = rs::<4, 2>();
        let w: Vec<F> = (0..code.msg_len())
            .map(|i| F::from_u64(5 * i as u64 + 9))
            .collect();
        let codeword = code.encode(&w);

        for (index, &expected) in codeword.iter().enumerate() {
            let weights = code.codeword_index_weights::<EF>(index);
            let actual: EF = weights
                .iter()
                .zip(&w)
                .map(|(&weight, &value)| weight * EF::from(value))
                .sum();
            assert_eq!(
                actual,
                EF::from(expected),
                "coefficient RS weights must reproduce codeword index {index}"
            );
        }
    }

    #[test]
    fn systematic_codeword_mle_weights_match_encoded_mle() {
        let code = systematic_rs::<4, 1>();
        let w: Vec<EF> = (0..code.msg_len())
            .map(|i| EF::from(F::from_u64(11 * i as u64 + 9)))
            .collect();
        let codeword = code.encode_algebra(&w);
        let point: Vec<EF> = (0..code.log_codeword_len())
            .map(|i| EF::from(F::from_u64(5 * i as u64 + 13)))
            .collect();

        let expected = Poly::new(codeword).eval_ext::<F>(&Point::new(point.clone()));
        let weights = code.systematic_codeword_mle_weights::<EF>(&point);
        let actual: EF = weights
            .iter()
            .zip(&w)
            .map(|(&weight, &value)| weight * value)
            .sum();

        assert_eq!(actual, expected);
    }

    #[test]
    fn codeword_mle_weights_match_coefficient_encoded_mle() {
        let code = rs::<4, 1>();
        let w: Vec<EF> = (0..code.msg_len())
            .map(|i| EF::from(F::from_u64(13 * i as u64 + 7)))
            .collect();
        let codeword = code.encode_algebra(&w);
        let point: Vec<EF> = (0..code.log_codeword_len())
            .map(|i| EF::from(F::from_u64(3 * i as u64 + 19)))
            .collect();

        let expected = Poly::new(codeword).eval_ext::<F>(&Point::new(point.clone()));
        let weights = code.codeword_mle_weights::<EF>(&point);
        let actual: EF = weights
            .iter()
            .zip(&w)
            .map(|(&weight, &value)| weight * value)
            .sum();

        assert_eq!(actual, expected);
    }

    #[test]
    fn systematic_message_from_codeword_extracts_stride_entries() {
        let code = systematic_rs::<4, 2>();
        let w: Vec<EF> = (0..code.msg_len())
            .map(|i| EF::from(F::from_u64(i as u64 + 17)))
            .collect();
        let codeword = code.encode_algebra(&w);

        assert_eq!(code.systematic_message_from_codeword(&codeword), w);
        assert_eq!(code.message_from_codeword(&codeword), w);
    }

    #[test]
    fn coefficient_message_from_codeword_decodes_coefficients() {
        let code = rs::<4, 2>();
        let w: Vec<EF> = (0..code.msg_len())
            .map(|i| EF::from(F::from_u64(i as u64 + 23)))
            .collect();
        let codeword = code.encode_algebra(&w);

        assert_eq!(code.message_from_codeword(&codeword), w);
    }

    #[test]
    fn systematic_encode_extension_matches_lift_of_base_encode() {
        let code = systematic_rs::<5, 1>();
        let w_base: Vec<F> = (0..code.msg_len())
            .map(|i| F::from_u64(3 * i as u64 + 5))
            .collect();
        let w_ext: Vec<EF> = w_base.iter().map(|&x| EF::from(x)).collect();

        let f_base = code.encode(&w_base);
        let f_ext = code.encode_algebra(&w_ext);

        assert_eq!(f_base.len(), f_ext.len());
        for (b, e) in f_base.iter().zip(&f_ext) {
            assert_eq!(EF::from(*b), *e);
        }
    }

    #[test]
    fn systematic_batch_encode_algebra_matches_individual_encode() {
        let code = systematic_rs::<4, 2>();
        let messages: Vec<Vec<EF>> = (0..3)
            .map(|j| {
                (0..code.msg_len())
                    .map(|i| EF::from(F::from_u64((17 * j + i) as u64 + 3)))
                    .collect()
            })
            .collect();

        let batched = code.encode_algebra_batch(&messages);
        assert_eq!(batched.height(), code.codeword_len());
        assert_eq!(batched.width(), messages.len());
        for (col, message) in messages.iter().enumerate() {
            let expected = code.encode_algebra(message);
            for row in 0..code.codeword_len() {
                assert_eq!(batched.values[row * messages.len() + col], expected[row]);
            }
        }
    }

    #[test]
    fn systematic_message_subspace_matches_message_mle() {
        use rand::RngExt;

        let code = systematic_rs::<4, 2>();
        let mut rng = SmallRng::seed_from_u64(0x575952);
        let w: Vec<EF> = (0..code.msg_len()).map(|_| rng.random()).collect();
        let f = code.encode_algebra::<EF>(&w);

        let w_poly = Poly::<EF>::new(w);
        let f_poly = Poly::<EF>::new(f);

        for _ in 0..8 {
            let message_point = Point::<EF>::rand(&mut rng, code.log_msg_len());
            let codeword_point = code.systematic_message_point(message_point.as_slice());
            assert_eq!(
                w_poly.eval_ext::<F>(&message_point),
                f_poly.eval_ext::<F>(&codeword_point),
                "systematic RS subspace must expose the message MLE"
            );
        }
    }

    fn whir_rs(
        log_k: usize,
        log_inv_rate: usize,
        log_fold: usize,
    ) -> ReedSolomonCode<F, Radix2DFTSmallBatch<F>> {
        ReedSolomonCode::new_whir_boolean(
            log_k,
            log_inv_rate,
            log_fold,
            Radix2DFTSmallBatch::<F>::default(),
        )
    }

    fn random_ext(rng: &mut SmallRng, len: usize) -> Vec<EF> {
        use rand::RngExt;
        (0..len).map(|_| rng.random()).collect()
    }

    #[test]
    fn whir_table_exponent_is_a_bijection() {
        for (log_msg, log_fold) in [(1, 0), (1, 1), (5, 0), (5, 2), (5, 5), (7, 3)] {
            let mut seen = vec![false; 1 << log_msg];
            for b in 0..1usize << log_msg {
                let e = whir_table_exponent(b, log_msg, log_fold);
                assert!(!seen[e], "exponent {e} hit twice");
                seen[e] = true;
                assert_eq!(whir_table_index(e, log_msg, log_fold), b);
            }
        }
    }

    #[test]
    fn whir_boolean_codeword_matches_monomial_definition() {
        let mut rng = SmallRng::seed_from_u64(0xb001);
        for (log_k, log_inv_rate, log_fold) in [(3, 1, 1), (4, 2, 2), (5, 1, 3), (4, 1, 4)] {
            let code = whir_rs(log_k, log_inv_rate, log_fold);
            let w = random_ext(&mut rng, code.msg_len());
            let f = code.encode_algebra::<EF>(&w);
            for (i, &entry) in f.iter().enumerate() {
                let x = EF::from(code.rs_domain_point(i));
                let expected: EF = w
                    .iter()
                    .enumerate()
                    .map(|(b, &value)| {
                        value * x.exp_u64(whir_table_exponent(b, log_k, log_fold) as u64)
                    })
                    .sum();
                assert_eq!(entry, expected, "codeword entry {i}");
            }
        }
    }

    #[test]
    fn whir_boolean_round_trip_base_and_extension() {
        use rand::RngExt;

        let mut rng = SmallRng::seed_from_u64(0xb002);
        for (log_k, log_inv_rate, log_fold) in [(1, 1, 1), (4, 1, 2), (6, 2, 4), (5, 3, 0)] {
            let code = whir_rs(log_k, log_inv_rate, log_fold);
            let base: Vec<F> = (0..code.msg_len()).map(|_| rng.random()).collect();
            assert_eq!(code.message_from_codeword(&code.encode(&base)), base);
            let ext = random_ext(&mut rng, code.msg_len());
            assert_eq!(
                code.message_from_codeword(&code.encode_algebra::<EF>(&ext)),
                ext
            );
            // The table WHIR commits for this code is the message itself.
            assert_eq!(code.whir_table_from_message(&ext, log_fold), ext);
        }
    }

    #[test]
    fn whir_boolean_adjoint_identity() {
        let mut rng = SmallRng::seed_from_u64(0xb003);
        for (log_k, log_inv_rate, log_fold) in [(3, 1, 1), (5, 2, 2), (4, 1, 4)] {
            let code = whir_rs(log_k, log_inv_rate, log_fold);
            let message = random_ext(&mut rng, code.msg_len());
            let query = random_ext(&mut rng, code.codeword_len());
            let lhs: EF = code
                .codeword_query_weights(&query)
                .iter()
                .zip(&message)
                .map(|(&a, &m)| a * m)
                .sum();
            let rhs: EF = query
                .iter()
                .zip(code.encode_algebra::<EF>(&message))
                .map(|(&q, c)| q * c)
                .sum();
            assert_eq!(lhs, rhs, "<A^T q, m> must equal <q, A m>");
        }
    }

    #[test]
    fn fast_codeword_mle_weights_match_naive_sum_for_every_layout() {
        let mut rng = SmallRng::seed_from_u64(0xb004);
        for (log_k, log_inv_rate, log_fold) in [(3, 1, 1), (5, 2, 2), (4, 1, 4), (4, 3, 0)] {
            let dft = Radix2DFTSmallBatch::<F>::default();
            let codes = [
                whir_rs(log_k, log_inv_rate, log_fold),
                ReedSolomonCode::new_systematic(log_k, log_inv_rate, dft.clone()),
                ReedSolomonCode::new_coefficient(log_k, log_inv_rate, dft),
            ];
            for code in codes {
                let message = random_ext(&mut rng, code.msg_len());
                let codeword = code.encode_algebra::<EF>(&message);
                let table = code.whir_table_from_message(&message, log_fold);
                let z = Point::<EF>::rand(&mut rng, code.log_codeword_len());
                let weights = code.whir_table_codeword_mle_weights(z.as_slice(), log_fold);

                // <A^T eq_z, P> = MLE(C(P))(z).
                let lowered: EF = weights.iter().zip(&table).map(|(&a, &p)| a * p).sum();
                assert_eq!(lowered, Poly::new(codeword).eval_ext::<F>(&z));

                // Residual coefficient at a table point r, against the naive
                // sum over all n code positions:
                //   sum_i eq(z, bin(i)) * C(eq_r)[i].
                let r = Point::<EF>::rand(&mut rng, code.log_msg_len());
                let fast = Poly::new(weights).eval_ext::<F>(&r);
                let whir_code = whir_rs(log_k, log_inv_rate, log_fold);
                let encoded_eq = whir_code.encode_algebra::<EF>(
                    Poly::<EF>::new_from_point(r.as_slice(), EF::ONE).as_slice(),
                );
                let naive: EF = Poly::<EF>::new_from_point(z.as_slice(), EF::ONE)
                    .as_slice()
                    .iter()
                    .zip(encoded_eq)
                    .map(|(&q, c)| q * c)
                    .sum();
                assert_eq!(fast, naive);
            }
        }
    }

    #[test]
    fn whir_leaf_rows_read_back_every_codeword_position() {
        let mut rng = SmallRng::seed_from_u64(0xb005);
        for (log_k, log_inv_rate, log_fold) in [(3, 1, 1), (5, 2, 2), (4, 1, 4), (4, 2, 0)] {
            let code = whir_rs(log_k, log_inv_rate, log_fold);
            let codeword = code.encode_algebra::<EF>(&random_ext(&mut rng, code.msg_len()));
            let leaves = code.whir_leaf_matrix(&codeword, log_fold);
            let width = 1 << log_fold;
            assert_eq!(leaves.width(), width);
            for (index, &entry) in codeword.iter().enumerate() {
                let row = code.whir_leaf_row(index, log_fold);
                let slice = &leaves.values[row * width..(row + 1) * width];
                assert_eq!(code.codeword_value_from_whir_leaf(index, slice), entry);
            }
        }
    }
}
