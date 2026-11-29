//! Sumcheck for the residual coefficient of a codeword-MLE root claim.
//!
//! With bits numbered from the most significant end, the monomial for
//! exponent bit `p` extends to `X_p(z) = prod_{t > p} (1 + z_t c_{p,t})`,
//! where `1 + c_{p,t}` is the root of unity of order `2^(t-p)`. The
//! summand is `eq(alpha, z) * prod_p (1 - r_p + r_p X_p(z))`, with `r_p`
//! the WHIR-table coordinate attached to exponent bit `p`.
//!
//! Given fixed public `alpha` and `r`, round `t` has degree `1 + min(t,m)`.
//! A false coefficient passes the interactive check with probability at most
//! `sum_t (1 + min(t,m)) / |EF|`; this error is per delegated claim.

use alloc::vec::Vec;

use p3_challenger::FieldChallenger;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{ExtensionField, Field, TwoAdicField, batch_multiplicative_inverse};
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::poly::Poly;
use serde::{Deserialize, Serialize};

use super::TerminalRootError;
use crate::code::{ReedSolomonCode, whir_table_exponent_bit};

/// Sumcheck proof for a delegated codeword-MLE coefficient.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MleWeightProof<EF> {
    /// Round polynomials in ascending monomial order, binding the high bit first.
    pub rounds: Vec<Vec<EF>>,
}

/// A codeword-MLE residual coefficient and its proof.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MleWeightDelegation<EF> {
    /// Claimed sum of the public summand over codeword positions.
    pub theta: EF,
    /// Sumcheck binding this value to the root sumcheck point.
    pub proof: MleWeightProof<EF>,
}

struct Domain<F, EF> {
    // roots[k] is omega^(2^(log_codeword_len - k)).
    roots: Vec<F>,
    // Indexed by exponent bit, not by coordinate in the WHIR table.
    r: Vec<EF>,
}

impl<F: TwoAdicField, EF: ExtensionField<F>> Domain<F, EF> {
    fn new<Dft: TwoAdicSubgroupDft<F>>(
        code: &ReedSolomonCode<F, Dft>,
        alpha: &[EF],
        r: &[EF],
    ) -> Result<Self, TerminalRootError> {
        let fold = code.whir_log_fold().ok_or(TerminalRootError::Unsupported(
            "codeword-MLE delegation requires WHIR Boolean encoding",
        ))?;
        let m = code.log_msg_len();
        let l = code.log_codeword_len();
        if alpha.len() != l || r.len() != m || fold > m || m > l || l >= usize::BITS as usize {
            return Err(TerminalRootError::Shape(
                "codeword-MLE delegation dimensions",
            ));
        }
        let mut roots = F::zero_vec(l + 1);
        roots[l] = F::two_adic_generator(l);
        for k in (0..l).rev() {
            roots[k] = roots[k + 1].square();
        }
        let mut by_exponent = EF::zero_vec(m);
        for (j, &rj) in r.iter().enumerate() {
            by_exponent[whir_table_exponent_bit(j, m, fold)] = rj;
        }
        Ok(Self {
            roots,
            r: by_exponent,
        })
    }

    fn eval(&self, alpha: &[EF], rho: &[EF]) -> EF {
        let eq: EF = alpha.iter().zip(rho).map(|(&a, &z)| eq_bit(a, z)).product();
        self.r.iter().enumerate().fold(eq, |acc, (p, &rp)| {
            let x: EF = rho[p..]
                .iter()
                .zip(&self.roots[1..])
                .map(|(&z, &root)| root_factor(z, root))
                .product();
            acc * (EF::ONE - rp + rp * x)
        })
    }
}

#[inline]
fn eq_bit<EF: Field>(a: EF, z: EF) -> EF {
    let a0 = EF::ONE - a;
    a0 + (a - a0) * z
}

#[inline]
fn root_factor<F: Field, EF: ExtensionField<F>>(z: EF, root: F) -> EF {
    EF::ONE + z * (root - F::ONE)
}

const fn coefficient_count(t: usize, m: usize) -> usize {
    // t is one-based: at most the first t exponent bits affect this variable.
    2 + if t < m { t } else { m }
}

/// Evaluate the public delegated summand at an extension-field point in `O(m L)`.
pub fn eval_delegated_summand<F, EF, Dft>(
    code: &ReedSolomonCode<F, Dft>,
    alpha: &[EF],
    r: &[EF],
    rho: &[EF],
) -> Result<EF, TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    Dft: TwoAdicSubgroupDft<F>,
{
    if alpha.len() != rho.len() {
        return Err(TerminalRootError::Shape(
            "codeword-MLE delegation evaluation point",
        ));
    }
    Ok(Domain::new(code, alpha, r)?.eval(alpha, rho))
}

// A suffix i indexes the low L-t bits of a codeword position in round t.
// The factors p >= t are independent of the round variable; tabulate their
// product once at increasing periods 2^(L-p), then include the suffix eq.
fn weight_inactive_factors<F: Field, EF: ExtensionField<F>>(
    table: &mut [EF],
    roots: &[F],
    t: usize,
    prefix: &[EF],
    complements: &[EF],
) {
    let m = prefix.len();
    if t >= m {
        return;
    }
    let l = roots.len() - 1;
    let mut product = EF::zero_vec(table.len());
    let last = m - 1;
    let first_root = roots[l - last];
    let mut period = 1 << (l - last);
    for (value, power) in product[..period].iter_mut().zip(first_root.powers()) {
        *value = complements[last] + prefix[last] * power;
    }
    for p in (t..last).rev() {
        let (low, high) = product[..2 * period].split_at_mut(period);
        double_period(low, high, prefix[p], complements[p], roots[l - p]);
        period *= 2;
    }
    let mul = |weight: &mut EF, factor: EF| *weight *= factor;
    if table.len() <= PARALLEL_CHUNK {
        table.iter_mut().zip(product).for_each(|(a, b)| mul(a, b));
    } else {
        table
            .par_iter_mut()
            .zip(product.into_par_iter())
            .for_each(|(a, b)| mul(a, b));
    }
}

// At each interpolation point only min(m,t) factors change. Evaluating them
// costs O(t 2^(L-t)), so over O(t) points and all rounds the total field work
// is bounded by n * sum_t O(t^2 / 2^t) = O(n), with O(n) peak storage.
struct Round<'a, F, EF> {
    omega: F,
    roots: &'a [F],
    alpha: EF,
    suffix: &'a [EF],
    prefix: &'a [EF],
    complements: &'a [EF],
}

impl<F: TwoAdicField, EF: ExtensionField<F>> Round<'_, F, EF> {
    fn eval(&self, x: F, scaled: &mut [EF]) -> EF {
        for ((scaled, &rp), &root) in scaled
            .iter_mut()
            .zip(self.prefix)
            .zip(self.roots.iter().rev())
        {
            *scaled = rp * (F::ONE + x * (root - F::ONE));
        }
        let sum_chunk = |chunk: &[EF], start: usize| {
            let mut omega_i = self.omega.exp_u64(start as u64);
            let mut sum = EF::ZERO;
            for &weight in chunk {
                let mut power = omega_i;
                let mut value = weight;
                for (&rp, &complement) in scaled.iter().zip(self.complements) {
                    value *= complement + rp * power;
                    power = power.square();
                }
                sum += value;
                omega_i *= self.omega;
            }
            sum
        };
        let suffix_sum: EF = if self.suffix.len() <= PARALLEL_CHUNK {
            sum_chunk(self.suffix, 0)
        } else {
            self.suffix
                .par_chunks(PARALLEL_CHUNK)
                .enumerate()
                .map(|(chunk, values)| sum_chunk(values, chunk * PARALLEL_CHUNK))
                .sum()
        };
        suffix_sum * eq_bit(self.alpha, EF::from(x))
    }
}

const PARALLEL_CHUNK: usize = 1 << 12;

// The root powers in the second half of the doubled period are the
// negatives of those in the first half.
fn double_period<F: Field, EF: ExtensionField<F>>(
    low: &mut [EF],
    high: &mut [EF],
    r: EF,
    complement: EF,
    generator: F,
) {
    let update = |low: &mut [EF], high: &mut [EF], start: usize| {
        let mut power = generator.exp_u64(start as u64);
        for (value, next) in low.iter_mut().zip(high) {
            let term = r * power;
            *next = *value * (complement - term);
            *value *= complement + term;
            power *= generator;
        }
    };
    if low.len() <= PARALLEL_CHUNK {
        update(low, high, 0);
    } else {
        low.par_chunks_mut(PARALLEL_CHUNK)
            .zip(high.par_chunks_mut(PARALLEL_CHUNK))
            .enumerate()
            .for_each(|(chunk, (low, high))| update(low, high, chunk * PARALLEL_CHUNK));
    }
}

// Interpolate on [0, 1, omega, omega^2, ...]. These points exist even when
// the characteristic is smaller than the round degree. The first two
// evaluations also give the initial sum before any challenge is sampled.
struct Interpolation<F> {
    grid: Vec<F>,
    inv_diffs: Vec<F>,
}

impl<F: Field> Interpolation<F> {
    fn new(omega: F, len: usize) -> Self {
        let grid: Vec<_> = core::iter::once(F::ZERO)
            .chain(omega.powers())
            .take(len)
            .collect();
        let points = &grid;
        let diffs: Vec<_> = (0..len)
            .flat_map(|i| ((i + 1)..len).map(move |j| points[j] - points[i]))
            .collect();
        Self {
            grid,
            inv_diffs: batch_multiplicative_inverse(&diffs),
        }
    }

    fn coefficients<EF: ExtensionField<F>>(&self, mut values: Vec<EF>) -> Vec<EF> {
        let len = values.len();
        let width = self.grid.len();
        for order in 1..len {
            for j in (order..len).rev() {
                let i = j - order;
                let row_start = i * (2 * width - i - 1) / 2;
                values[j] = (values[j] - values[j - 1]) * self.inv_diffs[row_start + order - 1];
            }
        }
        for i in (0..len - 1).rev() {
            for j in i..len - 1 {
                let next = values[j + 1];
                values[j] -= next * self.grid[i];
            }
        }
        values
    }
}

fn eval_poly<EF: Field>(coefficients: &[EF], at: EF) -> EF {
    coefficients
        .iter()
        .rev()
        .fold(EF::ZERO, |acc, &c| acc * at + c)
}

/// Prove the residual coefficient `theta` after the root sumcheck binds `r`.
///
/// Observes `theta`, then each round polynomial before sampling its challenge.
/// The prover uses `O(n)` field work by tabulating the suffix product in
/// increasing period order for each interpolation point.
pub fn prove_mle_weight<F, EF, Dft, Challenger>(
    code: &ReedSolomonCode<F, Dft>,
    alpha: &[EF],
    r: &[EF],
    challenger: &mut Challenger,
) -> Result<(EF, MleWeightProof<EF>), TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    Dft: TwoAdicSubgroupDft<F>,
    Challenger: FieldChallenger<F>,
{
    prove_inner(
        code,
        alpha,
        r,
        challenger,
        #[cfg(test)]
        None,
    )
}

fn prove_inner<F, EF, Dft, Challenger>(
    code: &ReedSolomonCode<F, Dft>,
    alpha: &[EF],
    r: &[EF],
    challenger: &mut Challenger,
    #[cfg(test)] offset: Option<EF>,
) -> Result<(EF, MleWeightProof<EF>), TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    Dft: TwoAdicSubgroupDft<F>,
    Challenger: FieldChallenger<F>,
{
    let domain = Domain::new(code, alpha, r)?;
    let l = alpha.len();
    let m = r.len();
    let mut rounds = Vec::with_capacity(l);
    if l == 0 {
        challenger.observe_algebra_element(EF::ONE);
        return Ok((EF::ONE, MleWeightProof { rounds }));
    }
    let interpolation = Interpolation::new(domain.roots[l], coefficient_count(l, m));
    let complements: Vec<EF> = domain.r.iter().map(|&rp| EF::ONE - rp).collect();
    let mut prefix = domain.r;
    let mut scaled = EF::zero_vec(m);
    let mut eq_prefix = EF::ONE;
    let mut theta = EF::ZERO;
    #[cfg(test)]
    let mut error = offset.unwrap_or(EF::ZERO);
    for (index, &a) in alpha.iter().enumerate() {
        let t = index + 1;
        let active = t.min(m);
        let mut suffix = if m == 0 {
            // The eq over the remaining suffix sums to one.
            alloc::vec![eq_prefix]
        } else {
            Poly::new_from_point(&alpha[t..], eq_prefix).into_evals()
        };
        weight_inactive_factors(&mut suffix, &domain.roots, t, &prefix, &complements);
        let round = Round {
            omega: domain.roots[l],
            roots: &domain.roots[t - active + 1..t + 1],
            alpha: a,
            suffix: &suffix,
            prefix: &prefix[..active],
            complements: &complements[..active],
        };
        let values: Vec<_> = interpolation.grid[..coefficient_count(t, m)]
            .iter()
            .map(|&x| round.eval(x, &mut scaled[..active]))
            .collect();
        if t == 1 {
            theta = values[0] + values[1];
            #[cfg(test)]
            {
                theta += error;
            }
            challenger.observe_algebra_element(theta);
        }
        let coefficients = interpolation.coefficients(values);
        #[cfg(test)]
        let coefficients = {
            // Keep all round-sum identities valid, but carry a nonzero error
            // to the final evaluation: adding error * X increases h(0)+h(1)
            // by error, and carries error * rho to the next round.
            let mut coefficients = coefficients;
            coefficients[1] += error;
            coefficients
        };
        challenger.observe_algebra_slice(&coefficients);
        let rho: EF = challenger.sample_algebra_element();
        #[cfg(test)]
        {
            error *= rho;
        }
        for (rp, &root) in prefix.iter_mut().zip(domain.roots[1..=t].iter().rev()) {
            *rp *= root_factor(rho, root);
        }
        eq_prefix *= eq_bit(a, rho);
        rounds.push(coefficients);
    }
    Ok((theta, MleWeightProof { rounds }))
}

/// Verify a delegated residual coefficient in `O(m L)` field operations.
///
/// The caller must already have bound `alpha` and `r` in the transcript.
pub fn verify_mle_weight<F, EF, Dft, Challenger>(
    code: &ReedSolomonCode<F, Dft>,
    alpha: &[EF],
    r: &[EF],
    theta: EF,
    proof: &MleWeightProof<EF>,
    challenger: &mut Challenger,
) -> Result<(), TerminalRootError>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
    Dft: TwoAdicSubgroupDft<F>,
    Challenger: FieldChallenger<F>,
{
    let domain = Domain::new(code, alpha, r)?;
    if proof.rounds.len() != alpha.len() {
        return Err(TerminalRootError::MleDelegation("round count"));
    }
    challenger.observe_algebra_element(theta);
    let mut claim = theta;
    let mut rho = Vec::with_capacity(alpha.len());
    for (i, coefficients) in proof.rounds.iter().enumerate() {
        if coefficients.len() != coefficient_count(i + 1, r.len()) {
            return Err(TerminalRootError::MleDelegation("round coefficient count"));
        }
        if coefficients[0] + coefficients.iter().copied().sum::<EF>() != claim {
            return Err(TerminalRootError::MleDelegation("round sum"));
        }
        challenger.observe_algebra_slice(coefficients);
        let z = challenger.sample_algebra_element();
        claim = eval_poly(coefficients, z);
        rho.push(z);
    }
    if claim != domain.eval(alpha, &rho) {
        return Err(TerminalRootError::MleDelegation("final evaluation"));
    }
    Ok(())
}

#[cfg(test)]
#[path = "mle_delegation_tests.rs"]
mod tests;
