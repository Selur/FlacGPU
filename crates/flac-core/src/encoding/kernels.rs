//! Hot inner loops behind a trait so SIMD and GPU-assisted implementations can replace the scalar oracle.

use std::ops::Range;

use crate::format::subframe::fold;

/// Numeric kernels of the encoder. Every implementation must produce results identical to `ScalarKernels`,
/// except `autocorrelation`, whose floating-point results only steer the search.
pub trait DspKernels: Send + Sync {
    fn name(&self) -> &'static str;

    /// `autoc[lag] = sum(x[i] * x[i - lag])` for `lag in 0..autoc.len()` over the rows `i` (with `i >= lag`) of
    /// `rows`, ascending and disjoint ranges within `x`, summed in increasing `i`. Rows outside them must be zero
    /// in `x` (an apodization window's zero stretches): their products are zero and are skipped.
    fn autocorrelation(&self, x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]);

    /// Residual of fixed predictor `order` (0..=4) for `samples[order..]`; false if a value leaves i32.
    fn fixed_residual(&self, samples: &[i32], order: usize, residual: &mut [i32]) -> bool;

    /// Residual of a quantized LPC predictor for `samples[coefs.len()..]`; false if a value leaves i32.
    fn lpc_residual(&self, samples: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) -> bool;

    /// Zigzag-folds `residual` into `folded` and, per partition (`first` samples, then `len` each, `sums.len()`
    /// partitions), stores the sum of folded values and the OR of `r ^ (r >> 31)`.
    fn partition_stats(
        &self,
        residual: &[i32],
        first: usize,
        len: usize,
        folded: &mut [u32],
        sums: &mut [u64],
        magnitudes: &mut [u32],
    );

    /// For each partition `p` (`first` samples, then `len` each, `ks.len()` partitions):
    /// `out[p] = [sum(u >> k), sum(u >> (k + 1)), sum(u >> (k + 2))]` with `k = ks[p]`.
    fn rice_sums3(&self, folded: &[u32], first: usize, len: usize, ks: &[u32], out: &mut [[u64; 3]]);
}

/// Portable reference implementation.
pub struct ScalarKernels;

#[inline]
fn store(slot: &mut i32, value: i64) -> bool {
    *slot = value as i32;
    value == *slot as i64
}

impl DspKernels for ScalarKernels {
    fn name(&self) -> &'static str {
        "scalar"
    }

    fn autocorrelation(&self, x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]) {
        for (lag, out) in autoc.iter_mut().enumerate() {
            *out = rows.iter().flat_map(|r| r.start.max(lag)..r.end).map(|i| x[i] * x[i - lag]).sum();
        }
    }

    fn fixed_residual(&self, s: &[i32], order: usize, residual: &mut [i32]) -> bool {
        let n = s.len();
        debug_assert_eq!(residual.len(), n - order);
        let mut ok = true;
        for i in order..n {
            let x = |k: usize| s[i - k] as i64;
            let r = match order {
                0 => x(0),
                1 => x(0) - x(1),
                2 => x(0) - 2 * x(1) + x(2),
                3 => x(0) - 3 * x(1) + 3 * x(2) - x(3),
                _ => x(0) - 4 * x(1) + 6 * x(2) - 4 * x(3) + x(4),
            };
            ok &= store(&mut residual[i - order], r);
        }
        ok
    }

    fn lpc_residual(&self, s: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) -> bool {
        let order = coefs.len();
        debug_assert_eq!(residual.len(), s.len() - order);
        let mut ok = true;
        for i in order..s.len() {
            let mut sum = 0i64;
            for (j, &c) in coefs.iter().enumerate() {
                sum += c as i64 * s[i - 1 - j] as i64;
            }
            ok &= store(&mut residual[i - order], s[i] as i64 - (sum >> shift));
        }
        ok
    }

    fn partition_stats(
        &self,
        residual: &[i32],
        first: usize,
        len: usize,
        folded: &mut [u32],
        sums: &mut [u64],
        magnitudes: &mut [u32],
    ) {
        let mut pos = 0;
        for p in 0..sums.len() {
            let n = if p == 0 { first } else { len };
            let (mut sum, mut mag) = (0u64, 0u32);
            for i in pos..pos + n {
                let r = residual[i];
                folded[i] = fold(r);
                sum += folded[i] as u64;
                mag |= (r ^ (r >> 31)) as u32;
            }
            sums[p] = sum;
            magnitudes[p] = mag;
            pos += n;
        }
    }

    fn rice_sums3(&self, folded: &[u32], first: usize, len: usize, ks: &[u32], out: &mut [[u64; 3]]) {
        let mut pos = 0;
        for (p, &k) in ks.iter().enumerate() {
            let n = if p == 0 { first } else { len };
            let mut acc = [0u64; 3];
            for &u in &folded[pos..pos + n] {
                let base = u >> k;
                acc[0] += base as u64;
                acc[1] += (base >> 1) as u64;
                acc[2] += (base >> 2) as u64;
            }
            out[p] = acc;
            pos += n;
        }
    }
}
