//! Kernel bodies written for auto-vectorization. They are `#[inline(always)]` so each instruction-set wrapper
//! compiles its own copy; every function returns exactly what `flac_core::ScalarKernels` returns.

use std::ops::Range;

/// Samples processed per block; accumulators of one block stay in registers.
const BLOCK: usize = 32;

#[inline(always)]
fn fold(r: i32) -> u32 {
    ((r as u32) << 1) ^ ((r >> 31) as u32)
}

/// LPC residual; uses 32-bit lanes when every partial sum provably fits, 64-bit lanes otherwise.
#[inline(always)]
pub fn lpc_residual(s: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) -> bool {
    let peak = s.iter().fold(0u32, |m, &x| m.max(x.unsigned_abs())) as u64;
    let coef_sum: u64 = coefs.iter().map(|c| c.unsigned_abs() as u64).sum();
    // |partial sums| <= coef_sum * peak and |residual| <= peak + coef_sum * peak.
    if (coef_sum + 1) * peak < (1u64 << 31) {
        lpc_residual_i32(s, coefs, shift, residual);
        true
    } else {
        lpc_residual_i64(s, coefs, shift, residual)
    }
}

#[inline(always)]
fn lpc_residual_i32(s: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) {
    let order = coefs.len();
    let m = residual.len();
    let mut t0 = 0;
    while t0 + BLOCK <= m {
        let mut acc = [0i32; BLOCK];
        for (j, &c) in coefs.iter().enumerate() {
            let src: &[i32; BLOCK] = s[t0 + order - 1 - j..][..BLOCK].try_into().unwrap();
            for k in 0..BLOCK {
                acc[k] = acc[k].wrapping_add(c.wrapping_mul(src[k]));
            }
        }
        let cur: &[i32; BLOCK] = s[t0 + order..][..BLOCK].try_into().unwrap();
        let out: &mut [i32; BLOCK] = (&mut residual[t0..t0 + BLOCK]).try_into().unwrap();
        for k in 0..BLOCK {
            out[k] = cur[k].wrapping_sub(acc[k] >> shift);
        }
        t0 += BLOCK;
    }
    for t in t0..m {
        let mut sum = 0i32;
        for (j, &c) in coefs.iter().enumerate() {
            sum = sum.wrapping_add(c.wrapping_mul(s[t + order - 1 - j]));
        }
        residual[t] = s[t + order].wrapping_sub(sum >> shift);
    }
}

#[inline(always)]
fn lpc_residual_i64(s: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) -> bool {
    let order = coefs.len();
    let m = residual.len();
    let mut bad = false;
    let mut t0 = 0;
    while t0 + BLOCK <= m {
        let mut acc = [0i64; BLOCK];
        for (j, &c) in coefs.iter().enumerate() {
            let src: &[i32; BLOCK] = s[t0 + order - 1 - j..][..BLOCK].try_into().unwrap();
            for k in 0..BLOCK {
                acc[k] += c as i64 * src[k] as i64;
            }
        }
        let cur: &[i32; BLOCK] = s[t0 + order..][..BLOCK].try_into().unwrap();
        let out: &mut [i32; BLOCK] = (&mut residual[t0..t0 + BLOCK]).try_into().unwrap();
        for k in 0..BLOCK {
            let r = cur[k] as i64 - (acc[k] >> shift);
            out[k] = r as i32;
            bad |= r != out[k] as i64;
        }
        t0 += BLOCK;
    }
    for t in t0..m {
        let mut sum = 0i64;
        for (j, &c) in coefs.iter().enumerate() {
            sum += c as i64 * s[t + order - 1 - j] as i64;
        }
        let r = s[t + order] as i64 - (sum >> shift);
        residual[t] = r as i32;
        bad |= r != residual[t] as i64;
    }
    !bad
}

/// Fixed predictor residual in 64-bit lanes (exact for any 32-bit input).
#[inline(always)]
pub fn fixed_residual(s: &[i32], order: usize, residual: &mut [i32]) -> bool {
    let m = residual.len();
    let x0 = &s[order..order + m];
    let mut bad = false;
    macro_rules! run {
        (|$i:ident| $expr:expr) => {
            for $i in 0..m {
                let r: i64 = $expr;
                residual[$i] = r as i32;
                bad |= r != residual[$i] as i64;
            }
        };
    }
    match order {
        0 => residual.copy_from_slice(x0),
        1 => {
            let x1 = &s[..m];
            run!(|i| x0[i] as i64 - x1[i] as i64)
        }
        2 => {
            let (x1, x2) = (&s[1..1 + m], &s[..m]);
            run!(|i| x0[i] as i64 - 2 * x1[i] as i64 + x2[i] as i64)
        }
        3 => {
            let (x1, x2, x3) = (&s[2..2 + m], &s[1..1 + m], &s[..m]);
            run!(|i| x0[i] as i64 - 3 * x1[i] as i64 + 3 * x2[i] as i64 - x3[i] as i64)
        }
        _ => {
            let (x1, x2, x3, x4) = (&s[3..3 + m], &s[2..2 + m], &s[1..1 + m], &s[..m]);
            run!(|i| x0[i] as i64 - 4 * x1[i] as i64 + 6 * x2[i] as i64 - 4 * x3[i] as i64 + x4[i] as i64)
        }
    }
    !bad
}

#[inline(always)]
pub fn partition_stats(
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
        let r = &residual[pos..pos + n];
        let f = &mut folded[pos..pos + n];
        let (mut sum, mut mag) = (0u64, 0u32);
        for i in 0..n {
            let u = fold(r[i]);
            f[i] = u;
            sum += u as u64;
            mag |= (r[i] ^ (r[i] >> 31)) as u32;
        }
        sums[p] = sum;
        magnitudes[p] = mag;
        pos += n;
    }
}

#[inline(always)]
pub fn rice_sums3(folded: &[u32], first: usize, len: usize, ks: &[u32], out: &mut [[u64; 3]]) {
    let mut pos = 0;
    for (p, &k) in ks.iter().enumerate() {
        let n = if p == 0 { first } else { len };
        // sum(b >> 1) = (sum(b) - sum(b & 1)) / 2 and sum(b >> 2) = (sum(b) - sum(b & 3)) / 4 exactly; the
        // small remainders fit 32-bit lanes for any partition below 2^30 samples.
        let (mut a, mut odd, mut low) = (0u64, 0u32, 0u32);
        for &u in &folded[pos..pos + n] {
            let base = u >> k;
            a += base as u64;
            odd += base & 1;
            low += base & 3;
        }
        out[p] = [a, (a - odd as u64) >> 1, (a - low as u64) >> 2];
        pos += n;
    }
}

/// Largest lag count handled with stack accumulators (LPC order 32 plus lag 0).
const MAX_LAGS: usize = 33;

/// Autocorrelation vectorized across lags. Each lag still sums its products in increasing sample order over the
/// same rows, starting from the same initial value as `Iterator::sum`, so the results are bit-identical to the
/// scalar reference (Rust never reassociates or contracts floating-point operations).
///
/// The lag counts of the presets (LPC order 7, 8, 12, 32 plus lag 0) get a body with the count fixed at compile
/// time, which the compiler keeps in registers: about 3x faster than the same loop with a run-time count.
#[inline(always)]
pub fn autocorrelation(x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]) {
    let lags = autoc.len();
    if lags > MAX_LAGS || x.len() < lags {
        for (lag, out) in autoc.iter_mut().enumerate() {
            *out = rows.iter().flat_map(|r| r.start.max(lag)..r.end).map(|i| x[i] * x[i - lag]).sum();
        }
        return;
    }
    match lags {
        8 => autocorrelation_lags::<8>(x, rows, autoc),
        9 => autocorrelation_lags::<9>(x, rows, autoc),
        13 => autocorrelation_lags::<13>(x, rows, autoc),
        33 => autocorrelation_lags::<33>(x, rows, autoc),
        _ => autocorrelation_any(x, rows, autoc),
    }
}

/// `autocorrelation` for exactly `L` lags (`x.len() >= L`).
#[inline(always)]
fn autocorrelation_lags<const L: usize>(x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]) {
    let last = L - 1;
    let zero: f64 = std::iter::empty::<f64>().sum();
    // rev[j] accumulates lag `last - j`, so the inner loop reads x forward.
    let mut rev = [zero; L];
    for r in rows {
        // Rows before `last` contribute to the lags they reach.
        for i in r.start..r.end.min(last) {
            for lag in 0..=i {
                rev[last - lag] += x[i] * x[i - lag];
            }
        }
        for i in r.start.max(last)..r.end {
            let xi = x[i];
            let window = &x[i - last..=i];
            for j in 0..L {
                rev[j] += xi * window[j];
            }
        }
    }
    for (lag, out) in autoc.iter_mut().enumerate() {
        *out = rev[last - lag];
    }
}

/// `autocorrelation` for any lag count up to `MAX_LAGS` (`x.len() >= autoc.len()`).
#[inline(always)]
fn autocorrelation_any(x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]) {
    let lags = autoc.len();
    let last = lags - 1;
    let zero: f64 = std::iter::empty::<f64>().sum();
    let mut rev = [zero; MAX_LAGS];
    let rev = &mut rev[..lags];
    for r in rows {
        for i in r.start..r.end.min(last) {
            for lag in 0..=i {
                rev[last - lag] += x[i] * x[i - lag];
            }
        }
        for i in r.start.max(last)..r.end {
            let xi = x[i];
            let window = &x[i - last..=i];
            for j in 0..lags {
                rev[j] += xi * window[j];
            }
        }
    }
    for (lag, out) in autoc.iter_mut().enumerate() {
        *out = rev[last - lag];
    }
}
