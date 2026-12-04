//! LPC analysis: Levinson-Durbin recursion, order estimation and coefficient quantization.

use super::dmath;
use crate::format::{MAX_LPC_ORDER, MAX_QLP_PRECISION, MIN_QLP_PRECISION};

/// Predictor coefficients for every order 1..=max, from one autocorrelation.
pub struct LpcModels {
    /// `coefs[o - 1][..o]` are the coefficients of order `o`.
    pub coefs: Vec<[f64; MAX_LPC_ORDER]>,
    /// Prediction error energy per order (same indexing).
    pub error: Vec<f64>,
}

/// Levinson-Durbin recursion; stops early when the error energy reaches zero.
pub fn levinson_durbin(autoc: &[f64], max_order: usize) -> LpcModels {
    let mut models = LpcModels { coefs: Vec::with_capacity(max_order), error: Vec::with_capacity(max_order) };
    let mut lpc = [0.0f64; MAX_LPC_ORDER];
    let mut err = autoc[0];
    for i in 0..max_order {
        if err <= 0.0 {
            break;
        }
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[j] * autoc[i - j];
        }
        r /= err;
        lpc[i] = r;
        for j in 0..i / 2 {
            let tmp = lpc[j];
            lpc[j] += r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
        }
        if i % 2 == 1 {
            lpc[i / 2] += lpc[i / 2] * r;
        }
        err *= 1.0 - r * r;
        let mut c = [0.0; MAX_LPC_ORDER];
        for j in 0..=i {
            c[j] = -lpc[j];
        }
        models.coefs.push(c);
        models.error.push(err.max(0.0));
    }
    models
}

/// Expected encoded size of a subframe of `order` from its error energy (bits, rough).
pub fn estimate_bits(error: f64, block_size: usize, order: usize, precision: u32, bps: u32) -> f64 {
    let n = block_size as f64;
    let per_sample = if error > 0.0 { (0.5 * dmath::log2(error * 0.5 / n)).max(0.0) } else { 0.0 };
    per_sample * (n - order as f64) + order as f64 * (precision + bps) as f64
}

/// Default coefficient precision for a block size and subframe width.
pub fn default_precision(block_size: usize, bps: u32, order: usize) -> u32 {
    let base: u32 = match block_size {
        0..=192 => 7,
        193..=384 => 8,
        385..=576 => 9,
        577..=1152 => 10,
        1153..=2304 => 11,
        2305..=4608 => 12,
        _ => 13,
    };
    limit_precision(base, bps, order)
}

/// For narrow samples keep `bps + precision + log2(order)` within 32 bits so 32-bit decoders stay exact.
pub fn limit_precision(precision: u32, bps: u32, order: usize) -> u32 {
    let mut p = precision.min(MAX_QLP_PRECISION);
    if bps <= 17 {
        let ilog2 = usize::BITS - 1 - order.max(1).leading_zeros();
        p = p.min(32u32.saturating_sub(bps + ilog2));
    }
    p.max(MIN_QLP_PRECISION)
}

/// Quantizes coefficients to `precision` bits with error feedback; returns `(coefs, shift)`.
pub fn quantize(coefs: &[f64], precision: u32) -> Option<([i32; MAX_LPC_ORDER], u32)> {
    let cmax = coefs.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    if !cmax.is_finite() || cmax <= 0.0 {
        return None;
    }
    let qmax: i64 = (1 << (precision - 1)) - 1;
    let qmin: i64 = -(1 << (precision - 1));
    // log2cmax such that 2^log2cmax <= cmax < 2^(log2cmax + 1)
    let log2cmax = dmath::floor_log2(cmax);
    let shift = precision as i32 - 1 - log2cmax - 1;
    let shift = shift.min(15);
    let mut q = [0i32; MAX_LPC_ORDER];
    let mut error = 0.0f64;
    if shift >= 0 {
        let scale = (1u32 << shift) as f64;
        for (i, &c) in coefs.iter().enumerate() {
            error += c * scale;
            let v = (error.round() as i64).clamp(qmin, qmax);
            error -= v as f64;
            q[i] = v as i32;
        }
        Some((q, shift as u32))
    } else {
        let scale = (1u64 << (-shift) as u32) as f64;
        for (i, &c) in coefs.iter().enumerate() {
            error += c / scale;
            let v = (error.round() as i64).clamp(qmin, qmax);
            error -= v as f64;
            q[i] = v as i32;
        }
        Some((q, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_fits_precision() {
        let coefs = [1.9, -0.95, 0.01];
        for p in MIN_QLP_PRECISION..=MAX_QLP_PRECISION {
            let (q, shift) = quantize(&coefs, p).unwrap();
            let lim = 1i32 << (p - 1);
            assert!(q[..3].iter().all(|&c| (-lim..lim).contains(&c)), "precision {p}");
            assert!(shift <= 15);
        }
    }

    #[test]
    fn levinson_recovers_ar1() {
        // Autocorrelation of an AR(1) process x[n] = 0.9 x[n-1] + e.
        let autoc: Vec<f64> = (0..4).map(|k| 0.9f64.powi(k)).collect();
        let m = levinson_durbin(&autoc, 3);
        assert!((m.coefs[0][0] - 0.9).abs() < 1e-12);
        assert!(m.coefs[2][1].abs() < 1e-9 && m.coefs[2][2].abs() < 1e-9);
    }
}
