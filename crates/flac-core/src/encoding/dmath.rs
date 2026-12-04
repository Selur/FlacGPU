//! Deterministic replacements for `cos` and `log2`.
//!
//! The platform math libraries differ in the last bits of transcendental functions, which would let
//! Windows, Linux and macOS pick different predictors. These use only IEEE-754 basic operations, which are
//! correctly rounded everywhere, and Rust neither reassociates nor fuses them, so every platform gets the
//! same bits. Accuracy is within a few ulp of the exact values.

use std::f64::consts::{FRAC_2_PI, LOG2_E};

// pi/2 split into three parts so that k * PIO2_n is exact for the small k used here (fdlibm).
const PIO2_1: f64 = f64::from_bits(0x3ff921fb54400000); // 1.5707963267341256
const PIO2_2: f64 = f64::from_bits(0x3dd0b4611a600000); // 6.077100506303966e-11
const PIO2_3: f64 = f64::from_bits(0x3ba3198a2e000000); // 2.0222662487111665e-21

// fdlibm __kernel_sin / __kernel_cos coefficients.
const S1: f64 = f64::from_bits(0xbfc5555555555549); // -0.16666666666666632
const S2: f64 = f64::from_bits(0x3f8111111110f8a6); // 0.00833333333332249
const S3: f64 = f64::from_bits(0xbf2a01a019c161d5); // -0.0001984126982985795
const S4: f64 = f64::from_bits(0x3ec71de357b1fe7d); // 2.7557313707070068e-06
const S5: f64 = f64::from_bits(0xbe5ae5e68a2b9ceb); // -2.5050760253406863e-08
const S6: f64 = f64::from_bits(0x3de5d93a5acfd57c); // 1.58969099521155e-10
const C1: f64 = f64::from_bits(0x3fa555555555554c); // 0.0416666666666666
const C2: f64 = f64::from_bits(0xbf56c16c16c15177); // -0.001388888888887411
const C3: f64 = f64::from_bits(0x3efa01a019cb1590); // 2.480158728947673e-05
const C4: f64 = f64::from_bits(0xbe927e4f809c52ad); // -2.7557314351390663e-07
const C5: f64 = f64::from_bits(0x3e21ee9ebdb4b1c4); // 2.087572321298175e-09
const C6: f64 = f64::from_bits(0xbda8fae9be8838d4); // -1.1359647557788195e-11

/// sin(x) for |x| <= pi/4.
fn sin_kernel(x: f64) -> f64 {
    let z = x * x;
    x + x * z * (S1 + z * (S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)))))
}

/// cos(x) for |x| <= pi/4.
fn cos_kernel(x: f64) -> f64 {
    let z = x * x;
    let r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    let hz = 0.5 * z;
    let w = 1.0 - hz;
    w + (((1.0 - w) - hz) + z * r)
}

/// Cosine for moderate arguments (|x| < 2^20); window functions use [0, 8 pi].
pub fn cos(x: f64) -> f64 {
    let k = (x * FRAC_2_PI).round();
    let r = ((x - k * PIO2_1) - k * PIO2_2) - k * PIO2_3;
    match (k as i64).rem_euclid(4) {
        0 => cos_kernel(r),
        1 => -sin_kernel(r),
        2 => -cos_kernel(r),
        _ => sin_kernel(r),
    }
}

/// Exponent and mantissa of a positive finite `x`: x = m * 2^e with m in [1, 2).
fn split(x: f64) -> (i64, f64) {
    let (x, bias) = if x < f64::MIN_POSITIVE { (x * 2f64.powi(54), 54) } else { (x, 0) };
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023 - bias;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    (e, m)
}

/// floor(log2(x)) for positive finite `x`, exact.
pub fn floor_log2(x: f64) -> i32 {
    split(x).0 as i32
}

/// Base-2 logarithm of a positive finite `x` (NaN otherwise).
pub fn log2(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 || x.is_infinite() {
        return f64::NAN;
    }
    let (mut e, mut m) = split(x);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln(m) = 2 atanh(s) = 2 (s + s^3/3 + s^5/5 + ...), s = (m - 1)/(m + 1), |s| <= 0.1716.
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut term = s;
    let mut sum = 0.0;
    for k in 0..13 {
        sum += term / (2 * k + 1) as f64;
        term *= s2;
    }
    e as f64 + 2.0 * sum * LOG2_E
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv(bits: impl IntoIterator<Item = u64>) -> u64 {
        bits.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b).wrapping_mul(0x100_0000_01b3))
    }

    #[test]
    fn close_to_std() {
        for i in 0..200_000 {
            let x = i as f64 * 1.3e-4;
            assert!((cos(x) - x.cos()).abs() < 4e-16, "cos({x})");
        }
        for i in 1..200_000 {
            let x = i as f64 * 0.37 + 1e-9;
            let want = x.log2();
            assert!((log2(x) - want).abs() <= 4e-16 * want.abs().max(1.0), "log2({x})");
        }
        for x in [1e-300, 5e-324, 0.75, 1.0, 1.999_999_999_999_999_8, 2.0, 3.0, 1e300] {
            assert_eq!(floor_log2(x), x.log2().floor() as i32, "floor_log2({x})");
        }
    }

    /// Bit-exact results, the same on every platform; a failure here means the platform's floating-point
    /// arithmetic differs, which would also change encoder decisions.
    #[test]
    fn golden_bits() {
        let cos_hash = fnv((0..100_000).map(|i| cos(i as f64 * 2.6e-4).to_bits()));
        let log_hash = fnv((1..100_000).map(|i| log2(i as f64 * 0.731 + 1e-7).to_bits()));
        assert_eq!((cos_hash, log_hash), (GOLDEN_COS, GOLDEN_LOG2));
    }

    const GOLDEN_COS: u64 = 7605057621743480950;
    const GOLDEN_LOG2: u64 = 13518786330531974229;
}
