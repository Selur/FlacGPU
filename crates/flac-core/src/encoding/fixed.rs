//! Fixed predictor helpers.

/// Sum of absolute fixed order-2 residuals, used to estimate channel cost cheaply.
pub fn order2_abs_sum(s: &[i32]) -> u64 {
    s.windows(3).map(|w| (w[2] as i64 - 2 * w[1] as i64 + w[0] as i64).unsigned_abs()).sum()
}
