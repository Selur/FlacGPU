//! Apodization windows applied before autocorrelation.

use std::f64::consts::PI;

use super::dmath::cos;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Window {
    /// Tukey window with taper fraction `p` (0 = rectangle, 1 = Hann).
    Tukey(f32),
    /// `n` windows, each a Tukey window over one overlapping part of the block.
    PartialTukey(u8),
    /// `n` windows, each the block with one overlapping part punched out.
    PunchoutTukey(u8),
    Hann,
    Welch,
    Bartlett,
    Flattop,
}

const PART_OVERLAP: f64 = 0.5;
const PART_TAPER: f64 = 0.5;

/// Adds a Tukey taper over `[start, end)` scaled by `sign` to `w`.
fn add_tukey(w: &mut [f64], start: usize, end: usize, p: f64, sign: f64) {
    let len = end.saturating_sub(start);
    if len == 0 {
        return;
    }
    let np = ((p / 2.0) * len as f64) as usize;
    for i in 0..len {
        let v = if np > 0 && i < np {
            0.5 - 0.5 * cos(PI * i as f64 / np as f64)
        } else if np > 0 && i >= len - np {
            0.5 - 0.5 * cos(PI * (len - 1 - i) as f64 / np as f64)
        } else {
            1.0
        };
        w[start + i] += sign * v;
    }
}

fn part_bounds(n: usize, parts: usize, m: usize) -> (usize, usize) {
    let units = 1.0 / (1.0 - PART_OVERLAP) - 1.0;
    let denom = parts as f64 + units;
    let start = (m as f64 / denom * n as f64) as usize;
    let end = (((m + 1) as f64 + units) / denom * n as f64) as usize;
    (start.min(n), end.min(n))
}

impl Window {
    /// Number of distinct windows this entry expands to.
    pub fn count(&self) -> usize {
        match self {
            Window::PartialTukey(k) | Window::PunchoutTukey(k) => (*k).max(1) as usize,
            _ => 1,
        }
    }

    /// Computes sub-window `index` (< `count()`) for a block of `n` samples.
    pub fn compute(&self, n: usize, index: usize) -> Vec<f64> {
        let mut w = vec![0.0; n];
        if n == 0 {
            return w;
        }
        let nm1 = (n.max(2) - 1) as f64;
        match *self {
            Window::Tukey(p) => {
                let p = (p as f64).clamp(0.0, 1.0);
                add_tukey(&mut w, 0, n, p, 1.0);
            }
            Window::PartialTukey(k) => {
                let (s, e) = part_bounds(n, k.max(1) as usize, index);
                add_tukey(&mut w, s, e, PART_TAPER, 1.0);
            }
            Window::PunchoutTukey(k) => {
                let (s, e) = part_bounds(n, k.max(1) as usize, index);
                add_tukey(&mut w, 0, s, PART_TAPER, 1.0);
                add_tukey(&mut w, e, n, PART_TAPER, 1.0);
            }
            Window::Hann => {
                for (i, v) in w.iter_mut().enumerate() {
                    *v = 0.5 - 0.5 * cos(2.0 * PI * i as f64 / nm1);
                }
            }
            Window::Welch => {
                let h = nm1 / 2.0;
                for (i, v) in w.iter_mut().enumerate() {
                    let x = (i as f64 - h) / h;
                    *v = 1.0 - x * x;
                }
            }
            Window::Bartlett => {
                let h = nm1 / 2.0;
                for (i, v) in w.iter_mut().enumerate() {
                    *v = 1.0 - ((i as f64 - h) / h).abs();
                }
            }
            Window::Flattop => {
                for (i, v) in w.iter_mut().enumerate() {
                    let x = 2.0 * PI * i as f64 / nm1;
                    *v = 0.21557895 - 0.41663158 * cos(x) + 0.277263158 * cos(2.0 * x) - 0.083578947 * cos(3.0 * x)
                        + 0.006947368 * cos(4.0 * x);
                }
            }
        }
        w
    }
}
