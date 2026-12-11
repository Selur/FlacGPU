//! Differential test: every kernel set available on this CPU must match the scalar reference exactly.

use flac_core::{DspKernels, ScalarKernels};
use flac_cpu::{CpuOptimization, select_kernels};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn signed(&mut self, bits: u32) -> i32 {
        ((self.next() >> (64 - bits)) as i64 - (1i64 << (bits - 1))) as i32
    }
}

fn kernel_sets() -> Vec<&'static dyn DspKernels> {
    [
        CpuOptimization::Portable,
        CpuOptimization::Sse41,
        CpuOptimization::Avx,
        CpuOptimization::Avx2,
        CpuOptimization::Avx512,
    ]
    .into_iter()
    .filter_map(select_kernels)
    .collect()
}

fn signals(rng: &mut Rng) -> Vec<(u32, Vec<i32>)> {
    let mut v = Vec::new();
    for bits in [8u32, 16, 17, 24, 25, 31] {
        for len in [1usize, 5, 31, 32, 33, 100, 4096] {
            let mut s: Vec<i32> = (0..len).map(|_| rng.signed(bits)).collect();
            // Extremes exercise the overflow checks.
            if len > 3 {
                s[1] = (1 << (bits - 1)) - 1;
                s[2] = -(1 << (bits - 1));
            }
            v.push((bits, s));
        }
    }
    v
}

#[test]
fn residuals_match_scalar() {
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);
    let sets = kernel_sets();
    assert!(!sets.is_empty());
    for (bits, s) in signals(&mut rng) {
        for order in 0..=4usize.min(s.len()) {
            let mut want = vec![0; s.len() - order];
            let ok = ScalarKernels.fixed_residual(&s, order, &mut want);
            for k in &sets {
                let mut got = vec![0; s.len() - order];
                assert_eq!(k.fixed_residual(&s, order, &mut got), ok, "{} fixed {order} bits {bits}", k.name());
                if ok {
                    assert_eq!(got, want, "{} fixed {order} bits {bits}", k.name());
                }
            }
        }
        for order in [1usize, 2, 8, 12, 32] {
            if order >= s.len() {
                continue;
            }
            for precision in [5u32, 12, 15] {
                let coefs: Vec<i32> = (0..order).map(|_| rng.signed(precision)).collect();
                for shift in [0u32, 9, 15] {
                    let mut want = vec![0; s.len() - order];
                    let ok = ScalarKernels.lpc_residual(&s, &coefs, shift, &mut want);
                    for k in &sets {
                        let mut got = vec![0; s.len() - order];
                        let label =
                            format!("{} lpc order {order} prec {precision} shift {shift} bits {bits}", k.name());
                        assert_eq!(k.lpc_residual(&s, &coefs, shift, &mut got), ok, "{label}");
                        if ok {
                            assert_eq!(got, want, "{label}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
// Single-range row sets are intended: they are the whole signal or one part of it.
#[allow(clippy::single_range_in_vec_init)]
fn autocorrelation_is_bit_identical() {
    let mut rng = Rng(7);
    let sets = kernel_sets();
    for len in [0usize, 1, 5, 12, 13, 40, 4096] {
        let x: Vec<f64> = (0..len).map(|i| rng.signed(16) as f64 * (0.5 - 0.5 * (i as f64 * 0.01).cos())).collect();
        // Whole signal, a part, and two parts with a gap (partial and punch-out windows), also gaps shorter than
        // the lag count.
        let (q, h) = (len / 4, len / 2);
        let row_sets: [Vec<std::ops::Range<usize>>; 5] =
            [vec![0..len], vec![q..len - q], vec![0..q, h..len], vec![0..h.saturating_sub(3), h..len], vec![]];
        for rows in &row_sets {
            // Rows outside `rows` must be zero.
            let mut xz = vec![0.0; len];
            for r in rows {
                xz[r.clone()].copy_from_slice(&x[r.clone()]);
            }
            for lags in [1usize, 2, 8, 9, 13, 20, 33, 40] {
                let mut want = vec![0.0; lags];
                ScalarKernels.autocorrelation(&xz, rows, &mut want);
                for k in &sets {
                    let mut got = vec![1.0; lags];
                    k.autocorrelation(&xz, rows, &mut got);
                    let same = got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(
                        same,
                        "{} autocorrelation len {len} rows {rows:?} lags {lags}: {got:?} != {want:?}",
                        k.name()
                    );
                }
            }
        }
    }
}

#[test]
fn rice_statistics_match_scalar() {
    let mut rng = Rng(42);
    let sets = kernel_sets();
    for (_, r) in signals(&mut rng) {
        for parts in [1usize, 2, 4] {
            if r.len() < parts * 2 || r.len() % parts != 0 {
                continue;
            }
            let len = r.len() / parts;
            let first = len - 1;
            let r = &r[1..];
            let (mut f0, mut s0, mut m0) = (vec![0u32; r.len()], vec![0u64; parts], vec![0u32; parts]);
            ScalarKernels.partition_stats(r, first, len, &mut f0, &mut s0, &mut m0);
            for k in &sets {
                let (mut f, mut s, mut m) = (vec![0u32; r.len()], vec![0u64; parts], vec![0u32; parts]);
                k.partition_stats(r, first, len, &mut f, &mut s, &mut m);
                assert_eq!((&f, &s, &m), (&f0, &s0, &m0), "{} partition_stats", k.name());
                for shift in [0u32, 3, 14, 28, 30] {
                    let ks: Vec<u32> = (0..parts as u32).map(|p| (shift + p) % 31).collect();
                    let (mut want, mut got) = (vec![[0u64; 3]; parts], vec![[0u64; 3]; parts]);
                    ScalarKernels.rice_sums3(&f, first, len, &ks, &mut want);
                    k.rice_sums3(&f, first, len, &ks, &mut got);
                    assert_eq!(got, want, "{} rice_sums3", k.name());
                }
            }
        }
    }
}
