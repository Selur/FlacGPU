//! Instruction-set variants of the portable kernels, one `DspKernels` type per target feature set.

use std::ops::Range;

use flac_core::DspKernels;

use crate::portable;

/// Defines a kernel set whose bodies are compiled with `$features` enabled.
#[cfg(target_arch = "x86_64")]
macro_rules! kernel_set {
    ($(#[$doc:meta])* $ty:ident, $name:literal, $features:literal) => {
        $(#[$doc])*
        pub struct $ty(());

        impl $ty {
            /// # Safety
            /// The running CPU must support every feature in the set.
            pub const unsafe fn new() -> Self {
                Self(())
            }
        }

        impl DspKernels for $ty {
            fn name(&self) -> &'static str {
                $name
            }

            fn autocorrelation(&self, x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]) {
                #[target_feature(enable = $features)]
                fn inner(x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]) {
                    portable::autocorrelation(x, rows, autoc)
                }
                // SAFETY: construction requires the features (see `new`).
                unsafe { inner(x, rows, autoc) }
            }

            fn fixed_residual(&self, s: &[i32], order: usize, residual: &mut [i32]) -> bool {
                #[target_feature(enable = $features)]
                fn inner(s: &[i32], order: usize, residual: &mut [i32]) -> bool {
                    portable::fixed_residual(s, order, residual)
                }
                // SAFETY: construction requires the features (see `new`).
                unsafe { inner(s, order, residual) }
            }

            fn lpc_residual(&self, s: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) -> bool {
                #[target_feature(enable = $features)]
                fn inner(s: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) -> bool {
                    portable::lpc_residual(s, coefs, shift, residual)
                }
                // SAFETY: construction requires the features (see `new`).
                unsafe { inner(s, coefs, shift, residual) }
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
                #[target_feature(enable = $features)]
                fn inner(r: &[i32], first: usize, len: usize, f: &mut [u32], s: &mut [u64], m: &mut [u32]) {
                    portable::partition_stats(r, first, len, f, s, m)
                }
                // SAFETY: construction requires the features (see `new`).
                unsafe { inner(residual, first, len, folded, sums, magnitudes) }
            }

            fn rice_sums3(&self, folded: &[u32], first: usize, len: usize, ks: &[u32], out: &mut [[u64; 3]]) {
                #[target_feature(enable = $features)]
                fn inner(folded: &[u32], first: usize, len: usize, ks: &[u32], out: &mut [[u64; 3]]) {
                    portable::rice_sums3(folded, first, len, ks, out)
                }
                // SAFETY: construction requires the features (see `new`).
                unsafe { inner(folded, first, len, ks, out) }
            }
        }
    };
}

/// Portable kernels compiled for the target's baseline (SSE2 on x86-64, NEON on AArch64).
pub struct PortableKernels;

impl DspKernels for PortableKernels {
    fn name(&self) -> &'static str {
        if cfg!(target_arch = "aarch64") { "neon" } else { "portable" }
    }

    fn autocorrelation(&self, x: &[f64], rows: &[Range<usize>], autoc: &mut [f64]) {
        portable::autocorrelation(x, rows, autoc)
    }

    fn fixed_residual(&self, s: &[i32], order: usize, residual: &mut [i32]) -> bool {
        portable::fixed_residual(s, order, residual)
    }

    fn lpc_residual(&self, s: &[i32], coefs: &[i32], shift: u32, residual: &mut [i32]) -> bool {
        portable::lpc_residual(s, coefs, shift, residual)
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
        portable::partition_stats(residual, first, len, folded, sums, magnitudes)
    }

    fn rice_sums3(&self, folded: &[u32], first: usize, len: usize, ks: &[u32], out: &mut [[u64; 3]]) {
        portable::rice_sums3(folded, first, len, ks, out)
    }
}

#[cfg(target_arch = "x86_64")]
kernel_set!(
    /// SSE4.1 kernels (x86-64 without AVX): 32-bit multiplies (`pmulld`) instead of SSE2 emulation.
    Sse41Kernels,
    "sse4.1",
    "sse4.1"
);

#[cfg(target_arch = "x86_64")]
kernel_set!(
    /// AVX kernels (x86-64 without AVX2): 256-bit floating point, 128-bit VEX integer code.
    AvxKernels,
    "avx",
    "avx,sse4.2"
);

#[cfg(target_arch = "x86_64")]
kernel_set!(
    /// AVX2 kernels (x86-64).
    Avx2Kernels,
    "avx2",
    "avx2"
);

#[cfg(target_arch = "x86_64")]
kernel_set!(
    /// AVX-512 kernels (F, BW, VL; x86-64).
    Avx512Kernels,
    "avx512",
    "avx512f,avx512bw,avx512vl,avx2"
);
