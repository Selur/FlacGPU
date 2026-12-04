//! Runtime CPU feature detection and kernel selection.

use flac_core::{DspKernels, ScalarKernels};

use crate::variants::PortableKernels;
#[cfg(target_arch = "x86_64")]
use crate::variants::{Avx2Kernels, Avx512Kernels, AvxKernels, Sse41Kernels};

static SCALAR: ScalarKernels = ScalarKernels;
static PORTABLE: PortableKernels = PortableKernels;
// SAFETY: these statics are only handed out after the matching runtime feature check.
#[cfg(target_arch = "x86_64")]
static SSE41: Sse41Kernels = unsafe { Sse41Kernels::new() };
#[cfg(target_arch = "x86_64")]
static AVX: AvxKernels = unsafe { AvxKernels::new() };
#[cfg(target_arch = "x86_64")]
static AVX2: Avx2Kernels = unsafe { Avx2Kernels::new() };
#[cfg(target_arch = "x86_64")]
static AVX512: Avx512Kernels = unsafe { Avx512Kernels::new() };

/// Requested CPU code path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpuOptimization {
    /// Best path the running CPU supports.
    #[default]
    Auto,
    /// Scalar reference kernels.
    Scalar,
    /// Auto-vectorized kernels for the build target's baseline.
    Portable,
    Sse41,
    Avx,
    Avx2,
    Avx512,
}

/// Instruction set extensions relevant to the encoder.
#[derive(Clone, Debug)]
pub struct CpuFeatures {
    pub arch: &'static str,
    pub features: Vec<&'static str>,
}

impl CpuFeatures {
    pub fn detect() -> Self {
        #[allow(unused_mut)]
        let mut features = Vec::new();
        #[cfg(target_arch = "x86_64")]
        {
            macro_rules! probe {
                ($($f:tt),*) => { $( if std::arch::is_x86_feature_detected!($f) { features.push($f); } )* };
            }
            probe!("sse4.1", "sse4.2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl");
        }
        #[cfg(target_arch = "aarch64")]
        {
            macro_rules! probe {
                ($($f:tt),*) => { $( if std::arch::is_aarch64_feature_detected!($f) { features.push($f); } )* };
            }
            probe!("neon", "sve", "sve2");
        }
        Self { arch: std::env::consts::ARCH, features }
    }

    pub fn has(&self, feature: &str) -> bool {
        self.features.contains(&feature)
    }
}

#[cfg(target_arch = "x86_64")]
fn has_sse41() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

#[cfg(target_arch = "x86_64")]
fn has_avx() -> bool {
    std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("sse4.2")
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    has_avx2()
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

/// Kernels for the requested optimization; None if the CPU or build target does not support it.
pub fn select_kernels(opt: CpuOptimization) -> Option<&'static dyn DspKernels> {
    #[cfg(target_arch = "x86_64")]
    {
        match opt {
            CpuOptimization::Auto if has_avx512() => return Some(&AVX512),
            CpuOptimization::Auto if has_avx2() => return Some(&AVX2),
            CpuOptimization::Auto if has_avx() => return Some(&AVX),
            CpuOptimization::Auto if has_sse41() => return Some(&SSE41),
            CpuOptimization::Avx512 => return has_avx512().then_some(&AVX512 as &dyn DspKernels),
            CpuOptimization::Avx2 => return has_avx2().then_some(&AVX2 as &dyn DspKernels),
            CpuOptimization::Avx => return has_avx().then_some(&AVX as &dyn DspKernels),
            CpuOptimization::Sse41 => return has_sse41().then_some(&SSE41 as &dyn DspKernels),
            _ => {}
        }
    }
    match opt {
        CpuOptimization::Scalar => Some(&SCALAR),
        CpuOptimization::Auto | CpuOptimization::Portable => Some(&PORTABLE),
        CpuOptimization::Sse41 | CpuOptimization::Avx | CpuOptimization::Avx2 | CpuOptimization::Avx512 => None,
    }
}
