//! GPU backends for the encoder. Each backend is behind a cargo feature.
//!
//! A backend evaluates predictor candidates: for each job it computes the residual of an integer predictor
//! and the exact size of its partitioned Rice coding, exactly as the CPU reference does. Floating-point
//! analysis and the final selection stay on the CPU, so the output does not depend on the device.

use std::fmt;

#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
#[cfg(feature = "opencl")]
pub mod opencl;

/// Evaluation algorithm shared by the GPU kernels (backend preludes define address spaces and barriers).
#[allow(dead_code)]
const EVALUATE_BODY: &str = include_str!("../kernels/common/evaluate_body.h");

/// GPU compute APIs the encoder can target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    OpenCl,
    Metal,
    Cuda,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BackendKind::OpenCl => "OpenCL",
            BackendKind::Metal => "Metal",
            BackendKind::Cuda => "CUDA",
        })
    }
}

/// A compute device reported by a backend.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub backend: BackendKind,
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub version: String,
    /// "GPU", "CPU" or "other".
    pub kind: &'static str,
    pub compute_units: u32,
    pub global_memory: u64,
}

#[derive(Debug, Clone)]
pub struct GpuError(pub String);

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

/// One candidate: integer predictor over a signal in the shared sample buffer. Layout matches the kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EvalJob {
    /// Index of the signal's first sample in the sample buffer.
    pub offset: u32,
    /// Block size.
    pub n: u32,
    pub order: u32,
    pub shift: u32,
    /// 1 when 32-bit arithmetic is exact for this predictor and signal (set by `new`).
    pub narrow: u32,
    pub coefs: [i32; 32],
}

impl EvalJob {
    /// Job for a predictor over a signal whose largest absolute sample is `peak`.
    pub fn new(offset: u32, n: u32, peak: u32, order: u32, shift: u32, coefs: [i32; 32]) -> Self {
        let coef_sum: u64 = coefs[..order as usize].iter().map(|c| c.unsigned_abs() as u64).sum();
        // Every partial sum is at most coef_sum * peak and the residual at most (coef_sum + 1) * peak.
        let narrow = ((coef_sum + 1) * peak as u64) < (1u64 << 31);
        Self { offset, n, order, shift, narrow: narrow as u32, coefs }
    }
}

/// Largest absolute sample of a signal (input of `EvalJob::new`).
pub fn peak(samples: &[i32]) -> u32 {
    samples.iter().fold(0u32, |m, &x| m.max(x.unsigned_abs()))
}

/// Result marker of a job whose residual does not fit in 32 bits.
pub const NOT_ENCODABLE: u64 = u64::MAX;

/// Partition order range and search policy (mirrors `flac_core::encoding::rice::PartitionSearch`).
#[derive(Clone, Copy, Debug)]
pub struct PartitionLimits {
    pub min_order: u32,
    pub max_order: u32,
    pub exact_all: bool,
}

/// A device that computes the exact residual-section size of predictor candidates.
pub trait Evaluator: Send {
    fn device(&self) -> &DeviceInfo;

    /// Exact residual-section size of every job (`NOT_ENCODABLE` if a residual leaves i32).
    fn evaluate(
        &mut self,
        samples: &[i32],
        jobs: &[EvalJob],
        limits: PartitionLimits,
        results: &mut Vec<u64>,
    ) -> Result<(), GpuError>;
}

/// Opens a device of a compiled backend (`index` from `list_devices` of that backend, or its default).
pub fn open(kind: BackendKind, index: Option<usize>) -> Result<Box<dyn Evaluator>, GpuError> {
    let _ = index;
    match kind {
        #[cfg(feature = "opencl")]
        BackendKind::OpenCl => Ok(Box::new(opencl::OpenClEvaluator::new(index)?)),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        BackendKind::Metal => Ok(Box::new(metal::MetalEvaluator::new(index)?)),
        other => Err(GpuError(format!("the {other} backend is not available in this build"))),
    }
}

/// Backends compiled into this binary.
pub fn compiled_backends() -> Vec<BackendKind> {
    let mut v = Vec::new();
    if cfg!(feature = "opencl") {
        v.push(BackendKind::OpenCl);
    }
    if cfg!(all(feature = "metal", target_vendor = "apple")) {
        v.push(BackendKind::Metal);
    }
    v
}

/// Devices of all compiled backends.
pub fn list_devices() -> Vec<DeviceInfo> {
    #[allow(unused_mut)]
    let mut v = Vec::new();
    #[cfg(feature = "opencl")]
    v.extend(opencl::list_devices());
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    v.extend(metal::list_devices());
    v
}
