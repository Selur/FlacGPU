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

/// Header of one candidate: integer predictor over a signal in the shared sample buffer, its coefficients in the
/// job list's coefficient stream. Layout matches `Job` in the kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EvalJob {
    /// Index of the signal's first sample in the sample buffer.
    pub offset: u32,
    /// Index of the first coefficient in the coefficient stream.
    pub coef_start: u32,
    /// Block size.
    pub n: u32,
    /// Order in bits 0..8, quantization shift in bits 8..16, bit 16 set when 32-bit arithmetic is exact.
    packed: u32,
}

impl EvalJob {
    pub fn order(&self) -> u32 {
        self.packed & 0xFF
    }

    pub fn shift(&self) -> u32 {
        (self.packed >> 8) & 0xFF
    }

    /// True when 32-bit arithmetic is exact for this predictor and signal.
    pub fn narrow(&self) -> bool {
        self.packed & (1 << 16) != 0
    }
}

/// The candidates of one evaluation: a 16-byte header per job and the coefficients of all jobs as 16-bit values,
/// each job's up to its order (FLAC coefficients have at most 15 bits).
#[derive(Clone, Debug, Default)]
pub struct JobList {
    jobs: Vec<EvalJob>,
    coefs: Vec<i16>,
}

impl JobList {
    pub fn clear(&mut self) {
        self.jobs.clear();
        self.coefs.clear();
    }

    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    pub fn jobs(&self) -> &[EvalJob] {
        &self.jobs
    }

    /// The coefficient stream (`EvalJob::coef_start` indexes it).
    pub fn coef_stream(&self) -> &[i16] {
        &self.coefs
    }

    /// Coefficients of job `i`.
    pub fn coefs(&self, i: usize) -> &[i16] {
        let job = &self.jobs[i];
        &self.coefs[job.coef_start as usize..(job.coef_start + job.order()) as usize]
    }

    /// Adds a predictor (`coefs.len()` is its order, at most 32) over the signal at `offset` of `n` samples whose
    /// largest absolute sample is `peak`.
    pub fn push(&mut self, offset: u32, n: u32, peak: u32, shift: u32, coefs: &[i32]) -> Result<(), GpuError> {
        if coefs.len() > 32 || shift > 0xFF {
            return Err(GpuError(format!("predictor order {} or shift {shift} out of range", coefs.len())));
        }
        let coef_start = u32::try_from(self.coefs.len()).map_err(|_| GpuError("job list too large".into()))?;
        for &c in coefs {
            let c = i16::try_from(c).map_err(|_| GpuError(format!("coefficient {c} does not fit 16 bits")))?;
            self.coefs.push(c);
        }
        let coef_sum: u64 = coefs.iter().map(|c| c.unsigned_abs() as u64).sum();
        // Every partial sum is at most coef_sum * peak and the residual at most (coef_sum + 1) * peak.
        let narrow = ((coef_sum + 1) * peak as u64) < (1u64 << 31);
        let packed = coefs.len() as u32 | shift << 8 | (narrow as u32) << 16;
        self.jobs.push(EvalJob { offset, coef_start, n, packed });
        Ok(())
    }

    /// Appends the jobs of `other`; its sample offsets must already refer to this list's sample buffer.
    pub fn append(&mut self, other: &JobList) -> Result<(), GpuError> {
        let base = u32::try_from(self.coefs.len()).map_err(|_| GpuError("job list too large".into()))?;
        base.checked_add(other.coefs.len() as u32).ok_or_else(|| GpuError("job list too large".into()))?;
        self.coefs.extend_from_slice(&other.coefs);
        self.jobs.extend(other.jobs.iter().map(|j| EvalJob { coef_start: j.coef_start + base, ..*j }));
        Ok(())
    }
}

/// Largest absolute sample of a signal (input of `JobList::push`).
/// Work-group size override for measurements: `FLACGPU_WORK_GROUP` = 32…1024, a power of two. The output does
/// not depend on it (integer reductions, ties broken by index).
#[cfg(any(feature = "opencl", feature = "metal"))]
pub(crate) fn work_group_override() -> Option<usize> {
    let v: usize = std::env::var("FLACGPU_WORK_GROUP").ok()?.parse().ok()?;
    (v.is_power_of_two() && (32..=1024).contains(&v)).then_some(v)
}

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

/// Most evaluations an `Evaluator` keeps in flight: while the device works on one, the next one is uploaded.
pub const MAX_IN_FLIGHT: usize = 2;

/// A device that computes the exact residual-section size of predictor candidates.
pub trait Evaluator: Send {
    fn device(&self) -> &DeviceInfo;

    /// Evaluations worth keeping in flight (at most `MAX_IN_FLIGHT`): 1 where an upload cannot overlap the
    /// device's work or the backend does not report kernel times.
    fn in_flight(&self) -> usize {
        MAX_IN_FLIGHT
    }

    /// Starts evaluating every job (at most `in_flight()` evaluations may be outstanding). The inputs are copied
    /// to the device before this returns; the results come from `collect`, in submission order.
    fn submit(&mut self, samples: &[i32], jobs: &JobList, limits: PartitionLimits) -> Result<(), GpuError>;

    /// True when the oldest outstanding evaluation has finished (`collect` will not wait).
    fn ready(&mut self) -> bool;

    /// Waits for the oldest outstanding evaluation and stores the exact residual-section size of each of its jobs
    /// (`NOT_ENCODABLE` if a residual leaves i32) in `results`. Returns the device time of its kernels when the
    /// backend measures it.
    fn collect(&mut self, results: &mut Vec<u64>) -> Result<Option<std::time::Duration>, GpuError>;

    /// `submit` followed by `collect`.
    fn evaluate(
        &mut self,
        samples: &[i32],
        jobs: &JobList,
        limits: PartitionLimits,
        results: &mut Vec<u64>,
    ) -> Result<(), GpuError> {
        self.submit(samples, jobs, limits)?;
        self.collect(results).map(|_| ())
    }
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
