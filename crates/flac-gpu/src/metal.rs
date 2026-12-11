//! Metal backend (macOS, Apple Silicon and Intel Macs): the shared evaluation kernel compiled from source at
//! run time (`kernels/metal/evaluate.metal` + `kernels/common/evaluate_body.h`).
//!
//! Buffers use shared storage: on Apple Silicon the CPU and GPU see the same memory, so uploads are plain
//! copies into the buffer and results are read in place.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};

use crate::{BackendKind, DeviceInfo, GpuError, JobList, MAX_IN_FLIGHT, PartitionLimits};

const ENTRY: &str = include_str!("../kernels/metal/evaluate.metal");
/// Upper bound for the per-dispatch scratch buffer (folded residuals of the threadgroups in flight).
const SCRATCH_BUDGET: usize = 256 << 20;

/// Kernel parameters, layout of `struct Params` in the Metal source.
#[repr(C)]
struct Params {
    first_job: u32,
    scratch_stride: u32,
    min_po: u32,
    max_po: u32,
    exact_all: u32,
}

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

fn all_devices() -> Vec<Device> {
    // The system default device is the one Metal recommends (the discrete GPU on dual-GPU Macs).
    MTLCreateSystemDefaultDevice().into_iter().collect()
}

fn describe(device: &ProtocolObject<dyn MTLDevice>, index: usize) -> DeviceInfo {
    DeviceInfo {
        backend: BackendKind::Metal,
        index,
        name: device.name().to_string(),
        vendor: "Apple".into(),
        version: if device.hasUnifiedMemory() { "unified memory".into() } else { "discrete memory".into() },
        kind: "GPU",
        compute_units: 0,
        global_memory: device.recommendedMaxWorkingSetSize(),
    }
}

pub fn list_devices() -> Vec<DeviceInfo> {
    all_devices().iter().enumerate().map(|(i, d)| describe(d, i)).collect()
}

/// Shared-storage buffer that keeps its allocation between batches.
struct Grow {
    buffer: Option<Buffer>,
    bytes: usize,
}

impl Grow {
    fn new() -> Self {
        Self { buffer: None, bytes: 0 }
    }

    fn ensure(&mut self, device: &ProtocolObject<dyn MTLDevice>, bytes: usize) -> Result<&Buffer, GpuError> {
        if self.buffer.is_none() || self.bytes < bytes {
            let bytes = bytes.max(16).next_power_of_two();
            let buffer = device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| GpuError(format!("allocating a {bytes}-byte Metal buffer failed")))?;
            self.buffer = Some(buffer);
            self.bytes = bytes;
        }
        Ok(self.buffer.as_ref().unwrap())
    }
}

/// Copies `data` to the start of a shared buffer.
fn upload<T: Copy>(buffer: &ProtocolObject<dyn MTLBuffer>, data: &[T]) {
    let bytes = std::mem::size_of_val(data);
    debug_assert!(bytes <= buffer.length());
    // SAFETY: the buffer is shared storage of at least `bytes` bytes and no command using it is in flight.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, buffer.contents().as_ptr() as *mut u8, bytes) };
}

/// Evaluates predictor candidates on the system's Metal device.
pub struct MetalEvaluator {
    info: DeviceInfo,
    device: Device,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    work_group: usize,
    slots: Vec<Slot>,
    /// Slots with an outstanding evaluation, oldest first.
    pending: VecDeque<usize>,
}

/// Buffers and command buffer of one evaluation in flight; while the GPU runs one slot, the other is filled.
struct Slot {
    samples: Grow,
    jobs: Grow,
    coefs: Grow,
    scratch: Grow,
    results: Grow,
    /// The committed command buffer (None for an empty evaluation) and the job count.
    command: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    jobs_count: usize,
}

impl Slot {
    fn new() -> Self {
        Self {
            samples: Grow::new(),
            jobs: Grow::new(),
            coefs: Grow::new(),
            scratch: Grow::new(),
            results: Grow::new(),
            command: None,
            jobs_count: 0,
        }
    }
}

// SAFETY: Metal devices, queues, pipelines and buffers are thread-safe objects; the evaluator is used by one
// thread at a time (it needs `&mut self`).
unsafe impl Send for MetalEvaluator {}

impl MetalEvaluator {
    /// Opens device `index` from `list_devices` (only the system default device is listed).
    pub fn new(index: Option<usize>) -> Result<Self, GpuError> {
        let mut devices = all_devices();
        let pos = index.unwrap_or(0);
        if pos >= devices.len() {
            return Err(GpuError(if devices.is_empty() {
                "no Metal device found".into()
            } else {
                format!("Metal device {pos} not found (see --list-devices)")
            }));
        }
        let device = devices.swap_remove(pos);
        let info = describe(&device, pos);
        let queue = device.newCommandQueue().ok_or_else(|| GpuError("creating a Metal command queue failed".into()))?;
        // 256 threads fit every Apple GPU; the pipeline reports its own limit, which is checked below.
        let work_group = crate::work_group_override().unwrap_or(256);
        let source = format!("#define WG {work_group}\n{}", ENTRY.replace("#include_body", crate::EVALUATE_BODY));
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(&source), None)
            .map_err(|e| GpuError(format!("compiling the Metal kernel on {}: {e}", info.name)))?;
        let function = library
            .newFunctionWithName(&NSString::from_str("evaluate"))
            .ok_or_else(|| GpuError("Metal kernel function missing".into()))?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| GpuError(format!("creating the Metal pipeline: {e}")))?;
        if pipeline.maxTotalThreadsPerThreadgroup() < work_group {
            return Err(GpuError(format!(
                "{} allows only {} threads per threadgroup",
                info.name,
                pipeline.maxTotalThreadsPerThreadgroup()
            )));
        }
        Ok(Self {
            info,
            device,
            queue,
            pipeline,
            work_group,
            slots: (0..MAX_IN_FLIGHT).map(|_| Slot::new()).collect(),
            pending: VecDeque::new(),
        })
    }
}

impl crate::Evaluator for MetalEvaluator {
    fn device(&self) -> &DeviceInfo {
        &self.info
    }

    /// One: uploads are CPU copies into shared memory, so a second evaluation in flight gains nothing, and
    /// without kernel times the scheduler measures the device by the evaluation's wall time.
    fn in_flight(&self) -> usize {
        1
    }

    fn submit(&mut self, samples: &[i32], list: &JobList, limits: PartitionLimits) -> Result<(), GpuError> {
        if self.pending.len() >= MAX_IN_FLIGHT {
            return Err(GpuError("too many evaluations in flight".into()));
        }
        if limits.max_order > 8 {
            return Err(GpuError("partition orders above 8 are not supported on the GPU".into()));
        }
        let index = (0..MAX_IN_FLIGHT).find(|i| !self.pending.contains(i)).expect("a free slot");
        let (jobs, coefs) = (list.jobs(), list.coef_stream());
        let slot = &mut self.slots[index];
        slot.command = None;
        slot.jobs_count = jobs.len();
        if jobs.is_empty() {
            self.pending.push_back(index);
            return Ok(());
        }
        let stride = jobs.iter().map(|j| j.n as usize).max().unwrap();
        let per_dispatch = (SCRATCH_BUDGET.max(stride * 4) / (stride * 4)).clamp(1, jobs.len());

        // The slot is idle (its last command buffer was collected), so its buffers may be overwritten while the
        // GPU works on the other slot.
        upload(slot.samples.ensure(&self.device, std::mem::size_of_val(samples))?, samples);
        upload(slot.jobs.ensure(&self.device, std::mem::size_of_val(jobs))?, jobs);
        upload(slot.coefs.ensure(&self.device, std::mem::size_of_val(coefs))?, coefs);
        slot.scratch.ensure(&self.device, per_dispatch * stride * 4)?;
        slot.results.ensure(&self.device, jobs.len() * 8)?;
        let buffers = [&slot.samples, &slot.jobs, &slot.scratch, &slot.results].map(|g| g.buffer.as_ref().unwrap());
        let coefs_buffer = slot.coefs.buffer.as_ref().unwrap();

        let command = self.queue.commandBuffer().ok_or_else(|| GpuError("creating a command buffer failed".into()))?;
        let mut first = 0usize;
        while first < jobs.len() {
            let count = per_dispatch.min(jobs.len() - first);
            let params = Params {
                first_job: first as u32,
                scratch_stride: stride as u32,
                min_po: limits.min_order,
                max_po: limits.max_order,
                exact_all: limits.exact_all as u32,
            };
            let encoder =
                command.computeCommandEncoder().ok_or_else(|| GpuError("creating a compute encoder failed".into()))?;
            encoder.setComputePipelineState(&self.pipeline);
            // SAFETY: buffer indices and types match the kernel signature; the buffers live until completion.
            unsafe {
                for (i, b) in buffers.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(b), 0, i);
                }
                let ptr = NonNull::from(&params).cast::<c_void>();
                encoder.setBytes_length_atIndex(ptr, std::mem::size_of::<Params>(), 4);
                encoder.setBuffer_offset_atIndex(Some(coefs_buffer), 0, 5);
            }
            let groups = MTLSize { width: count, height: 1, depth: 1 };
            let threads = MTLSize { width: self.work_group, height: 1, depth: 1 };
            encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
            encoder.endEncoding();
            first += count;
        }
        command.commit();
        slot.command = Some(command);
        self.pending.push_back(index);
        Ok(())
    }

    fn ready(&mut self) -> bool {
        let Some(&index) = self.pending.front() else {
            return true;
        };
        match &self.slots[index].command {
            None => true,
            Some(command) => {
                matches!(command.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
            }
        }
    }

    fn collect(&mut self, results: &mut Vec<u64>) -> Result<Option<std::time::Duration>, GpuError> {
        let index = self.pending.pop_front().ok_or_else(|| GpuError("no evaluation in flight".into()))?;
        let slot = &mut self.slots[index];
        results.clear();
        results.resize(slot.jobs_count, 0);
        let Some(command) = slot.command.take() else {
            return Ok(None);
        };
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            let reason = command.error().map(|e| e.to_string()).unwrap_or_else(|| "unknown error".into());
            return Err(GpuError(format!("Metal command buffer failed: {reason}")));
        }
        let out = slot.results.buffer.as_ref().unwrap();
        // SAFETY: the command buffer completed; the shared buffer holds `jobs_count` results.
        unsafe {
            std::ptr::copy_nonoverlapping(out.contents().as_ptr() as *const u64, results.as_mut_ptr(), slot.jobs_count);
        }
        Ok(None)
    }
}

impl Drop for MetalEvaluator {
    /// Waits for command buffers still running on the slots' buffers.
    fn drop(&mut self) {
        for slot in &mut self.slots {
            if let Some(command) = slot.command.take() {
                command.waitUntilCompleted();
            }
        }
    }
}
