//! OpenCL backend: device discovery and exact candidate evaluation (`kernels/opencl/evaluate.cl`).
//!
//! The OpenCL library is loaded at runtime, so binaries run on systems without OpenCL.

use std::ptr;

use std::collections::VecDeque;

use opencl3::command_queue::{CL_QUEUE_PROFILING_ENABLE, CommandQueue};
use opencl3::context::Context;
use opencl3::device::{CL_DEVICE_TYPE_ALL, CL_DEVICE_TYPE_CPU, CL_DEVICE_TYPE_GPU, Device};
use opencl3::event::{CL_COMPLETE, Event};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_MEM_WRITE_ONLY};
use opencl3::platform::get_platforms;
use opencl3::program::Program;
use opencl3::types::{CL_BLOCKING, cl_uint};

use crate::{BackendKind, DeviceInfo, EvalJob, GpuError, JobList, MAX_IN_FLIGHT, PartitionLimits};

const ENTRY: &str = include_str!("../kernels/opencl/evaluate.cl");

/// Kernel source: OpenCL prelude, the shared algorithm, OpenCL entry point.
fn source(work_group: usize) -> String {
    format!("#define WG {work_group}\n{}", ENTRY.replace("#include_body", crate::EVALUATE_BODY))
}

/// Upper bound for the per-launch scratch buffer (folded residuals of the work-groups in flight). A larger buffer
/// only raises the memory the driver commits on the host; launches of this size keep the device busy.
const SCRATCH_BUDGET: u64 = 64 << 20;

/// In-order command queue with profiling (kernel times for the scheduler). OpenCL 1.2 platforms (Apple) lack the
/// 2.0 queue function; they get the 1.2 one.
fn new_queue(context: &Context) -> Result<CommandQueue, GpuError> {
    #[allow(deprecated)]
    CommandQueue::create_default_with_properties(context, CL_QUEUE_PROFILING_ENABLE, 0)
        .or_else(|_| CommandQueue::create_default(context, CL_QUEUE_PROFILING_ENABLE))
        .map_err(err("creating queue"))
}

fn err(context: &str) -> impl Fn(opencl3::error_codes::ClError) -> GpuError + '_ {
    move |e| GpuError(format!("{context}: {e}"))
}

/// All OpenCL devices in platform order, paired with their descriptions.
fn enumerate() -> Vec<(Device, DeviceInfo)> {
    let Ok(platforms) = get_platforms() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for platform in platforms {
        let platform_name = platform.name().unwrap_or_default();
        for id in platform.get_devices(CL_DEVICE_TYPE_ALL).unwrap_or_default() {
            let device = Device::new(id);
            let kind = match device.dev_type().unwrap_or(0) {
                t if t & CL_DEVICE_TYPE_GPU != 0 => "GPU",
                t if t & CL_DEVICE_TYPE_CPU != 0 => "CPU",
                _ => "other",
            };
            let info = DeviceInfo {
                backend: BackendKind::OpenCl,
                index: out.len(),
                name: device.name().unwrap_or_default().trim().to_string(),
                vendor: format!("{} ({platform_name})", device.vendor().unwrap_or_default().trim()),
                version: device.version().unwrap_or_default().trim().to_string(),
                kind,
                compute_units: device.max_compute_units().unwrap_or(0),
                global_memory: device.global_mem_size().unwrap_or(0),
            };
            out.push((device, info));
        }
    }
    out
}

pub fn list_devices() -> Vec<DeviceInfo> {
    enumerate().into_iter().map(|(_, info)| info).collect()
}

/// Growable device buffer that keeps its allocation between batches.
struct Grow<T> {
    buffer: Option<Buffer<T>>,
    capacity: usize,
    flags: u64,
}

impl<T> Grow<T> {
    fn new(flags: u64) -> Self {
        Self { buffer: None, capacity: 0, flags }
    }

    fn ensure(&mut self, context: &Context, count: usize) -> Result<&mut Buffer<T>, GpuError> {
        if self.buffer.is_none() || self.capacity < count {
            let count = count.max(1).next_power_of_two();
            // SAFETY: no host pointer is passed; the buffer is only accessed through the queue.
            let buffer = unsafe { Buffer::<T>::create(context, self.flags, count, ptr::null_mut()) }
                .map_err(err("allocating device buffer"))?;
            self.buffer = Some(buffer);
            self.capacity = count;
        }
        Ok(self.buffer.as_mut().unwrap())
    }
}

/// Device buffers, queue and host result buffer of one evaluation in flight.
struct Slot {
    queue: Option<CommandQueue>,
    samples: Grow<i32>,
    jobs: Grow<EvalJob>,
    coefs: Grow<i16>,
    scratch: Grow<u32>,
    results: Grow<u64>,
    /// Jobs of the outstanding evaluation.
    count: usize,
    /// Its first and last kernel (None for an empty evaluation).
    first: Option<Event>,
    done: Option<Event>,
}

impl Slot {
    fn new() -> Self {
        Self {
            queue: None,
            samples: Grow::new(CL_MEM_READ_ONLY),
            jobs: Grow::new(CL_MEM_READ_ONLY),
            coefs: Grow::new(CL_MEM_READ_ONLY),
            scratch: Grow::new(CL_MEM_READ_WRITE),
            results: Grow::new(CL_MEM_WRITE_ONLY),
            count: 0,
            first: None,
            done: None,
        }
    }
}

/// Evaluates predictor candidates on one OpenCL device, two evaluations in flight on separate queues: the upload
/// of one overlaps the kernels of the other.
pub struct OpenClEvaluator {
    info: DeviceInfo,
    context: Context,
    kernel: Kernel,
    work_group: usize,
    max_alloc: u64,
    slots: Vec<Slot>,
    /// Slots with an outstanding evaluation, oldest first.
    pending: VecDeque<usize>,
    /// Device-clock end of the last collected evaluation's kernels.
    last_end: Option<u64>,
}

impl OpenClEvaluator {
    /// Opens `index` from `list_devices`, or the first GPU.
    pub fn new(index: Option<usize>) -> Result<Self, GpuError> {
        let mut devices = enumerate();
        if devices.is_empty() {
            return Err(GpuError("no OpenCL device found (is an OpenCL runtime installed?)".into()));
        }
        let pos = match index {
            Some(i) if i < devices.len() => i,
            Some(i) => return Err(GpuError(format!("OpenCL device {i} not found (see --list-devices)"))),
            // The GPU with the most compute units; integrated GPUs lose against discrete ones.
            None => devices
                .iter()
                .enumerate()
                .filter(|(_, (_, info))| info.kind == "GPU")
                .max_by_key(|(i, (_, info))| (info.compute_units, std::cmp::Reverse(*i)))
                .map(|(i, _)| i)
                .ok_or_else(|| GpuError("no OpenCL GPU found (choose a device with --gpu-device)".into()))?,
        };
        let (device, info) = devices.swap_remove(pos);
        if !device.compiler_available().unwrap_or(false) {
            return Err(GpuError(format!("{} has no OpenCL compiler", info.name)));
        }
        let max_wg = device.max_work_group_size().map_err(err("querying device"))?;
        let work_group = if let Some(wg) = crate::work_group_override().filter(|&w| w <= max_wg) {
            wg
        } else if max_wg >= 256 {
            256
        } else if max_wg >= 128 {
            128
        } else {
            64
        };
        let max_alloc = device.max_mem_alloc_size().map_err(err("querying device"))?;
        let context = Context::from_device(&device).map_err(err("creating context"))?;
        // NVIDIA: warp shuffles via inline PTX for the per-order sums (2026-12-11: -12 % kernel time at level 8 on an
        // RTX 4080, same results); any driver that rejects them gets the portable kernel.
        let nvidia = info.vendor.to_ascii_uppercase().contains("NVIDIA");
        let build = |options: &str| Program::create_and_build_from_source(&context, &source(work_group), options);
        let program = match nvidia.then(|| build("-cl-std=CL1.2 -DNVIDIA_SHUFFLE")) {
            Some(Ok(program)) => program,
            _ => build("-cl-std=CL1.2")
                .map_err(|log| GpuError(format!("building OpenCL program on {}: {log}", info.name)))?,
        };
        let kernel = Kernel::create(&program, "evaluate").map_err(err("creating kernel"))?;
        Ok(Self {
            info,
            context,
            kernel,
            work_group,
            max_alloc,
            slots: (0..MAX_IN_FLIGHT).map(|_| Slot::new()).collect(),
            pending: VecDeque::new(),
            last_end: None,
        })
    }
}

impl crate::Evaluator for OpenClEvaluator {
    fn device(&self) -> &DeviceInfo {
        &self.info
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
        slot.count = jobs.len();
        slot.first = None;
        slot.done = None;
        if jobs.is_empty() {
            self.pending.push_back(index);
            return Ok(());
        }
        let stride = jobs.iter().map(|j| j.n as usize).max().unwrap();
        let budget = SCRATCH_BUDGET.min(self.max_alloc / 2).max(stride as u64 * 4);
        let per_launch = ((budget / (stride as u64 * 4)) as usize).clamp(1, jobs.len());

        // A fresh queue per batch: on an AMD RDNA2 driver (AMD-APP 3652.0) a reused queue intermittently produced
        // wrong results from the second batch on, while a new queue was always exact. Creating one is cheap.
        let queue = new_queue(&self.context)?;
        // Blocking uploads: the caller's slices may change once this returns. The other slot's kernels keep
        // running on their own queue meanwhile.
        let samples_buf = slot.samples.ensure(&self.context, samples.len())?;
        // SAFETY: blocking writes of slices that live for the call.
        unsafe { queue.enqueue_write_buffer(samples_buf, CL_BLOCKING, 0, samples, &[]) }
            .map_err(err("uploading samples"))?;
        let jobs_buf = slot.jobs.ensure(&self.context, jobs.len())?;
        unsafe { queue.enqueue_write_buffer(jobs_buf, CL_BLOCKING, 0, jobs, &[]) }.map_err(err("uploading jobs"))?;
        let coefs_buf = slot.coefs.ensure(&self.context, coefs.len())?;
        if !coefs.is_empty() {
            unsafe { queue.enqueue_write_buffer(coefs_buf, CL_BLOCKING, 0, coefs, &[]) }
                .map_err(err("uploading coefficients"))?;
        }
        slot.scratch.ensure(&self.context, per_launch * stride)?;
        slot.results.ensure(&self.context, jobs.len())?;

        let (samples_buf, jobs_buf) = (slot.samples.buffer.as_ref().unwrap(), slot.jobs.buffer.as_ref().unwrap());
        let coefs_buf = slot.coefs.buffer.as_ref().unwrap();
        let (scratch_buf, results_buf) = (slot.scratch.buffer.as_ref().unwrap(), slot.results.buffer.as_ref().unwrap());
        let (min_po, max_po, exact) =
            (limits.min_order as cl_uint, limits.max_order as cl_uint, limits.exact_all as cl_uint);
        let stride_arg = stride as cl_uint;
        let mut first = 0usize;
        let mut last = None;
        while first < jobs.len() {
            let count = per_launch.min(jobs.len() - first);
            let first_arg = first as cl_uint;
            // SAFETY: argument types match the kernel signature; buffers are large enough for `count` groups.
            let event = unsafe {
                ExecuteKernel::new(&self.kernel)
                    .set_arg(samples_buf)
                    .set_arg(jobs_buf)
                    .set_arg(coefs_buf)
                    .set_arg(scratch_buf)
                    .set_arg(results_buf)
                    .set_arg(&first_arg)
                    .set_arg(&stride_arg)
                    .set_arg(&min_po)
                    .set_arg(&max_po)
                    .set_arg(&exact)
                    .set_global_work_size(count * self.work_group)
                    .set_local_work_size(self.work_group)
                    .enqueue_nd_range(&queue)
            }
            .map_err(err("launching kernel"))?;
            if slot.first.is_none() {
                slot.first = Some(event);
            } else {
                last = Some(event);
            }
            first += count;
        }
        // The results are read in `collect`: a non-blocking read into pageable memory would wait for the kernels
        // here on some drivers (NVIDIA).
        queue.flush().map_err(err("submitting"))?;
        // One launch: its event is both the first and the last.
        slot.done = match last {
            Some(event) => Some(event),
            None => slot.first.take(),
        };
        slot.queue = Some(queue);
        self.pending.push_back(index);
        Ok(())
    }

    fn ready(&mut self) -> bool {
        let Some(&index) = self.pending.front() else {
            return true;
        };
        match &self.slots[index].done {
            None => true,
            // Errors count as finished: `collect` reports them.
            // The queue is in order: the last kernel's end is the evaluation's end.
            Some(event) => event.command_execution_status().map_or(true, |s| s.0 == CL_COMPLETE || s.0 < 0),
        }
    }

    fn collect(&mut self, results: &mut Vec<u64>) -> Result<Option<std::time::Duration>, GpuError> {
        let index = self.pending.pop_front().ok_or_else(|| GpuError("no evaluation in flight".into()))?;
        let slot = &mut self.slots[index];
        results.clear();
        results.resize(slot.count, 0);
        let (first, Some(last)) = (slot.first.take(), slot.done.take()) else {
            return Ok(None);
        };
        let (queue, buffer) = (slot.queue.as_ref().unwrap(), slot.results.buffer.as_ref().unwrap());
        // SAFETY: `results` has `count` elements of the buffer's type; the blocking read follows the kernels.
        unsafe { queue.enqueue_read_buffer(buffer, CL_BLOCKING, 0, results.as_mut_slice(), &[]) }
            .map_err(err("reading results"))?;
        // Device busy time on the device clock: up to the last kernel's end, from the first kernel's start or the
        // previous evaluation's end, whichever is later (the kernels of two evaluations may overlap).
        let start = first.as_ref().unwrap_or(&last).profiling_command_start();
        Ok(match (start, last.profiling_command_end()) {
            (Ok(s), Ok(e)) if e >= s => {
                let from = self.last_end.map_or(s, |prev| s.max(prev)).min(e);
                self.last_end = Some(e);
                Some(std::time::Duration::from_nanos(e - from))
            }
            _ => None,
        })
    }
}
