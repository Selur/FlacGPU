//! Batch pipeline: read PCM, encode frames in parallel, write them in order, finalize metadata.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use crate::md5fast::Md5;
#[cfg(feature = "gpu")]
use flac_core::encoding::frame::FramePlan;
#[cfg(feature = "gpu")]
use flac_core::encoding::frame::SplitPlan;
use flac_core::encoding::frame::{FrameFormat, split_depth};
use flac_core::format::metadata::default_channel_mask;
use flac_core::stream::{StreamParams, StreamWriter};
use flac_core::{EncoderConfig, FrameEncoder};
use flac_io::{PcmFormat, PcmSource};
use rayon::prelude::*;

use crate::configuration::Backend;
use crate::{EncodeOptions, Error, Result};

/// Smallest OpenCL GPU `--backend auto` uses; integrated GPUs are slower than the CPU kernels.
#[cfg(feature = "gpu")]
const AUTO_GPU_MIN_COMPUTE_UNITS: u32 = 16;

/// GPU for `--backend auto`: Metal where compiled in (Apple GPUs), else an OpenCL GPU with enough compute units.
#[cfg(feature = "gpu")]
fn open_auto_gpu(device: Option<usize>) -> Option<Box<dyn flac_gpu::Evaluator>> {
    use flac_gpu::BackendKind;
    if flac_gpu::compiled_backends().contains(&BackendKind::Metal) {
        if let Ok(gpu) = flac_gpu::open(BackendKind::Metal, device) {
            return Some(gpu);
        }
    }
    flac_gpu::open(BackendKind::OpenCl, device).ok().filter(|g| g.device().compute_units >= AUTO_GPU_MIN_COMPUTE_UNITS)
}
/// Seek point spacing in seconds.
const SEEK_INTERVAL_SECONDS: u64 = 10;
/// Frames per batch and thread; batches amortize scheduling and keep all threads busy.
const FRAMES_PER_THREAD: usize = 8;

pub enum Output {
    /// Written to a temporary file next to the target, then renamed.
    File {
        path: PathBuf,
        overwrite: bool,
    },
    Stdout,
    /// Encoded and discarded (`-o nul`, `-o /dev/null`): for timing and checks.
    Discard,
}

#[derive(Clone, Debug)]
pub struct EncodeStats {
    pub samples: u64,
    pub frames: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub elapsed: Duration,
    pub format: PcmFormat,
    /// Where candidates were evaluated, e.g. "CPU (avx512)" or "OpenCL: <device>".
    pub engine: String,
}

/// Progress callback: (samples done, total samples if known).
pub type Progress<'a> = &'a mut dyn FnMut(u64, Option<u64>);

/// A GPU kept open between encodes of several inputs: the first encode that opens one leaves it here when it is
/// done, the next one takes it instead of opening the device again (about 0.2 s each). Also remembers that `auto`
/// found no usable GPU. Use one cache per set of options; clones share the same device.
#[derive(Clone, Default)]
pub struct GpuCache(#[cfg_attr(not(feature = "gpu"), allow(dead_code))] std::sync::Arc<Mutex<CachedGpu>>);

#[derive(Default)]
enum CachedGpu {
    #[default]
    Unknown,
    /// `auto` found no usable GPU.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    Unavailable,
    #[cfg(feature = "gpu")]
    Open(Box<dyn flac_gpu::Evaluator>),
}

impl GpuCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(feature = "gpu")]
    fn take(&self) -> Option<Box<dyn flac_gpu::Evaluator>> {
        let mut slot = self.0.lock().expect("GPU cache lock");
        match std::mem::take(&mut *slot) {
            CachedGpu::Open(gpu) => Some(gpu),
            other => {
                *slot = other;
                None
            }
        }
    }

    #[cfg(feature = "gpu")]
    fn put(&self, gpu: Box<dyn flac_gpu::Evaluator>) {
        *self.0.lock().expect("GPU cache lock") = CachedGpu::Open(gpu);
    }

    #[cfg(feature = "gpu")]
    fn mark_unavailable(&self) {
        *self.0.lock().expect("GPU cache lock") = CachedGpu::Unavailable;
    }

    #[cfg(feature = "gpu")]
    fn holds_gpu(&self) -> bool {
        matches!(*self.0.lock().expect("GPU cache lock"), CachedGpu::Open(_))
    }

    #[cfg(feature = "gpu")]
    fn known_unavailable(&self) -> bool {
        matches!(*self.0.lock().expect("GPU cache lock"), CachedGpu::Unavailable)
    }
}

pub fn encode(
    source: Box<dyn PcmSource>,
    output: Output,
    opts: &EncodeOptions,
    progress: Progress,
) -> Result<EncodeStats> {
    encode_with_gpu_cache(source, output, opts, progress, None)
}

/// `encode`, taking an open GPU from `cache` (and leaving it there afterwards) when one is given.
pub fn encode_with_gpu_cache(
    mut source: Box<dyn PcmSource>,
    output: Output,
    opts: &EncodeOptions,
    progress: Progress,
    cache: Option<&GpuCache>,
) -> Result<EncodeStats> {
    let start = Instant::now();
    let format = source.format();
    let cfg = opts.encoder_config(format.sample_rate)?;
    let backend = opts.resolve_backend()?;
    let total = source.total_samples();
    let seekable = matches!(output, Output::File { .. });
    let mut comments = Vec::new();
    if format.channel_mask != 0 && format.channel_mask != default_channel_mask(format.channels) {
        comments.push(format!("WAVEFORMATEXTENSIBLE_CHANNEL_MASK={:#06x}", format.channel_mask));
    }
    let mut extra_blocks = Vec::new();
    if opts.copy_tags {
        let metadata = source.metadata()?;
        comments.extend(metadata.comments);
        extra_blocks = metadata.blocks;
    }
    let expected_md5 = source.expected_md5();
    let params = StreamParams {
        sample_rate: format.sample_rate,
        channels: format.channels,
        bits_per_sample: format.bits_per_sample,
        block_size: cfg.block_size as u32,
        min_block_size: (cfg.block_size >> split_depth(&cfg, cfg.block_size)) as u32,
        total_samples: total,
        seek_interval: (opts.seek_table && seekable).then_some(SEEK_INTERVAL_SECONDS * format.sample_rate as u64),
        padding: opts.padding,
        vendor: format!("FlacGPU {}", env!("CARGO_PKG_VERSION")),
        comments,
        extra_blocks,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.thread_count())
        .build()
        .map_err(|e| Error::Config(format!("thread pool: {e}")))?;
    let kernels = opts.kernels()?;
    let engine = Engine::open(backend, opts)?;
    let mut pipeline = Pipeline {
        cfg,
        kernels,
        format,
        md5: opts.md5.then(Md5::new),
        pool,
        engine,
        gpu_cache: cache.cloned(),
        usage: EngineUsage::default(),
        verify: opts.verify,
    };

    let (samples, frames, output_bytes) = match output {
        Output::Stdout => {
            let mut writer = StreamWriter::new(BufWriter::with_capacity(1 << 20, std::io::stdout()), &params)?;
            pipeline.run(source.as_mut(), &mut writer, total, progress)?;
            let (s, b) = (writer.samples_written(), writer.bytes_written());
            writer.finish()?;
            check_input_md5(pipeline.md5.take().map(|m| m.finalize()), expected_md5)?;
            (s, s.div_ceil(pipeline.cfg.block_size as u64), b)
        }
        Output::Discard => {
            let mut writer = StreamWriter::new(std::io::sink(), &params)?;
            pipeline.run(source.as_mut(), &mut writer, total, progress)?;
            let (s, b) = (writer.samples_written(), writer.bytes_written());
            writer.finish()?;
            check_input_md5(pipeline.md5.take().map(|m| m.finalize()), expected_md5)?;
            (s, s.div_ceil(pipeline.cfg.block_size as u64), b)
        }
        Output::File { path, overwrite } => {
            if !overwrite && path.exists() {
                return Err(Error::Config(format!("{} exists (use --force to replace it)", path.display())));
            }
            let dir =
                path.parent().filter(|p| !p.as_os_str().is_empty()).map(PathBuf::from).unwrap_or_else(|| ".".into());
            let tmp = dir.join(format!(".flacgpu-{}.tmp", std::process::id()));
            let result = (|| -> Result<(u64, u64, u64)> {
                let file = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
                let mut writer = StreamWriter::new(file, &params)?;
                pipeline.run(source.as_mut(), &mut writer, total, progress)?;
                let (s, b) = (writer.samples_written(), writer.bytes_written());
                let md5 = pipeline.md5.take().map(|m| m.finalize());
                check_input_md5(md5, expected_md5)?;
                let (file, _) = writer.finish_seekable(md5)?;
                let file = file.into_inner().map_err(|e| e.into_error())?;
                if opts.fsync {
                    file.sync_all()?;
                }
                Ok((s, s.div_ceil(pipeline.cfg.block_size as u64), b))
            })();
            match result {
                Ok(r) => {
                    // The temporary file must not stay behind when the target cannot be replaced.
                    let replaced = (|| -> std::io::Result<()> {
                        if overwrite && path.exists() {
                            fs::remove_file(&path)?;
                        }
                        fs::rename(&tmp, &path)
                    })();
                    if let Err(e) = replaced {
                        let _ = fs::remove_file(&tmp);
                        return Err(e.into());
                    }
                    r
                }
                Err(e) => {
                    let _ = fs::remove_file(&tmp);
                    return Err(e);
                }
            }
        }
    };
    Ok(EncodeStats {
        samples,
        frames,
        input_bytes: samples * format.channels as u64 * format.md5_bytes() as u64,
        output_bytes,
        elapsed: start.elapsed(),
        format,
        engine: pipeline.usage.describe(kernels),
    })
}

struct Pipeline {
    cfg: EncoderConfig,
    kernels: &'static dyn flac_core::DspKernels,
    format: PcmFormat,
    md5: Option<Md5>,
    pool: rayon::ThreadPool,
    engine: Engine,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    gpu_cache: Option<GpuCache>,
    usage: EngineUsage,
    verify: bool,
}

/// Which paths encoded how many frames (for the summary line).
#[derive(Default)]
struct EngineUsage {
    cpu_frames: u64,
    gpu_frames: u64,
    gpu_name: Option<String>,
}

impl EngineUsage {
    fn describe(&self, kernels: &dyn flac_core::DspKernels) -> String {
        let cpu = format!("CPU ({})", kernels.name());
        match &self.gpu_name {
            Some(gpu) if self.cpu_frames == 0 => format!("{gpu} + {cpu}"),
            Some(gpu) if self.gpu_frames > 0 => {
                format!("{cpu} {} frames, {gpu} {} frames", self.cpu_frames, self.gpu_frames)
            }
            _ => cpu,
        }
    }
}

/// Where predictor candidates are evaluated.
enum Engine {
    /// Search and evaluation on the CPU threads.
    Cpu,
    /// Analysis on the CPU, exact candidate evaluation on a GPU for every batch. The device (backend, index) is
    /// opened by the GPU thread while the first batches are read and analysed.
    #[cfg(feature = "gpu")]
    Gpu(flac_gpu::BackendKind, Option<usize>),
    /// Per batch the faster of CPU and GPU path by measurement. The GPU (OpenCL device index or the best
    /// GPU) is opened in the background once the projected CPU time justifies it.
    #[cfg(feature = "gpu")]
    Adaptive(Option<usize>),
}

impl Engine {
    fn open(backend: Backend, opts: &EncodeOptions) -> Result<Self> {
        match backend {
            Backend::Cpu => Ok(Engine::Cpu),
            Backend::Auto => Ok(Self::auto(opts)),
            #[cfg(feature = "gpu")]
            Backend::Gpu(kind) => Ok(Engine::Gpu(kind, opts.gpu_device)),
            #[cfg(not(feature = "gpu"))]
            Backend::Gpu(kind) => Err(Error::Config(format!("the {kind} backend is not available in this build"))),
        }
    }

    /// Automatic choice: CPU and, if a suitable GPU starts in the background, whichever path is faster.
    fn auto(opts: &EncodeOptions) -> Self {
        #[cfg(feature = "gpu")]
        {
            Engine::Adaptive(opts.gpu_device)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = opts;
            Engine::Cpu
        }
    }
}

/// Compares the MD5 of the PCM read with the one the input states (FLAC input); skipped without either.
fn check_input_md5(read: Option<[u8; 16]>, stated: Option<[u8; 16]>) -> Result<()> {
    match (read, stated) {
        (Some(read), Some(stated)) if read != stated => {
            Err(Error::Input(flac_io::IoError::Format("decoded input does not match the MD5 stored in it".into())))
        }
        _ => Ok(()),
    }
}

/// Signed little-endian bytes of `samples`, `width` bytes each, the representation FLAC's MD5 covers.
pub(crate) fn md5_input(samples: &[i32], width: usize, out: &mut Vec<u8>) {
    out.resize(samples.len() * width, 0);
    match width {
        1 => out.iter_mut().zip(samples).for_each(|(o, &s)| *o = s as u8),
        2 => out.chunks_exact_mut(2).zip(samples).for_each(|(o, &s)| o.copy_from_slice(&(s as i16).to_le_bytes())),
        3 => out.chunks_exact_mut(3).zip(samples).for_each(|(o, &s)| o.copy_from_slice(&s.to_le_bytes()[..3])),
        _ => out.chunks_exact_mut(4).zip(samples).for_each(|(o, &s)| o.copy_from_slice(&s.to_le_bytes())),
    }
}

/// Decodes an encoded frame and compares it with its input (`--verify`).
fn verify_frame(frame: &[u8], input: &[&[i32]], stream: flac_core::decode::StreamFormat, number: u64) -> Result<()> {
    let decoded = flac_core::decode::decode_frame(frame, stream)
        .map_err(|e| Error::Verify(format!("frame {number} does not decode: {e}")))?;
    if decoded.length != frame.len() || decoded.number != number {
        return Err(Error::Verify(format!("frame {number}: header or length mismatch")));
    }
    for (ch, (got, want)) in decoded.channels.iter().zip(input).enumerate() {
        if let Some(i) = got.iter().zip(want.iter()).position(|(a, b)| a != b) {
            return Err(Error::Verify(format!("frame {number}, channel {ch}, sample {i}: {} != {}", got[i], want[i])));
        }
    }
    Ok(())
}

/// The frames of one block: one frame, or with variable blocking the frames of its split.
#[derive(Default)]
struct BlockOut {
    bytes: Vec<u8>,
    /// `(samples, bytes)` of each frame in `bytes`.
    parts: Vec<(u32, usize)>,
}

impl BlockOut {
    fn clear(&mut self) {
        self.bytes.clear();
        self.parts.clear();
    }

    fn write<W: Write>(&self, writer: &mut StreamWriter<W>) -> Result<()> {
        let mut pos = 0;
        for &(samples, len) in &self.parts {
            writer.write_frame(&self.bytes[pos..pos + len], samples)?;
            pos += len;
        }
        Ok(())
    }

    /// `--verify`: decodes each frame and compares it with the block's input (`input` starts at sample `first`;
    /// `number` is the first frame's header number, `variable` whether further frames count samples).
    fn verify(
        &self,
        input: &[&[i32]],
        stream: flac_core::decode::StreamFormat,
        number: u64,
        variable: bool,
    ) -> Result<()> {
        let (mut pos, mut offset) = (0, 0usize);
        for (k, &(samples, len)) in self.parts.iter().enumerate() {
            let slices: Vec<&[i32]> = input.iter().map(|c| &c[offset..offset + samples as usize]).collect();
            let n = if variable { number + offset as u64 } else { number + k as u64 };
            verify_frame(&self.bytes[pos..pos + len], &slices, stream, n)?;
            pos += len;
            offset += samples as usize;
        }
        Ok(())
    }
}

/// The encoder's end of the writer thread: the frames of each batch go there in order, written while the next batch
/// is encoded, and their buffers come back for reuse.
struct FrameSink {
    to_writer: mpsc::SyncSender<(Vec<BlockOut>, usize)>,
    recycled: mpsc::Receiver<Vec<BlockOut>>,
    /// Samples written so far (for progress).
    written: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl FrameSink {
    /// A buffer for the next batch's frames: a returned one if available.
    fn buffer(&self) -> Vec<BlockOut> {
        self.recycled.try_recv().unwrap_or_default()
    }

    /// Queues `outputs[..count]` for writing, after everything sent before.
    fn send(&self, outputs: Vec<BlockOut>, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        // A closed channel means the writer failed; its own error is reported when it is joined.
        self.to_writer.send((outputs, count)).map_err(|_| Error::Io(std::io::Error::other("writer stopped")))
    }

    fn samples_written(&self) -> u64 {
        self.written.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Deinterleaved samples of one batch; buffers are recycled between the reader and the encoder.
#[derive(Default)]
struct Batch {
    channels: Vec<Vec<i32>>,
    samples: usize,
}

/// Batches in flight between reader and encoder (one being read, one queued, one being encoded).
const BATCHES_IN_FLIGHT: usize = 3;

impl Pipeline {
    /// Reads and deinterleaves on a reader thread and hashes on a second thread while the pool encodes the previous
    /// batch.
    ///
    /// MD5 is serial and the slowest step at low levels; on its own thread it overlaps with reading and encoding.
    fn run<W: Write + Send>(
        &mut self,
        source: &mut dyn PcmSource,
        writer: &mut StreamWriter<W>,
        total: Option<u64>,
        progress: Progress,
    ) -> Result<()> {
        let bs = self.cfg.block_size;
        let nch = self.format.channels as usize;
        let threads = self.pool.current_num_threads();
        let batch_frames = (threads * FRAMES_PER_THREAD).max(4);
        let md5_width = self.format.md5_bytes();
        let mut md5 = self.md5.take();

        let (to_encoder, from_reader) = mpsc::sync_channel::<Batch>(BATCHES_IN_FLIGHT - 1);
        let (to_reader, from_encoder) = mpsc::channel::<Batch>();
        for _ in 0..BATCHES_IN_FLIGHT {
            to_reader.send(Batch { channels: vec![Vec::new(); nch], samples: 0 }).expect("receiver alive");
        }

        let (read_result, encode_result) = std::thread::scope(|scope| {
            // Frames are written on their own thread while the next batch is encoded; at most two batches wait.
            let (to_writer, writer_in) = mpsc::sync_channel::<(Vec<BlockOut>, usize)>(2);
            let (writer_back, recycled) = mpsc::channel::<Vec<BlockOut>>();
            let written = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let written_by_writer = written.clone();
            let writer_thread = scope.spawn(move || -> Result<()> {
                for (outputs, count) in writer_in {
                    for out in &outputs[..count] {
                        out.write(writer)?;
                    }
                    written_by_writer.store(writer.samples_written(), std::sync::atomic::Ordering::Relaxed);
                    let _ = writer_back.send(outputs);
                }
                Ok(())
            });
            let sink = FrameSink { to_writer, recycled, written };
            // MD5 input bytes travel to the hasher and back for reuse.
            let (to_hasher, hasher_in) = mpsc::sync_channel::<Vec<u8>>(2);
            let (hash_back, hashed) = mpsc::channel::<Vec<u8>>();
            for _ in 0..3 {
                hash_back.send(Vec::new()).expect("receiver alive");
            }
            let hashing = md5.is_some();
            let hasher = scope.spawn(move || -> Option<Md5> {
                while let Ok(buf) = hasher_in.recv() {
                    if let Some(m) = md5.as_mut() {
                        m.update(&buf);
                    }
                    // The reader may be gone already; keep hashing what is queued.
                    let _ = hash_back.send(buf);
                }
                md5
            });
            let reader = scope.spawn(move || -> Result<()> {
                let mut interleaved = Vec::new();
                // The first batch is small so adaptive scheduling has a measurement early.
                let mut frames = threads.max(4);
                // Ends when the input ends or the encoder stops taking batches.
                while let Ok(mut batch) = from_encoder.recv() {
                    interleaved.clear();
                    let got = source.read(&mut interleaved, frames * bs)?;
                    frames = batch_frames;
                    if got == 0 {
                        break;
                    }
                    for (ch, buf) in batch.channels.iter_mut().enumerate() {
                        buf.clear();
                        buf.resize(got, 0);
                        for (o, f) in buf.iter_mut().zip(interleaved.chunks_exact(nch)) {
                            *o = f[ch];
                        }
                    }
                    batch.samples = got;
                    if hashing {
                        let mut bytes = hashed.recv().expect("hasher alive");
                        md5_input(&interleaved, md5_width, &mut bytes);
                        to_hasher.send(bytes).expect("hasher alive");
                    }
                    if to_encoder.send(batch).is_err() || got % bs != 0 {
                        break;
                    }
                }
                Ok(())
            });
            let encode_result = match std::mem::replace(&mut self.engine, Engine::Cpu) {
                Engine::Cpu => self.encode_batches(from_reader, to_reader, &sink, total, progress),
                #[cfg(feature = "gpu")]
                Engine::Gpu(kind, device) => self.encode_batches_gpu(
                    GpuSource::Fixed(kind, device),
                    from_reader,
                    to_reader,
                    &sink,
                    total,
                    progress,
                ),
                #[cfg(feature = "gpu")]
                Engine::Adaptive(device) => {
                    self.encode_batches_gpu(GpuSource::Lazy(device), from_reader, to_reader, &sink, total, progress)
                }
            };
            // Closing the channel ends the writer once everything queued is written; its error comes first.
            drop(sink);
            let write_result = writer_thread.join().expect("writer thread panicked");
            let encode_result = write_result.and(encode_result);
            let read_result = reader.join().expect("reader thread panicked");
            let md5 = hasher.join().expect("hasher thread panicked");
            (read_result.map(|()| md5), encode_result)
        });
        self.md5 = read_result?;
        encode_result
    }

    /// Encodes batches as they arrive and writes their frames in order.
    fn encode_batches(
        &mut self,
        batches: mpsc::Receiver<Batch>,
        recycle: mpsc::Sender<Batch>,
        sink: &FrameSink,
        total: Option<u64>,
        progress: Progress,
    ) -> Result<()> {
        let encoders = self.encoders();
        let mut frame_number = 0u64;
        for batch in batches {
            frame_number += self.encode_cpu_batch(&encoders, &batch, frame_number, sink)?;
            let _ = recycle.send(batch);
            progress(sink.samples_written(), total);
        }
        Ok(())
    }

    /// One encoder per pool thread keeps windows and scratch buffers for the whole run.
    fn encoders(&self) -> Vec<Mutex<FrameEncoder>> {
        (0..self.pool.current_num_threads())
            .map(|_| Mutex::new(FrameEncoder::new(self.cfg.clone(), self.kernels)))
            .collect()
    }

    /// Encodes one batch entirely on the CPU threads and writes it; returns its frame count.
    fn encode_cpu_batch(
        &mut self,
        encoders: &[Mutex<FrameEncoder>],
        batch: &Batch,
        first_frame: u64,
        sink: &FrameSink,
    ) -> Result<u64> {
        let bs = self.cfg.block_size;
        let got = batch.samples;
        let frames = got.div_ceil(bs);
        let mut outputs = sink.buffer();
        self.encode_cpu_frames(encoders, batch, 0, frames, first_frame, &mut outputs)?;
        sink.send(outputs, frames)?;
        self.usage.cpu_frames += frames as u64;
        Ok(frames as u64)
    }

    /// Encodes frames `from..from + count` of `batch` on the CPU threads into `outputs[..count]`; the first one
    /// gets frame number `first_number`.
    fn encode_cpu_frames(
        &self,
        encoders: &[Mutex<FrameEncoder>],
        batch: &Batch,
        from: usize,
        count: usize,
        first_number: u64,
        outputs: &mut Vec<BlockOut>,
    ) -> Result<()> {
        let bs = self.cfg.block_size;
        let frame_format = self.frame_format();
        let got = batch.samples;
        outputs.resize_with(count.max(outputs.len()), BlockOut::default);
        let channels = &batch.channels;
        let stream = self.stream_format();
        let verify = self.verify;
        let variable = self.cfg.variable_blocks > 0;
        self.pool.install(|| {
            outputs[..count].par_iter_mut().enumerate().try_for_each(|(i, out)| {
                let thread = rayon::current_thread_index().expect("inside the pool");
                let mut enc = encoders[thread].lock().expect("encoder lock");
                let s = (from + i) * bs;
                let e = (s + bs).min(got);
                let slices: Vec<&[i32]> = channels.iter().map(|c| &c[s..e]).collect();
                out.clear();
                // Every block before this one is full, so its first sample is its index times the block size.
                let number = if variable { (first_number + i as u64) * bs as u64 } else { first_number + i as u64 };
                if variable {
                    enc.encode_split(&slices, frame_format, number, &mut out.bytes, &mut out.parts);
                } else {
                    enc.encode(&slices, frame_format, number, &mut out.bytes);
                    out.parts.push(((e - s) as u32, out.bytes.len()));
                }
                if verify { out.verify(&slices, stream, number, variable) } else { Ok(()) }
            })
        })
    }

    /// GPU path: the CPU threads analyse batch k+1 and finish batch k-1 while a GPU thread evaluates every
    /// candidate of batch k in one submission. With a pending GPU (adaptive mode) batches go to the CPU path
    /// until the device is ready, and afterwards to whichever path measures faster.
    #[cfg(feature = "gpu")]
    fn encode_batches_gpu(
        &mut self,
        source: GpuSource,
        batches: mpsc::Receiver<Batch>,
        recycle: mpsc::Sender<Batch>,
        sink: &FrameSink,
        total: Option<u64>,
        progress: Progress,
    ) -> Result<()> {
        let limits = flac_gpu::PartitionLimits {
            min_order: self.cfg.min_partition_order,
            max_order: self.cfg.max_partition_order,
            exact_all: self.cfg.exact_partition_search,
        };
        let encoders = self.encoders();
        let mut policy = Policy::new(matches!(source, GpuSource::Lazy(_)));
        let mut timing = PhaseTiming::default();
        let mut source = Some(source);
        let total_frames = total.map(|t| t.div_ceil(self.cfg.block_size as u64));
        // Set by the main thread when its side of a GPU batch takes at least as long as the device's.
        let main_bound = std::sync::atomic::AtomicBool::new(false);
        let main_bound = &main_bound;
        std::thread::scope(|scope| {
            let (to_gpu, gpu_input) = mpsc::sync_channel::<GpuWork>(1);
            let (gpu_output, from_gpu) = mpsc::channel::<GpuWork>();
            // The GPU thread reports the opened device's name, or why none could be opened.
            let (ready_tx, ready_rx) = mpsc::channel::<std::result::Result<String, String>>();
            // A closed channel to or from the GPU thread: the reason it reported, if any.
            let gpu_stopped = |ready_rx: &mpsc::Receiver<std::result::Result<String, String>>| match ready_rx.try_recv()
            {
                Ok(Err(reason)) => Error::Gpu(reason),
                _ => Error::Gpu("GPU thread stopped".into()),
            };
            let mut worker = Some((gpu_input, gpu_output, ready_tx));
            // Opens the device (unless given) and evaluates work sets until the input channel closes.
            let cache = self.gpu_cache.clone();
            let mut start_gpu = |source: GpuSource| {
                let (gpu_input, gpu_output, ready_tx) = worker.take().expect("GPU thread starts once");
                let cache = cache.clone();
                scope.spawn(move || {
                    let adaptive = matches!(source, GpuSource::Lazy(_));
                    let gpu = match cache.as_ref().and_then(GpuCache::take) {
                        Some(gpu) => Ok(gpu),
                        None => match source {
                            GpuSource::Fixed(kind, device) => flac_gpu::open(kind, device).map_err(|e| e.0),
                            GpuSource::Lazy(device) => open_auto_gpu(device).ok_or_else(|| "no suitable GPU".into()),
                        },
                    };
                    if adaptive && gpu.is_err() {
                        if let Some(cache) = &cache {
                            cache.mark_unavailable();
                        }
                    }
                    let _ = ready_tx.send(match &gpu {
                        Ok(g) => Ok(format!("{}: {}", g.device().backend, g.device().name)),
                        Err(e) => Err(e.clone()),
                    });
                    let Ok(mut gpu) = gpu else {
                        return;
                    };
                    // Up to `device_slots` batches on the device, so the next upload overlaps the current
                    // kernels. With one batch outstanding the thread polls for new work or the batch's end: the
                    // main thread may wait for that result before it sends more.
                    let mut pending = std::collections::VecDeque::<InFlight>::new();
                    let device_slots = gpu.in_flight().clamp(1, flac_gpu::MAX_IN_FLIGHT);
                    let mut closed = false;
                    let mut last_done = Instant::now();
                    // A device that reported an error is not handed on to the next input.
                    let healthy = std::cell::Cell::new(true);
                    // Collects the oldest batch and sends it to the main thread; false once that is gone.
                    let mut finish_oldest =
                        |pending: &mut std::collections::VecDeque<InFlight>, gpu: &mut Box<dyn flac_gpu::Evaluator>| {
                            let Some(InFlight { mut work, start, upload, submitted }) = pending.pop_front() else {
                                return true;
                            };
                            let mut kernels = None;
                            if submitted {
                                match gpu.collect(&mut work.results) {
                                    Ok(time) => kernels = time,
                                    Err(e) => {
                                        healthy.set(false);
                                        work.error = Some(e.0);
                                    }
                                }
                            }
                            let now = Instant::now();
                            // Device time of the batch: with measured kernel time the longer of upload and kernels
                            // (each overlaps the neighbouring batch); otherwise from its submission or the previous
                            // batch's end, whichever is later, to its collection.
                            work.gpu_time = match kernels {
                                Some(kernels) => kernels.max(upload),
                                None => now - start.max(last_done),
                            };
                            last_done = now;
                            gpu_output.send(work).is_ok()
                        };
                    loop {
                        if !closed && pending.len() < device_slots {
                            let next = if pending.is_empty() {
                                gpu_input.recv().ok()
                            } else {
                                match gpu_input.recv_timeout(GPU_POLL) {
                                    Ok(work) => Some(work),
                                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                                        closed = true;
                                        None
                                    }
                                }
                            };
                            match next {
                                Some(mut work) => {
                                    // The main thread waits for the older batch right after sending this one. When
                                    // the CPU side is the bottleneck, the device is likely done with it: deliver it
                                    // before this upload instead of after.
                                    if !pending.is_empty()
                                        && main_bound.load(std::sync::atomic::Ordering::Relaxed)
                                        && !finish_oldest(&mut pending, &mut gpu)
                                    {
                                        break;
                                    }
                                    let start = Instant::now();
                                    let submitted = match gpu.submit(&work.samples, &work.jobs, limits) {
                                        Ok(()) => true,
                                        Err(e) => {
                                            healthy.set(false);
                                            work.error = Some(e.0);
                                            false
                                        }
                                    };
                                    let upload = start.elapsed();
                                    pending.push_back(InFlight { work, start, upload, submitted });
                                    continue;
                                }
                                None if pending.is_empty() => break,
                                None if !closed && pending.len() < device_slots && !gpu.ready() => {
                                    continue;
                                }
                                None => {}
                            }
                        }
                        if pending.is_empty() || !finish_oldest(&mut pending, &mut gpu) {
                            break;
                        }
                    }
                    // Collect what is still outstanding (the main thread stopped early), then keep the device for
                    // the next input if it is clean.
                    while let Some(InFlight { mut work, submitted, .. }) = pending.pop_front() {
                        if submitted && gpu.collect(&mut work.results).is_err() {
                            healthy.set(false);
                        }
                    }
                    if healthy.get() {
                        if let Some(cache) = &cache {
                            cache.put(gpu);
                        }
                    }
                });
            };
            if !policy.adaptive {
                // A fixed GPU opens on its thread while the first batches are read and analysed; they wait for it
                // in the channel.
                start_gpu(source.take().unwrap());
                policy.assume_gpu();
            }

            let mut spare = vec![GpuWork::default(), GpuWork::default()];
            // CPU-encoded tails of the GPU batches in flight, in batch order.
            let mut tails = std::collections::VecDeque::<Tail>::new();
            let mut spare_tails = Vec::<Tail>::new();
            let mut in_flight = 0usize;
            let mut frame_number = 0u64;
            let mut frames_done = 0u64;
            if policy.adaptive && self.gpu_cache.as_ref().is_some_and(GpuCache::known_unavailable) {
                // An earlier input found no usable GPU.
                source = None;
                policy.gpu_ready(None);
            }
            // An already open GPU costs nothing to start: use it from the first batch on.
            let cached_gpu = self.gpu_cache.as_ref().is_some_and(GpuCache::holds_gpu);
            for batch in batches {
                if source.is_some() && (cached_gpu || policy.should_start_gpu(frames_done, total_frames)) {
                    start_gpu(source.take().unwrap());
                }
                let batch_frames = batch.samples.div_ceil(self.cfg.block_size) as u64;
                if source.is_none() && policy.waiting_for_gpu() {
                    // A long CPU batch would outlast the GPU start-up: wait for the device instead.
                    let ready = if policy.projected_cpu_seconds(batch_frames) >= AUTO_GPU_MIN_SECONDS {
                        ready_rx.recv().ok()
                    } else {
                        ready_rx.try_recv().ok()
                    };
                    if let Some(ready) = ready {
                        policy.gpu_ready(ready.ok());
                    }
                }
                frames_done += batch_frames;
                if policy.use_gpu() {
                    let mut work = spare.pop().expect("a work set is free");
                    // Adaptive mode: the last frames of a GPU-bound batch are encoded on the CPU meanwhile.
                    let tail = policy.cpu_tail(batch_frames as usize, self.pool.current_num_threads());
                    let gpu_frames = batch_frames as usize - tail;
                    let t0 = Instant::now();
                    self.analyze_batch(&encoders, &batch, frame_number, gpu_frames, &mut work);
                    let t1 = Instant::now();
                    // Exact copies of candidates are common only with the widest precision search (level 11: about a fifth;
                    // levels 7..=10: 0-5 %), so only there is it worth hashing them.
                    let merge_copies = self.cfg.precision_search >= 3;
                    self.pool.install(|| work.gather(merge_copies))?;
                    timing.phases[0] += t1 - t0;
                    timing.phases[1] += t1.elapsed();
                    work.host_time = t0.elapsed();
                    let tail_number = frame_number + gpu_frames as u64;
                    frame_number += batch_frames;
                    to_gpu.send(work).map_err(|_| gpu_stopped(&ready_rx))?;
                    let mut t = spare_tails.pop().unwrap_or_default();
                    (t.from, t.count, t.samples) = (gpu_frames, tail, batch.samples);
                    if tail > 0 {
                        if t.outputs.is_empty() {
                            t.outputs = sink.buffer();
                        }
                        let start = Instant::now();
                        self.encode_cpu_frames(&encoders, &batch, gpu_frames, tail, tail_number, &mut t.outputs)?;
                        // Fewer frames than threads take as long as one round of all threads: count it as
                        // such, so the rate stays the one of a full pool.
                        policy.record_cpu(tail.max(self.pool.current_num_threads()) as u64, start.elapsed());
                        self.usage.cpu_frames += tail as u64;
                    }
                    tails.push_back(t);
                    let _ = recycle.send(batch);
                    in_flight += 1;
                    if in_flight == 2 {
                        let done = from_gpu.recv().map_err(|_| gpu_stopped(&ready_rx))?;
                        in_flight -= 1;
                        self.finish_batch(&encoders, &done, sink, &mut timing, &mut policy)?;
                        let mut t = tails.pop_front().expect("a tail per GPU batch");
                        self.write_tail(&mut t, sink)?;
                        spare_tails.push(t);
                        main_bound.store(policy.host_bound(), std::sync::atomic::Ordering::Relaxed);
                        progress(sink.samples_written(), total);
                        spare.push(done);
                    }
                } else {
                    // Earlier GPU batches go first.
                    while in_flight > 0 {
                        let done = from_gpu.recv().map_err(|_| gpu_stopped(&ready_rx))?;
                        in_flight -= 1;
                        self.finish_batch(&encoders, &done, sink, &mut timing, &mut policy)?;
                        let mut t = tails.pop_front().expect("a tail per GPU batch");
                        self.write_tail(&mut t, sink)?;
                        spare_tails.push(t);
                        spare.push(done);
                    }
                    let start = Instant::now();
                    frame_number += self.encode_cpu_batch(&encoders, &batch, frame_number, sink)?;
                    let _ = recycle.send(batch);
                    progress(sink.samples_written(), total);
                    policy.record_cpu(batch_frames, start.elapsed());
                }
            }
            drop(to_gpu);
            if !policy.adaptive {
                // The fixed GPU's name (reported before it took any work), or why it could not be opened.
                match ready_rx.recv() {
                    Ok(Ok(name)) => policy.gpu_name = Some(name),
                    Ok(Err(reason)) => return Err(Error::Gpu(reason)),
                    Err(_) => {}
                }
            }
            for _ in 0..in_flight {
                let done = from_gpu.recv().map_err(|_| gpu_stopped(&ready_rx))?;
                self.finish_batch(&encoders, &done, sink, &mut timing, &mut policy)?;
                let mut t = tails.pop_front().expect("a tail per GPU batch");
                self.write_tail(&mut t, sink)?;
                spare_tails.push(t);
                progress(sink.samples_written(), total);
            }
            Ok::<(), Error>(())
        })?;
        timing.report();
        policy.report();
        self.usage.gpu_name = policy.gpu_name.take();
        self.usage.gpu_frames = timing.frames;
        Ok(())
    }

    /// Queues the CPU-encoded tail of a GPU batch for writing (its buffer goes to the writer).
    #[cfg(feature = "gpu")]
    fn write_tail(&self, tail: &mut Tail, sink: &FrameSink) -> Result<()> {
        sink.send(std::mem::take(&mut tail.outputs), tail.count)
    }

    /// Lists the candidates of the first `frames` blocks of `batch` into `work.plans` (CPU threads): one plan per
    /// block, or with variable blocking one per node of its split tree (`split_nodes`).
    #[cfg(feature = "gpu")]
    fn analyze_batch(
        &self,
        encoders: &[Mutex<FrameEncoder>],
        batch: &Batch,
        first_frame: u64,
        frames: usize,
        work: &mut GpuWork,
    ) {
        let bs = self.cfg.block_size;
        let got = batch.samples.min(frames * bs);
        let frame_format = self.frame_format();
        work.frames = frames;
        work.samples_in_batch = got;
        work.first_frame = first_frame;
        if self.verify {
            work.input.clone_from(&batch.channels);
        }
        // The frames to code of every block (with variable blocking chosen by `FrameEncoder::split_candidates`, as
        // on the CPU path), then their sample ranges in the batch.
        let channels = &batch.channels;
        let variable = self.cfg.variable_blocks > 0;
        work.splits.resize_with(frames.max(work.splits.len()), SplitPlan::default);
        let batch_start = first_frame * bs as u64;
        self.pool.install(|| {
            work.splits[..frames].par_iter_mut().enumerate().for_each(|(i, split)| {
                let (s, e) = (i * bs, ((i + 1) * bs).min(got));
                *split = if variable {
                    let thread = rayon::current_thread_index().expect("inside the pool");
                    let mut enc = encoders[thread].lock().expect("encoder lock");
                    let slices: Vec<&[i32]> = channels.iter().map(|c| &c[s..e]).collect();
                    enc.split_candidates(&slices, frame_format, batch_start + s as u64)
                } else {
                    SplitPlan { nodes: vec![(0, e - s)], tree: true }
                };
            });
        });
        work.nodes.clear();
        work.node_starts.clear();
        for (i, split) in work.splits[..frames].iter().enumerate() {
            work.node_starts.push(work.nodes.len());
            work.nodes.extend(split.nodes.iter().map(|&(o, n)| (i * bs + o, n)));
        }
        work.node_starts.push(work.nodes.len());
        work.plan_count = work.nodes.len();
        work.plans.resize_with(work.plan_count.max(work.plans.len()), FramePlan::default);
        let nodes = &work.nodes;
        self.pool.install(|| {
            work.plans[..nodes.len()].par_iter_mut().zip(nodes).for_each(|(plan, &(s, n))| {
                let thread = rayon::current_thread_index().expect("inside the pool");
                let mut enc = encoders[thread].lock().expect("encoder lock");
                let slices: Vec<&[i32]> = channels.iter().map(|c| &c[s..s + n]).collect();
                enc.analyze(&slices, frame_format, plan);
            });
        });
    }

    /// Selects and writes the frames of an evaluated batch (CPU threads, then in order to `writer`) and records
    /// the batch's cost in `policy`.
    #[cfg(feature = "gpu")]
    fn finish_batch(
        &self,
        encoders: &[Mutex<FrameEncoder>],
        work: &GpuWork,
        sink: &FrameSink,
        timing: &mut PhaseTiming,
        policy: &mut Policy,
    ) -> Result<()> {
        if let Some(e) = &work.error {
            return Err(Error::Gpu(e.clone()));
        }
        let t0 = Instant::now();
        let bs = self.cfg.block_size;
        let frame_format = self.frame_format();
        let frames = work.frames;
        let stream = self.stream_format();
        let verify = self.verify;
        let mut outputs = sink.buffer();
        outputs.resize_with(frames.max(outputs.len()), BlockOut::default);
        let variable = self.cfg.variable_blocks > 0;
        self.pool.install(|| {
            outputs[..frames].par_iter_mut().enumerate().try_for_each(|(i, out)| {
                let thread = rayon::current_thread_index().expect("inside the pool");
                let mut enc = encoders[thread].lock().expect("encoder lock");
                let block_start = i * bs;
                // Header numbers: the sample number in the stream (variable blocking; the batch starts at block
                // `first_frame`, and every earlier block is full) or the frame number.
                let batch_start = work.first_frame * bs as u64;
                let number_of =
                    |sample: usize| if variable { batch_start + sample as u64 } else { work.first_frame + i as u64 };
                // Every node of the block's split tree, coded from its evaluated sizes.
                let nodes = work.node_starts[i]..work.node_starts[i + 1];
                let mut coded: Vec<Vec<u8>> = Vec::with_capacity(nodes.len());
                for p in nodes.clone() {
                    let costs: Vec<Option<u64>> = work.candidate_jobs
                        [work.candidate_starts[p]..work.candidate_starts[p + 1]]
                        .iter()
                        .map(|&j| work.results[j as usize])
                        .map(|r| (r != flac_gpu::NOT_ENCODABLE).then_some(r))
                        .collect();
                    let mut bytes = Vec::new();
                    enc.finish(&work.plans[p], &costs, frame_format, number_of(work.nodes[p].0), &mut bytes);
                    coded.push(bytes);
                }
                out.clear();
                let sizes: Vec<usize> = coded.iter().map(Vec::len).collect();
                for k in work.splits[i].choose(&sizes) {
                    out.bytes.extend_from_slice(&coded[k]);
                    out.parts.push((work.nodes[nodes.start + k].1 as u32, coded[k].len()));
                }
                if !verify {
                    return Ok(());
                }
                let e = (block_start + bs).min(work.samples_in_batch);
                let slices: Vec<&[i32]> = work.input.iter().map(|c| &c[block_start..e]).collect();
                out.verify(&slices, stream, number_of(block_start), variable)
            })
        })?;
        let t1 = Instant::now();
        sink.send(outputs, frames)?;
        timing.phases[2] += work.gpu_time;
        timing.phases[3] += t1 - t0;
        timing.phases[4] += t1.elapsed();
        policy.record_gpu(frames as u64, work.host_time + t0.elapsed(), work.gpu_time);
        timing.jobs += work.jobs.len();
        timing.candidates += work.candidate_jobs.len();
        timing.batches += 1;
        timing.frames += frames as u64;
        Ok(())
    }

    fn stream_format(&self) -> flac_core::decode::StreamFormat {
        flac_core::decode::StreamFormat {
            sample_rate: self.format.sample_rate,
            channels: self.format.channels,
            bits_per_sample: self.format.bits_per_sample,
        }
    }

    fn frame_format(&self) -> FrameFormat {
        FrameFormat { sample_rate: self.format.sample_rate, bits_per_sample: self.format.bits_per_sample }
    }
}

/// A batch on the GPU thread: submitted at `start`, its upload took `upload`; `submitted` is false when
/// submission failed (the error is in the work).
#[cfg(feature = "gpu")]
struct InFlight {
    work: GpuWork,
    start: Instant,
    upload: Duration,
    submitted: bool,
}

/// Frames `from..from + count` of a GPU batch (of `samples` samples per channel), encoded on the CPU while the
/// GPU evaluates the others; written right after the batch's GPU frames.
#[cfg(feature = "gpu")]
#[derive(Default)]
struct Tail {
    outputs: Vec<BlockOut>,
    from: usize,
    count: usize,
    samples: usize,
}

/// One batch on its way through the GPU path: frame plans, the flattened candidates and their sizes.
#[cfg(feature = "gpu")]
#[derive(Default)]
struct GpuWork {
    /// One plan per block, or per node of each block's split tree with variable blocking.
    plans: Vec<FramePlan>,
    plan_count: usize,
    /// Blocks in the batch; `node_starts[i]..node_starts[i + 1]` are block `i`'s plans, `nodes[p]` the
    /// `(first sample in the batch, length)` of plan `p`.
    frames: usize,
    node_starts: Vec<usize>,
    nodes: Vec<(usize, usize)>,
    /// Per block, how its frames were chosen (decides between them after evaluation).
    splits: Vec<SplitPlan>,
    samples_in_batch: usize,
    first_frame: u64,
    /// Signals of all candidates, concatenated.
    samples: Vec<i32>,
    jobs: flac_gpu::JobList,
    /// `jobs[starts[i]..starts[i + 1]]` belong to frame `i`.
    starts: Vec<usize>,
    /// The job of every candidate, in `FrameEncoder::finish` order: candidates of a signal that are exact copies
    /// of an earlier one (same order, shift and coefficients) share its job. Frame `i`'s candidates are
    /// `candidate_jobs[candidate_starts[i]..candidate_starts[i + 1]]`.
    candidate_jobs: Vec<u32>,
    candidate_starts: Vec<usize>,
    /// Jobs of each frame and the frame-relative job of each of its candidates, built in parallel before they are
    /// appended to `jobs` and `candidate_jobs`.
    frame_jobs: Vec<(flac_gpu::JobList, Vec<u32>)>,
    /// First sample of each frame's signals in `samples`.
    offsets: Vec<u32>,
    results: Vec<u64>,
    /// Input channels of the batch, kept only for `--verify`.
    input: Vec<Vec<i32>>,
    error: Option<String>,
    /// CPU-side time of analysis and gathering.
    host_time: Duration,
    gpu_time: Duration,
}

#[cfg(feature = "gpu")]
impl GpuWork {
    /// Flattens the candidates of all plans into `samples`, `jobs` and `starts`, in `FrameEncoder::finish` order.
    /// Call it inside the thread pool: every frame copies its signals and builds its jobs in parallel.
    fn gather(&mut self, merge_copies: bool) -> Result<()> {
        self.jobs.clear();
        self.starts.clear();
        self.candidate_jobs.clear();
        self.candidate_starts.clear();
        self.error = None;
        let plans = &self.plans[..self.plan_count];
        // Sample range of each frame in `samples`.
        self.offsets.clear();
        let mut total = 0usize;
        for plan in plans {
            self.offsets.push(u32::try_from(total).map_err(|_| Error::Gpu("batch too large".into()))?);
            total += signals_with_candidates(plan).map(|s| s.samples.len()).sum::<usize>();
        }
        u32::try_from(total).map_err(|_| Error::Gpu("batch too large".into()))?;
        // Every element is overwritten below, so a reused buffer needs no clearing.
        self.samples.resize(total, 0);
        self.samples.truncate(total);
        let mut regions = Vec::with_capacity(plans.len());
        let mut rest = self.samples.as_mut_slice();
        for (i, &start) in self.offsets.iter().enumerate() {
            let end = self.offsets.get(i + 1).map_or(total, |&e| e as usize);
            let (region, tail) = rest.split_at_mut(end - start as usize);
            regions.push(region);
            rest = tail;
        }
        self.frame_jobs.resize_with(self.plan_count.max(self.frame_jobs.len()), Default::default);
        let offsets = &self.offsets;
        self.frame_jobs[..self.plan_count].par_iter_mut().zip(regions).enumerate().try_for_each(
            |(i, ((list, candidates), region))| {
                list.clear();
                candidates.clear();
                let mut offset = offsets[i];
                let mut pos = 0;
                // Exact copies within a signal give the same result: with `merge_copies` they share one job.
                let mut seen = std::collections::HashMap::<(usize, u32, [i32; 32]), u32>::new();
                for signal in signals_with_candidates(&plans[i]) {
                    let len = signal.samples.len();
                    region[pos..pos + len].copy_from_slice(&signal.samples);
                    let peak = flac_gpu::peak(&signal.samples);
                    seen.clear();
                    for c in &signal.candidates {
                        let (coefs, shift) = c.predictor();
                        let order = c.kind.order();
                        let job = if merge_copies {
                            *seen.entry((order, shift, coefs)).or_insert(list.len() as u32)
                        } else {
                            list.len() as u32
                        };
                        if job as usize == list.len() {
                            list.push(offset, len as u32, peak, shift, &coefs[..order]).map_err(|e| Error::Gpu(e.0))?;
                        }
                        candidates.push(job);
                    }
                    offset += len as u32;
                    pos += len;
                }
                Ok::<(), Error>(())
            },
        )?;
        for (list, candidates) in &self.frame_jobs[..self.plan_count] {
            let first = self.jobs.len() as u32;
            self.starts.push(self.jobs.len());
            self.candidate_starts.push(self.candidate_jobs.len());
            self.candidate_jobs.extend(candidates.iter().map(|&j| first + j));
            self.jobs.append(list).map_err(|e| Error::Gpu(e.0))?;
        }
        self.starts.push(self.jobs.len());
        self.candidate_starts.push(self.candidate_jobs.len());
        Ok(())
    }
}

/// The signals of `plan` that have candidates, in `FrameEncoder::finish` order.
#[cfg(feature = "gpu")]
fn signals_with_candidates(plan: &FramePlan) -> impl Iterator<Item = &flac_core::encoding::predictor::ChannelPlan> {
    plan.active.iter().map(|&slot| &plan.slots[slot]).filter(|s| !s.candidates.is_empty())
}

/// Per-phase wall time of the GPU path, printed when `FLACGPU_TIMING` is set.
#[cfg(feature = "gpu")]
#[derive(Default)]
struct PhaseTiming {
    phases: [Duration; 5],
    jobs: usize,
    /// Candidates before exact copies were merged into one job.
    candidates: usize,
    batches: usize,
    frames: u64,
}

#[cfg(feature = "gpu")]
impl PhaseTiming {
    const NAMES: [&str; 5] = ["analyze", "gather", "gpu (overlapped)", "finish", "write"];

    fn report(&self) {
        if std::env::var_os("FLACGPU_TIMING").is_none() {
            return;
        }
        let parts: Vec<String> =
            Self::NAMES.iter().zip(&self.phases).map(|(n, d)| format!("{n} {:.3} s", d.as_secs_f64())).collect();
        eprintln!(
            "timing: {} | {} batches, {} candidates, {} GPU jobs",
            parts.join(", "),
            self.batches,
            self.candidates,
            self.jobs
        );
    }
}

/// The GPU evaluator to open on the GPU thread: a fixed backend and device (an error if it cannot be opened) or,
/// in adaptive mode, the best suitable GPU (OpenCL device index), opened on demand.
#[cfg(feature = "gpu")]
enum GpuSource {
    Fixed(flac_gpu::BackendKind, Option<usize>),
    Lazy(Option<usize>),
}

/// Projected remaining CPU time from which `auto` starts the GPU; below it OpenCL's start-up (about 0.2 s of
/// driver loading, which can also delay process exit) does not pay off.
#[cfg(feature = "gpu")]
const AUTO_GPU_MIN_SECONDS: f64 = 0.5;

/// Fewest batches between re-measurements of the path currently not in use.
#[cfg(feature = "gpu")]
const MIN_PROBE_INTERVAL: f64 = 16.0;
/// Most batches between re-measurements, so a path that became faster is noticed.
#[cfg(feature = "gpu")]
const MAX_PROBE_INTERVAL: f64 = 1024.0;
/// How long the GPU thread waits for new work before it checks whether its oldest batch has finished.
#[cfg(feature = "gpu")]
const GPU_POLL: Duration = Duration::from_micros(50);
/// Largest share of a GPU batch that adaptive mode encodes on the CPU alongside the GPU.
#[cfg(feature = "gpu")]
const MAX_CPU_SHARE: f64 = 0.5;
/// Share of the run that re-measuring the slower path may cost.
#[cfg(feature = "gpu")]
const PROBE_BUDGET: f64 = 0.02;
/// Consecutive GPU batches per measurement, so the GPU evaluates one while the CPU threads prepare the next.
#[cfg(feature = "gpu")]
const GPU_PROBE_BATCHES: u32 = 2;
/// Weight of older measurements in the running time-per-frame estimates.
#[cfg(feature = "gpu")]
const DECAY: f64 = 0.7;

/// Chooses the path per batch. Both paths produce identical frames, so switching never changes the output.
#[cfg(feature = "gpu")]
struct Policy {
    adaptive: bool,
    /// None until the GPU thread reports; Some(None) if no GPU could be opened.
    gpu: Option<Option<()>>,
    gpu_name: Option<String>,
    /// Decaying sums of seconds and frames per path.
    cpu: (f64, f64),
    gpu_rate: (f64, f64),
    /// CPU-side and device time of GPU batches, kept apart for the CPU share of a batch.
    gpu_host: (f64, f64),
    gpu_device: (f64, f64),
    gpu_batches: u32,
    since_probe: u32,
    probing_gpu: u32,
    cpu_batches_total: u32,
    gpu_batches_total: u32,
}

#[cfg(feature = "gpu")]
impl Policy {
    fn new(adaptive: bool) -> Self {
        Self {
            adaptive,
            gpu: None,
            gpu_name: None,
            cpu: (0.0, 0.0),
            gpu_rate: (0.0, 0.0),
            gpu_host: (0.0, 0.0),
            gpu_device: (0.0, 0.0),
            gpu_batches: 0,
            since_probe: 0,
            probing_gpu: 0,
            cpu_batches_total: 0,
            gpu_batches_total: 0,
        }
    }

    fn waiting_for_gpu(&self) -> bool {
        self.gpu.is_none()
    }

    /// CPU time the given number of frames is expected to take (0 without a measurement).
    fn projected_cpu_seconds(&self, frames: u64) -> f64 {
        if self.cpu.1 == 0.0 { 0.0 } else { frames as f64 * self.cpu.0 / self.cpu.1 }
    }

    /// Adaptive mode: start the GPU once a CPU measurement projects enough remaining work.
    fn should_start_gpu(&self, frames_done: u64, total_frames: Option<u64>) -> bool {
        if self.cpu.1 == 0.0 {
            return false;
        }
        match total_frames {
            None => true,
            Some(total) => {
                let remaining = total.saturating_sub(frames_done) as f64;
                remaining * self.cpu.0 / self.cpu.1 >= AUTO_GPU_MIN_SECONDS
            }
        }
    }

    /// Fixed backend: every batch goes to the GPU, which opens on its thread meanwhile.
    fn assume_gpu(&mut self) {
        self.gpu = Some(Some(()));
    }

    fn gpu_ready(&mut self, name: Option<String>) {
        self.gpu = Some(name.as_ref().map(|_| ()));
        self.gpu_name = name;
        self.probing_gpu = GPU_PROBE_BATCHES;
    }

    fn use_gpu(&mut self) -> bool {
        let available = matches!(self.gpu, Some(Some(())));
        let choice = if !self.adaptive {
            available
        } else if !available {
            false
        } else if self.probing_gpu > 0 {
            self.probing_gpu -= 1;
            true
        } else if self.cpu.1 == 0.0 {
            false
        } else {
            let cpu = self.cpu.0 / self.cpu.1;
            let gpu = if self.gpu_rate.1 > 0.0 { self.gpu_rate.0 / self.gpu_rate.1 } else { 0.0 };
            let gpu_faster = gpu < cpu;
            // A re-measurement costs (slow / fast - 1) batches of the fast path per measured batch; space them
            // so that this stays within the budget.
            let (slow, fast, batches) = if gpu_faster { (cpu, gpu, 1.0) } else { (gpu, cpu, GPU_PROBE_BATCHES as f64) };
            let interval = if fast > 0.0 {
                (batches * (slow / fast - 1.0) / PROBE_BUDGET).clamp(MIN_PROBE_INTERVAL, MAX_PROBE_INTERVAL)
            } else {
                MIN_PROBE_INTERVAL
            };
            self.since_probe += 1;
            if self.since_probe as f64 >= interval {
                self.since_probe = 0;
                if gpu_faster {
                    false
                } else {
                    self.probing_gpu = GPU_PROBE_BATCHES - 1;
                    true
                }
            } else {
                gpu_faster
            }
        };
        if choice {
            self.gpu_batches_total += 1;
        } else {
            self.cpu_batches_total += 1;
        }
        choice
    }

    fn record_cpu(&mut self, frames: u64, time: Duration) {
        self.cpu = (self.cpu.0 * DECAY + time.as_secs_f64(), self.cpu.1 * DECAY + frames as f64);
    }

    /// A GPU batch of `frames` frames whose CPU side took `host` and whose evaluation took `device`.
    fn record_gpu(&mut self, frames: u64, host: Duration, device: Duration) {
        self.gpu_batches += 1;
        let decay = |(t, f): (f64, f64), time: Duration| (t * DECAY + time.as_secs_f64(), f * DECAY + frames as f64);
        // In steady state the GPU evaluates one batch while the CPU threads prepare the next and finish the
        // previous one, so a batch costs the longer of the two.
        self.gpu_rate = decay(self.gpu_rate, host.max(device));
        self.gpu_host = decay(self.gpu_host, host);
        self.gpu_device = decay(self.gpu_device, device);
    }

    /// True when the CPU side of a GPU frame takes at least as long as the device (measured rates).
    fn host_bound(&self) -> bool {
        let rate = |(t, f): (f64, f64)| if f > 0.0 { Some(t / f) } else { None };
        matches!((rate(self.gpu_host), rate(self.gpu_device)), (Some(h), Some(e)) if h >= e)
    }

    /// Frames of a GPU batch of `frames` frames to encode on the CPU while the GPU evaluates the rest (adaptive
    /// mode only), in whole rounds of `threads` frames: fewer frames than threads still take a full round. With
    /// per-frame costs E on the device, H on the CPU side of GPU frames and C for CPU encoding, a tail of t frames
    /// costs the GPU E (N - t) and the CPU side H (N - t) + C t; the tail with the smaller maximum wins (0 unless
    /// the device is the bottleneck).
    fn cpu_tail(&self, frames: usize, threads: usize) -> usize {
        let rate = |(t, f): (f64, f64)| if f > 0.0 { Some(t / f) } else { None };
        let (Some(c), Some(h), Some(e)) = (rate(self.cpu), rate(self.gpu_host), rate(self.gpu_device)) else {
            return 0;
        };
        if !self.adaptive || e <= h || threads == 0 {
            return 0;
        }
        let cost = |t: usize| {
            let gpu = (frames - t) as f64;
            (e * gpu).max(h * gpu + c * t as f64)
        };
        let limit = ((frames as f64 * MAX_CPU_SHARE) as usize).min(frames.saturating_sub(1));
        let mut best = 0;
        let mut t = threads;
        while t <= limit {
            if cost(t) < cost(best) {
                best = t;
            }
            t += threads;
        }
        best
    }

    fn report(&self) {
        if std::env::var_os("FLACGPU_TIMING").is_none() || !self.adaptive {
            return;
        }
        let per = |(t, f): (f64, f64)| if f > 0.0 { format!("{:.3} ms/frame", t / f * 1e3) } else { "-".into() };
        eprintln!("rates: cpu {} host {} device {}", per(self.cpu), per(self.gpu_host), per(self.gpu_device));
        eprintln!(
            "adaptive: {} CPU batches ({}), {} GPU batches ({}), GPU {}",
            self.cpu_batches_total,
            per(self.cpu),
            self.gpu_batches_total,
            per(self.gpu_rate),
            self.gpu_name.as_deref().unwrap_or("unavailable")
        );
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    /// Runs `batches` decisions with fixed costs per frame (ms) and returns how many batches went to the GPU.
    fn simulate(cpu_ms: f64, gpu_ms: f64, batches: u32) -> u32 {
        const FRAMES: u64 = 160;
        let cost = |ms: f64| Duration::from_secs_f64(ms * 1e-3 * FRAMES as f64);
        let mut policy = Policy::new(true);
        policy.record_cpu(FRAMES, cost(cpu_ms));
        policy.gpu_ready(Some("test".into()));
        let mut gpu = 0;
        for _ in 0..batches {
            if policy.use_gpu() {
                gpu += 1;
                policy.record_gpu(FRAMES, cost(gpu_ms), cost(gpu_ms));
            } else {
                policy.record_cpu(FRAMES, cost(cpu_ms));
            }
        }
        gpu
    }

    #[test]
    fn slightly_faster_gpu_is_used() {
        assert!(simulate(0.28, 0.22, 1000) >= 930);
    }

    #[test]
    fn much_faster_gpu_rarely_rechecks_the_cpu() {
        assert!(simulate(0.37, 0.06, 1000) >= 995);
    }

    #[test]
    fn slower_gpu_is_only_checked() {
        let gpu = simulate(0.28, 0.5, 1000);
        assert!((2..=40).contains(&gpu), "{gpu} GPU batches");
    }

    /// Policy with fixed per-frame costs (ms): CPU encoding, CPU side of GPU frames, device.
    fn rates(cpu_ms: f64, host_ms: f64, device_ms: f64) -> Policy {
        let ms = |v: f64| Duration::from_secs_f64(v * 1e-3 * 100.0);
        let mut policy = Policy::new(true);
        policy.record_cpu(100, ms(cpu_ms));
        policy.record_gpu(100, ms(host_ms), ms(device_ms));
        policy
    }

    #[test]
    fn cpu_tail_comes_in_whole_rounds() {
        // GPU-bound: slack (0.05 - 0.02) * 256 = 7.7 ms fits one round of 32 frames at 0.1 ms each.
        let tail = rates(0.1, 0.02, 0.05).cpu_tail(256, 32);
        assert!(tail > 0 && tail % 32 == 0, "tail {tail}");
        // A round costs more than the slack saves: no tail.
        assert_eq!(rates(0.4, 0.03, 0.04).cpu_tail(128, 16), 0);
        // CPU side already the bottleneck: no tail.
        assert_eq!(rates(0.1, 0.05, 0.04).cpu_tail(256, 32), 0);
        // Fixed backend (not adaptive): never.
        let mut fixed = rates(0.1, 0.02, 0.05);
        fixed.adaptive = false;
        assert_eq!(fixed.cpu_tail(256, 32), 0);
    }
}
