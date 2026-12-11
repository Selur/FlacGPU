//! User-facing options and their translation into an encoder configuration.

use flac_core::EncoderConfig;
use flac_core::encoding::config::DEFAULT_LEVEL;
pub use flac_cpu::CpuOptimization;
pub use flac_gpu::BackendKind;

use crate::{Error, Result};

/// Requested execution backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// Best available; falls back to the CPU.
    #[default]
    Auto,
    Cpu,
    Gpu(BackendKind),
}

#[derive(Clone, Debug)]
pub struct EncodeOptions {
    pub level: u8,
    pub block_size: Option<usize>,
    pub max_lpc_order: Option<usize>,
    pub lax: bool,
    pub padding: u32,
    pub md5: bool,
    /// Narrower search (`EncoderConfig::make_fast`).
    pub fast: bool,
    /// Variable blocking: block splits tried per block (0 = fixed blocking).
    pub variable_blocks: u32,
    /// Decode every frame after encoding and compare it with the input.
    pub verify: bool,
    pub seek_table: bool,
    /// Flush a file output to disk before it replaces the target.
    pub fsync: bool,
    /// Copy tags, pictures, cue sheet and application blocks from the input (FLAC input only).
    pub copy_tags: bool,
    /// None uses all logical CPUs.
    pub threads: Option<usize>,
    pub backend: Backend,
    pub gpu_device: Option<usize>,
    pub cpu_optimization: CpuOptimization,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            level: DEFAULT_LEVEL,
            block_size: None,
            max_lpc_order: None,
            lax: false,
            padding: 4096,
            md5: true,
            fast: false,
            variable_blocks: 0,
            verify: false,
            seek_table: true,
            fsync: true,
            copy_tags: false,
            threads: None,
            backend: Backend::Auto,
            gpu_device: None,
            cpu_optimization: CpuOptimization::Auto,
        }
    }
}

/// Largest power of two up to about 100 ms of audio, within 256..=16384 (4096 at 44.1/48 kHz).
pub fn default_block_size(sample_rate: u32) -> usize {
    let target = (sample_rate as usize / 10).clamp(256, 16384);
    1 << (usize::BITS - 1 - target.leading_zeros())
}

impl EncodeOptions {
    /// Encoder configuration for these options, validated for `sample_rate`.
    pub fn encoder_config(&self, sample_rate: u32) -> Result<EncoderConfig> {
        let mut cfg = EncoderConfig::level(self.level)
            .ok_or_else(|| Error::Config(format!("compression level {} out of range", self.level)))?;
        cfg.block_size = self.block_size.unwrap_or_else(|| default_block_size(sample_rate));
        if let Some(order) = self.max_lpc_order {
            cfg.max_lpc_order = order;
        }
        if self.fast {
            cfg.make_fast();
        }
        cfg.variable_blocks = self.variable_blocks;
        if self.variable_blocks > 0 && self.level > flac_core::encoding::config::SPLIT_SCOUT_LEVEL {
            cfg.split_scout = Some(flac_core::encoding::config::SPLIT_SCOUT_LEVEL);
        }
        cfg.validate(sample_rate, self.lax)?;
        Ok(cfg)
    }

    /// CPU kernels for the requested optimization; an unsupported explicit request is an error.
    pub fn kernels(&self) -> Result<&'static dyn flac_core::DspKernels> {
        flac_cpu::select_kernels(self.cpu_optimization).ok_or_else(|| {
            Error::Config(format!("CPU optimization {:?} is not supported on this CPU", self.cpu_optimization))
        })
    }

    pub fn thread_count(&self) -> usize {
        self.threads
            .filter(|&t| t > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
    }

    /// Checks the backend request: an explicit GPU backend must be compiled in. Auto is decided when encoding.
    pub fn resolve_backend(&self) -> Result<Backend> {
        match self.backend {
            Backend::Gpu(kind) => {
                if flac_gpu::compiled_backends().contains(&kind) {
                    Ok(self.backend)
                } else {
                    Err(Error::Config(format!("the {kind} backend is not available in this build")))
                }
            }
            Backend::Auto | Backend::Cpu => Ok(self.backend),
        }
    }
}
