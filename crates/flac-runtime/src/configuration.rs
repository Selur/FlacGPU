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
    /// Variable blocking (`variable_blocking`): blocks may be coded as halves, quarters and so on where that is
    /// smaller.
    pub variable_blocksize: bool,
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
            variable_blocksize: false,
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

/// Smallest frame variable blocking makes with `--lax`.
const LAX_SPLIT_MIN: usize = 512;
/// Largest block variable blocking starts from with `--lax`.
const LAX_SPLIT_MAX: usize = 16384;

/// Block size and number of halvings (`EncoderConfig::variable_blocks`). Fixed blocking: the given or default
/// block, no halvings. Variable blocking inside the subset: the same block, halved up to twice. With `--lax`: a
/// block 4 times the default (at most 16384, unless `-b` names one), halved down to 512 samples (or at least
/// once): large blocks pay on even material (solo piano, 44.1 kHz: 16384 is 1.3 % smaller than 4096) and lose on
/// busy material (7.1 film sound: 2.4 % larger), and the halvings recover the latter.
pub fn variable_blocking(variable: bool, lax: bool, block_size: Option<usize>, sample_rate: u32) -> (usize, u32) {
    let default = default_block_size(sample_rate);
    match (variable, lax) {
        (false, _) => (block_size.unwrap_or(default), 0),
        (true, false) => (block_size.unwrap_or(default), 2),
        (true, true) => {
            let block = block_size.unwrap_or((4 * default).min(LAX_SPLIT_MAX));
            let mut splits = 0;
            while splits < flac_core::encoding::config::MAX_SPLIT_DEPTH
                && block % (2 << splits) == 0
                && block >> (splits + 1) >= LAX_SPLIT_MIN
            {
                splits += 1;
            }
            (block, splits.max(1))
        }
    }
}

impl EncodeOptions {
    /// Encoder configuration for these options, validated for `sample_rate`.
    pub fn encoder_config(&self, sample_rate: u32) -> Result<EncoderConfig> {
        let mut cfg = EncoderConfig::level(self.level)
            .ok_or_else(|| Error::Config(format!("compression level {} out of range", self.level)))?;
        let (block_size, splits) = variable_blocking(self.variable_blocksize, self.lax, self.block_size, sample_rate);
        cfg.block_size = block_size;
        if let Some(order) = self.max_lpc_order {
            cfg.max_lpc_order = order;
        }
        if self.fast {
            cfg.make_fast();
        }
        cfg.variable_blocks = splits;
        if splits > 0 {
            cfg.split_scout = flac_core::encoding::config::split_scout_level(self.level);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variable_blocking_sizes() {
        assert_eq!(variable_blocking(false, true, None, 44100), (4096, 0));
        assert_eq!(variable_blocking(true, false, None, 44100), (4096, 2));
        assert_eq!(variable_blocking(true, false, Some(4608), 48000), (4608, 2));
        assert_eq!(variable_blocking(true, true, None, 44100), (16384, 5));
        assert_eq!(variable_blocking(true, true, None, 96000), (16384, 5));
        assert_eq!(variable_blocking(true, true, None, 8000), (2048, 2));
        assert_eq!(variable_blocking(true, true, Some(4608), 48000), (4608, 3));
        assert_eq!(variable_blocking(true, true, Some(1000), 48000), (1000, 1));
        for rate in [8000, 22050, 44100, 48000, 96000, 192000] {
            let opts = EncodeOptions { variable_blocksize: true, lax: true, ..Default::default() };
            let cfg = opts.encoder_config(rate).unwrap();
            assert!(cfg.block_size >> cfg.variable_blocks >= LAX_SPLIT_MIN, "{rate}");
        }
    }
}
