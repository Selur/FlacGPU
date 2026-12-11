//! Canonical PCM description and sample conversion.

use flac_core::format::metadata::RawBlock;

use crate::{IoError, Result};

/// Smallest and largest supported sample width.
pub const MIN_BITS: u32 = 4;
pub const MAX_BITS: u32 = 24;
pub const MAX_CHANNELS: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcmFormat {
    pub sample_rate: u32,
    pub channels: u32,
    /// Significant bits per sample.
    pub bits_per_sample: u32,
    /// WAVEFORMATEXTENSIBLE speaker mask; 0 if none was given.
    pub channel_mask: u32,
}

impl PcmFormat {
    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_CHANNELS).contains(&self.channels) {
            return Err(IoError::Unsupported(format!("{} channels (1..={MAX_CHANNELS} supported)", self.channels)));
        }
        if !(MIN_BITS..=MAX_BITS).contains(&self.bits_per_sample) {
            return Err(IoError::Unsupported(format!(
                "{}-bit samples ({MIN_BITS}..={MAX_BITS} supported)",
                self.bits_per_sample
            )));
        }
        if !(1..=1_048_575).contains(&self.sample_rate) {
            return Err(IoError::Unsupported(format!("sample rate {} Hz", self.sample_rate)));
        }
        Ok(())
    }

    /// Bytes per sample in the MD5 representation (signed little-endian).
    pub fn md5_bytes(&self) -> usize {
        self.bits_per_sample.div_ceil(8) as usize
    }
}

/// Metadata a source hands on to the output when tags are copied.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceMetadata {
    /// `KEY=value` entries, without the vendor string.
    pub comments: Vec<String>,
    /// Blocks copied unchanged, in input order.
    pub blocks: Vec<RawBlock>,
}

/// Source of interleaved integer PCM.
pub trait PcmSource: Send {
    fn format(&self) -> PcmFormat;
    /// Samples per channel, if the container states it.
    fn total_samples(&self) -> Option<u64>;
    /// Appends up to `max_frames` interleaved sample frames to `out`; returns the count, 0 at the end.
    /// Fills `out` with exactly `max_frames` interleaved sample frames unless the input ends first; returns the
    /// count, 0 at the end.
    fn read(&mut self, out: &mut Vec<i32>, max_frames: usize) -> Result<usize>;
    /// Tags and other metadata blocks of the input; empty for inputs without any.
    fn metadata(&self) -> Result<SourceMetadata> {
        Ok(SourceMetadata::default())
    }
    /// MD5 of the PCM as the input states it, if it does.
    fn expected_md5(&self) -> Option<[u8; 16]> {
        None
    }
    /// Whether the input is a FLAC stream (whose frames are decoded and CRC-checked while reading).
    fn is_flac(&self) -> bool {
        false
    }
}

/// Little-endian integer container layout of stored samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleLayout {
    /// Bytes per stored sample (1..=4).
    pub container_bytes: usize,
    /// Significant bits, left-justified in the container.
    pub valid_bits: u32,
    /// 8-bit WAV data is unsigned.
    pub unsigned: bool,
}

impl SampleLayout {
    /// Decodes stored samples into right-justified signed values.
    pub fn decode(&self, bytes: &[u8], out: &mut Vec<i32>) {
        let shift = self.container_bytes as u32 * 8 - self.valid_bits;
        match self.container_bytes {
            1 => out.extend(bytes.iter().map(|&b| {
                let v = if self.unsigned { b as i32 - 128 } else { b as i8 as i32 };
                v >> shift
            })),
            2 => out.extend(bytes.chunks_exact(2).map(|c| (i16::from_le_bytes([c[0], c[1]]) as i32) >> shift)),
            3 => out.extend(bytes.chunks_exact(3).map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) >> shift)),
            _ => out.extend(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) >> shift)),
        }
    }
}
