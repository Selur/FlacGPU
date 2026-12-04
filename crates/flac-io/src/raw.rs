//! Headerless interleaved little-endian PCM.

use std::io::Read;

use crate::Result;
use crate::pcm::{PcmFormat, PcmSource, SampleLayout};

pub struct RawReader<R: Read> {
    reader: R,
    format: PcmFormat,
    layout: SampleLayout,
    block_align: usize,
    total: Option<u64>,
    buf: Vec<u8>,
}

impl<R: Read> RawReader<R> {
    /// `container_bytes` is the stored size of one sample; data is signed except for 1-byte samples.
    pub fn new(reader: R, format: PcmFormat, container_bytes: usize, total_bytes: Option<u64>) -> Result<Self> {
        format.validate()?;
        let layout =
            SampleLayout { container_bytes, valid_bits: format.bits_per_sample, unsigned: container_bytes == 1 };
        let block_align = container_bytes * format.channels as usize;
        Ok(Self {
            reader,
            format,
            layout,
            block_align,
            total: total_bytes.map(|b| b / block_align as u64),
            buf: Vec::new(),
        })
    }
}

impl<R: Read + Send> PcmSource for RawReader<R> {
    fn format(&self) -> PcmFormat {
        self.format
    }

    fn total_samples(&self) -> Option<u64> {
        self.total
    }

    fn read(&mut self, out: &mut Vec<i32>, max_frames: usize) -> Result<usize> {
        self.buf.resize(max_frames * self.block_align, 0);
        let mut filled = 0;
        while filled < self.buf.len() {
            let n = self.reader.read(&mut self.buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        let usable = filled - filled % self.block_align;
        self.layout.decode(&self.buf[..usable], out);
        Ok(usable / self.block_align)
    }
}
