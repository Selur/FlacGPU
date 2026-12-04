//! RIFF/RF64 WAVE reader (PCM and WAVE_FORMAT_EXTENSIBLE).

use std::io::Read;

use crate::pcm::{PcmFormat, PcmSource, SampleLayout};
use crate::{IoError, Result};

const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// Largest fmt/ds64 chunk accepted; real ones are at most a few dozen bytes.
const MAX_HEADER_CHUNK: u64 = 64 * 1024;

pub struct WavReader<R: Read> {
    reader: R,
    format: PcmFormat,
    layout: SampleLayout,
    block_align: usize,
    /// Bytes of sample data left; None reads to end of input.
    remaining: Option<u64>,
    buf: Vec<u8>,
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(filled)
}

fn skip<R: Read>(r: &mut R, n: u64) -> Result<()> {
    let copied = std::io::copy(&mut r.take(n), &mut std::io::sink())?;
    if copied != n {
        return Err(IoError::Format("truncated chunk".into()));
    }
    Ok(())
}

impl<R: Read> WavReader<R> {
    /// Parses the header; `magic` holds the four bytes already consumed ("RIFF" or "RF64").
    pub fn new(mut reader: R, magic: [u8; 4]) -> Result<Self> {
        let rf64 = match &magic {
            b"RIFF" => false,
            b"RF64" => true,
            _ => return Err(IoError::Format("not a RIFF/RF64 file".into())),
        };
        let mut head = [0u8; 8];
        reader.read_exact(&mut head)?;
        if &head[4..8] != b"WAVE" {
            return Err(IoError::Format("RIFF file is not WAVE".into()));
        }
        let mut data_size64: Option<u64> = None;
        let mut fmt: Option<(PcmFormat, SampleLayout, usize)> = None;
        loop {
            let mut ch = [0u8; 8];
            if read_exact_or_eof(&mut reader, &mut ch)? < 8 {
                return Err(IoError::Format("no data chunk".into()));
            }
            let id = [ch[0], ch[1], ch[2], ch[3]];
            let size = u32_at(&ch, 4) as u64;
            if (&id == b"ds64" || &id == b"fmt ") && size > MAX_HEADER_CHUNK {
                return Err(IoError::Format(format!("oversized {} chunk", String::from_utf8_lossy(&id))));
            }
            match &id {
                b"ds64" => {
                    let mut body = vec![0u8; size as usize];
                    reader.read_exact(&mut body)?;
                    if body.len() >= 16 {
                        data_size64 = Some(u64::from_le_bytes(body[8..16].try_into().unwrap()));
                    }
                }
                b"fmt " => {
                    let mut body = vec![0u8; size as usize];
                    reader.read_exact(&mut body)?;
                    if size % 2 == 1 {
                        skip(&mut reader, 1)?;
                    }
                    fmt = Some(Self::parse_fmt(&body)?);
                }
                b"data" => {
                    let (format, layout, block_align) =
                        fmt.ok_or_else(|| IoError::Format("data chunk before fmt chunk".into()))?;
                    let remaining = match (rf64 && size == 0xFFFF_FFFF, data_size64) {
                        (true, Some(s)) => Some(s),
                        _ if size == 0 || size == 0xFFFF_FFFF => None,
                        _ => Some(size),
                    };
                    return Ok(Self { reader, format, layout, block_align, remaining, buf: Vec::new() });
                }
                _ => skip(&mut reader, size + (size & 1))?,
            }
        }
    }

    fn parse_fmt(b: &[u8]) -> Result<(PcmFormat, SampleLayout, usize)> {
        if b.len() < 16 {
            return Err(IoError::Format("fmt chunk too short".into()));
        }
        let tag = u16_at(b, 0);
        let channels = u16_at(b, 2) as u32;
        let sample_rate = u32_at(b, 4);
        let block_align = u16_at(b, 12) as usize;
        let container_bits = u16_at(b, 14) as u32;
        let (valid_bits, channel_mask) = match tag {
            WAVE_FORMAT_PCM => (container_bits, 0),
            WAVE_FORMAT_EXTENSIBLE if b.len() >= 40 => {
                let sub = u16_at(b, 24);
                if sub != WAVE_FORMAT_PCM {
                    return Err(IoError::Unsupported(format!("WAVE_FORMAT_EXTENSIBLE sub-format {sub:#06x}")));
                }
                let valid = u16_at(b, 18) as u32;
                (if valid == 0 { container_bits } else { valid }, u32_at(b, 20))
            }
            _ => return Err(IoError::Unsupported(format!("WAVE format tag {tag:#06x} (integer PCM only)"))),
        };
        let container_bytes = container_bits.div_ceil(8) as usize;
        if channels == 0 || !(1..=4).contains(&container_bytes) || block_align != container_bytes * channels as usize {
            return Err(IoError::Format("inconsistent fmt chunk".into()));
        }
        if valid_bits > container_bits {
            return Err(IoError::Format("valid bits exceed container size".into()));
        }
        let format = PcmFormat { sample_rate, channels, bits_per_sample: valid_bits, channel_mask };
        format.validate()?;
        let layout = SampleLayout { container_bytes, valid_bits, unsigned: container_bytes == 1 };
        Ok((format, layout, block_align))
    }
}

impl<R: Read + Send> PcmSource for WavReader<R> {
    fn format(&self) -> PcmFormat {
        self.format
    }

    fn total_samples(&self) -> Option<u64> {
        self.remaining.map(|r| r / self.block_align as u64)
    }

    fn read(&mut self, out: &mut Vec<i32>, max_frames: usize) -> Result<usize> {
        let mut want = (max_frames * self.block_align) as u64;
        if let Some(rem) = self.remaining {
            want = want.min(rem - rem % self.block_align as u64);
        }
        self.buf.resize(want as usize, 0);
        let got = read_exact_or_eof(&mut self.reader, &mut self.buf)?;
        let usable = got - got % self.block_align;
        if let Some(rem) = self.remaining.as_mut() {
            *rem -= got as u64;
            if got < want as usize {
                *rem = 0;
            }
        }
        self.layout.decode(&self.buf[..usable], out);
        Ok(usable / self.block_align)
    }
}
