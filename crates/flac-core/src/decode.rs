//! Frame decoder for verification: decodes frames of a known stream back to PCM.
//!
//! Covers everything the FLAC format allows in a frame (fixed and variable blocking, all subframe types,
//! both Rice coding methods, escapes, wasted bits, stereo decorrelation) and checks both CRCs. Arithmetic wraps
//! so corrupt input ends in an error (range or CRC check) instead of an overflow.

use crate::bitstream::{crc8, crc16};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeError(pub String);

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DecodeError {}

fn err<T>(msg: impl Into<String>) -> Result<T, DecodeError> {
    Err(DecodeError(msg.into()))
}

/// MSB-first bit reader over a byte slice.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// The 64 bits starting at the byte holding `pos`; bytes past the end read as zero.
    fn word(&self) -> u64 {
        let byte = self.pos / 8;
        match self.data.get(byte..byte + 8) {
            Some(b) => u64::from_be_bytes(b.try_into().unwrap()),
            None => (0..8).fold(0u64, |w, i| (w << 8) | self.data.get(byte + i).copied().unwrap_or(0) as u64),
        }
    }

    fn read(&mut self, bits: u32) -> Result<u64, DecodeError> {
        if bits > 56 {
            let high = self.read(bits - 32)?;
            return Ok((high << 32) | self.read(32)?);
        }
        if bits == 0 {
            return Ok(0);
        }
        if self.pos + bits as usize > self.data.len() * 8 {
            return err("unexpected end of frame");
        }
        let v = (self.word() << (self.pos % 8)) >> (64 - bits);
        self.pos += bits as usize;
        Ok(v)
    }

    fn read_signed(&mut self, bits: u32) -> Result<i64, DecodeError> {
        if bits == 0 {
            return Ok(0);
        }
        let v = self.read(bits)?;
        Ok(((v << (64 - bits)) as i64) >> (64 - bits))
    }

    fn read_unary(&mut self) -> Result<u64, DecodeError> {
        let end = self.data.len() * 8;
        let mut zeros = 0u64;
        loop {
            if self.pos >= end {
                return err("unexpected end of frame");
            }
            // At least 57 bits of the word are valid after the shift; zero bits past the end are caught above.
            let bits = self.word() << (self.pos % 8);
            let run = bits.leading_zeros().min(57);
            if run < 57 {
                if self.pos + run as usize >= end {
                    return err("unexpected end of frame");
                }
                self.pos += run as usize + 1;
                return Ok(zeros + run as u64);
            }
            zeros += 57;
            self.pos += 57;
        }
    }

    fn read_utf8(&mut self) -> Result<u64, DecodeError> {
        let first = self.read(8)?;
        let extra = match first {
            0x00..=0x7F => return Ok(first),
            0xC0..=0xDF => 1,
            0xE0..=0xEF => 2,
            0xF0..=0xF7 => 3,
            0xF8..=0xFB => 4,
            0xFC..=0xFD => 5,
            0xFE => 6,
            _ => return err("invalid coded number"),
        };
        let mut v = first & (0x3F >> extra);
        for _ in 0..extra {
            let b = self.read(8)?;
            if b & 0xC0 != 0x80 {
                return err("invalid coded number continuation");
            }
            v = (v << 6) | (b & 0x3F);
        }
        Ok(v)
    }

    fn byte_pos(&self) -> usize {
        self.pos / 8
    }

    fn align(&mut self) {
        self.pos = self.pos.div_ceil(8) * 8;
    }
}

/// Stream parameters a frame may refer to.
#[derive(Clone, Copy, Debug)]
pub struct StreamFormat {
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
}

/// A decoded frame.
#[derive(Clone, Debug, Default)]
pub struct DecodedFrame {
    /// Frame number (fixed blocking) or first sample number (variable blocking).
    pub number: u64,
    pub variable_blocking: bool,
    /// One vector per channel.
    pub channels: Vec<Vec<i32>>,
    /// Bytes the frame occupied.
    pub length: usize,
}

fn fixed_predict(order: usize, s: &[i64], i: usize) -> i64 {
    match order {
        0 => 0,
        1 => s[i - 1],
        2 => s[i - 1].wrapping_mul(2).wrapping_sub(s[i - 2]),
        3 => s[i - 1].wrapping_mul(3).wrapping_sub(s[i - 2].wrapping_mul(3)).wrapping_add(s[i - 3]),
        _ => s[i - 1]
            .wrapping_mul(4)
            .wrapping_sub(s[i - 2].wrapping_mul(6))
            .wrapping_add(s[i - 3].wrapping_mul(4))
            .wrapping_sub(s[i - 4]),
    }
}

fn read_residual(r: &mut BitReader, n: usize, order: usize, out: &mut Vec<i64>) -> Result<(), DecodeError> {
    let method = r.read(2)?;
    let param_bits = match method {
        0 => 4,
        1 => 5,
        _ => return err("reserved residual coding method"),
    };
    let escape = (1u64 << param_bits) - 1;
    let porder = r.read(4)? as u32;
    let parts = 1usize << porder;
    if n % parts != 0 || (n >> porder) < order {
        return err("invalid partition order");
    }
    for p in 0..parts {
        let len = if p == 0 { (n >> porder) - order } else { n >> porder };
        let k = r.read(param_bits)?;
        if k == escape {
            let width = r.read(5)? as u32;
            for _ in 0..len {
                out.push(r.read_signed(width)?);
            }
        } else {
            for _ in 0..len {
                let q = r.read_unary()?;
                let low = r.read(k as u32)?;
                let u = (q << k) | low;
                out.push(((u >> 1) as i64) ^ -((u & 1) as i64));
            }
        }
    }
    Ok(())
}

fn read_subframe(r: &mut BitReader, n: usize, bps: u32) -> Result<Vec<i64>, DecodeError> {
    if r.read(1)? != 0 {
        return err("subframe padding bit set");
    }
    let kind = r.read(6)?;
    let wasted = if r.read(1)? == 1 { r.read_unary()? as u32 + 1 } else { 0 };
    if wasted >= bps {
        return err("wasted bits exceed sample size");
    }
    let bps = bps - wasted;
    let mut s: Vec<i64> = Vec::with_capacity(n);
    match kind {
        0 => {
            let v = r.read_signed(bps)?;
            s.resize(n, v);
        }
        1 => {
            for _ in 0..n {
                s.push(r.read_signed(bps)?);
            }
        }
        8..=12 => {
            let order = (kind - 8) as usize;
            if order > n {
                return err("fixed order exceeds block");
            }
            for _ in 0..order {
                s.push(r.read_signed(bps)?);
            }
            let mut res = Vec::with_capacity(n);
            read_residual(r, n, order, &mut res)?;
            for e in res {
                let i = s.len();
                s.push(fixed_predict(order, &s, i).wrapping_add(e));
            }
        }
        32..=63 => {
            let order = (kind - 31) as usize;
            if order > n {
                return err("LPC order exceeds block");
            }
            for _ in 0..order {
                s.push(r.read_signed(bps)?);
            }
            let precision = r.read(4)? as u32 + 1;
            if precision == 16 {
                return err("invalid coefficient precision");
            }
            let shift = r.read_signed(5)?;
            if shift < 0 {
                return err("negative LPC shift");
            }
            let coefs: Vec<i64> = (0..order).map(|_| r.read_signed(precision)).collect::<Result<_, _>>()?;
            let mut res = Vec::with_capacity(n);
            read_residual(r, n, order, &mut res)?;
            for e in res {
                let i = s.len();
                let pred =
                    coefs.iter().enumerate().fold(0i64, |acc, (j, c)| acc.wrapping_add(c.wrapping_mul(s[i - 1 - j])));
                s.push((pred >> shift).wrapping_add(e));
            }
        }
        _ => return err(format!("reserved subframe type {kind}")),
    }
    if wasted > 0 {
        s.iter_mut().for_each(|v| *v <<= wasted);
    }
    Ok(s)
}

const BLOCK_SIZES: [u32; 16] = [0, 192, 576, 1152, 2304, 4608, 0, 0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
const SAMPLE_RATES: [u32; 12] = [0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000];
const BITS: [u32; 8] = [0, 8, 12, 0, 16, 20, 24, 32];

/// Decodes the frame at the start of `data`.
pub fn decode_frame(data: &[u8], format: StreamFormat) -> Result<DecodedFrame, DecodeError> {
    let mut r = BitReader::new(data);
    if r.read(15)? != 0x7FFC {
        return err("missing frame sync code");
    }
    let variable_blocking = r.read(1)? == 1;
    let bs_code = r.read(4)? as usize;
    let sr_code = r.read(4)? as usize;
    let ch_code = r.read(4)?;
    let bps_code = r.read(3)? as usize;
    if r.read(1)? != 0 {
        return err("reserved header bit set");
    }
    let number = r.read_utf8()?;
    let n = match bs_code {
        0 => return err("reserved block size code"),
        6 => r.read(8)? as u32 + 1,
        7 => r.read(16)? as u32 + 1,
        c => BLOCK_SIZES[c],
    } as usize;
    let sample_rate = match sr_code {
        0 => format.sample_rate,
        12 => r.read(8)? as u32 * 1000,
        13 => r.read(16)? as u32,
        14 => r.read(16)? as u32 * 10,
        15 => return err("invalid sample rate code"),
        c => SAMPLE_RATES[c],
    };
    let bps = match bps_code {
        0 => format.bits_per_sample,
        3 => return err("reserved bit depth code"),
        c => BITS[c],
    };
    if sample_rate != format.sample_rate || bps != format.bits_per_sample {
        return err("frame header disagrees with stream format");
    }
    let header_end = r.byte_pos();
    let crc = r.read(8)? as u8;
    if crc != crc8(&data[..header_end]) {
        return err("frame header CRC mismatch");
    }
    let (count, side) = match ch_code {
        0..=7 => (ch_code as u32 + 1, None),
        8..=10 => (2, Some(ch_code)),
        _ => return err("reserved channel assignment"),
    };
    if count != format.channels {
        return err("channel count disagrees with stream format");
    }
    let mut chans = Vec::with_capacity(count as usize);
    for ch in 0..count {
        // The side channel carries one extra bit.
        let extra = match side {
            Some(8) if ch == 1 => 1,
            Some(9) if ch == 0 => 1,
            Some(10) if ch == 1 => 1,
            _ => 0,
        };
        chans.push(read_subframe(&mut r, n, bps + extra)?);
    }
    r.align();
    let end = r.byte_pos();
    let crc = r.read(16)? as u16;
    if crc != crc16(&data[..end]) {
        return err("frame CRC mismatch");
    }
    if let Some(mode) = side {
        let (a, b) = (chans[0].clone(), chans[1].clone());
        for i in 0..n {
            let (l, rr) = match mode {
                8 => (a[i], a[i].wrapping_sub(b[i])),
                9 => (a[i].wrapping_add(b[i]), b[i]),
                _ => {
                    let side = b[i];
                    let mid = (a[i] << 1) | (side & 1);
                    (mid.wrapping_add(side) >> 1, mid.wrapping_sub(side) >> 1)
                }
            };
            chans[0][i] = l;
            chans[1][i] = rr;
        }
    }
    let limit = 1i64 << (bps - 1);
    let mut channels = Vec::with_capacity(chans.len());
    for c in chans {
        if c.iter().any(|&v| v < -limit || v >= limit) {
            return err("decoded sample outside the sample size");
        }
        channels.push(c.into_iter().map(|v| v as i32).collect());
    }
    Ok(DecodedFrame { number, variable_blocking, channels, length: end + 2 })
}
