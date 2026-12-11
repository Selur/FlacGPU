//! Frame header and footer coding.

use super::ChannelAssignment;
use crate::bitstream::{BitWriter, crc8, crc16};

/// Parameters of one fixed-blocksize frame header.
#[derive(Clone, Copy, Debug)]
pub struct FrameHeader {
    pub block_size: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub assignment: ChannelAssignment,
    /// Frame number, or with `variable` blocking the number of the frame's first sample.
    pub frame_number: u64,
    /// Variable blocking strategy.
    pub variable: bool,
}

fn block_size_code(n: u32) -> (u64, Option<(u64, u32)>) {
    match n {
        192 => (1, None),
        576 | 1152 | 2304 | 4608 => (2 + (n / 576).trailing_zeros() as u64, None),
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 => (8 + (n / 256).trailing_zeros() as u64, None),
        _ if n <= 256 => (6, Some((n as u64 - 1, 8))),
        _ => (7, Some((n as u64 - 1, 16))),
    }
}

/// Sample rate header code plus optional trailing field; code 0 means "taken from STREAMINFO".
pub fn sample_rate_code(rate: u32) -> (u64, Option<(u64, u32)>) {
    match rate {
        88200 => (1, None),
        176400 => (2, None),
        192000 => (3, None),
        8000 => (4, None),
        16000 => (5, None),
        22050 => (6, None),
        24000 => (7, None),
        32000 => (8, None),
        44100 => (9, None),
        48000 => (10, None),
        96000 => (11, None),
        r if r % 1000 == 0 && r / 1000 <= 255 => (12, Some((r as u64 / 1000, 8))),
        r if r <= 65535 => (13, Some((r as u64, 16))),
        r if r % 10 == 0 && r / 10 <= 65535 => (14, Some((r as u64 / 10, 16))),
        _ => (0, None),
    }
}

/// Bits-per-sample header code; 0 means "taken from STREAMINFO".
pub fn bits_per_sample_code(bps: u32) -> u64 {
    match bps {
        8 => 1,
        12 => 2,
        16 => 4,
        20 => 5,
        24 => 6,
        32 => 7,
        _ => 0,
    }
}

impl FrameHeader {
    /// Writes the header including its CRC-8. The writer must be byte aligned at the frame start.
    pub fn write(&self, w: &mut BitWriter) {
        debug_assert!(w.is_aligned());
        let start = w.bytes().len();
        w.write(0xFFF8 | self.variable as u64, 16); // sync code, reserved bit, blocking strategy
        let (bs_code, bs_extra) = block_size_code(self.block_size);
        let (sr_code, sr_extra) = sample_rate_code(self.sample_rate);
        w.write(bs_code, 4);
        w.write(sr_code, 4);
        let ch_code = match self.assignment {
            ChannelAssignment::Independent => self.channels as u64 - 1,
            ChannelAssignment::LeftSide => 8,
            ChannelAssignment::SideRight => 9,
            ChannelAssignment::MidSide => 10,
        };
        w.write(ch_code, 4);
        w.write(bits_per_sample_code(self.bits_per_sample), 3);
        w.write(0, 1);
        w.write_utf8(self.frame_number);
        if let Some((v, bits)) = bs_extra {
            w.write(v, bits);
        }
        if let Some((v, bits)) = sr_extra {
            w.write(v, bits);
        }
        let crc = crc8(&w.bytes()[start..]);
        w.write(crc as u64, 8);
    }
}

/// Pads the frame to a byte boundary and appends the CRC-16 over `frame_start..`.
pub fn write_footer(w: &mut BitWriter, frame_start: usize) {
    w.byte_align();
    let crc = crc16(&w.bytes()[frame_start..]);
    w.write(crc as u64, 16);
}
