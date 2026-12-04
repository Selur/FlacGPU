//! STREAMINFO metadata block.

use crate::bitstream::BitWriter;

/// Payload size of a STREAMINFO block in bytes.
pub const STREAMINFO_LEN: usize = 34;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamInfo {
    pub min_block_size: u16,
    pub max_block_size: u16,
    /// 0 means unknown.
    pub min_frame_size: u32,
    /// 0 means unknown.
    pub max_frame_size: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    /// 0 means unknown.
    pub total_samples: u64,
    /// All zero means unknown.
    pub md5: [u8; 16],
}

impl StreamInfo {
    /// Writes the 34-byte payload (without block header).
    pub fn write_payload(&self, w: &mut BitWriter) {
        w.write(self.min_block_size as u64, 16);
        w.write(self.max_block_size as u64, 16);
        w.write(self.min_frame_size.min(0xFF_FFFF) as u64, 24);
        w.write(self.max_frame_size.min(0xFF_FFFF) as u64, 24);
        w.write(self.sample_rate as u64, 20);
        w.write(self.channels as u64 - 1, 3);
        w.write(self.bits_per_sample as u64 - 1, 5);
        w.write(self.total_samples & ((1u64 << 36) - 1), 36);
        for b in self.md5 {
            w.write(b as u64, 8);
        }
    }

    /// Parses a 34-byte payload; None if it is too short.
    pub fn parse(payload: &[u8]) -> Option<StreamInfo> {
        let b: &[u8; STREAMINFO_LEN] = payload.get(..STREAMINFO_LEN)?.try_into().ok()?;
        let be = |r: std::ops::Range<usize>| b[r].iter().fold(0u64, |v, &x| (v << 8) | x as u64);
        let packed = be(10..18);
        Some(StreamInfo {
            min_block_size: be(0..2) as u16,
            max_block_size: be(2..4) as u16,
            min_frame_size: be(4..7) as u32,
            max_frame_size: be(7..10) as u32,
            sample_rate: (packed >> 44) as u32,
            channels: ((packed >> 41) & 7) as u32 + 1,
            bits_per_sample: ((packed >> 36) & 31) as u32 + 1,
            total_samples: packed & ((1u64 << 36) - 1),
            md5: b[18..34].try_into().unwrap(),
        })
    }

    pub fn payload_bytes(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        self.write_payload(&mut w);
        w.into_bytes()
    }
}
