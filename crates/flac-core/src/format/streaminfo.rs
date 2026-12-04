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

    pub fn payload_bytes(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        self.write_payload(&mut w);
        w.into_bytes()
    }
}
