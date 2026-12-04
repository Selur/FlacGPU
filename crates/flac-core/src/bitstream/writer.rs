//! MSB-first bit writer.

/// Appends bits MSB-first into a byte vector. Fewer than 8 bits are pending between calls.
#[derive(Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    pending: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Wraps an existing buffer; new bits are appended after its current contents.
    pub fn from_vec(buf: Vec<u8>) -> Self {
        Self { buf, acc: 0, pending: 0 }
    }

    /// Writes the low `bits` bits of `value`.
    #[inline]
    pub fn write(&mut self, value: u64, bits: u32) {
        debug_assert!(bits <= 64);
        if bits > 32 {
            self.write32((value >> 32) as u32, bits - 32);
            self.write32(value as u32, 32);
        } else {
            self.write32(value as u32, bits);
        }
    }

    #[inline]
    fn write32(&mut self, value: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let masked = if bits == 32 { value as u64 } else { (value as u64) & ((1u64 << bits) - 1) };
        self.acc = (self.acc << bits) | masked;
        self.pending += bits;
        while self.pending >= 8 {
            self.pending -= 8;
            self.buf.push((self.acc >> self.pending) as u8);
        }
    }

    /// Writes a two's-complement value in `bits` bits.
    #[inline]
    pub fn write_signed(&mut self, value: i64, bits: u32) {
        self.write(value as u64, bits);
    }

    /// Writes `zeros` zero bits followed by a one bit.
    #[inline]
    pub fn write_unary(&mut self, mut zeros: u64) {
        while zeros >= 32 {
            self.write32(0, 32);
            zeros -= 32;
        }
        self.write32(1, zeros as u32 + 1);
    }

    /// Writes one zigzag-folded residual with Rice parameter `k`.
    #[inline]
    pub fn write_rice(&mut self, folded: u32, k: u32) {
        let q = (folded >> k) as u64;
        if q + 1 + k as u64 <= 32 {
            let low = if k == 0 { 0 } else { folded & ((1u32 << k) - 1) };
            self.write32((1u32 << k) | low, q as u32 + 1 + k);
        } else {
            self.write_unary(q);
            self.write(folded as u64, k);
        }
    }

    /// Writes a FLAC "UTF-8" coded number (up to 36 bits).
    pub fn write_utf8(&mut self, value: u64) {
        debug_assert!(value < (1u64 << 36));
        if value < 0x80 {
            self.write(value, 8);
            return;
        }
        let extra = match value {
            v if v < 0x800 => 1,
            v if v < 0x1_0000 => 2,
            v if v < 0x20_0000 => 3,
            v if v < 0x400_0000 => 4,
            v if v < 0x8000_0000 => 5,
            _ => 6,
        };
        let lead_marker: u64 = (0xFF00u64 >> (extra + 1)) & 0xFF;
        self.write(lead_marker | (value >> (6 * extra)), 8);
        for i in (0..extra).rev() {
            self.write(0x80 | ((value >> (6 * i)) & 0x3F), 8);
        }
    }

    /// Pads with zero bits up to the next byte boundary.
    pub fn byte_align(&mut self) {
        if self.pending > 0 {
            self.write32(0, 8 - self.pending);
        }
    }

    pub fn is_aligned(&self) -> bool {
        self.pending == 0
    }

    /// Total bits written so far, including the existing buffer contents.
    pub fn bit_len(&self) -> u64 {
        self.buf.len() as u64 * 8 + self.pending as u64
    }

    /// Bytes completed so far.
    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Returns the buffer; the writer must be byte aligned.
    pub fn into_bytes(self) -> Vec<u8> {
        assert!(self.pending == 0, "BitWriter::into_bytes on unaligned data");
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_and_alignment() {
        let mut w = BitWriter::new();
        w.write(0b101, 3);
        w.write(0x1F, 5);
        w.write(0xABCD_EF01_2345, 48);
        w.write(1, 1);
        w.byte_align();
        assert_eq!(w.into_bytes(), vec![0b1011_1111, 0xAB, 0xCD, 0xEF, 0x01, 0x23, 0x45, 0x80]);
    }

    #[test]
    fn utf8_numbers() {
        let cases: [(u64, &[u8]); 4] = [
            (0x7F, &[0x7F]),
            (0x80, &[0xC2, 0x80]),
            (0x800, &[0xE0, 0xA0, 0x80]),
            (0xF_FFFF_FFFF, &[0xFE, 0xBF, 0xBF, 0xBF, 0xBF, 0xBF, 0xBF]),
        ];
        for (value, expected) in cases {
            let mut w = BitWriter::new();
            w.write_utf8(value);
            assert_eq!(w.into_bytes(), expected, "value {value:#x}");
        }
    }

    #[test]
    fn rice_long_quotient() {
        let mut w = BitWriter::new();
        w.write_rice(100, 1);
        // 50 zeros, a one, then the low bit 0: 52 bits.
        assert_eq!(w.bit_len(), 52);
    }
}
