//! Subframe representation, exact size accounting and writing.

use crate::bitstream::BitWriter;

/// Predictor model of a subframe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubframeKind {
    Constant,
    Verbatim,
    Fixed { order: u32 },
    Lpc { order: u32, precision: u32, shift: u32, coefs: [i32; 32] },
}

impl SubframeKind {
    pub fn order(&self) -> usize {
        match self {
            SubframeKind::Constant | SubframeKind::Verbatim => 0,
            SubframeKind::Fixed { order } | SubframeKind::Lpc { order, .. } => *order as usize,
        }
    }
}

/// Partitioned Rice coding of a residual. A parameter equal to `escape_code()` marks a verbatim partition.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RiceCoding {
    /// 4 (coding method 0) or 5 (coding method 1).
    pub param_bits: u32,
    pub partition_order: u32,
    pub params: Vec<u8>,
    /// Sample width of escaped partitions; unused entries are 0.
    pub escape_widths: Vec<u8>,
}

impl RiceCoding {
    pub fn escape_code(&self) -> u8 {
        if self.param_bits == 4 { 15 } else { 31 }
    }
}

/// Bits of the subframe header including the wasted-bits field.
pub fn header_bits(wasted_bits: u32) -> u64 {
    8 + wasted_bits as u64
}

/// A fully decided subframe. `bits` is the exact encoded size and must match what `write` emits.
#[derive(Clone, Debug)]
pub struct Subframe {
    pub kind: SubframeKind,
    pub wasted_bits: u32,
    /// Sample width after removing wasted bits.
    pub bps: u32,
    pub rice: RiceCoding,
    pub bits: u64,
}

#[inline]
pub fn fold(r: i32) -> u32 {
    ((r as u32) << 1) ^ ((r >> 31) as u32)
}

impl Subframe {
    /// Writes the subframe. `samples` are the wasted-bit-shifted channel samples, `residual` excludes warm-up.
    pub fn write(&self, w: &mut BitWriter, samples: &[i32], residual: &[i32]) {
        let start = w.bit_len();
        let type_code: u64 = match &self.kind {
            SubframeKind::Constant => 0,
            SubframeKind::Verbatim => 1,
            SubframeKind::Fixed { order } => 8 | *order as u64,
            SubframeKind::Lpc { order, .. } => 32 | (*order as u64 - 1),
        };
        w.write(type_code, 7);
        if self.wasted_bits > 0 {
            w.write(1, 1);
            w.write_unary(self.wasted_bits as u64 - 1);
        } else {
            w.write(0, 1);
        }
        match &self.kind {
            SubframeKind::Constant => w.write_signed(samples[0] as i64, self.bps),
            SubframeKind::Verbatim => {
                for &s in samples {
                    w.write_signed(s as i64, self.bps);
                }
            }
            SubframeKind::Fixed { order } => {
                for &s in &samples[..*order as usize] {
                    w.write_signed(s as i64, self.bps);
                }
                self.write_residual(w, samples.len(), residual);
            }
            SubframeKind::Lpc { order, precision, shift, coefs } => {
                for &s in &samples[..*order as usize] {
                    w.write_signed(s as i64, self.bps);
                }
                w.write(*precision as u64 - 1, 4);
                w.write(*shift as u64, 5);
                for &c in &coefs[..*order as usize] {
                    w.write_signed(c as i64, *precision);
                }
                self.write_residual(w, samples.len(), residual);
            }
        }
        debug_assert_eq!(w.bit_len() - start, self.bits, "subframe size accounting mismatch for {:?}", self.kind);
    }

    fn write_residual(&self, w: &mut BitWriter, block_size: usize, residual: &[i32]) {
        let rc = &self.rice;
        w.write(if rc.param_bits == 4 { 0 } else { 1 }, 2);
        w.write(rc.partition_order as u64, 4);
        let part_len = block_size >> rc.partition_order;
        let order = self.kind.order();
        let mut pos = 0usize;
        for (p, &k) in rc.params.iter().enumerate() {
            let len = if p == 0 { part_len - order } else { part_len };
            let part = &residual[pos..pos + len];
            pos += len;
            w.write(k as u64, rc.param_bits);
            if k == rc.escape_code() {
                let width = rc.escape_widths[p] as u32;
                w.write(width as u64, 5);
                if width > 0 {
                    for &r in part {
                        w.write_signed(r as i64, width);
                    }
                }
            } else {
                for &r in part {
                    w.write_rice(fold(r), k as u32);
                }
            }
        }
    }
}
