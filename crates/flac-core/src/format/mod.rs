//! FLAC format structures and header coding (RFC 9639).

pub mod frame;
pub mod metadata;
pub mod streaminfo;
pub mod subframe;

/// Largest predictor order the format allows.
pub const MAX_LPC_ORDER: usize = 32;
/// Largest LPC order allowed in the streamable subset for sample rates up to 48 kHz.
pub const SUBSET_MAX_LPC_ORDER_48K: usize = 12;
/// Largest Rice partition order allowed in the streamable subset.
pub const SUBSET_MAX_PARTITION_ORDER: u32 = 8;
/// Largest Rice partition order the format allows.
pub const MAX_PARTITION_ORDER: u32 = 15;
/// Largest block size allowed in the streamable subset for sample rates up to 48 kHz.
pub const SUBSET_MAX_BLOCK_SIZE_48K: usize = 4608;
/// Largest block size allowed in the streamable subset.
pub const SUBSET_MAX_BLOCK_SIZE: usize = 16384;
/// Largest block size the format allows.
pub const MAX_BLOCK_SIZE: usize = 65535;
/// Smallest block size allowed for any frame but the last.
pub const MIN_BLOCK_SIZE: usize = 16;
/// Smallest and largest quantized LPC coefficient precision.
pub const MIN_QLP_PRECISION: u32 = 5;
pub const MAX_QLP_PRECISION: u32 = 15;

/// Inter-channel decorrelation of a frame (frame header channel assignment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelAssignment {
    Independent,
    LeftSide,
    SideRight,
    MidSide,
}
