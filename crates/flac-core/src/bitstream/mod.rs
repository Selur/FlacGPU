//! Bit-level output and FLAC checksums.

pub mod crc;
pub mod writer;

pub use crc::{crc8, crc16};
pub use writer::BitWriter;
