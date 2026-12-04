//! Backend-neutral FLAC core: format structures, bitstream writing and the scalar reference encoder.
//!
//! The scalar code in this crate is the correctness oracle for every optimized CPU and GPU path.

pub mod bitstream;
pub mod decode;
pub mod encoding;
pub mod format;
pub mod stream;

pub use encoding::config::{EncoderConfig, OrderSearch, StereoSearch};
pub use encoding::frame::FrameEncoder;
pub use encoding::kernels::{DspKernels, ScalarKernels};

/// Errors raised by the core while validating or encoding a stream.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unsupported stream parameters: {0}")]
    Unsupported(String),
    #[error("setting outside the FLAC streamable subset: {0} (allow with --lax)")]
    NotSubset(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
