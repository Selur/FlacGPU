//! Hardware detection, backend selection and the parallel encoding pipeline.

pub mod check;
pub mod configuration;
pub mod hardware;
mod md5fast;
pub mod scheduler;

pub use check::{CheckStats, Md5Check, check};
pub use configuration::{Backend, EncodeOptions};
pub use scheduler::{EncodeStats, GpuCache, Output, encode, encode_with_gpu_cache};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Core(#[from] flac_core::Error),
    #[error(transparent)]
    Input(#[from] flac_io::IoError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Config(String),
    #[error("GPU: {0}")]
    Gpu(String),
    #[error("verification failed: {0}")]
    Verify(String),
}

pub type Result<T> = std::result::Result<T, Error>;
