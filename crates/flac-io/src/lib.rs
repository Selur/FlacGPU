//! PCM input: WAV (RIFF/RF64, WAVE_FORMAT_EXTENSIBLE), FLAC and raw interleaved PCM.

pub mod flac;
pub mod pcm;
pub mod raw;
pub mod readers;
pub mod wav;

pub use pcm::{PcmFormat, PcmSource, SourceMetadata};
pub use readers::{RawSpec, open_input};

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("invalid input: {0}")]
    Format(String),
    #[error("unsupported input: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, IoError>;
