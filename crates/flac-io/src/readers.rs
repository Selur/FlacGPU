//! Input selection by signature.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::pcm::{PcmFormat, PcmSource};
use crate::raw::RawReader;
use crate::wav::WavReader;
use crate::{IoError, Result};

/// Layout of headerless input.
#[derive(Clone, Copy, Debug)]
pub struct RawSpec {
    pub format: PcmFormat,
    pub container_bytes: usize,
}

/// Opens a WAV file (or stdin for "-"); with `raw` set, reads headerless PCM instead.
pub fn open_input(path: &Path, raw: Option<RawSpec>) -> Result<Box<dyn PcmSource>> {
    let stdin = path.as_os_str() == "-";
    let mut reader: Box<dyn Read + Send> = if stdin {
        Box::new(BufReader::with_capacity(1 << 20, std::io::stdin()))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, File::open(path)?))
    };
    if let Some(spec) = raw {
        let total = if stdin { None } else { Some(std::fs::metadata(path)?.len()) };
        return Ok(Box::new(RawReader::new(reader, spec.format, spec.container_bytes, total)?));
    }
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    match &magic {
        b"RIFF" | b"RF64" => Ok(Box::new(WavReader::new(reader, magic)?)),
        b"fLaC" => Err(IoError::Unsupported("FLAC input (decode to WAV first)".into())),
        _ => Err(IoError::Format("unknown input format (expected RIFF/RF64 WAVE)".into())),
    }
}
