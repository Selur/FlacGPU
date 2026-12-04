//! Input selection by signature.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::flac::FlacReader;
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

/// Opens a WAV or FLAC file (or stdin for "-"); with `raw` set, reads headerless PCM instead.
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
    if magic.starts_with(b"ID3") {
        skip_id3v2(&mut reader, magic[3])?;
        reader.read_exact(&mut magic)?;
        if &magic != b"fLaC" {
            return Err(IoError::Format("ID3v2 tag not followed by a FLAC stream".into()));
        }
    }
    match &magic {
        b"RIFF" | b"RF64" => Ok(Box::new(WavReader::new(reader, magic)?)),
        b"fLaC" => Ok(Box::new(FlacReader::new(reader)?)),
        _ => Err(IoError::Format("unknown input format (expected RIFF/RF64 WAVE or FLAC)".into())),
    }
}

/// Skips an ID3v2 tag whose "ID3" and major version byte are already read; some taggers put one before "fLaC".
fn skip_id3v2(reader: &mut dyn Read, major: u8) -> Result<()> {
    let mut head = [0u8; 6];
    reader.read_exact(&mut head)?;
    if major == 0xFF || head[2..].iter().any(|b| b & 0x80 != 0) {
        return Err(IoError::Format("invalid ID3v2 header".into()));
    }
    let size = head[2..].iter().fold(0u64, |v, &b| (v << 7) | b as u64);
    let footer = if head[1] & 0x10 != 0 { 10 } else { 0 };
    let skipped = std::io::copy(&mut reader.take(size + footer), &mut std::io::sink())?;
    if skipped != size + footer {
        return Err(IoError::Format("truncated ID3v2 tag".into()));
    }
    Ok(())
}
