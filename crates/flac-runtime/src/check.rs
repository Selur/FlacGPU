//! `--test`: decodes a whole FLAC stream and checks it without encoding anything.
//!
//! The FLAC reader checks every frame while decoding (sync, header, CRC-8, CRC-16, sample count against STREAMINFO);
//! this adds the MD5 of the decoded PCM against the one stored in STREAMINFO. Hashing runs on its own thread.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use flac_io::PcmSource;
use md5::{Digest, Md5};

use crate::scheduler::{Progress, md5_input};
use crate::{Error, Result};

/// Outcome of the MD5 comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Md5Check {
    /// The decoded PCM matches the stored MD5.
    Matches,
    /// The stream stores no MD5 (all zero), so only the frames were checked.
    NotStored,
}

#[derive(Clone, Debug)]
pub struct CheckStats {
    pub samples: u64,
    pub md5: Md5Check,
    pub elapsed: Duration,
}

/// Sample frames read per chunk.
const CHUNK: usize = 1 << 18;

/// Decodes `source` (a FLAC stream) to the end and checks it; any damage is an error.
pub fn check(mut source: Box<dyn PcmSource>, progress: Progress) -> Result<CheckStats> {
    let start = Instant::now();
    if !source.is_flac() {
        return Err(Error::Config("--test needs FLAC input".into()));
    }
    let format = source.format();
    let width = format.md5_bytes();
    let total = source.total_samples();
    let stored = source.expected_md5();
    let channels = format.channels as usize;
    // Two buffers in flight between the reader and the hasher.
    let (to_hasher, chunks) = mpsc::sync_channel::<Vec<i32>>(2);
    let (to_reader, spare) = mpsc::channel::<Vec<i32>>();
    let hasher = std::thread::spawn(move || {
        let mut md5 = Md5::new();
        let mut bytes = Vec::new();
        for chunk in chunks {
            md5_input(&chunk, width, &mut bytes);
            md5.update(&bytes);
            let _ = to_reader.send(chunk);
        }
        <[u8; 16]>::from(md5.finalize())
    });
    let mut samples = 0u64;
    let read = (|| -> Result<()> {
        loop {
            let mut buf = spare.try_recv().unwrap_or_default();
            buf.clear();
            let n = source.read(&mut buf, CHUNK)?;
            if n == 0 {
                return Ok(());
            }
            samples += n as u64;
            debug_assert_eq!(buf.len(), n * channels);
            progress(samples, total);
            if to_hasher.send(buf).is_err() {
                return Ok(());
            }
        }
    })();
    drop(to_hasher);
    let digest = hasher.join().expect("hasher thread panicked");
    read?;
    if let Some(t) = total {
        if samples != t {
            return Err(Error::Verify(format!("stream holds {samples} samples, STREAMINFO states {t}")));
        }
    }
    let md5 = match stored {
        Some(want) if want != digest => {
            return Err(Error::Verify("decoded audio does not match the MD5 stored in STREAMINFO".into()));
        }
        Some(_) => Md5Check::Matches,
        None => Md5Check::NotStored,
    };
    Ok(CheckStats { samples, md5, elapsed: start.elapsed() })
}
