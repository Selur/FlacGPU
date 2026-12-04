//! FLAC input: metadata blocks and frames decoded with the frame decoder of `flac-core`.

use std::io::Read;

use flac_core::decode::{StreamFormat, decode_frame};
use flac_core::format::metadata::{BlockType, RawBlock, parse_vorbis_comment};
use flac_core::format::streaminfo::{STREAMINFO_LEN, StreamInfo};

use crate::pcm::{PcmFormat, PcmSource, SourceMetadata};
use crate::{IoError, Result};

/// Bytes kept ahead of the decode position. A verbatim frame of the largest block size with 8 channels of
/// 24 bits (plus the side channel bit) needs about 1.6 MB.
const WINDOW: usize = 2 << 20;
/// Largest window tried before a frame that does not decode counts as corrupt; frames can exceed the verbatim
/// size when an encoder picks poor Rice parameters.
const MAX_WINDOW: usize = 64 << 20;
/// Bytes read beyond the window in one refill, so the buffer is compacted about once per megabyte.
const READ_CHUNK: usize = 1 << 20;

/// Comment holding the speaker mask of channel layouts other than the FLAC default.
const CHANNEL_MASK_TAG: &str = "WAVEFORMATEXTENSIBLE_CHANNEL_MASK";

pub struct FlacReader<R: Read> {
    reader: R,
    format: PcmFormat,
    stream: StreamFormat,
    info: StreamInfo,
    vorbis: Option<Vec<u8>>,
    blocks: Vec<RawBlock>,
    buf: Vec<u8>,
    /// Decode position in `buf`.
    pos: usize,
    eof: bool,
    window: usize,
    frames: u64,
    samples: u64,
    variable_blocking: Option<bool>,
    /// Interleaved samples of the last decoded frame not yet handed out.
    pending: Vec<i32>,
    pending_pos: usize,
}

fn truncated(e: std::io::Error) -> IoError {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        IoError::Format("truncated FLAC metadata".into())
    } else {
        e.into()
    }
}

fn is_channel_mask(comment: &str) -> bool {
    comment.split_once('=').is_some_and(|(key, _)| key.eq_ignore_ascii_case(CHANNEL_MASK_TAG))
}

/// Speaker mask from a WAVEFORMATEXTENSIBLE_CHANNEL_MASK comment ("0x..." or decimal).
fn channel_mask(comments: &[String]) -> Option<u32> {
    let value = comments.iter().find(|c| is_channel_mask(c))?.split_once('=')?.1.trim();
    match value.strip_prefix("0x").or_else(|| value.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => value.parse().ok(),
    }
}

impl<R: Read> FlacReader<R> {
    /// Reads the metadata blocks; the "fLaC" signature has already been consumed.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut info = None;
        let mut vorbis = None;
        let mut blocks = Vec::new();
        loop {
            let mut head = [0u8; 4];
            reader.read_exact(&mut head).map_err(truncated)?;
            let last = head[0] & 0x80 != 0;
            let kind = head[0] & 0x7F;
            let len = u32::from_be_bytes([0, head[1], head[2], head[3]]) as u64;
            if info.is_none() && kind != BlockType::StreamInfo as u8 {
                return Err(IoError::Format("first metadata block is not STREAMINFO".into()));
            }
            let mut payload = Vec::new();
            // `take` keeps a lying length from allocating more than the input holds.
            (&mut reader).take(len).read_to_end(&mut payload)?;
            if payload.len() as u64 != len {
                return Err(IoError::Format("truncated FLAC metadata".into()));
            }
            let copied = match kind {
                0 => {
                    if info.is_some() || payload.len() != STREAMINFO_LEN {
                        return Err(IoError::Format("invalid STREAMINFO block".into()));
                    }
                    info = StreamInfo::parse(&payload);
                    None
                }
                4 if vorbis.is_some() => {
                    return Err(IoError::Format("more than one VORBIS_COMMENT block".into()));
                }
                4 => {
                    vorbis = Some(payload);
                    None
                }
                2 => Some((BlockType::Application, payload)),
                5 => Some((BlockType::CueSheet, payload)),
                6 => Some((BlockType::Picture, payload)),
                127 => return Err(IoError::Format("invalid metadata block type 127".into())),
                // PADDING and SEEKTABLE are rebuilt; reserved types have no defined meaning to copy.
                _ => None,
            };
            if let Some((kind, payload)) = copied {
                blocks.push(RawBlock { kind, payload });
            }
            if last {
                break;
            }
        }
        let info = info.expect("checked for the first block");
        let comments = vorbis.as_deref().and_then(parse_vorbis_comment).map(|(_, c)| c).unwrap_or_default();
        let format = PcmFormat {
            sample_rate: info.sample_rate,
            channels: info.channels,
            bits_per_sample: info.bits_per_sample,
            channel_mask: channel_mask(&comments).unwrap_or(0),
        };
        format.validate()?;
        let stream = StreamFormat {
            sample_rate: info.sample_rate,
            channels: info.channels,
            bits_per_sample: info.bits_per_sample,
        };
        Ok(Self {
            reader,
            format,
            stream,
            info,
            vorbis,
            blocks,
            buf: Vec::new(),
            pos: 0,
            eof: false,
            window: WINDOW,
            frames: 0,
            samples: 0,
            variable_blocking: None,
            pending: Vec::new(),
            pending_pos: 0,
        })
    }

    fn total(&self) -> Option<u64> {
        (self.info.total_samples > 0).then_some(self.info.total_samples)
    }

    /// Ensures at least `want` bytes after `pos` unless the input ends first.
    fn fill(&mut self, want: usize) -> Result<()> {
        if self.eof || self.buf.len() - self.pos >= want {
            return Ok(());
        }
        self.buf.drain(..self.pos);
        self.pos = 0;
        let mut filled = self.buf.len();
        self.buf.resize(want + READ_CHUNK, 0);
        while filled < self.buf.len() {
            match self.reader.read(&mut self.buf[filled..]) {
                Ok(0) => {
                    self.eof = true;
                    break;
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        self.buf.truncate(filled);
        Ok(())
    }

    /// Decodes the next frame into `pending`; false at the end of the stream.
    fn decode_next(&mut self) -> Result<bool> {
        let total = self.total();
        // Data after the stated sample count (e.g. an ID3v1 tag) is not audio.
        if total.is_some_and(|t| self.samples >= t) {
            return Ok(false);
        }
        let frame = loop {
            self.fill(self.window)?;
            if self.pos == self.buf.len() {
                if let Some(t) = total {
                    return Err(IoError::Format(format!("FLAC stream ends after {} of {t} samples", self.samples)));
                }
                return Ok(false);
            }
            match decode_frame(&self.buf[self.pos..], self.stream) {
                Ok(frame) => break frame,
                // The frame may extend past the window; retry with more data before calling it corrupt.
                Err(_) if !self.eof && self.window < MAX_WINDOW => self.window *= 2,
                Err(e) => return Err(IoError::Format(format!("FLAC frame {}: {e}", self.frames))),
            }
        };
        if *self.variable_blocking.get_or_insert(frame.variable_blocking) != frame.variable_blocking {
            return Err(IoError::Format(format!("FLAC frame {}: blocking strategy changes", self.frames)));
        }
        let expected = if frame.variable_blocking { self.samples } else { self.frames };
        if frame.number != expected {
            return Err(IoError::Format(format!(
                "FLAC frame {}: number {} where {expected} was expected (missing or reordered frames)",
                self.frames, frame.number
            )));
        }
        let n = frame.channels[0].len();
        if total.is_some_and(|t| self.samples + n as u64 > t) {
            return Err(IoError::Format("FLAC stream holds more samples than STREAMINFO states".into()));
        }
        self.pending.clear();
        self.pending_pos = 0;
        for i in 0..n {
            self.pending.extend(frame.channels.iter().map(|c| c[i]));
        }
        self.pos += frame.length;
        self.frames += 1;
        self.samples += n as u64;
        Ok(true)
    }
}

impl<R: Read + Send> PcmSource for FlacReader<R> {
    fn format(&self) -> PcmFormat {
        self.format
    }

    fn total_samples(&self) -> Option<u64> {
        self.total()
    }

    fn read(&mut self, out: &mut Vec<i32>, max_frames: usize) -> Result<usize> {
        let nch = self.format.channels as usize;
        let mut got = 0;
        while got < max_frames {
            if self.pending_pos == self.pending.len() && !self.decode_next()? {
                break;
            }
            let take = ((self.pending.len() - self.pending_pos) / nch).min(max_frames - got);
            out.extend_from_slice(&self.pending[self.pending_pos..self.pending_pos + take * nch]);
            self.pending_pos += take * nch;
            got += take;
        }
        Ok(got)
    }

    fn metadata(&self) -> Result<SourceMetadata> {
        let comments = match &self.vorbis {
            Some(payload) => {
                let (_, comments) = parse_vorbis_comment(payload)
                    .ok_or_else(|| IoError::Format("malformed VORBIS_COMMENT block".into()))?;
                // The encoder writes the channel mask itself from the input format.
                comments.into_iter().filter(|c| !is_channel_mask(c)).collect()
            }
            None => Vec::new(),
        };
        Ok(SourceMetadata { comments, blocks: self.blocks.clone() })
    }

    fn expected_md5(&self) -> Option<[u8; 16]> {
        (self.info.md5 != [0; 16]).then_some(self.info.md5)
    }
}
