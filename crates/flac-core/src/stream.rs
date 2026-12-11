//! Stream-level output: metadata blocks, ordered frames, seek table and final STREAMINFO.

use std::io::{Seek, SeekFrom, Write};

use crate::format::metadata::{
    BlockType, RawBlock, SeekPoint, seek_table_payload, vorbis_comment_payload, write_block,
};
use crate::format::streaminfo::StreamInfo;

/// Parameters fixed before the first frame is written.
#[derive(Clone, Debug)]
pub struct StreamParams {
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub block_size: u32,
    /// Smallest block a variable-blocking stream may use (equal to `block_size` for fixed blocking); the
    /// STREAMINFO written first states this range, the final one the sizes actually used.
    pub min_block_size: u32,
    /// Known in advance (from the input header); None for unbounded input.
    pub total_samples: Option<u64>,
    /// Seek point spacing in samples; None disables the seek table.
    pub seek_interval: Option<u64>,
    pub padding: u32,
    pub vendor: String,
    pub comments: Vec<String>,
    /// Written after VORBIS_COMMENT in this order (pictures, cue sheet, application blocks).
    pub extra_blocks: Vec<RawBlock>,
}

/// Writes a FLAC stream; frames must arrive in order.
pub struct StreamWriter<W: Write> {
    out: W,
    info: StreamInfo,
    seek_targets: Vec<u64>,
    seek_points: Vec<SeekPoint>,
    /// Offset of the seek table payload from the stream start, if present.
    seek_table_pos: Option<u64>,
    frame_bytes: u64,
    samples: u64,
    frames: u64,
    /// Variable blocking: block sizes seen, the last frame's held back (STREAMINFO's minimum excludes it).
    variable: bool,
    last_block: Option<u32>,
    min_seen: Option<u32>,
    max_seen: u32,
}

/// Offset of the STREAMINFO payload: "fLaC" plus the 4-byte block header.
const STREAMINFO_POS: u64 = 8;

impl<W: Write> StreamWriter<W> {
    pub fn new(mut out: W, p: &StreamParams) -> std::io::Result<Self> {
        let info = StreamInfo {
            min_block_size: p.min_block_size.min(p.block_size) as u16,
            max_block_size: p.block_size as u16,
            sample_rate: p.sample_rate,
            channels: p.channels,
            bits_per_sample: p.bits_per_sample,
            total_samples: p.total_samples.unwrap_or(0),
            ..Default::default()
        };
        let seek_targets: Vec<u64> = match (p.total_samples, p.seek_interval) {
            (Some(total), Some(step)) if total > 0 && step > 0 => (0..total).step_by(step as usize).collect(),
            _ => Vec::new(),
        };

        let mut header = b"fLaC".to_vec();
        write_block(&mut header, BlockType::StreamInfo, false, &info.payload_bytes());
        let mut seek_table_pos = None;
        if !seek_targets.is_empty() {
            seek_table_pos = Some(header.len() as u64 + 4);
            let placeholders = vec![SeekPoint::PLACEHOLDER; seek_targets.len()];
            write_block(&mut header, BlockType::SeekTable, false, &seek_table_payload(&placeholders));
        }
        let vorbis = vorbis_comment_payload(&p.vendor, &p.comments);
        write_block(&mut header, BlockType::VorbisComment, p.padding == 0 && p.extra_blocks.is_empty(), &vorbis);
        for (i, block) in p.extra_blocks.iter().enumerate() {
            let last = p.padding == 0 && i + 1 == p.extra_blocks.len();
            write_block(&mut header, block.kind, last, &block.payload);
        }
        if p.padding > 0 {
            write_block(&mut header, BlockType::Padding, true, &vec![0u8; p.padding as usize]);
        }
        out.write_all(&header)?;
        Ok(Self {
            out,
            info,
            seek_targets,
            seek_points: Vec::new(),
            seek_table_pos,
            frame_bytes: 0,
            samples: 0,
            frames: 0,
            variable: p.min_block_size < p.block_size,
            last_block: None,
            min_seen: None,
            max_seen: 0,
        })
    }

    /// Appends one encoded frame holding `samples` inter-channel samples.
    pub fn write_frame(&mut self, frame: &[u8], samples: u32) -> std::io::Result<()> {
        let end = self.samples + samples as u64;
        while let Some(&target) = self.seek_targets.get(self.seek_points.len()) {
            if target >= end {
                break;
            }
            // Several targets inside one frame share a point; the duplicates become placeholders.
            if self.seek_points.last().is_some_and(|p| p.sample == self.samples) {
                self.seek_targets.remove(self.seek_points.len());
                continue;
            }
            self.seek_points.push(SeekPoint {
                sample: self.samples,
                offset: self.frame_bytes,
                frame_samples: samples as u16,
            });
        }
        self.out.write_all(frame)?;
        let len = frame.len() as u32;
        if self.frames == 0 || len < self.info.min_frame_size {
            self.info.min_frame_size = len;
        }
        self.info.max_frame_size = self.info.max_frame_size.max(len);
        self.frame_bytes += frame.len() as u64;
        self.samples = end;
        self.frames += 1;
        if let Some(prev) = self.last_block.replace(samples) {
            self.min_seen = Some(self.min_seen.map_or(prev, |m| m.min(prev)));
        }
        self.max_seen = self.max_seen.max(samples);
        Ok(())
    }

    pub fn samples_written(&self) -> u64 {
        self.samples
    }

    pub fn bytes_written(&self) -> u64 {
        self.frame_bytes
    }

    /// Final STREAMINFO for the samples written so far.
    pub fn stream_info(&self, md5: Option<[u8; 16]>) -> StreamInfo {
        let mut info = self.info.clone();
        if self.variable && self.frames > 0 {
            // The minimum excludes the last block unless it is the only one.
            info.min_block_size = self.min_seen.or(self.last_block).unwrap_or(0) as u16;
            info.max_block_size = self.max_seen as u16;
        }
        info.total_samples = self.samples;
        info.md5 = md5.unwrap_or([0; 16]);
        info
    }

    /// Finishes a non-seekable stream; header fields stay as written at the start.
    pub fn finish(mut self) -> std::io::Result<W> {
        self.out.flush()?;
        Ok(self.out)
    }
}

impl<W: Write + Seek> StreamWriter<W> {
    /// Rewrites STREAMINFO and the seek table with final values.
    pub fn finish_seekable(mut self, md5: Option<[u8; 16]>) -> std::io::Result<(W, StreamInfo)> {
        let info = self.stream_info(md5);
        let end = self.out.stream_position()?;
        self.out.seek(SeekFrom::Start(STREAMINFO_POS))?;
        self.out.write_all(&info.payload_bytes())?;
        if let Some(pos) = self.seek_table_pos {
            // Slots after the filled points keep their placeholder bytes.
            let payload = seek_table_payload(&self.seek_points);
            self.out.seek(SeekFrom::Start(pos))?;
            self.out.write_all(&payload)?;
        }
        self.out.seek(SeekFrom::Start(end))?;
        self.out.flush()?;
        Ok((self.out, info))
    }
}
