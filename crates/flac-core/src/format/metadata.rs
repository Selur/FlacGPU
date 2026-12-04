//! Metadata block headers, SEEKTABLE, VORBIS_COMMENT and PADDING.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockType {
    StreamInfo = 0,
    Padding = 1,
    SeekTable = 3,
    VorbisComment = 4,
}

/// Bytes per seek point.
pub const SEEK_POINT_LEN: usize = 18;
/// Sample number marking a placeholder seek point.
pub const SEEK_PLACEHOLDER: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeekPoint {
    pub sample: u64,
    /// Byte offset of the frame header relative to the first frame.
    pub offset: u64,
    pub frame_samples: u16,
}

impl SeekPoint {
    pub const PLACEHOLDER: SeekPoint = SeekPoint { sample: SEEK_PLACEHOLDER, offset: 0, frame_samples: 0 };
}

/// Appends a metadata block header and payload.
pub fn write_block(out: &mut Vec<u8>, kind: BlockType, last: bool, payload: &[u8]) {
    assert!(payload.len() < (1 << 24), "metadata block too large");
    out.push(((last as u8) << 7) | kind as u8);
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(payload);
}

pub fn seek_table_payload(points: &[SeekPoint]) -> Vec<u8> {
    let mut out = Vec::with_capacity(points.len() * SEEK_POINT_LEN);
    for p in points {
        out.extend_from_slice(&p.sample.to_be_bytes());
        out.extend_from_slice(&p.offset.to_be_bytes());
        out.extend_from_slice(&p.frame_samples.to_be_bytes());
    }
    out
}

/// VORBIS_COMMENT payload: little-endian lengths, vendor string and `KEY=value` entries.
pub fn vorbis_comment_payload(vendor: &str, comments: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor.as_bytes());
    out.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for c in comments {
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        out.extend_from_slice(c.as_bytes());
    }
    out
}

/// Channel mask FLAC assumes for a channel count when no WAVEFORMATEXTENSIBLE_CHANNEL_MASK tag is present.
pub fn default_channel_mask(channels: u32) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x33,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x70F,
        8 => 0x63F,
        _ => 0,
    }
}
