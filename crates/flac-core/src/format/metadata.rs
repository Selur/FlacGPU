//! Metadata block headers, SEEKTABLE, VORBIS_COMMENT, PADDING and blocks copied verbatim.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockType {
    StreamInfo = 0,
    Padding = 1,
    Application = 2,
    SeekTable = 3,
    VorbisComment = 4,
    CueSheet = 5,
    Picture = 6,
}

/// A metadata block whose payload is copied unchanged from another stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawBlock {
    pub kind: BlockType,
    pub payload: Vec<u8>,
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

/// Parses a VORBIS_COMMENT payload into the vendor string and the `KEY=value` entries.
pub fn parse_vorbis_comment(payload: &[u8]) -> Option<(String, Vec<String>)> {
    fn take<'a>(rest: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        let (head, tail) = rest.split_at_checked(n)?;
        *rest = tail;
        Some(head)
    }
    fn length(rest: &mut &[u8]) -> Option<usize> {
        Some(u32::from_le_bytes(take(rest, 4)?.try_into().ok()?) as usize)
    }
    fn string(rest: &mut &[u8]) -> Option<String> {
        let len = length(rest)?;
        String::from_utf8(take(rest, len)?.to_vec()).ok()
    }
    let mut rest = payload;
    let vendor = string(&mut rest)?;
    let count = length(&mut rest)?;
    // Each entry needs at least its 4-byte length, which bounds the allocation.
    let mut comments = Vec::with_capacity(count.min(rest.len() / 4));
    for _ in 0..count {
        comments.push(string(&mut rest)?);
    }
    Some((vendor, comments))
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
