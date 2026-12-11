//! FLAC input: streams built with the `flac-core` encoder decode back to their samples; metadata comes through;
//! malformed streams end in an error, never in a panic or an endless loop.

use std::io::Cursor;

use flac_core::encoding::frame::FrameFormat;
use flac_core::format::metadata::{BlockType, RawBlock};
use flac_core::stream::{StreamParams, StreamWriter};
use flac_core::{EncoderConfig, FrameEncoder, ScalarKernels};
use flac_io::flac::FlacReader;
use flac_io::{IoError, PcmSource};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Sine plus noise per channel, `n` samples each.
fn signal(channels: usize, n: usize, bits: u32, seed: u64) -> Vec<Vec<i32>> {
    let mut rng = Rng(seed);
    let amp = ((1i64 << (bits - 1)) - 1) as f64 * 0.6;
    let noise = (1i64 << (bits - 4).max(1)) as u64;
    (0..channels)
        .map(|c| {
            (0..n)
                .map(|i| {
                    let s = amp * (i as f64 * 0.01 * (c + 1) as f64).sin();
                    s as i32 + (rng.next() % noise) as i32 - (noise / 2) as i32
                })
                .collect()
        })
        .collect()
}

struct Built {
    bytes: Vec<u8>,
    channels: Vec<Vec<i32>>,
}

/// Encodes `channels` at level 5 with `block_size`; `total` false leaves STREAMINFO's sample count at 0.
fn build(
    channels: Vec<Vec<i32>>,
    bits: u32,
    block_size: usize,
    total: bool,
    comments: Vec<String>,
    extra_blocks: Vec<RawBlock>,
) -> Built {
    let n = channels[0].len();
    let params = StreamParams {
        sample_rate: 44100,
        channels: channels.len() as u32,
        bits_per_sample: bits,
        block_size: block_size as u32,
        min_block_size: block_size as u32,
        total_samples: total.then_some(n as u64),
        seek_interval: None,
        padding: 16,
        vendor: "test".into(),
        comments,
        extra_blocks,
    };
    let mut cfg = EncoderConfig::level(5).unwrap();
    cfg.block_size = block_size;
    let mut enc = FrameEncoder::new(cfg, &ScalarKernels);
    let mut writer = StreamWriter::new(Cursor::new(Vec::new()), &params).unwrap();
    let format = FrameFormat { sample_rate: 44100, bits_per_sample: bits };
    for (number, start) in (0..n).step_by(block_size).enumerate() {
        let end = (start + block_size).min(n);
        let slices: Vec<&[i32]> = channels.iter().map(|c| &c[start..end]).collect();
        let mut frame = Vec::new();
        enc.encode(&slices, format, number as u64, &mut frame);
        writer.write_frame(&frame, (end - start) as u32).unwrap();
    }
    let bytes = if total { writer.finish_seekable(None).unwrap().0 } else { writer.finish().unwrap() }.into_inner();
    Built { bytes, channels }
}

fn open(bytes: &[u8]) -> flac_io::Result<FlacReader<Cursor<Vec<u8>>>> {
    assert_eq!(&bytes[..4], b"fLaC");
    FlacReader::new(Cursor::new(bytes[4..].to_vec()))
}

fn interleave(chans: &[Vec<i32>]) -> Vec<i32> {
    let n = chans[0].len();
    (0..n).flat_map(|i| chans.iter().map(move |c| c[i])).collect()
}

#[test]
fn decodes_to_input_with_any_read_size() {
    for (channels, bits, block, n) in [(2, 16, 4096, 20000), (1, 8, 192, 1000), (8, 24, 1152, 5000), (6, 20, 576, 577)]
    {
        let built = build(signal(channels, n, bits, 7), bits, block, true, Vec::new(), Vec::new());
        let want = interleave(&built.channels);
        for read_size in [1usize, 7, 1000, 4096, 1 << 16] {
            let mut reader = open(&built.bytes).unwrap();
            assert_eq!(reader.total_samples(), Some(n as u64));
            let fmt = reader.format();
            assert_eq!((fmt.channels, fmt.bits_per_sample, fmt.sample_rate), (channels as u32, bits, 44100));
            let mut got = Vec::new();
            loop {
                let before = got.len();
                let count = reader.read(&mut got, read_size).unwrap();
                assert_eq!(got.len() - before, count * channels, "samples appended match the returned count");
                if count < read_size {
                    // A short read means the end; the next one returns 0.
                    assert_eq!(reader.read(&mut got, read_size).unwrap(), 0);
                    break;
                }
            }
            assert!(got == want, "{channels} ch {bits} bit, read size {read_size}: decoded samples differ");
        }
    }
}

#[test]
fn reads_stream_without_sample_count() {
    let built = build(signal(2, 9000, 16, 3), 16, 4096, false, Vec::new(), Vec::new());
    let mut reader = open(&built.bytes).unwrap();
    assert_eq!(reader.total_samples(), None);
    let mut got = Vec::new();
    while reader.read(&mut got, 3000).unwrap() > 0 {}
    assert!(got == interleave(&built.channels));
}

#[test]
fn metadata_comes_through() {
    let picture = RawBlock { kind: BlockType::Picture, payload: vec![1, 2, 3, 4, 5] };
    let app = RawBlock { kind: BlockType::Application, payload: b"TESTdata".to_vec() };
    let comments =
        vec!["ARTIST=Someone".to_string(), "WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x0033".into(), "TITLE=Ünïcode".into()];
    let built = build(signal(4, 1000, 16, 5), 16, 4096, true, comments, vec![picture.clone(), app.clone()]);
    let reader = open(&built.bytes).unwrap();
    assert_eq!(reader.format().channel_mask, 0x33);
    let meta = reader.metadata().unwrap();
    // The channel mask is not copied as a tag: the encoder writes it from the input format.
    assert_eq!(meta.comments, vec!["ARTIST=Someone".to_string(), "TITLE=Ünïcode".into()]);
    assert_eq!(meta.blocks, vec![picture, app]);
}

#[test]
fn stated_md5_is_reported() {
    let mut built = build(signal(1, 100, 16, 9), 16, 4096, true, Vec::new(), Vec::new());
    assert_eq!(open(&built.bytes).unwrap().expected_md5(), None, "all-zero MD5 means unknown");
    // STREAMINFO payload starts at byte 8; the MD5 is its last 16 bytes.
    built.bytes[8 + 18..8 + 34].copy_from_slice(&[0xAB; 16]);
    assert_eq!(open(&built.bytes).unwrap().expected_md5(), Some([0xAB; 16]));
}

#[test]
fn rejects_32_bit_and_missing_streaminfo() {
    let mut built = build(signal(1, 100, 16, 9), 16, 4096, true, Vec::new(), Vec::new());
    let mut bad = built.bytes.clone();
    // Bits per sample - 1 occupies bits 4..9 of STREAMINFO byte 12/13: set it to 31.
    bad[8 + 12] |= 0x01;
    bad[8 + 13] |= 0xF0;
    assert!(matches!(open(&bad), Err(IoError::Unsupported(_))));
    built.bytes[4] = (built.bytes[4] & 0x80) | 1;
    assert!(matches!(open(&built.bytes), Err(IoError::Format(_))));
}

#[test]
fn truncated_stream_is_an_error() {
    let built = build(signal(2, 20000, 16, 4), 16, 4096, true, Vec::new(), Vec::new());
    let cut = &built.bytes[..built.bytes.len() - 100];
    let mut reader = open(cut).unwrap();
    let mut got = Vec::new();
    let result = loop {
        match reader.read(&mut got, 4096) {
            Ok(0) => break Ok(()),
            Ok(_) => {}
            Err(e) => break Err(e),
        }
    };
    assert!(result.is_err(), "a stream shorter than STREAMINFO states must not end quietly");
}

#[test]
fn id3v2_prefix_is_skipped() {
    let built = build(signal(2, 3000, 16, 8), 16, 1024, true, Vec::new(), Vec::new());
    // ID3v2.4 header with a 300-byte body (synchsafe size 0x02 0x2C) and the footer flag.
    let mut file = b"ID3\x04\x00\x10\x00\x00\x02\x2C".to_vec();
    file.extend(std::iter::repeat_n(0u8, 300 + 10));
    file.extend_from_slice(&built.bytes);
    let path = std::env::temp_dir().join(format!("flacgpu-id3-{}.flac", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let result = flac_io::open_input(&path, None).map(|mut src| {
        let mut got = Vec::new();
        while src.read(&mut got, 4096).unwrap() > 0 {}
        got
    });
    let _ = std::fs::remove_file(&path);
    assert!(result.unwrap() == interleave(&built.channels));
}

#[test]
fn mutated_streams_do_not_panic() {
    let built = build(signal(2, 6000, 16, 11), 16, 1024, true, vec!["A=b".into()], Vec::new());
    let mut rng = Rng(0x1234_5678);
    for iteration in 0..3000 {
        let mut bytes = built.bytes.clone();
        match iteration % 3 {
            0 => {
                let cut = 4 + (rng.next() as usize % (bytes.len() - 4));
                bytes.truncate(cut);
            }
            1 => {
                for _ in 0..1 + rng.next() % 4 {
                    let i = 4 + (rng.next() as usize % (bytes.len() - 4));
                    bytes[i] ^= 1 << (rng.next() % 8);
                }
            }
            _ => {
                // Damage the metadata area, where lengths and types live.
                let i = 4 + (rng.next() as usize % 80.min(bytes.len() - 4));
                bytes[i] = rng.next() as u8;
            }
        }
        let Ok(mut reader) = open(&bytes) else { continue };
        let _ = reader.metadata();
        let mut got = Vec::new();
        let mut reads = 0;
        while let Ok(count) = reader.read(&mut got, 4096) {
            if count == 0 {
                break;
            }
            reads += 1;
            assert!(reads < 100, "iteration {iteration}: reader does not end");
        }
    }
}
