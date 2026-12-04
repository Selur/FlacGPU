//! Malformed input must end in an error, never in a panic or an endless loop.

use std::io::Cursor;

use flac_io::PcmSource;
use flac_io::wav::WavReader;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn valid_wav(extensible: bool, rf64: bool) -> Vec<u8> {
    let data: Vec<u8> = (0..400u32).flat_map(|i| ((i * 37) as i16).to_le_bytes()).collect();
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&(if extensible { 0xFFFEu16 } else { 1 }).to_le_bytes());
    fmt.extend_from_slice(&2u16.to_le_bytes());
    fmt.extend_from_slice(&44100u32.to_le_bytes());
    fmt.extend_from_slice(&(44100u32 * 4).to_le_bytes());
    fmt.extend_from_slice(&4u16.to_le_bytes());
    fmt.extend_from_slice(&16u16.to_le_bytes());
    if extensible {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        fmt.extend_from_slice(&3u32.to_le_bytes());
        fmt.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
    }
    let mut out = Vec::new();
    out.extend_from_slice(if rf64 { b"RF64" } else { b"RIFF" });
    out.extend_from_slice(&(if rf64 { u32::MAX } else { (4 + 8 + fmt.len() + 8 + data.len()) as u32 }).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    if rf64 {
        out.extend_from_slice(b"ds64");
        out.extend_from_slice(&28u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    out.extend_from_slice(&fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(if rf64 { u32::MAX } else { data.len() as u32 }).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

/// Parses and reads everything; any result is fine as long as it terminates without panicking.
fn exercise(bytes: &[u8]) -> usize {
    let Some(magic) = bytes.get(..4) else { return 0 };
    let magic: [u8; 4] = magic.try_into().unwrap();
    let Ok(mut reader) = WavReader::new(Cursor::new(bytes[4..].to_vec()), magic) else { return 0 };
    let mut total = 0;
    let mut buf = Vec::new();
    for _ in 0..10_000 {
        buf.clear();
        match reader.read(&mut buf, 1000) {
            Ok(0) | Err(_) => break,
            Ok(n) => total += n,
        }
    }
    total
}

#[test]
fn valid_files_read_completely() {
    for (ext, rf64) in [(false, false), (true, false), (false, true)] {
        assert_eq!(exercise(&valid_wav(ext, rf64)), 400 / 2, "extensible {ext} rf64 {rf64}");
    }
}

#[test]
fn mutated_headers_never_panic() {
    let mut rng = Rng(0xF00D);
    for (ext, rf64) in [(false, false), (true, false), (false, true)] {
        let good = valid_wav(ext, rf64);
        let header = good.len() - 800;
        for _ in 0..20_000 {
            let mut bad = good.clone();
            for _ in 0..1 + rng.next() % 4 {
                let i = (rng.next() as usize) % header;
                bad[i] = rng.next() as u8;
            }
            if rng.next() % 5 == 0 {
                let cut = (rng.next() as usize) % bad.len();
                bad.truncate(cut);
            }
            exercise(&bad);
        }
    }
}

#[test]
fn random_bytes_never_panic() {
    let mut rng = Rng(7);
    for _ in 0..20_000 {
        let len = (rng.next() % 200) as usize;
        let mut bytes: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        if len >= 12 && rng.next() % 2 == 0 {
            bytes[..4].copy_from_slice(b"RIFF");
            bytes[8..12].copy_from_slice(b"WAVE");
        }
        exercise(&bytes);
    }
}

#[test]
fn oversized_header_chunks_are_rejected() {
    let mut bad = valid_wav(false, false);
    // fmt chunk size field directly after "WAVEfmt ".
    bad[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    let magic: [u8; 4] = bad[..4].try_into().unwrap();
    assert!(WavReader::new(Cursor::new(bad[4..].to_vec()), magic).is_err());
}
