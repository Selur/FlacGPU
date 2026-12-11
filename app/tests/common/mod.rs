//! Helpers shared by the CLI integration tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

pub fn work_dir() -> PathBuf {
    let base = std::env::var("FLACGPU_TEST_TMP").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let dir = base.join("flacgpu-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic xorshift noise.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn signed(&mut self, bits: u32) -> i32 {
        if bits == 0 {
            return 0;
        }
        ((self.next() >> 20) as i64 % (1i64 << (bits - 1))) as i32 * if self.next() & 1 == 0 { 1 } else { -1 }
    }
}

/// Writes a WAV; uses WAVE_FORMAT_EXTENSIBLE when `valid_bits` differs from the container or channels > 2.
pub fn write_wav(path: &Path, rate: u32, channels: u32, container_bits: u32, valid_bits: u32, samples: &[i32]) {
    let bytes = (container_bits / 8) as usize;
    let mut data = Vec::with_capacity(samples.len() * bytes);
    for &s in samples {
        let stored = (s as i64) << (container_bits - valid_bits);
        if bytes == 1 {
            data.push((stored + 128) as u8);
        } else {
            data.extend_from_slice(&(stored as i32).to_le_bytes()[..bytes]);
        }
    }
    let extensible = valid_bits != container_bits || channels > 2;
    let block_align = channels as usize * bytes;
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&(if extensible { 0xFFFEu16 } else { 1 }).to_le_bytes());
    fmt.extend_from_slice(&(channels as u16).to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    fmt.extend_from_slice(&(rate * block_align as u32).to_le_bytes());
    fmt.extend_from_slice(&(block_align as u16).to_le_bytes());
    fmt.extend_from_slice(&(container_bits as u16).to_le_bytes());
    if extensible {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&(valid_bits as u16).to_le_bytes());
        fmt.extend_from_slice(&0u32.to_le_bytes());
        fmt.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + 8 + fmt.len() + 8 + data.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    out.extend_from_slice(&fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// GPU backends (CLI names) with a usable GPU on this machine, from `--list-devices`.
pub fn gpu_backends() -> Vec<&'static str> {
    let out = Command::new(env!("CARGO_BIN_EXE_flacgpu")).arg("--list-devices").output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    [("OpenCL GPU", "opencl"), ("Metal GPU", "metal")]
        .into_iter()
        .filter(|(m, _)| text.contains(m))
        .map(|(_, b)| b)
        .collect()
}
