//! End-to-end: synthetic WAV -> flacgpu -> reference `flac` (test + decode) -> sample comparison.
//!
//! Reference decoder: $FLACGPU_REF_FLAC, else `flac` on PATH; without one the round trips are skipped.
//! Work files go to $FLACGPU_TEST_TMP or the system temp directory.

use std::path::{Path, PathBuf};
use std::process::Command;

fn reference_flac() -> PathBuf {
    std::env::var("FLACGPU_REF_FLAC").map(PathBuf::from).unwrap_or_else(|_| "flac".into())
}

/// Whether the reference decoder runs; the round trips are skipped (with a message) without it.
fn reference_available() -> bool {
    let ok = Command::new(reference_flac()).arg("--version").output().is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("skipping: reference flac not found (set FLACGPU_REF_FLAC)");
    }
    ok
}

fn work_dir() -> PathBuf {
    let base = std::env::var("FLACGPU_TEST_TMP").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let dir = base.join("flacgpu-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic xorshift noise.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn signed(&mut self, bits: u32) -> i32 {
        if bits == 0 {
            return 0;
        }
        ((self.next() >> 20) as i64 % (1i64 << (bits - 1))) as i32 * if self.next() & 1 == 0 { 1 } else { -1 }
    }
}

/// Writes a WAV; uses WAVE_FORMAT_EXTENSIBLE when `valid_bits` differs from the container or channels > 2.
fn write_wav(path: &Path, rate: u32, channels: u32, container_bits: u32, valid_bits: u32, samples: &[i32]) {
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

fn read_all(path: &Path) -> (flac_io::PcmFormat, Vec<i32>) {
    let mut src = flac_io::open_input(path, None).unwrap();
    let mut all = Vec::new();
    while src.read(&mut all, 65536).unwrap() > 0 {}
    (src.format(), all)
}

struct Case {
    name: &'static str,
    rate: u32,
    channels: u32,
    container: u32,
    bits: u32,
    samples: Vec<i32>,
}

fn run_case(case: &Case, level: u8, extra: &[&str]) -> u64 {
    let dir = work_dir();
    let tag = format!("{}-l{level}{}", case.name, extra.join("").replace(['-', ' '], ""));
    let wav = dir.join(format!("{tag}.wav"));
    let flac = dir.join(format!("{tag}.flac"));
    let decoded = dir.join(format!("{tag}.dec.wav"));
    write_wav(&wav, case.rate, case.channels, case.container, case.bits, &case.samples);

    let status = Command::new(env!("CARGO_BIN_EXE_flacgpu"))
        .arg(&wav)
        .arg("-o")
        .arg(&flac)
        .arg(format!("-{level}"))
        .args(["-f", "-q"])
        .args(extra)
        .status()
        .unwrap();
    assert!(status.success(), "{} level {level}: encoder failed", case.name);

    let r = reference_flac();
    let test = Command::new(&r).args(["-t", "-s", "-w"]).arg(&flac).output().expect("reference flac not found");
    assert!(
        test.status.success(),
        "{} level {level}: flac -t failed: {}",
        case.name,
        String::from_utf8_lossy(&test.stderr)
    );
    let dec = Command::new(&r).args(["-d", "-f", "-s", "-o"]).arg(&decoded).arg(&flac).output().unwrap();
    assert!(
        dec.status.success(),
        "{} level {level}: flac -d failed: {}",
        case.name,
        String::from_utf8_lossy(&dec.stderr)
    );

    let (fmt, samples) = read_all(&decoded);
    assert_eq!(
        (fmt.sample_rate, fmt.channels, fmt.bits_per_sample),
        (case.rate, case.channels, case.bits),
        "{}",
        case.name
    );
    assert_eq!(samples.len(), case.samples.len(), "{} level {level}: sample count", case.name);
    if let Some(i) = samples.iter().zip(&case.samples).position(|(a, b)| a != b) {
        panic!("{} level {level}: first mismatch at {i}: {} != {}", case.name, samples[i], case.samples[i]);
    }
    let size = std::fs::metadata(&flac).unwrap().len();
    for p in [&wav, &flac, &decoded] {
        let _ = std::fs::remove_file(p);
    }
    size
}

fn interleave(chans: &[Vec<i32>]) -> Vec<i32> {
    let n = chans[0].len();
    (0..n).flat_map(|i| chans.iter().map(move |c| c[i])).collect()
}

fn tone(n: usize, rate: f64, freq: f64, amp: f64, rng: &mut Rng, noise_bits: u32) -> Vec<i32> {
    (0..n)
        .map(|i| {
            let t = i as f64 / rate;
            let v = amp * (2.0 * std::f64::consts::PI * freq * t).sin()
                + 0.3 * amp * (2.0 * std::f64::consts::PI * freq * 2.7 * t).sin();
            v.round() as i32 + rng.signed(noise_bits)
        })
        .collect()
}

fn cases() -> Vec<Case> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let n = 44100 * 3 + 1234;
    let l = tone(n, 44100.0, 440.0, 12000.0, &mut rng, 6);
    let r: Vec<i32> = l.iter().enumerate().map(|(i, &v)| (v as f64 * 0.8) as i32 + ((i as i32 % 50) - 25)).collect();
    let mut v = vec![Case {
        name: "stereo16",
        rate: 44100,
        channels: 2,
        container: 16,
        bits: 16,
        samples: interleave(&[l, r]),
    }];

    let noise: Vec<i32> = (0..2 * 30000).map(|_| rng.signed(16)).collect();
    v.push(Case { name: "noise16", rate: 48000, channels: 2, container: 16, bits: 16, samples: noise });

    v.push(Case { name: "silence", rate: 44100, channels: 2, container: 16, bits: 16, samples: vec![0; 2 * 20000] });

    let full: Vec<i32> = (0..2 * 20000).map(|i| if (i / 7) % 2 == 0 { 32767 } else { -32768 }).collect();
    v.push(Case { name: "fullscale16", rate: 44100, channels: 2, container: 16, bits: 16, samples: full });

    let a = tone(96000, 96000.0, 1000.0, 4_000_000.0, &mut rng, 10);
    let b = tone(96000, 96000.0, 1300.0, 3_000_000.0, &mut rng, 10);
    v.push(Case {
        name: "stereo24-96k",
        rate: 96000,
        channels: 2,
        container: 24,
        bits: 24,
        samples: interleave(&[a, b]),
    });

    let m = tone(22050, 22050.0, 300.0, 100.0, &mut rng, 3);
    v.push(Case { name: "mono8", rate: 22050, channels: 1, container: 8, bits: 8, samples: m });

    let six: Vec<Vec<i32>> =
        (0..6).map(|c| tone(48000, 48000.0, 200.0 + 100.0 * c as f64, 8000.0, &mut rng, 4)).collect();
    v.push(Case { name: "6ch16", rate: 48000, channels: 6, container: 16, bits: 16, samples: interleave(&six) });

    let wasted: Vec<i32> =
        tone(2 * 20000, 44100.0, 500.0, 2_000_000.0, &mut rng, 0).iter().map(|&x| x & !0xFF).collect();
    v.push(Case { name: "wasted24", rate: 44100, channels: 2, container: 24, bits: 24, samples: wasted });

    let p20 = tone(2 * 15000, 48000.0, 700.0, 300_000.0, &mut rng, 4);
    v.push(Case { name: "20in24", rate: 48000, channels: 2, container: 24, bits: 20, samples: p20 });

    let short = tone(2 * 100, 44100.0, 1000.0, 5000.0, &mut rng, 2);
    v.push(Case { name: "short", rate: 44100, channels: 2, container: 16, bits: 16, samples: short });

    let tiny = vec![5, -3, 7, 1, 2, 2];
    v.push(Case { name: "tiny", rate: 44100, channels: 2, container: 16, bits: 16, samples: tiny });

    let odd = tone(5000, 37.0, 3.0, 1000.0, &mut rng, 2);
    v.push(Case { name: "rate37", rate: 37, channels: 1, container: 16, bits: 16, samples: odd });
    for c in &mut v {
        let max = (1i32 << (c.bits - 1)) - 1;
        c.samples.iter_mut().for_each(|s| *s = (*s).clamp(-max - 1, max));
    }
    v
}

#[test]
fn roundtrip_all_levels() {
    if !reference_available() {
        return;
    }
    for case in cases() {
        let mut sizes = Vec::new();
        for level in [0u8, 3, 5, 8] {
            sizes.push(run_case(&case, level, &[]));
        }
        sizes.push(run_case(&case, 11, &["--lax"]));
        eprintln!("{:>14}: sizes L0/3/5/8/11 = {sizes:?}", case.name);
    }
}

#[test]
fn roundtrip_block_sizes() {
    if !reference_available() {
        return;
    }
    let case = &cases()[0];
    for bs in ["192", "576", "1000", "4608", "16384"] {
        run_case(case, 5, &["-b", bs, "--lax"]);
    }
}

/// GPU backends (CLI names) with a usable GPU on this machine, from `--list-devices`.
fn gpu_backends() -> Vec<&'static str> {
    let out = Command::new(env!("CARGO_BIN_EXE_flacgpu")).arg("--list-devices").output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    [("OpenCL GPU", "opencl"), ("Metal GPU", "metal")]
        .into_iter()
        .filter(|(m, _)| text.contains(m))
        .map(|(_, b)| b)
        .collect()
}

#[test]
fn roundtrip_gpu() {
    if !reference_available() {
        return;
    }
    let backends = gpu_backends();
    if backends.is_empty() {
        eprintln!("skipping: no GPU backend with a device");
    }
    for backend in backends {
        for case in cases() {
            for level in [5u8, 8] {
                run_case(&case, level, &["--backend", backend]);
            }
            run_case(&case, 11, &["--lax", "--backend", backend]);
        }
    }
}
