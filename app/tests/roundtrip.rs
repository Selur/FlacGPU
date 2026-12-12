//! End-to-end: synthetic WAV -> flacgpu -> reference `flac` (test + decode) -> sample comparison.
//!
//! Reference decoder: $FLACGPU_REF_FLAC, else `flac` on PATH; without one the round trips are skipped.
//! Work files go to $FLACGPU_TEST_TMP or the system temp directory.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Rng, gpu_backends, work_dir, write_wav};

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
        sizes.push(run_case(&case, 8, &["--fast"]));
        sizes.push(run_case(&case, 8, &["--variable-blocksize"]));
        sizes.push(run_case(&case, 11, &["--lax", "--fast"]));
        sizes.push(run_case(&case, 9, &["--variable-blocksize", "--lax"]));
        eprintln!("{:>14}: sizes L0/3/5/8/11, L8/11 fast, L8 variable, L9 lax variable = {sizes:?}", case.name);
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
            run_case(&case, 8, &["--fast", "--backend", backend]);
            run_case(&case, 8, &["--variable-blocksize", "--backend", backend]);
            run_case(&case, 9, &["--variable-blocksize", "--lax", "--backend", backend]);
        }
    }
}

fn flacgpu(args: &[&std::ffi::OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_flacgpu")).args(args).output().unwrap()
}

/// Smallest valid PNG (2x2 RGB) for a PICTURE block.
fn tiny_png() -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = out[start..].iter().fold(!0u32, |mut c, &b| {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            }
            c
        });
        out.extend_from_slice(&(!crc).to_be_bytes());
    }
    // zlib stream with one stored block holding two filtered rows of two RGB pixels.
    let raw = [0u8, 255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255, 0];
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &raw {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    let mut idat = vec![0x78, 0x01, 1, raw.len() as u8, 0, !(raw.len() as u8), 0xFF];
    idat.extend_from_slice(&raw);
    idat.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut png, b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0]);
    chunk(&mut png, b"IDAT", &idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

/// Reference-encoded FLAC (with tags and a picture) as input: samples, tags and blocks survive re-encoding.
/// The tags are ASCII: `flac -T` converts from the locale's charset, which is ASCII in a plain ssh session.
/// Non-ASCII tags are covered in `flac-io/tests/flac_input.rs`.
#[test]
fn roundtrip_flac_input() {
    if !reference_available() {
        return;
    }
    let dir = work_dir();
    let png = dir.join("cover.png");
    std::fs::write(&png, tiny_png()).unwrap();
    for case in cases() {
        let wav = dir.join(format!("{}-in.wav", case.name));
        let src = dir.join(format!("{}-in.flac", case.name));
        write_wav(&wav, case.rate, case.channels, case.container, case.bits, &case.samples);
        let made = Command::new(reference_flac())
            .current_dir(&dir)
            .args(["-s", "-f", "-5", "-T", "ARTIST=Some Artist", "-T", "TITLE=Some Title"])
            .arg("--picture=3|image/png|front||cover.png")
            .arg("-o")
            .arg(&src)
            .arg(&wav)
            .output()
            .unwrap();
        assert!(
            made.status.success(),
            "{}: reference encode failed: {}",
            case.name,
            String::from_utf8_lossy(&made.stderr)
        );

        for copy in [false, true] {
            let out = dir.join(format!("{}-out{}.flac", case.name, if copy { "-tags" } else { "" }));
            let mut args: Vec<&std::ffi::OsStr> = vec![src.as_os_str(), "-o".as_ref(), out.as_os_str()];
            args.extend(["-f", "-q", "-8"].map(std::ffi::OsStr::new));
            if copy {
                args.push("--copy-tags".as_ref());
            }
            let run = flacgpu(&args);
            assert!(run.status.success(), "{}: {}", case.name, String::from_utf8_lossy(&run.stderr));
            let test = Command::new(reference_flac()).args(["-t", "-s", "-w"]).arg(&out).output().unwrap();
            assert!(test.status.success(), "{}: flac -t failed: {}", case.name, String::from_utf8_lossy(&test.stderr));

            let (fmt, samples) = read_all(&out);
            assert_eq!((fmt.sample_rate, fmt.channels, fmt.bits_per_sample), (case.rate, case.channels, case.bits));
            assert!(samples == case.samples, "{}: decoded samples differ", case.name);
            let meta = flac_io::open_input(&out, None).unwrap().metadata().unwrap();
            if copy {
                assert_eq!(meta.comments, vec!["ARTIST=Some Artist".to_string(), "TITLE=Some Title".into()]);
                assert_eq!(meta.blocks.len(), 1, "{}: picture block", case.name);
                assert!(meta.blocks[0].payload.windows(9).any(|w| w == b"image/png"));
            } else {
                assert!(
                    meta.comments.is_empty() && meta.blocks.is_empty(),
                    "{}: tags copied without --copy-tags",
                    case.name
                );
            }
            let _ = std::fs::remove_file(&out);
        }
        let _ = std::fs::remove_file(&wav);
        let _ = std::fs::remove_file(&src);
    }
    let _ = std::fs::remove_file(&png);
}

/// flacgpu reads its own output; no reference decoder needed.
#[test]
fn reencode_own_output() {
    let dir = work_dir();
    for case in cases() {
        let wav = dir.join(format!("{}-self.wav", case.name));
        let first = dir.join(format!("{}-self1.flac", case.name));
        let second = dir.join(format!("{}-self2.flac", case.name));
        write_wav(&wav, case.rate, case.channels, case.container, case.bits, &case.samples);
        for (input, output, level) in [(&wav, &first, "-0"), (&first, &second, "-5")] {
            let run = flacgpu(&[
                input.as_os_str(),
                "-o".as_ref(),
                output.as_os_str(),
                "-f".as_ref(),
                "-q".as_ref(),
                level.as_ref(),
            ]);
            assert!(run.status.success(), "{}: {}", case.name, String::from_utf8_lossy(&run.stderr));
        }
        let (_, samples) = read_all(&second);
        assert!(samples == case.samples, "{}: decoded samples differ", case.name);
        for p in [&wav, &first, &second] {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[test]
fn flac_input_needs_output_name() {
    let run = flacgpu(&["does-not-matter.FLAC".as_ref()]);
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("needs -o"));
}

/// A stored MD5 that does not match the decoded PCM fails the encode (unless MD5 is off) and leaves no output.
#[test]
fn flac_input_md5_mismatch() {
    let dir = work_dir();
    let case = &cases()[0];
    let wav = dir.join("md5-in.wav");
    let src = dir.join("md5-in.flac");
    let out = dir.join("md5-out.flac");
    write_wav(&wav, case.rate, case.channels, case.container, case.bits, &case.samples);
    let run = flacgpu(&[wav.as_os_str(), "-o".as_ref(), src.as_os_str(), "-f".as_ref(), "-q".as_ref()]);
    assert!(run.status.success());
    let mut bytes = std::fs::read(&src).unwrap();
    // STREAMINFO payload starts at byte 8; the MD5 is its last 16 bytes.
    bytes[8 + 33] ^= 1;
    std::fs::write(&src, &bytes).unwrap();
    let _ = std::fs::remove_file(&out);
    let run = flacgpu(&[src.as_os_str(), "-o".as_ref(), out.as_os_str(), "-q".as_ref()]);
    assert!(!run.status.success() && String::from_utf8_lossy(&run.stderr).contains("MD5"));
    assert!(!out.exists(), "failed encode left an output file");
    let run = flacgpu(&[src.as_os_str(), "-o".as_ref(), out.as_os_str(), "-q".as_ref(), "--no-md5".as_ref()]);
    assert!(run.status.success());
    for p in [&wav, &src, &out] {
        let _ = std::fs::remove_file(p);
    }
}

/// `-l` (the LPC order in flac and FLACCL) is rejected with a pointer to `--level` and `--max-lpc-order`.
#[test]
fn lpc_order_short_option_sets_the_maximum_order() {
    // -l N is the maximum LPC order, as in flac: same bytes as --max-lpc-order N.
    let dir = work_dir();
    let wav = dir.join("lpc-order.wav");
    let samples: Vec<i32> = (0..20_000).map(|i| ((i as f64 * 0.05).sin() * 9000.0) as i32 + (i % 13) - 6).collect();
    write_wav(&wav, 44100, 1, 16, 16, &samples);
    let encode = |name: &str, args: &[&str]| {
        let out = dir.join(name);
        let status = Command::new(env!("CARGO_BIN_EXE_flacgpu"))
            .arg(&wav)
            .arg("-o")
            .arg(&out)
            .args(["-f", "-q", "-8"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "{args:?}");
        std::fs::read(out).unwrap()
    };
    for order in ["0", "4", "12"] {
        let short = encode("lpc-short.flac", &["-l", order]);
        let joined = encode("lpc-joined.flac", &[&format!("-l{order}")]);
        let long = encode("lpc-long.flac", &["--max-lpc-order", order]);
        assert!(short == long && joined == long, "-l {order}");
    }
    assert_ne!(encode("lpc-4.flac", &["-l", "4"]), encode("lpc-12.flac", &["-l", "12"]));
    // FLACCL's min,max range is rejected with a hint.
    for args in [&["-l", "4,12"][..], &["-l4,12"], &["--max-lpc-order=4,12"]] {
        let out = Command::new(env!("CARGO_BIN_EXE_flacgpu")).args(args).arg("in.wav").output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let msg = String::from_utf8_lossy(&out.stderr);
        assert!(msg.contains("only the maximum order"), "{args:?}: {msg}");
    }
}

/// ffmpeg for the seek test ($FLACGPU_REF_FFMPEG, else `ffmpeg` on PATH), if it runs. Unlike libFLAC it relies on
/// the frame headers' numbers and the seek table when seeking, so it catches errors libFLAC tolerates.
fn reference_ffmpeg() -> Option<PathBuf> {
    let path = std::env::var("FLACGPU_REF_FFMPEG").map(PathBuf::from).unwrap_or_else(|_| "ffmpeg".into());
    let ok = Command::new(&path).arg("-version").output().is_ok_and(|o| o.status.success());
    if !ok {
        eprintln!("skipping the ffmpeg part: ffmpeg not found (set FLACGPU_REF_FFMPEG)");
    }
    ok.then_some(path)
}

/// Seeking in fixed and variable-blocksize output with `flac --skip/--until` and, if present, ffmpeg `-ss`: every
/// range decodes to exactly the input, also at block and split boundaries. The signal switches between quiet and
/// loud passages every 700 samples so that the variable-blocksize encoder really splits blocks.
#[test]
fn reference_decoder_seeks_correctly() {
    if !reference_available() {
        return;
    }
    let dir = work_dir();
    let wav = dir.join("seek.wav");
    let (frames, channels) = (44_100 * 3 + 517, 2usize);
    let mut rng = Rng(0x5EE4_2026_1211);
    let mut samples = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let loud = (i / 700) % 3 == 0;
        let tone = ((i as f64 * if loud { 0.09 } else { 0.013 }).sin() * if loud { 12_000.0 } else { 300.0 }) as i32;
        for c in 0..channels {
            samples.push(tone + rng.signed(if loud { 9 } else { 3 }) + c as i32 * 7);
        }
    }
    write_wav(&wav, 44_100, channels as u32, 16, 16, &samples);
    for (name, extra) in [
        ("fixed", &[][..] as &[&str]),
        ("variable", &["--variable-blocksize"][..]),
        ("variable-lax", &["--variable-blocksize", "--lax"][..]),
    ] {
        let flac = dir.join(format!("seek-{name}.flac"));
        let status = Command::new(env!("CARGO_BIN_EXE_flacgpu"))
            .arg(&wav)
            .arg("-o")
            .arg(&flac)
            .args(["-f", "-q", "-5"])
            .args(extra)
            .status()
            .unwrap();
        assert!(status.success(), "{name}: encode");
        // STREAMINFO (payload from byte 8): minimum and maximum block size; variable output must really vary.
        let data = std::fs::read(&flac).unwrap();
        let (min_block, max_block) = (u16::from_be_bytes([data[8], data[9]]), u16::from_be_bytes([data[10], data[11]]));
        if name.starts_with("variable") {
            assert!(min_block < max_block, "no split was made: block sizes {min_block}..{max_block}");
        }
        for start in [0usize, 1, 511, 512, 1023, 1024, 1025, 2047, 2048, 4095, 4096, 4097, 9000, 70_001, frames - 300] {
            for len in [1usize, 700, 5000] {
                let len = len.min(frames - start);
                let out = Command::new(reference_flac())
                    .args(["-d", "-c", "-s", "--force-raw-format", "--endian=little", "--sign=signed"])
                    .arg(format!("--skip={start}"))
                    .arg(format!("--until=+{len}"))
                    .arg(&flac)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{name} {start}+{len}: {}", String::from_utf8_lossy(&out.stderr));
                let got: Vec<i32> =
                    out.stdout.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as i32).collect();
                let want = &samples[start * channels..(start + len) * channels];
                assert!(got == want, "{name}: samples {start}..{} differ after seeking", start + len);
            }
        }
        // ffmpeg seeks by time: starts at multiples of 441 samples (10 ms) are exact in its microsecond timestamps.
        if let Some(ffmpeg) = reference_ffmpeg() {
            for start in [441usize, 3969, 4410, 8820, 41_013, 70_560, 131_859] {
                let out = Command::new(&ffmpeg)
                    .args([
                        "-v",
                        "error",
                        "-ss",
                        &format!("{}.{:05}", start / 44_100, (start % 44_100) * 100_000 / 44_100),
                    ])
                    .arg("-i")
                    .arg(&flac)
                    .args(["-f", "s16le", "-"])
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{name} ffmpeg {start}: {}", String::from_utf8_lossy(&out.stderr));
                let got: Vec<i32> =
                    out.stdout.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as i32).collect();
                assert!(got == samples[start * channels..], "{name}: ffmpeg output after seeking to {start} differs");
            }
        }
    }
}
