//! Generated test corpus with recorded checksums: the bitstream of every case and setting must stay the same on
//! every platform and backend.
//!
//! The signals cover the material classes of the test plan (tonal and dense music, piano-like decays, speech-like
//! bursts with pauses, silence, 5.1 with a near-silent LFE, high resolution, 8 bit, wasted bits, full scale, odd
//! channel counts and lengths). They are built from integer noise and `flac_core`'s deterministic cosine, so they
//! are bit-identical everywhere. The checksum covers the audio frames only (the vendor string carries the version).
//!
//! Real recordings under `app/tests/data` (freely licensed, see `app/tests/data/README.md`) are encoded the same way,
//! straight from their FLAC files.
//!
//! `app/tests/golden.txt` holds the expected MD5 of every input and output; set FLACGPU_UPDATE_GOLDEN=1 to rewrite
//! it after an intended change of the bitstream.

mod common;

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Rng, gpu_backends, work_dir, write_wav};
use flac_core::encoding::dmath::cos;
use md5::{Digest, Md5};

struct Case {
    name: &'static str,
    rate: u32,
    channels: u32,
    container: u32,
    bits: u32,
    /// Interleaved.
    samples: Vec<i32>,
}

/// Encoder settings checked for every case.
const SETTINGS: [&[&str]; 10] = [
    &["-0"],
    &["-3"],
    &["-5"],
    &["-8"],
    &["-11", "--lax"],
    &["-8", "--fast"],
    &["-5", "-b", "1152"],
    &["-5", "--variable-blocksize"],
    &["-8", "--variable-blocksize"],
    &["-9", "--variable-blocksize", "--lax"],
];

/// Real recordings in `app/tests/data`: case name and file.
const RECORDINGS: [(&str, &str); 1] = [("woodmetal", "wood-metal-sequence.flac")];

fn golden_file() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden.txt")
}

/// `amp * cos(2 pi f i / rate)` with the phase reduced to one turn, so the argument stays small.
fn tone(i: usize, rate: u32, freq: f64, amp: f64) -> f64 {
    amp * cos((i as f64 * freq / rate as f64).fract() * TAU)
}

fn interleave(chans: &[Vec<i32>]) -> Vec<i32> {
    let n = chans[0].len();
    (0..n).flat_map(|i| chans.iter().map(move |c| c[i])).collect()
}

fn clamp(v: f64, bits: u32) -> i32 {
    let max = ((1i64 << (bits - 1)) - 1) as f64;
    v.round().clamp(-max - 1.0, max) as i32
}

fn corpus() -> Vec<Case> {
    let mut rng = Rng(0x5EED_C0DE_2026_1211);
    let mut v = Vec::new();

    // Tonal music: a chord with slowly changing partial levels, the right channel shifted and noisier.
    let n = 44100 * 6;
    let chord = [220.0, 277.18, 329.63, 440.0, 659.25];
    let mut l = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for i in 0..n {
        let lfo = 0.6 + 0.4 * cos((i as f64 / (44100.0 * 2.5)).fract() * TAU);
        let s: f64 = chord.iter().enumerate().map(|(k, &f)| tone(i, 44100, f, 2500.0 / (k + 1) as f64) * lfo).sum();
        l.push(clamp(s + rng.signed(5) as f64, 16));
        r.push(clamp(0.8 * s + tone(i, 44100, 110.0, 1500.0) + rng.signed(6) as f64, 16));
    }
    v.push(Case { name: "music44", rate: 44100, channels: 2, container: 16, bits: 16, samples: interleave(&[l, r]) });

    // Piano-like: a new note every half second, partials decaying exponentially.
    let n = 48000 * 4;
    let notes = [261.63, 329.63, 392.0, 523.25, 440.0, 349.23, 293.66, 246.94];
    let mut l = Vec::with_capacity(n);
    // Exponential decay by repeated multiplication (exact IEEE arithmetic; `powf` may differ between platforms).
    let mut decay = 1.0f64;
    for i in 0..n {
        let note = i / 24000;
        decay = if i % 24000 == 0 { 1.0 } else { decay * (1.0 - 1.0 / 9000.0) };
        let f = notes[note % notes.len()];
        let s = (tone(i, 48000, f, 9000.0) + tone(i, 48000, 2.0 * f, 3000.0) + tone(i, 48000, 3.0 * f, 1200.0)) * decay;
        l.push(clamp(s + rng.signed(3) as f64, 16));
    }
    let r: Vec<i32> =
        l.iter().enumerate().map(|(i, &x)| clamp(x as f64 * 0.9 + rng.signed(3) as f64 + (i % 2) as f64, 16)).collect();
    v.push(Case { name: "piano48", rate: 48000, channels: 2, container: 16, bits: 16, samples: interleave(&[l, r]) });

    // Dense, noise-like music: low-passed noise (one-pole filter in integers) plus a high tone.
    let n = 48000 * 4;
    let (mut yl, mut yr) = (0i64, 0i64);
    let mut l = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for i in 0..n {
        yl += (rng.signed(16) as i64 * 4 - yl) / 3;
        yr += (rng.signed(16) as i64 * 4 - yr) / 5;
        l.push(clamp(yl as f64 + tone(i, 48000, 7000.0, 2000.0), 16));
        r.push(clamp(yr as f64 + tone(i, 48000, 9000.0, 1500.0), 16));
    }
    v.push(Case { name: "dense48", rate: 48000, channels: 2, container: 16, bits: 16, samples: interleave(&[l, r]) });

    // Speech-like: voiced bursts (modulated harmonics) and noise, separated by pauses, mono 16 kHz.
    let n = 16000 * 5;
    let mut m = Vec::with_capacity(n);
    for i in 0..n {
        let syllable = (i / 2400) % 5;
        let pos = i % 2400;
        let s = if syllable == 4 || pos > 2000 {
            rng.signed(2) as f64
        } else {
            let env = cos((pos as f64 / 4000.0).fract() * TAU - TAU / 4.0).max(0.0);
            let f0 = 120.0 + 20.0 * syllable as f64;
            (tone(i, 16000, f0, 4000.0) + tone(i, 16000, 3.0 * f0, 1500.0) + tone(i, 16000, 7.0 * f0, 600.0)) * env
                + rng.signed(9) as f64
        };
        m.push(clamp(s, 16));
    }
    v.push(Case { name: "speech16k", rate: 16000, channels: 1, container: 16, bits: 16, samples: m });

    // Near silence: zeros with rare dither steps.
    let n = 2 * 44100 * 3;
    let quiet: Vec<i32> = (0..n).map(|_| if rng.next() % 97 == 0 { rng.signed(2) } else { 0 }).collect();
    v.push(Case { name: "silence44", rate: 44100, channels: 2, container: 16, bits: 16, samples: quiet });

    // 5.1 with an almost silent LFE (escape partitions) and quiet surrounds.
    let n = 48000 * 4;
    let six: Vec<Vec<i32>> = (0..6)
        .map(|c| {
            (0..n)
                .map(|i| match c {
                    3 => clamp(tone(i, 48000, 40.0, 3.0), 16),
                    4 | 5 => clamp(tone(i, 48000, 300.0 + 50.0 * c as f64, 200.0) + rng.signed(3) as f64, 16),
                    _ => clamp(tone(i, 48000, 220.0 * (c + 1) as f64, 7000.0) + rng.signed(5) as f64, 16),
                })
                .collect()
        })
        .collect();
    v.push(Case { name: "surround51", rate: 48000, channels: 6, container: 16, bits: 16, samples: interleave(&six) });

    // High resolution: 24 bit at 96 kHz.
    let n = 96000 * 3;
    let a: Vec<i32> = (0..n)
        .map(|i| clamp(tone(i, 96000, 1000.0, 4.0e6) + tone(i, 96000, 15000.0, 5.0e5) + rng.signed(10) as f64, 24))
        .collect();
    let b: Vec<i32> = (0..n).map(|i| clamp(tone(i, 96000, 1300.0, 3.0e6) + rng.signed(11) as f64, 24)).collect();
    v.push(Case { name: "hires96", rate: 96000, channels: 2, container: 24, bits: 24, samples: interleave(&[a, b]) });

    // 8 bit mono.
    let m: Vec<i32> = (0..22050 * 3).map(|i| clamp(tone(i, 22050, 300.0, 90.0) + rng.signed(3) as f64, 8)).collect();
    v.push(Case { name: "mono8", rate: 22050, channels: 1, container: 8, bits: 8, samples: m });

    // Wasted bits: 24-bit container whose low 8 bits are zero.
    let n = 2 * 44100 * 3;
    let w: Vec<i32> =
        (0..n).map(|i| clamp(tone(i / 2, 44100, 500.0 + 3.0 * (i % 2) as f64, 2.0e6), 24) & !0xFF).collect();
    v.push(Case { name: "wasted24", rate: 44100, channels: 2, container: 24, bits: 24, samples: w });

    // Full scale square wave.
    let full: Vec<i32> = (0..2 * 44100 * 2).map(|i| if (i / 90) % 2 == 0 { 32767 } else { -32768 }).collect();
    v.push(Case { name: "fullscale", rate: 44100, channels: 2, container: 16, bits: 16, samples: full });

    // Three channels of 20 bits in a 24-bit container at 32 kHz, length not a multiple of any block size.
    let n = 100_003;
    let three: Vec<Vec<i32>> = (0..3)
        .map(|c| {
            (0..n).map(|i| clamp(tone(i, 32000, 700.0 + 211.0 * c as f64, 3.0e5) + rng.signed(6) as f64, 20)).collect()
        })
        .collect();
    v.push(Case { name: "odd3ch20", rate: 32000, channels: 3, container: 24, bits: 20, samples: interleave(&three) });
    v
}

fn hex(digest: impl AsRef<[u8]>) -> String {
    digest.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// MD5 of the audio frames of a FLAC file (everything after the last metadata block).
fn frames_md5(path: &Path) -> String {
    let data = std::fs::read(path).unwrap();
    assert_eq!(&data[..4], b"fLaC", "{}", path.display());
    let mut pos = 4;
    loop {
        let header = &data[pos..pos + 4];
        let len = u32::from_be_bytes([0, header[1], header[2], header[3]]) as usize;
        pos += 4 + len;
        if header[0] & 0x80 != 0 {
            break;
        }
    }
    hex(Md5::digest(&data[pos..]))
}

fn pcm_md5(samples: &[i32]) -> String {
    let mut h = Md5::new();
    for &s in samples {
        h.update(s.to_le_bytes());
    }
    hex(h.finalize())
}

/// Encodes `input` with every setting and records the frame checksums under `name`.
fn encode_all(name: &str, input: &Path, tag: &str, backend: Option<&str>, out: &mut BTreeMap<String, String>) {
    for settings in SETTINGS {
        let flac = work_dir().join(format!("golden-{tag}-{name}.flac"));
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_flacgpu"));
        cmd.arg(input).arg("-o").arg(&flac).args(["-f", "-q", "--no-fsync"]).args(settings);
        cmd.args(["--backend", backend.unwrap_or("cpu")]);
        let status = cmd.status().unwrap();
        assert!(status.success(), "{name} {settings:?}: encoder failed");
        out.insert(format!("{name} {}", settings.join(" ")), frames_md5(&flac));
    }
}

/// Every checksum, keyed "case input" and "case <settings>[ backend]".
fn checksums(backend: Option<&str>) -> BTreeMap<String, String> {
    let dir = work_dir();
    let mut out = BTreeMap::new();
    // Own file names per backend: the CPU and GPU tests run at the same time.
    let tag = backend.unwrap_or("cpu");
    for case in corpus() {
        let wav = dir.join(format!("golden-{tag}-{}.wav", case.name));
        write_wav(&wav, case.rate, case.channels, case.container, case.bits, &case.samples);
        if backend.is_none() {
            out.insert(format!("{} input", case.name), pcm_md5(&case.samples));
        }
        encode_all(case.name, &wav, tag, backend, &mut out);
    }
    for (name, file) in RECORDINGS {
        let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("data").join(file);
        if backend.is_none() {
            out.insert(format!("{name} input"), hex(Md5::digest(std::fs::read(&input).unwrap())));
        }
        encode_all(name, &input, tag, backend, &mut out);
    }
    out
}

fn read_golden() -> BTreeMap<String, String> {
    let text = std::fs::read_to_string(golden_file()).unwrap_or_default();
    text.lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.rsplit_once(' ').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect()
}

fn compare(what: &str, got: &BTreeMap<String, String>, want: &BTreeMap<String, String>) {
    let wrong: Vec<String> = got
        .iter()
        .filter(|(k, v)| want.get(*k) != Some(*v))
        .map(|(k, v)| format!("  {k}: got {v}, expected {}", want.get(k).map_or("nothing", |s| s.as_str())))
        .collect();
    assert!(
        wrong.is_empty(),
        "{what}: {} of {} checksums differ from app/tests/golden.txt (set FLACGPU_UPDATE_GOLDEN=1 after an \
         intended bitstream change):\n{}",
        wrong.len(),
        got.len(),
        wrong.join("\n")
    );
}

#[test]
fn corpus_matches_recorded_checksums() {
    let got = checksums(None);
    if std::env::var_os("FLACGPU_UPDATE_GOLDEN").is_some() {
        let mut text = String::from(
            "# MD5 of the generated corpus inputs and of the audio frames flacgpu writes for them (app/tests/golden.rs).\n",
        );
        for (k, v) in &got {
            text.push_str(&format!("{k} {v}\n"));
        }
        std::fs::write(golden_file(), text).unwrap();
        eprintln!("rewrote {} ({} checksums)", golden_file().display(), got.len());
        return;
    }
    compare("CPU", &got, &read_golden());
}

#[test]
fn gpu_backends_match_recorded_checksums() {
    let want = read_golden();
    for backend in gpu_backends() {
        compare(backend, &checksums(Some(backend)), &want);
    }
}
