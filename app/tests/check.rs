//! `--test` (check a whole FLAC file) and `--benchmark` (encode without output).

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::work_dir;

fn recording() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("data").join("wood-metal-sequence.flac")
}

fn flacgpu(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_flacgpu")).args(args).output().unwrap()
}

fn test_file(path: &Path) -> Output {
    flacgpu(&["-t".as_ref(), path.as_os_str()])
}

#[test]
fn test_accepts_intact_files_and_rejects_damage() {
    let good = recording();
    let out = test_file(&good);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stderr).contains("MD5 ok"));

    let data = std::fs::read(&good).unwrap();
    let dir = work_dir();
    // A flipped bit in the audio (frame CRC), a cut file, and a file whose stored MD5 is wrong.
    let mut flipped = data.clone();
    flipped[300_000] ^= 0x10;
    let cut = data[..400_000].to_vec();
    let mut wrong_md5 = data.clone();
    // STREAMINFO payload starts at byte 8; its MD5 is the last 16 of its 34 bytes.
    wrong_md5[8 + 18] ^= 1;
    for (name, bytes, reason) in [("flipped", flipped, "CRC"), ("cut", cut, "end of frame"), ("md5", wrong_md5, "MD5")]
    {
        let path = dir.join(format!("check-{name}.flac"));
        std::fs::write(&path, bytes).unwrap();
        let out = test_file(&path);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{name}: {err}");
        assert!(err.contains(reason), "{name}: {err}");
    }

    // Files written by flacgpu itself, with and without MD5 and with variable blocking, pass.
    for (name, extra) in
        [("plain", &[][..] as &[&str]), ("nomd5", &["--no-md5"][..]), ("variable", &["--variable-blocksize"][..])]
    {
        let path = dir.join(format!("check-own-{name}.flac"));
        let mut args: Vec<&std::ffi::OsStr> =
            vec![good.as_os_str(), "-o".as_ref(), path.as_os_str(), "-f".as_ref(), "-q".as_ref(), "-5".as_ref()];
        args.extend(extra.iter().map(|a: &&str| std::ffi::OsStr::new(*a)));
        assert!(flacgpu(&args).status.success(), "{name}: encode");
        let out = test_file(&path);
        assert!(out.status.success(), "{name}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn test_needs_flac_input() {
    let dir = work_dir();
    let wav = dir.join("check-input.wav");
    common::write_wav(&wav, 44100, 1, 16, 16, &[0; 1000]);
    let out = test_file(&wav);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("needs FLAC input"));
}

#[test]
fn benchmark_writes_nothing_and_reports_speed() {
    let dir = work_dir();
    let wav = dir.join("check-bench.wav");
    common::write_wav(&wav, 44100, 2, 16, 16, &(0..20_000).map(|i| (i % 300) - 150).collect::<Vec<i32>>());
    let flac = wav.with_extension("flac");
    let _ = std::fs::remove_file(&flac);
    let out = flacgpu(&[wav.as_os_str(), "--benchmark".as_ref(), "-q".as_ref(), "-5".as_ref()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report = String::from_utf8_lossy(&out.stdout);
    assert!(report.contains("x realtime") && report.contains("level 5"), "{report}");
    assert!(!flac.exists(), "--benchmark must not write {}", flac.display());
}

#[test]
fn several_inputs_go_on_after_a_failure() {
    let dir = work_dir();
    let samples: Vec<i32> = (0..30_000).map(|i| (i * 7 % 500) - 250).collect();
    let (a, b, bad) = (dir.join("multi-a.wav"), dir.join("multi-b.wav"), dir.join("multi-bad.wav"));
    common::write_wav(&a, 44100, 2, 16, 16, &samples);
    common::write_wav(&b, 48000, 1, 16, 16, &samples);
    std::fs::write(&bad, b"not audio").unwrap();
    for f in [a.with_extension("flac"), b.with_extension("flac")] {
        let _ = std::fs::remove_file(f);
    }
    // Encoding: the broken file in the middle is reported, the others are written, the exit code is 1.
    let out = flacgpu(&[a.as_os_str(), bad.as_os_str(), b.as_os_str(), "-f".as_ref(), "-5".as_ref()]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("3 files, 2 ok, 1 failed") && err.contains("multi-bad.wav"), "{err}");
    assert!(a.with_extension("flac").exists() && b.with_extension("flac").exists());
    // Testing both results passes.
    let out = flacgpu(&["-t".as_ref(), a.with_extension("flac").as_os_str(), b.with_extension("flac").as_os_str()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // -o names one output, so it takes one input (except nul).
    let out = flacgpu(&[a.as_os_str(), b.as_os_str(), "-o".as_ref(), dir.join("multi-x.flac").as_os_str()]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("-o takes a single input"));
}

/// Several inputs share one GPU (opened once, handed from file to file): every output must equal the one from
/// encoding that file on its own. Runs on every GPU backend found.
#[test]
fn several_inputs_share_the_gpu_without_changing_output() {
    let dir = work_dir();
    let mut rng = common::Rng(0x6E0_2026_1211);
    let inputs: Vec<PathBuf> = (0..3)
        .map(|k| {
            let path = dir.join(format!("shared-gpu-{k}.wav"));
            let samples: Vec<i32> = (0..44_100 * 2 * 2)
                .map(|i| ((i as f64 * (0.01 + 0.004 * k as f64)).sin() * 9000.0) as i32 + rng.signed(6))
                .collect();
            common::write_wav(&path, 44_100, 2, 16, 16, &samples);
            path
        })
        .collect();
    for backend in common::gpu_backends() {
        // Each file alone.
        let mut single = Vec::new();
        for input in &inputs {
            let out = input.with_extension(format!("{backend}-single.flac"));
            let status = Command::new(env!("CARGO_BIN_EXE_flacgpu"))
                .arg(input)
                .arg("-o")
                .arg(&out)
                .args(["-f", "-q", "-8", "--backend", backend])
                .status()
                .unwrap();
            assert!(status.success(), "{backend}: single encode");
            single.push(std::fs::read(&out).unwrap());
        }
        // All in one call, each to its default name.
        for input in &inputs {
            let _ = std::fs::remove_file(input.with_extension("flac"));
        }
        let status = Command::new(env!("CARGO_BIN_EXE_flacgpu"))
            .args(&inputs)
            .args(["-f", "-q", "-8", "--backend", backend])
            .status()
            .unwrap();
        assert!(status.success(), "{backend}: encode of several inputs");
        for (input, want) in inputs.iter().zip(&single) {
            let got = std::fs::read(input.with_extension("flac")).unwrap();
            assert!(&got == want, "{backend}: {} differs when encoded together", input.display());
        }
    }
}
