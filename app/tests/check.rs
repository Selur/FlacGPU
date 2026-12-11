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
