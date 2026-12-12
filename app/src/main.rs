//! flacgpu command line.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::bail;
use clap::{Parser, ValueEnum};
use flac_core::encoding::config::{DEFAULT_LEVEL, MAX_LEVEL};
use flac_io::{PcmFormat, RawSpec};
use flac_runtime::configuration::{BackendKind, CpuOptimization};
use flac_runtime::{Backend, EncodeOptions, Output};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendArg {
    Auto,
    Cpu,
    Opencl,
    Metal,
    Cuda,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CpuOptArg {
    Auto,
    Scalar,
    Portable,
    Sse41,
    Avx,
    Avx2,
    Avx512,
}

/// Native FLAC encoder with CPU and GPU backends.
#[derive(Parser, Debug)]
#[command(
    version,
    about,
    disable_version_flag = true,
    after_help = "Compression levels can also be given as -0 .. -11."
)]
struct Cli {
    /// Print version (long form only: -V is --verify, as in flac).
    #[arg(long, action = clap::ArgAction::Version)]
    version: Option<bool>,

    /// Input WAV/RF64/FLAC files, or "-" for stdin; several are processed one after another.
    #[arg(required_unless_present_any = ["list_devices", "show_config"])]
    inputs: Vec<PathBuf>,

    /// Output FLAC file, "-" for stdout, or nul (/dev/null) to discard (default: input with .flac extension;
    /// required for .flac input). With several inputs only nul is allowed.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Compression level 0..=11.
    #[arg(long, default_value_t = DEFAULT_LEVEL, value_parser = clap::value_parser!(u8).range(0..=MAX_LEVEL as i64))]
    level: u8,

    /// Block size in samples (default: about 100 ms of audio).
    #[arg(short = 'b', long)]
    block_size: Option<usize>,

    /// Override the maximum LPC order of the level (0: fixed predictors only), as flac -l.
    #[arg(short = 'l', long)]
    max_lpc_order: Option<usize>,

    /// Faster, narrower search: at most 2 LPC orders per window, no precision search, partition orders up to 6.
    #[arg(long)]
    fast: bool,

    /// Variable block size: each block may be coded as halves or quarters where that is smaller (about 1.5x the
    /// work); with --lax from blocks of 4x the default size (16384 at 44.1/48 kHz) down to 512.
    #[arg(long)]
    variable_blocksize: bool,

    /// Padding block size in bytes.
    #[arg(short, long, default_value_t = 4096)]
    padding: u32,

    /// Allow settings outside the FLAC streamable subset.
    #[arg(long)]
    lax: bool,

    /// Decode every frame after encoding and compare it with the input.
    #[arg(short = 'V', long)]
    verify: bool,

    /// Omit the STREAMINFO MD5 checksum.
    #[arg(long)]
    no_md5: bool,

    /// Omit the seek table.
    #[arg(long)]
    no_seektable: bool,

    /// Do not flush the output file to disk before it replaces the target (faster; a crash can leave it truncated).
    #[arg(long)]
    no_fsync: bool,

    /// Copy tags, pictures, cue sheet and application blocks from FLAC input.
    #[arg(long)]
    copy_tags: bool,

    /// Replace an existing output file.
    #[arg(short, long)]
    force: bool,

    /// No progress or summary output.
    #[arg(short, long)]
    quiet: bool,

    /// Execution backend.
    #[arg(long, value_enum, default_value = "auto")]
    backend: BackendArg,

    /// GPU device index from --list-devices.
    #[arg(long)]
    gpu_device: Option<usize>,

    /// CPU code path.
    #[arg(long, value_enum, default_value = "auto")]
    cpu_optimization: CpuOptArg,

    /// Worker threads (0 or omitted: all logical CPUs).
    #[arg(long)]
    threads: Option<usize>,

    /// Treat the input as headerless little-endian PCM.
    #[arg(long, requires_all = ["raw_rate", "raw_channels", "raw_bits"])]
    raw: bool,
    #[arg(long)]
    raw_rate: Option<u32>,
    #[arg(long)]
    raw_channels: Option<u32>,
    /// Significant bits per raw sample; stored in whole bytes.
    #[arg(long)]
    raw_bits: Option<u32>,

    /// Show CPU features, kernels and GPU devices.
    #[arg(long)]
    list_devices: bool,

    /// Print the effective encoder configuration and exit.
    #[arg(long)]
    show_config: bool,

    /// Test a FLAC file (decode every frame, check CRCs, sample count and MD5) instead of encoding, as flac -t.
    #[arg(short = 't', long, conflicts_with_all = ["output", "benchmark", "verify", "copy_tags"])]
    test: bool,

    /// Encode without writing anything and report the speed (as -o nul, without flushing to disk).
    #[arg(long, conflicts_with_all = ["output", "copy_tags"])]
    benchmark: bool,
}

/// The system's null device as an output name (`nul` on Windows, `/dev/null` elsewhere), as FLACCL accepts it.
fn is_null_device(path: &std::path::Path) -> bool {
    if cfg!(windows) {
        path.to_str().is_some_and(|p| p.eq_ignore_ascii_case("nul"))
    } else {
        path == std::path::Path::new("/dev/null")
    }
}

/// A FLACCL-style `-l min,max` (`-l4,12` or `-l 4,12`) before a `--`: flacgpu, like flac, takes only the maximum
/// LPC order, so the range is rejected with a hint instead of failing as an unparsable number.
fn lpc_order_range(args: impl Iterator<Item = String>) -> Option<String> {
    let args: Vec<String> = args.take_while(|a| a != "--").collect();
    args.iter().enumerate().find_map(|(i, a)| {
        let value = match a.strip_prefix("-l") {
            Some("") => args.get(i + 1)?.as_str(),
            Some(rest) => rest,
            None => a.strip_prefix("--max-lpc-order").map(|r| r.trim_start_matches('='))?,
        };
        value.contains(',').then(|| value.to_string())
    })
}

/// Rewrites "-N" level shorthands into "--level N".
fn expand_level_shorthand(args: impl Iterator<Item = String>) -> Vec<String> {
    let mut out = Vec::new();
    for a in args {
        match a.strip_prefix('-').and_then(|n| n.parse::<u8>().ok()) {
            Some(level) if !a.starts_with("--") => {
                out.push("--level".into());
                out.push(level.to_string());
            }
            _ => out.push(a),
        }
    }
    out
}

fn options(cli: &Cli) -> EncodeOptions {
    EncodeOptions {
        level: cli.level,
        block_size: cli.block_size,
        max_lpc_order: cli.max_lpc_order,
        lax: cli.lax,
        padding: cli.padding,
        md5: !cli.no_md5,
        fast: cli.fast,
        variable_blocksize: cli.variable_blocksize,
        verify: cli.verify,
        seek_table: !cli.no_seektable,
        fsync: !cli.no_fsync,
        copy_tags: cli.copy_tags,
        threads: cli.threads,
        backend: match cli.backend {
            BackendArg::Auto => Backend::Auto,
            BackendArg::Cpu => Backend::Cpu,
            BackendArg::Opencl => Backend::Gpu(BackendKind::OpenCl),
            BackendArg::Metal => Backend::Gpu(BackendKind::Metal),
            BackendArg::Cuda => Backend::Gpu(BackendKind::Cuda),
        },
        gpu_device: cli.gpu_device,
        cpu_optimization: match cli.cpu_optimization {
            CpuOptArg::Auto => CpuOptimization::Auto,
            CpuOptArg::Scalar => CpuOptimization::Scalar,
            CpuOptArg::Portable => CpuOptimization::Portable,
            CpuOptArg::Sse41 => CpuOptimization::Sse41,
            CpuOptArg::Avx => CpuOptimization::Avx,
            CpuOptArg::Avx2 => CpuOptimization::Avx2,
            CpuOptArg::Avx512 => CpuOptimization::Avx512,
        },
    }
}

fn default_output(input: &std::path::Path) -> anyhow::Result<PathBuf> {
    if input.as_os_str() == "-" {
        bail!("reading from stdin needs -o");
    }
    if input.extension().is_some_and(|e| e.eq_ignore_ascii_case("flac")) {
        bail!("FLAC input needs -o (the default output name is the input file)");
    }
    Ok(input.with_extension("flac"))
}

fn run(cli: Cli) -> anyhow::Result<()> {
    if cli.list_devices {
        print!("{}", flac_runtime::hardware::report());
        return Ok(());
    }
    let opts = options(&cli);
    if cli.show_config {
        let rate = cli.raw_rate.unwrap_or(44100);
        println!("{:#?}", opts.encoder_config(rate)?);
        println!(
            "threads: {}, backend: {:?}, kernels: {}",
            opts.thread_count(),
            opts.resolve_backend()?,
            opts.kernels()?.name()
        );
        return Ok(());
    }
    opts.resolve_backend()?;
    opts.kernels()?;
    let inputs = &cli.inputs;
    if inputs.len() > 1 {
        if inputs.iter().any(|i| i.as_os_str() == "-") {
            bail!("stdin (\"-\") cannot be combined with other inputs");
        }
        if cli.output.as_ref().is_some_and(|o| !is_null_device(o)) {
            bail!("-o takes a single input (with several inputs only -o nul is allowed)");
        }
        if cli.raw {
            bail!("--raw takes a single input");
        }
    }
    let raw = cli.raw.then(|| {
        let bits = cli.raw_bits.unwrap();
        RawSpec {
            format: PcmFormat {
                sample_rate: cli.raw_rate.unwrap(),
                channels: cli.raw_channels.unwrap(),
                bits_per_sample: bits,
                channel_mask: 0,
            },
            container_bytes: bits.div_ceil(8) as usize,
        }
    });
    let mut failed = 0usize;
    // One GPU for all inputs: opened by the first file that uses it, then handed on.
    let gpu = flac_runtime::GpuCache::new();
    for input in inputs {
        let result =
            if cli.test { test_file(input, raw, cli.quiet) } else { encode_file(&cli, &opts, input, raw, &gpu) };
        if let Err(e) = result {
            let e = e.context(input.display().to_string());
            // A single input reports its error as the program's; several go on with the next file.
            if inputs.len() == 1 {
                return Err(e);
            }
            eprintln!("flacgpu: {e:#}");
            failed += 1;
        }
    }
    if inputs.len() > 1 {
        if !cli.quiet || failed > 0 {
            eprintln!("{} files, {} ok, {failed} failed", inputs.len(), inputs.len() - failed);
        }
        if failed > 0 {
            bail!("{failed} of {} files failed", inputs.len());
        }
    }
    Ok(())
}

/// Encodes one input.
fn encode_file(
    cli: &Cli,
    opts: &EncodeOptions,
    input: &Path,
    raw: Option<RawSpec>,
    gpu: &flac_runtime::GpuCache,
) -> anyhow::Result<()> {
    let output_path = match &cli.output {
        Some(p) => p.clone(),
        None if cli.benchmark => PathBuf::from(NULL_DEVICE),
        None => default_output(input)?,
    };
    let output = if output_path.as_os_str() == "-" {
        Output::Stdout
    } else if is_null_device(&output_path) {
        Output::Discard
    } else {
        let same = match (std::fs::canonicalize(input), std::fs::canonicalize(&output_path)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        if same {
            bail!("input and output are the same file");
        }
        Output::File { path: output_path.clone(), overwrite: cli.force }
    };
    let source = flac_io::open_input(input, raw)?;
    let fmt = source.format();
    let show_progress = !cli.quiet && std::io::stderr().is_terminal();
    if !cli.quiet {
        eprintln!(
            "{} | {} Hz, {}-bit, {} ch | level {}{}{} | {} threads",
            input.display(),
            fmt.sample_rate,
            fmt.bits_per_sample,
            fmt.channels,
            cli.level,
            if cli.fast { " fast" } else { "" },
            if cli.variable_blocksize { " variable blocksize" } else { "" },
            opts.thread_count()
        );
    }
    let mut progress = |done: u64, total: Option<u64>| {
        if show_progress {
            if let Some(t) = total.filter(|&t| t > 0) {
                eprint!("\r{:5.1}%", done as f64 * 100.0 / t as f64);
            }
        }
    };
    let stats = flac_runtime::encode_with_gpu_cache(source, output, opts, &mut progress, Some(gpu))?;
    if cli.benchmark {
        // Always printed: the speed is the result.
        let secs = stats.elapsed.as_secs_f64().max(1e-9);
        let audio = stats.samples as f64 / fmt.sample_rate as f64;
        println!(
            "{}: level {}{}{} | {:.3} s, {:.1}x realtime, {:.1} MB/s in | ratio {:.4} ({} B) | {}",
            input.display(),
            cli.level,
            if cli.fast { " fast" } else { "" },
            if cli.variable_blocksize { " variable blocksize" } else { "" },
            secs,
            audio / secs,
            stats.input_bytes as f64 / secs / 1e6,
            stats.output_bytes as f64 / stats.input_bytes.max(1) as f64,
            stats.output_bytes,
            stats.engine
        );
        return Ok(());
    }
    if !cli.quiet {
        let secs = stats.elapsed.as_secs_f64();
        let audio = stats.samples as f64 / fmt.sample_rate as f64;
        eprintln!(
            "\r{} samples, {} frames, ratio {:.4}, {:.2} s, {:.1}x realtime, {}",
            stats.samples,
            stats.frames,
            stats.output_bytes as f64 / stats.input_bytes.max(1) as f64,
            secs,
            audio / secs.max(1e-9),
            stats.engine
        );
    }
    Ok(())
}

/// Output path that discards (`--benchmark`).
const NULL_DEVICE: &str = if cfg!(windows) { "nul" } else { "/dev/null" };

/// `--test`: decodes and checks a FLAC file.
fn test_file(input: &Path, raw: Option<RawSpec>, quiet: bool) -> anyhow::Result<()> {
    let source = flac_io::open_input(input, raw)?;
    let rate = source.format().sample_rate;
    let show_progress = !quiet && std::io::stderr().is_terminal();
    let mut progress = |done: u64, total: Option<u64>| {
        if show_progress {
            if let Some(t) = total.filter(|&t| t > 0) {
                eprint!("\r{:5.1}%", done as f64 * 100.0 / t as f64);
            }
        }
    };
    let stats = flac_runtime::check(source, &mut progress)?;
    if !quiet {
        let secs = stats.elapsed.as_secs_f64().max(1e-9);
        let md5 = match stats.md5 {
            flac_runtime::Md5Check::Matches => "MD5 ok",
            flac_runtime::Md5Check::NotStored => "no MD5 stored, frames ok",
        };
        eprintln!(
            "\r{}: ok ({} samples, {md5}, {:.2} s, {:.1}x realtime)",
            input.display(),
            stats.samples,
            secs,
            stats.samples as f64 / rate as f64 / secs
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Some(range) = lpc_order_range(std::env::args().skip(1)) {
        eprintln!(
            "flacgpu: LPC order '{range}': -l/--max-lpc-order takes only the maximum order (as in flac, e.g. -l 12); \
             the minimum comes from the level"
        );
        return ExitCode::from(2);
    }
    let cli = Cli::parse_from(expand_level_shorthand(std::env::args()));
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("flacgpu: {e:#}");
            ExitCode::FAILURE
        }
    }
}
