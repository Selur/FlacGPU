//! Single-thread frame encoding and kernel timings on real audio.
//!
//! Input: $FLACGPU_BENCH_WAV (64 frames from 60 s on), else a synthetic stereo signal.

use std::hint::black_box;
use std::path::PathBuf;

use criterion::{Criterion, criterion_group, criterion_main};
use flac_core::encoding::frame::FrameFormat;
use flac_core::encoding::rice::PartitionSearch;
use flac_core::{EncoderConfig, FrameEncoder};
use flac_cpu::{CpuOptimization, select_kernels};

const FRAMES: usize = 64;
const BLOCK: usize = 4096;

struct Input {
    channels: Vec<Vec<i32>>,
    format: FrameFormat,
}

/// Stereo 16-bit test signal: two detuned tones with slow modulation and pseudo-random noise.
fn synthetic() -> Input {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut noise = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % 512) as i32 - 256
    };
    let n = FRAMES * BLOCK;
    let channels = (0..2)
        .map(|c| {
            (0..n)
                .map(|i| {
                    let t = i as f64 / 44100.0;
                    let env = 0.6 + 0.4 * (t * 0.7).sin();
                    let v = env
                        * (9000.0 * (t * (220.0 + c as f64 * 3.0) * std::f64::consts::TAU).sin()
                            + 3000.0 * (t * 1375.0 * std::f64::consts::TAU).sin());
                    v as i32 + noise()
                })
                .collect()
        })
        .collect();
    Input { channels, format: FrameFormat { sample_rate: 44100, bits_per_sample: 16 } }
}

fn load() -> Input {
    let Some(path) = std::env::var_os("FLACGPU_BENCH_WAV").map(PathBuf::from) else {
        eprintln!("FLACGPU_BENCH_WAV not set: using a synthetic signal");
        return synthetic();
    };
    let mut src = flac_io::open_input(&path, None).expect("benchmark WAV");
    let f = src.format();
    let nch = f.channels as usize;
    let mut skip = Vec::new();
    src.read(&mut skip, f.sample_rate as usize * 60).unwrap();
    let mut buf = Vec::new();
    src.read(&mut buf, FRAMES * BLOCK).unwrap();
    let channels = (0..nch).map(|c| buf.iter().skip(c).step_by(nch).copied().collect()).collect();
    Input { channels, format: FrameFormat { sample_rate: f.sample_rate, bits_per_sample: f.bits_per_sample } }
}

fn encode_all(enc: &mut FrameEncoder, input: &Input, out: &mut Vec<u8>) -> usize {
    let mut total = 0;
    for f in 0..FRAMES {
        let slices: Vec<&[i32]> = input.channels.iter().map(|c| &c[f * BLOCK..(f + 1) * BLOCK]).collect();
        out.clear();
        enc.encode(&slices, input.format, f as u64, out);
        total += out.len();
    }
    total
}

fn variants() -> Vec<(&'static str, EncoderConfig)> {
    let l8 = EncoderConfig::level(8).unwrap();
    let mut v = vec![("level5", EncoderConfig::level(5).unwrap()), ("level8", l8.clone())];
    let mut c = l8.clone();
    c.exact_partition_search = false;
    v.push(("l8-no-exact-po", c));
    let mut c = l8.clone();
    c.precision_search = 0;
    v.push(("l8-no-prec-search", c));
    let mut c = l8.clone();
    c.precision_search = 0;
    c.exact_partition_search = false;
    v.push(("l8-no-exact-no-prec", c));
    let mut c = EncoderConfig::level(11).unwrap();
    c.max_lpc_order = 12;
    v.push(("level11-order12", c));
    let mut c = l8.clone();
    c.windows.truncate(1);
    v.push(("l8-one-window", c));
    let mut c = l8.clone();
    c.max_lpc_order = 0;
    v.push(("l8-fixed-only", c));
    let mut c = l8;
    c.stereo = flac_core::StereoSearch::Estimate;
    v.push(("l8-stereo-estimate", c));
    v
}

fn bench(c: &mut Criterion) {
    let input = load();
    let choice = match std::env::var("FLACGPU_BENCH_KERNELS").as_deref() {
        Ok("scalar") => CpuOptimization::Scalar,
        Ok("portable") => CpuOptimization::Portable,
        Ok("sse41") => CpuOptimization::Sse41,
        Ok("avx") => CpuOptimization::Avx,
        Ok("avx2") => CpuOptimization::Avx2,
        _ => CpuOptimization::Auto,
    };
    let kernels = select_kernels(choice).expect("kernels supported");
    let mut g = c.benchmark_group(format!("frames64-{}", kernels.name()));
    g.sample_size(10);
    let mut out = Vec::new();
    for (name, cfg) in variants() {
        let mut enc = FrameEncoder::new(cfg, kernels);
        let bytes = encode_all(&mut enc, &input, &mut out);
        eprintln!("{name}: {bytes} bytes");
        g.bench_function(name, |b| b.iter(|| black_box(encode_all(&mut enc, &input, &mut out))));
    }
    g.finish();

    let mut g = c.benchmark_group(format!("kernels-{}", kernels.name()));
    let x = &input.channels[0][..BLOCK];
    let xf: Vec<f64> = x.iter().map(|&s| s as f64).collect();
    let mut autoc = [0.0; 13];
    // All rows of the block.
    let rows = std::slice::from_ref(&(0..BLOCK));
    g.bench_function("autocorrelation-13", |b| b.iter(|| kernels.autocorrelation(black_box(&xf), rows, &mut autoc)));
    let coefs = [3000, -2500, 1800, -1200, 900, -600, 400, -300, 200, -100, 60, -30];
    let mut res = vec![0i32; BLOCK - 12];
    g.bench_function("lpc-residual-12", |b| b.iter(|| kernels.lpc_residual(black_box(x), &coefs, 11, &mut res)));
    let mut res8 = vec![0i32; BLOCK - 8];
    g.bench_function("lpc-residual-8", |b| b.iter(|| kernels.lpc_residual(black_box(x), &coefs[..8], 11, &mut res8)));
    let mut res2 = vec![0i32; BLOCK - 2];
    g.bench_function("fixed-residual-2", |b| b.iter(|| kernels.fixed_residual(black_box(x), 2, &mut res2)));
    let mut rs = flac_core::encoding::rice::RiceScratch::default();
    let mut rc = Default::default();
    g.bench_function("rice-estimate", |b| {
        b.iter(|| {
            rs.choose(
                kernels,
                black_box(&res2),
                BLOCK,
                2,
                PartitionSearch { min_order: 0, max_order: 8, exact_all: false },
                u64::MAX,
                &mut rc,
            )
        })
    });
    g.bench_function("rice-exact-all", |b| {
        b.iter(|| {
            rs.choose(
                kernels,
                black_box(&res2),
                BLOCK,
                2,
                PartitionSearch { min_order: 0, max_order: 8, exact_all: true },
                u64::MAX,
                &mut rc,
            )
        })
    });
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
