//! Every compiled GPU backend must return exactly the CPU reference size for every candidate.
//! A backend without a usable device is skipped with a message.

use flac_core::DspKernels;
use flac_core::ScalarKernels;
use flac_core::encoding::rice::{PartitionSearch, RiceScratch};
use flac_core::format::subframe::RiceCoding;
use flac_gpu::{Evaluator, JobList, NOT_ENCODABLE, PartitionLimits};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn signed(&mut self, bits: u32) -> i32 {
        ((self.next() >> (64 - bits)) as i64 - (1i64 << (bits - 1))) as i32
    }
}

fn reference(samples: &[i32], jobs: &JobList, i: usize, limits: PartitionLimits) -> u64 {
    let job = &jobs.jobs()[i];
    let order = job.order() as usize;
    let coefs: Vec<i32> = jobs.coefs(i).iter().map(|&c| c as i32).collect();
    let mut residual = vec![0; samples.len() - order];
    if !ScalarKernels.lpc_residual(samples, &coefs, job.shift(), &mut residual) {
        return NOT_ENCODABLE;
    }
    let search =
        PartitionSearch { min_order: limits.min_order, max_order: limits.max_order, exact_all: limits.exact_all };
    RiceScratch::default()
        .choose(&ScalarKernels, &residual, samples.len(), order, search, u64::MAX, &mut RiceCoding::default())
        .unwrap()
}

#[test]
fn gpu_sizes_match_cpu_reference() {
    // Every device of every compiled backend: vendors differ in compilers and work-group sizes.
    for device in flac_gpu::list_devices() {
        match flac_gpu::open(device.backend, Some(device.index)) {
            Ok(mut gpu) => check(gpu.as_mut()),
            Err(e) => eprintln!("skipping {} {}: {e}", device.backend, device.name),
        }
    }
}

fn check(gpu: &mut dyn Evaluator) {
    eprintln!("device: {} {}", gpu.device().backend, gpu.device().name);
    let mut rng = Rng(0x5EED_F1AC);
    let mut samples = Vec::new();
    let mut jobs = JobList::default();
    let mut signals = Vec::new();
    for (n, bits) in
        [(4096u32, 16u32), (4096, 17), (4608, 24), (1000, 16), (192, 25), (17, 16), (16384, 16), (4096, 31)]
    {
        let offset = samples.len() as u32;
        let mut phase = 0.0f64;
        let sig: Vec<i32> = (0..n)
            .map(|i| {
                phase += 0.013 + (i % 97) as f64 * 1e-5;
                let amp = (1i64 << (bits - 2)) as f64;
                ((amp * phase.sin()) as i64 + (rng.signed(bits.min(20) - 6) as i64))
                    .clamp(-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) as i32
            })
            .collect();
        samples.extend_from_slice(&sig);
        signals.push((offset, sig));
    }
    for (offset, sig) in &signals {
        let n = sig.len() as u32;
        let fixed: [&[i32]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
        for f in fixed {
            let mut coefs = [0; 32];
            coefs[..f.len()].copy_from_slice(f);
            if (f.len() as u32) < n {
                jobs.push(*offset, n, flac_gpu::peak(sig), 0, &coefs[..f.len()]).unwrap();
            }
        }
        for _ in 0..12 {
            let order = (1 + rng.next() % 32) as u32;
            if order >= n {
                continue;
            }
            let precision = 5 + (rng.next() % 11) as u32;
            let mut coefs = [0; 32];
            for c in coefs.iter_mut().take(order as usize) {
                *c = rng.signed(precision);
            }
            let shift = (rng.next() % 16) as u32;
            jobs.push(*offset, n, flac_gpu::peak(sig), shift, &coefs[..order as usize]).unwrap();
        }
    }
    for limits in [
        PartitionLimits { min_order: 0, max_order: 8, exact_all: false },
        PartitionLimits { min_order: 0, max_order: 8, exact_all: true },
        PartitionLimits { min_order: 2, max_order: 6, exact_all: true },
        PartitionLimits { min_order: 0, max_order: 0, exact_all: false },
    ] {
        let mut got = Vec::new();
        gpu.evaluate(&samples, &jobs, limits, &mut got).unwrap();
        let mut invalid = 0;
        for (i, job) in jobs.jobs().iter().enumerate() {
            let sig = &samples[job.offset as usize..(job.offset + job.n) as usize];
            let want = reference(sig, &jobs, i, limits);
            invalid += (want == NOT_ENCODABLE) as usize;
            assert_eq!(got[i], want, "job {i} (n {} order {} shift {}) {limits:?}", job.n, job.order(), job.shift());
        }
        eprintln!("{limits:?}: {} jobs, {invalid} not encodable", jobs.len());
    }
}

/// Throughput of each backend on level-11-like work (n = 4096, orders 1..=32, exact partition search).
/// Run with `cargo test -p flac-gpu --release --features opencl -- --ignored --nocapture throughput`.
#[test]
#[ignore]
fn throughput() {
    let mut rng = Rng(77);
    let n = 4096u32;
    let mut samples = Vec::new();
    for s in 0..64 {
        let mut phase = 0.0f64;
        samples.extend((0..n).map(|i| {
            phase += 0.01 + s as f64 * 1e-4;
            ((20000.0 * phase.sin()) as i32) + rng.signed(8) + (i % 3) as i32
        }));
    }
    let mut jobs = JobList::default();
    for s in 0..64u32 {
        let sig = &samples[(s * n) as usize..((s + 1) * n) as usize];
        for k in 0..640u32 {
            let order = 1 + k % 32;
            let mut coefs = [0; 32];
            for c in coefs.iter_mut().take(order as usize) {
                *c = rng.signed(12) / 8;
            }
            jobs.push(s * n, n, flac_gpu::peak(sig), 12, &coefs[..order as usize]).unwrap();
        }
    }
    for kind in flac_gpu::compiled_backends() {
        let Ok(mut gpu) = flac_gpu::open(kind, None) else { continue };
        for exact_all in [false, true] {
            let limits = PartitionLimits { min_order: 0, max_order: 8, exact_all };
            let mut out = Vec::new();
            gpu.evaluate(&samples, &jobs, limits, &mut out).unwrap();
            let start = std::time::Instant::now();
            for _ in 0..3 {
                gpu.evaluate(&samples, &jobs, limits, &mut out).unwrap();
            }
            let per = start.elapsed().as_secs_f64() / 3.0 / jobs.len() as f64;
            eprintln!(
                "{}: exact_all {exact_all}: {:.1} ns per candidate ({} jobs)",
                gpu.device().name,
                per * 1e9,
                jobs.len()
            );
        }
    }
}

/// Large submissions (many work-groups per launch) on every device, checked against the CPU reference.
#[test]
fn large_batches_match_cpu_reference() {
    let mut rng = Rng(99);
    let n = 4096u32;
    let signals = 12u32;
    let mut samples = Vec::new();
    for s in 0..signals {
        let mut phase = 0.0f64;
        samples.extend((0..n).map(|i| {
            phase += 0.01 + s as f64 * 3e-4;
            ((12000.0 * phase.sin()) as i32) + rng.signed(6) + (i % 5) as i32
        }));
    }
    let mut jobs = JobList::default();
    for s in 0..signals {
        let sig = &samples[(s * n) as usize..((s + 1) * n) as usize];
        for k in 0..500u32 {
            let order = k % 33;
            let mut coefs = [0; 32];
            if order == 2 {
                coefs[..2].copy_from_slice(&[2, -1]);
            } else {
                for c in coefs.iter_mut().take(order as usize) {
                    *c = rng.signed(12) / 16;
                }
            }
            let shift = if order == 2 { 0 } else { 10 };
            jobs.push(s * n, n, flac_gpu::peak(sig), shift, &coefs[..order as usize]).unwrap();
        }
    }
    for device in flac_gpu::list_devices() {
        let Ok(mut gpu) = flac_gpu::open(device.backend, Some(device.index)) else { continue };
        // Repeated, because a synchronization error shows up only in some runs.
        for (round, exact_all) in [false, true].into_iter().cycle().take(16).enumerate() {
            let limits = PartitionLimits { min_order: 0, max_order: 8, exact_all };
            let mut got = Vec::new();
            gpu.evaluate(&samples, &jobs, limits, &mut got).unwrap();
            let mut wrong = 0;
            for (i, job) in jobs.jobs().iter().enumerate() {
                let sig = &samples[job.offset as usize..(job.offset + job.n) as usize];
                let want = reference(sig, &jobs, i, limits);
                if got[i] != want {
                    if wrong < 3 {
                        eprintln!("{} job {i} order {}: gpu {} cpu {want}", device.name, job.order(), got[i]);
                    }
                    wrong += 1;
                }
            }
            if round < 2 {
                eprintln!("{} exact_all {exact_all}: {} jobs, {wrong} wrong", device.name, jobs.len());
            }
            assert_eq!(wrong, 0, "{} exact_all {exact_all}, round {round}", device.name);
        }
    }
}
