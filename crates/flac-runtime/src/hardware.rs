//! System description for `--list-devices`.

use std::fmt::Write;

use flac_cpu::{CpuFeatures, CpuOptimization, select_kernels};

/// Human-readable report of CPU features, kernels and GPU backends.
pub fn report() -> String {
    let cpu = CpuFeatures::detect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut s = String::new();
    let _ = writeln!(s, "CPU: {} | {threads} logical threads", cpu.arch);
    let _ = writeln!(s, "  features: {}", if cpu.features.is_empty() { "none".into() } else { cpu.features.join(" ") });
    let auto = select_kernels(CpuOptimization::Auto).map_or("none", |k| k.name());
    let all = [
        CpuOptimization::Scalar,
        CpuOptimization::Portable,
        CpuOptimization::Sse41,
        CpuOptimization::Avx,
        CpuOptimization::Avx2,
        CpuOptimization::Avx512,
    ];
    let names: Vec<&str> = all.iter().filter_map(|&o| select_kernels(o)).map(|k| k.name()).collect();
    let _ = writeln!(s, "  kernels:  {auto} (available: {})", names.join(", "));
    let backends = flac_gpu::compiled_backends();
    if backends.is_empty() {
        let _ = writeln!(s, "GPU: no GPU backend compiled into this build");
    } else {
        let names: Vec<String> = backends.iter().map(|b| b.to_string()).collect();
        let _ = writeln!(s, "GPU backends: {}", names.join(", "));
        let devices = flac_gpu::list_devices();
        if devices.is_empty() {
            let _ = writeln!(s, "  no devices (no runtime installed or no compatible driver)");
        }
        for d in devices {
            let _ = writeln!(
                s,
                "  [{}] {} {} {} | {} | {} | {} CUs, {} MiB",
                d.index,
                d.backend,
                d.kind,
                d.name,
                d.vendor,
                d.version,
                d.compute_units,
                d.global_memory >> 20
            );
        }
    }
    s
}
