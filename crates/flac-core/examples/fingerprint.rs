//! Prints hashes of the floating-point intermediate results, to compare platforms bit for bit.
//! Usage: cargo run --release -p flac-core --example fingerprint

use flac_core::EncoderConfig;
use flac_core::encoding::lpc;
use flac_core::encoding::predictor::WindowSet;

fn fnv(bits: impl IntoIterator<Item = u64>) -> u64 {
    bits.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b).wrapping_mul(0x100_0000_01b3))
}

fn main() {
    let cfg = EncoderConfig::level(11).unwrap();
    for n in [192usize, 1000, 4096, 4608, 8192, 16384] {
        let set = WindowSet::new(&cfg, n);
        for (i, w) in set.windows.iter().enumerate() {
            println!("window n={n} #{i}: {:016x}", fnv(w.iter().map(|v| v.to_bits())));
        }
    }
    let values: Vec<f64> = (1..20000).map(|i| (i as f64).powf(1.37) * 0.731).collect();
    println!("log2:  {:016x}", fnv(values.iter().map(|v| v.log2().to_bits())));
    println!("cos:   {:016x}", fnv(values.iter().map(|v| v.cos().to_bits())));
    println!("powf:  {:016x}", fnv(values.iter().map(|v| v.to_bits())));
    let est: Vec<f64> = values.iter().map(|&e| lpc::estimate_bits(e * 1e6, 8192, 12, 13, 24)).collect();
    println!("estimate_bits: {:016x}", fnv(est.iter().map(|v| v.to_bits())));
}
