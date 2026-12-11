//! Partitioned Rice coding: partition order search, exact bit cost and provable lower bounds.

use super::kernels::DspKernels;
use crate::format::subframe::RiceCoding;
#[cfg(test)]
use crate::format::subframe::fold;

/// Largest Rice parameter (coding method 1).
pub const MAX_RICE_PARAM: u32 = 30;
/// Largest Rice parameter coding method 0 can express.
const MAX_RICE_PARAM_METHOD0: u32 = 14;
/// Marks an escaped partition in `RiceScratch::params`.
const ESCAPE: u8 = 255;

/// Reusable buffers for the Rice search.
#[derive(Default)]
pub struct RiceScratch {
    folded: Vec<u32>,
    /// Sum of folded residuals per partition; order `po` occupies `level(po)`.
    sums: Vec<u64>,
    /// OR of `r ^ (r >> 31)` per partition (same layout); gives the escape width.
    magnitudes: Vec<u32>,
    params: Vec<u8>,
    widths: Vec<u8>,
    best_params: Vec<u8>,
    best_widths: Vec<u8>,
    hints: Vec<u32>,
    lows: Vec<u32>,
    exact_sums: Vec<[u64; 3]>,
}

/// Rice parameter with the lowest estimate `n*(k+1) + (sum >> k)`; ties keep the lower parameter.
#[inline]
fn estimate_param(sum: u64, n: u64) -> (u32, u64) {
    if n == 0 {
        return (0, 0);
    }
    // Partition lengths are powers of two except for the first partition and odd block sizes.
    let mean = if n.is_power_of_two() { sum >> n.trailing_zeros() } else { sum / n };
    let k0 = if mean == 0 { 0 } else { 63 - mean.leading_zeros() };
    let lo = k0.saturating_sub(1);
    let hi = (k0 + 1).min(MAX_RICE_PARAM);
    let mut best = (lo, n * (lo as u64 + 1) + (sum >> lo));
    for k in lo + 1..=hi {
        let c = n * (k as u64 + 1) + (sum >> k);
        if c < best.1 {
            best = (k, c);
        }
    }
    best
}

/// Two's-complement width needed to store every residual of a partition verbatim.
#[inline]
fn escape_width(magnitude: u32, sum: u64) -> u32 {
    match (magnitude, sum) {
        (_, 0) => 0,
        (0, _) => 1,
        (m, _) => 33 - m.leading_zeros(),
    }
}

/// Estimated coded size of one partition (without its parameter field) for choosing the partition order.
///
/// `sum >> k` overstates `sum(u >> k)` by about `n(2^k - 1)/2^(k+1)` (the dropped low bits average half their
/// range), so that amount is taken off the Rice estimate. Escape coding is counted exactly: without it, all-zero or
/// near-silent partitions look as expensive as `n` bits and finer orders are never chosen for them.
#[inline]
fn partition_estimate(n: u64, sum: u64, width: u32) -> u64 {
    let (k, rice) = estimate_param(sum, n);
    let rice = if k > 0 { rice - ((n * ((1u64 << k) - 1)) >> (k + 1)) } else { rice };
    if width <= 31 { rice.min(5 + n * width as u64) } else { rice }
}

/// Lower bound on the coded size of one partition (without its parameter field).
///
/// `sum(u >> k) >= (S - n(2^k - 1)) / 2^k`, so `n(k+1) + max(0, (S + n)/2^k - n)` bounds the Rice cost for
/// every `k`. The bound is convex in `k` with its real minimum at `k* = log2((S + n) / n) + log2(ln 2)`, and
/// `log2(ln 2) = -0.53`, so with `j = floor(log2(floor((S + n) / n)))` the integer minimum lies in `j-1..=j+1`.
/// Escape coding is counted exactly.
#[inline]
fn partition_lower_bound(n: u64, sum: u64, width: u32) -> u64 {
    let rice = if sum == 0 {
        n
    } else {
        let a = sum + n;
        let q = if n.is_power_of_two() { a >> n.trailing_zeros() } else { a / n };
        let j = 63 - q.leading_zeros();
        (j.saturating_sub(1)..=(j + 1).min(MAX_RICE_PARAM))
            .map(|k| n * (k as u64 + 1) + (a.saturating_sub(n << k) >> k))
            .min()
            .unwrap()
    };
    if width <= 31 { rice.min(5 + n * width as u64) } else { rice }
}

/// Lowest Rice parameter evaluated exactly for a partition whose estimate prefers `k_hint`.
#[inline]
fn exact_low_param(k_hint: u32) -> u32 {
    k_hint.saturating_sub(1)
}

/// Exact best coding of one partition from its sums for `lo..=lo+2`: Rice around `k_hint` or escape.
/// Returns `(param or ESCAPE, width, bits)`.
fn exact_partition(n: u64, acc: [u64; 3], width: u32, k_hint: u32) -> (u8, u8, u64) {
    let lo = exact_low_param(k_hint);
    let hi = (k_hint + 1).min(MAX_RICE_PARAM);
    let mut best = (0u8, 0u8, u64::MAX);
    for k in lo..=hi {
        let bits = n * (k as u64 + 1) + acc[(k - lo) as usize];
        if bits < best.2 {
            best = (k as u8, 0, bits);
        }
    }
    // Escape: raw two's-complement samples of a common width (5-bit width field counted here).
    if width <= 31 {
        let bits = 5 + n * width as u64;
        if bits < best.2 {
            best = (ESCAPE, width as u8, bits);
        }
    }
    best
}

/// Index range of partition order `po` in the per-level statistics.
#[inline]
fn level(po: u32) -> std::ops::Range<usize> {
    (1usize << po) - 1..(2usize << po) - 1
}

/// Highest usable partition order up to `max_po`: divides the block and leaves the first partition
/// non-empty. Order 0 is always usable, and every order below a usable one is usable too.
fn max_usable_order(block_size: usize, order: usize, max_po: u32) -> u32 {
    let mut po = max_po;
    while po > 0 && (block_size % (1 << po) != 0 || (block_size >> po) <= order) {
        po -= 1;
    }
    po
}

/// Partition order range and search policy of one `RiceScratch::choose` call.
#[derive(Clone, Copy, Debug)]
pub struct PartitionSearch {
    pub min_order: u32,
    pub max_order: u32,
    /// Exact cost for every order instead of only for the order with the best estimate.
    pub exact_all: bool,
}

impl RiceScratch {
    /// Folds the residual and fills the statistics of every order from `top` down to 0.
    fn prepare(&mut self, kernels: &dyn DspKernels, residual: &[i32], block_size: usize, order: usize, top: u32) {
        let part_len = block_size >> top;
        self.folded.resize(residual.len(), 0);
        self.sums.resize((2usize << top) - 1, 0);
        self.magnitudes.resize((2usize << top) - 1, 0);
        let fine = level(top);
        kernels.partition_stats(
            residual,
            part_len - order,
            part_len,
            &mut self.folded,
            &mut self.sums[fine.clone()],
            &mut self.magnitudes[fine],
        );
        for po in (0..top).rev() {
            let (dst, src) = (level(po).start, level(po + 1).start);
            for p in 0..1usize << po {
                self.sums[dst + p] = self.sums[src + 2 * p] + self.sums[src + 2 * p + 1];
                self.magnitudes[dst + p] = self.magnitudes[src + 2 * p] | self.magnitudes[src + 2 * p + 1];
            }
        }
    }

    /// Lower bound on the residual section size at partition order `po`.
    fn lower_bound(&self, po: u32, block_size: usize, order: usize) -> u64 {
        let len = (block_size >> po) as u64;
        let range = level(po);
        let (sums, mags) = (&self.sums[range.clone()], &self.magnitudes[range]);
        let mut bound = 6u64;
        for p in 0..sums.len() {
            let n = if p == 0 { len - order as u64 } else { len };
            bound += 4 + partition_lower_bound(n, sums[p], escape_width(mags[p], sums[p]));
        }
        bound
    }

    /// Estimated residual section size at partition order `po` (parameter fields counted as 4 bits).
    fn estimate(&self, po: u32, block_size: usize, order: usize) -> u64 {
        let len = (block_size >> po) as u64;
        let range = level(po);
        let (sums, mags) = (&self.sums[range.clone()], &self.magnitudes[range]);
        let mut estimate = 0u64;
        for (p, &sum) in sums.iter().enumerate() {
            let n = if p == 0 { len - order as u64 } else { len };
            estimate += 4 + partition_estimate(n, sum, escape_width(mags[p], sum));
        }
        estimate
    }

    /// Chooses partition order and parameters for `residual` (which excludes `order` warm-up samples).
    ///
    /// Returns the exact size of the residual section in bits, or None when it is provably `>= cutoff`
    /// (the caller then discards the candidate; with `cutoff = u64::MAX` a result is always returned).
    #[allow(clippy::too_many_arguments)]
    pub fn choose(
        &mut self,
        kernels: &dyn DspKernels,
        residual: &[i32],
        block_size: usize,
        order: usize,
        search: PartitionSearch,
        cutoff: u64,
        out: &mut RiceCoding,
    ) -> Option<u64> {
        debug_assert_eq!(residual.len() + order, block_size);
        let top = max_usable_order(block_size, order, search.max_order);
        let bottom = search.min_order.min(top);
        self.prepare(kernels, residual, block_size, order, top);
        let pruning = cutoff != u64::MAX;

        if !search.exact_all {
            // The order with the best estimate is coded exactly; ties go to the lower order.
            let mut best = (u64::MAX, top);
            for po in (bottom..=top).rev() {
                let estimate = self.estimate(po, block_size, order);
                if estimate <= best.0 {
                    best = (estimate, po);
                }
            }
            let po = best.1;
            if pruning && self.lower_bound(po, block_size, order) >= cutoff {
                return None;
            }
            let bits = self.exact_for_order(kernels, order, po, block_size);
            self.store(out, po);
            return (bits < cutoff).then_some(bits);
        }

        // Every order is coded exactly: the lower bound rarely rules one out here and costs more than it saves.
        let mut best_bits = u64::MAX;
        let mut best_po = top;
        for po in (bottom..=top).rev() {
            let bits = self.exact_for_order(kernels, order, po, block_size);
            // Ties go to the lower order.
            if bits <= best_bits {
                best_bits = bits;
                best_po = po;
                std::mem::swap(&mut self.params, &mut self.best_params);
                std::mem::swap(&mut self.widths, &mut self.best_widths);
            }
        }
        if best_bits >= cutoff {
            return None;
        }
        std::mem::swap(&mut self.params, &mut self.best_params);
        std::mem::swap(&mut self.widths, &mut self.best_widths);
        self.store(out, best_po);
        Some(best_bits)
    }

    /// Exact coding at partition order `po`; fills `params/widths`.
    fn exact_for_order(&mut self, kernels: &dyn DspKernels, order: usize, po: u32, block_size: usize) -> u64 {
        let len = block_size >> po;
        let range = level(po);
        let count = range.len();
        self.hints.resize(count, 0);
        self.lows.resize(count, 0);
        for (p, i) in range.clone().enumerate() {
            let n = if p == 0 { len - order } else { len };
            let k_hint = estimate_param(self.sums[i], n as u64).0;
            self.hints[p] = k_hint;
            self.lows[p] = exact_low_param(k_hint);
        }
        self.exact_sums.resize(count, [0; 3]);
        kernels.rice_sums3(&self.folded, len - order, len, &self.lows, &mut self.exact_sums);
        self.params.resize(count, 0);
        self.widths.resize(count, 0);
        let mut data_bits = 0u64;
        let mut max_k = 0u32;
        for (p, i) in range.enumerate() {
            let n = if p == 0 { len - order } else { len };
            let (sum, mag) = (self.sums[i], self.magnitudes[i]);
            let (k, width, bits) = exact_partition(n as u64, self.exact_sums[p], escape_width(mag, sum), self.hints[p]);
            if k != ESCAPE {
                max_k = max_k.max(k as u32);
            }
            self.params[p] = k;
            self.widths[p] = width;
            data_bits += bits;
        }
        let param_bits = if max_k <= MAX_RICE_PARAM_METHOD0 { 4 } else { 5 };
        2 + 4 + count as u64 * param_bits + data_bits
    }

    fn store(&self, out: &mut RiceCoding, po: u32) {
        let max_k = self.params.iter().filter(|&&k| k != ESCAPE).map(|&k| k as u32).max().unwrap_or(0);
        out.param_bits = if max_k <= MAX_RICE_PARAM_METHOD0 { 4 } else { 5 };
        out.partition_order = po;
        let esc = out.escape_code();
        out.params.clear();
        out.params.extend(self.params.iter().map(|&k| if k == ESCAPE { esc } else { k }));
        out.escape_widths.clear();
        out.escape_widths.extend_from_slice(&self.widths);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::kernels::ScalarKernels;

    fn recount(residual: &[i32], block: usize, order: usize, rc: &RiceCoding) -> u64 {
        let len = block >> rc.partition_order;
        let mut pos = 0;
        let mut count = 6 + (rc.params.len() as u64) * rc.param_bits as u64;
        for (p, &k) in rc.params.iter().enumerate() {
            let n = if p == 0 { len - order } else { len };
            for &r in &residual[pos..pos + n] {
                if k == rc.escape_code() {
                    count += rc.escape_widths[p] as u64;
                } else {
                    count += (fold(r) >> k) as u64 + 1 + k as u64;
                }
            }
            if k == rc.escape_code() {
                count += 5;
            }
            pos += n;
        }
        count
    }

    fn signals() -> Vec<Vec<i32>> {
        let mut x = 0x1234_5678u32;
        let mut noise = |bits: u32| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> (32 - bits)) as i32 - (1 << (bits - 1))
        };
        vec![
            (0..256).map(|i| ((i * 7919) % 201) - 100).collect(),
            (0..256).map(|_| noise(4)).collect(),
            (0..256).map(|i| if i % 64 == 0 { noise(24) } else { noise(3) }).collect(),
            (0..256).map(|i| if i < 128 { 0 } else { -1 }).collect(),
            vec![0; 256],
            (0..256).map(|_| noise(31)).collect(),
        ]
    }

    #[test]
    fn exact_matches_recount() {
        for residual in signals() {
            for exact_all in [false, true] {
                let mut s = RiceScratch::default();
                let mut rc = RiceCoding::default();
                let search = PartitionSearch { min_order: 0, max_order: 4, exact_all };
                let bits = s.choose(&ScalarKernels, &residual[2..], 256, 2, search, u64::MAX, &mut rc).unwrap();
                assert_eq!(bits, recount(&residual[2..], 256, 2, &rc));
            }
        }
    }

    #[test]
    fn lower_bound_never_exceeds_exact() {
        for residual in signals() {
            for po in 0..=4u32 {
                let mut s = RiceScratch::default();
                let mut rc = RiceCoding::default();
                let search = PartitionSearch { min_order: po, max_order: po, exact_all: true };
                let exact = s.choose(&ScalarKernels, &residual, 256, 0, search, u64::MAX, &mut rc).unwrap();
                // A cutoff just above the exact size must keep the candidate, one at it must reject it.
                assert_eq!(s.choose(&ScalarKernels, &residual, 256, 0, search, exact + 1, &mut rc), Some(exact));
                assert_eq!(s.choose(&ScalarKernels, &residual, 256, 0, search, exact, &mut rc), None);
                // Every k must respect the per-partition bound.
                let len = 256usize >> po;
                for part in residual.chunks(len) {
                    let n = part.len() as u64;
                    let sum: u64 = part.iter().map(|&r| fold(r) as u64).sum();
                    let mag = part.iter().fold(0u32, |m, &r| m | (r ^ (r >> 31)) as u32);
                    let lb = partition_lower_bound(n, sum, escape_width(mag, sum));
                    for k in 0..=MAX_RICE_PARAM {
                        let cost: u64 = part.iter().map(|&r| (fold(r) >> k) as u64 + 1 + k as u64).sum();
                        assert!(lb <= cost, "po {po} k {k}: bound {lb} > cost {cost}");
                    }
                }
            }
        }
    }
}
