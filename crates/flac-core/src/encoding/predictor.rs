//! Per-channel model search: constant, verbatim, fixed and LPC candidates compared by exact size.
//!
//! Candidates are generated in a fixed order. The CPU path evaluates each one as it is generated (with exact
//! pruning); the batch path collects them (`analyze_channel`), lets another engine compute their exact
//! residual sizes and then picks the winner (`select_channel`, `code_channel`). Both keep the first candidate of
//! minimal size.

use std::ops::Range;

use super::config::{EncoderConfig, OrderSearch};
use super::kernels::DspKernels;
use super::lpc;
use super::rice::{PartitionSearch, RiceScratch};
use crate::format::MAX_LPC_ORDER;
use crate::format::subframe::{RiceCoding, Subframe, SubframeKind, header_bits};

/// The chosen subframe of one channel together with the data needed to write it.
pub struct ChannelResult {
    pub subframe: Subframe,
    /// Samples after removing wasted bits.
    pub samples: Vec<i32>,
    /// Residual of the chosen predictor (excludes warm-up).
    pub residual: Vec<i32>,
}

impl Default for ChannelResult {
    fn default() -> Self {
        Self {
            subframe: Subframe {
                kind: SubframeKind::Verbatim,
                wasted_bits: 0,
                bps: 0,
                rice: RiceCoding::default(),
                bits: 0,
            },
            samples: Vec::new(),
            residual: Vec::new(),
        }
    }
}

/// A predictor candidate: the model and its parameter bits (precision, shift, coefficients).
#[derive(Clone, Debug)]
pub struct Candidate {
    pub kind: SubframeKind,
    pub model_bits: u64,
}

impl Candidate {
    /// Integer predictor coefficients and shift: LPC as quantized, fixed order `k` as its binomial predictor.
    pub fn predictor(&self) -> ([i32; MAX_LPC_ORDER], u32) {
        match &self.kind {
            SubframeKind::Lpc { coefs, shift, .. } => (*coefs, *shift),
            SubframeKind::Fixed { order } => {
                let mut c = [0i32; MAX_LPC_ORDER];
                let fixed: &[i32] = match order {
                    0 => &[],
                    1 => &[1],
                    2 => &[2, -1],
                    3 => &[3, -3, 1],
                    _ => &[4, -6, 4, -1],
                };
                c[..fixed.len()].copy_from_slice(fixed);
                (c, 0)
            }
            SubframeKind::Constant | SubframeKind::Verbatim => ([0; MAX_LPC_ORDER], 0),
        }
    }
}

/// Analysis of one signal: prepared samples and its candidates in evaluation order.
#[derive(Clone, Debug, Default)]
pub struct ChannelPlan {
    /// Samples after removing wasted bits; a single value for a constant signal.
    pub samples: Vec<i32>,
    /// Sample width after removing wasted bits.
    pub bps: u32,
    pub wasted: u32,
    pub constant: bool,
    pub candidates: Vec<Candidate>,
}

/// Reusable buffers of the channel search.
#[derive(Default)]
pub struct ChannelScratch {
    windowed: Vec<f64>,
    autoc: Vec<f64>,
    residual: Vec<i32>,
    rice: RiceScratch,
    rice_tmp: RiceCoding,
}

/// Windows for the current block size, expanded to individual sub-windows.
pub struct WindowSet {
    pub block_size: usize,
    pub windows: Vec<Vec<f64>>,
    /// Non-zero stretches of each window (the rows its autocorrelation needs).
    pub rows: Vec<Vec<Range<usize>>>,
}

impl WindowSet {
    pub fn new(cfg: &EncoderConfig, block_size: usize) -> Self {
        let windows: Vec<Vec<f64>> =
            cfg.windows.iter().flat_map(|w| (0..w.count()).map(move |i| w.compute(block_size, i))).collect();
        let rows = windows.iter().map(|w| nonzero_runs(w)).collect();
        Self { block_size, windows, rows }
    }
}

/// Maximal ranges of `w` without exact zeros.
fn nonzero_runs(w: &[f64]) -> Vec<Range<usize>> {
    let mut runs = Vec::new();
    let mut start = None;
    for (i, &v) in w.iter().enumerate() {
        match (v != 0.0, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                runs.push(s..i);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push(s..w.len());
    }
    runs
}

fn partition_search(cfg: &EncoderConfig) -> PartitionSearch {
    PartitionSearch {
        min_order: cfg.min_partition_order,
        max_order: cfg.max_partition_order,
        exact_all: cfg.exact_partition_search,
    }
}

/// Bits of a predicted subframe besides its residual section: header, warm-up and model parameters.
fn fixed_bits(kind: &SubframeKind, model_bits: u64, wasted: u32, bps: u32) -> u64 {
    header_bits(wasted) + kind.order() as u64 * bps as u64 + model_bits
}

/// Removes wasted bits into `samples`; returns `(bps, wasted)`, or None for a constant signal
/// (then `samples` holds the single value).
fn prepare(input: &[i32], bps: u32, samples: &mut Vec<i32>) -> Option<(u32, u32)> {
    samples.clear();
    if input.iter().all(|&s| s == input[0]) {
        samples.push(input[0]);
        return None;
    }
    let wasted = input.iter().fold(0i32, |acc, &s| acc | s).trailing_zeros().min(bps - 1);
    samples.extend(input.iter().map(|&s| s >> wasted));
    Some((bps - wasted, wasted))
}

/// Calls `f` for every candidate of `samples` (width `bps`) in evaluation order.
fn generate(
    cfg: &EncoderConfig,
    kernels: &dyn DspKernels,
    samples: &[i32],
    bps: u32,
    windows: &WindowSet,
    scratch: &mut ChannelScratch,
    f: &mut dyn FnMut(SubframeKind, u64, &mut ChannelScratch),
) {
    let n = samples.len();
    for order in cfg.min_fixed_order as usize..=cfg.max_fixed_order.min(4) as usize {
        if order >= n {
            break;
        }
        f(SubframeKind::Fixed { order: order as u32 }, 0, scratch);
    }

    let max_order = cfg.max_lpc_order.min(n.saturating_sub(1)).min(MAX_LPC_ORDER);
    if max_order == 0 {
        return;
    }
    for (window, rows) in windows.windows.iter().zip(&windows.rows) {
        scratch.windowed.clear();
        scratch.windowed.extend(samples.iter().zip(window).map(|(&s, &w)| s as f64 * w));
        scratch.autoc.resize(max_order + 1, 0.0);
        kernels.autocorrelation(&scratch.windowed, rows, &mut scratch.autoc);
        if scratch.autoc[0].is_nan() || scratch.autoc[0] <= 0.0 {
            continue;
        }
        let models = lpc::levinson_durbin(&scratch.autoc, max_order);
        let available = models.coefs.len();
        if available == 0 {
            continue;
        }
        let mut orders: Vec<usize> = (1..=available).collect();
        if let OrderSearch::Estimate(keep) = cfg.order_search {
            // Each order's estimate once (the comparator would recompute it for every comparison).
            let est: Vec<f64> = (1..=available)
                .map(|o| lpc::estimate_bits(models.error[o - 1], n, o, lpc::default_precision(n, bps, o), bps))
                .collect();
            orders.sort_by(|&a, &b| est[a - 1].total_cmp(&est[b - 1]).then(a.cmp(&b)));
            orders.truncate(keep.max(1) as usize);
        }
        for order in orders {
            let base = lpc::default_precision(n, bps, order);
            for step in 0..=cfg.precision_search {
                let precision = lpc::limit_precision(base.saturating_sub(step), bps, order);
                if step > 0 && precision == lpc::limit_precision(base.saturating_sub(step - 1), bps, order) {
                    break;
                }
                let Some((coefs, shift)) = lpc::quantize(&models.coefs[order - 1][..order], precision) else {
                    continue;
                };
                let kind = SubframeKind::Lpc { order: order as u32, precision, shift, coefs };
                f(kind, 4 + 5 + order as u64 * precision as u64, scratch);
            }
        }
    }
}

/// Residual of `kind` for `samples` into `residual`; false if a value leaves i32.
fn residual_of(kernels: &dyn DspKernels, kind: &SubframeKind, samples: &[i32], residual: &mut Vec<i32>) -> bool {
    let order = kind.order();
    residual.resize(samples.len() - order, 0);
    match kind {
        SubframeKind::Fixed { order } => kernels.fixed_residual(samples, *order as usize, residual),
        SubframeKind::Lpc { order, shift, coefs, .. } => {
            kernels.lpc_residual(samples, &coefs[..*order as usize], *shift, residual)
        }
        SubframeKind::Constant | SubframeKind::Verbatim => unreachable!("not a predicted subframe"),
    }
}

/// Sets `out` to the constant or verbatim baseline for a prepared signal.
fn init_result(out: &mut ChannelResult, prepared: Option<(u32, u32)>, bps: u32, len: usize) {
    out.residual.clear();
    out.subframe.rice = RiceCoding::default();
    match prepared {
        None => {
            out.subframe.kind = SubframeKind::Constant;
            out.subframe.wasted_bits = 0;
            out.subframe.bps = bps;
            out.subframe.bits = header_bits(0) + bps as u64;
        }
        Some((bps, wasted)) => {
            out.subframe.kind = SubframeKind::Verbatim;
            out.subframe.wasted_bits = wasted;
            out.subframe.bps = bps;
            out.subframe.bits = header_bits(wasted) + len as u64 * bps as u64;
        }
    }
}

/// Finds the smallest subframe for `samples` of width `bps` and stores it in `out`.
pub fn encode_channel(
    samples: &[i32],
    bps: u32,
    cfg: &EncoderConfig,
    windows: &WindowSet,
    kernels: &dyn DspKernels,
    scratch: &mut ChannelScratch,
    out: &mut ChannelResult,
) {
    let prepared = prepare(samples, bps, &mut out.samples);
    init_result(out, prepared, bps, out.samples.len());
    let Some((bps, wasted)) = prepared else {
        return;
    };
    let n = samples.len();
    let search = partition_search(cfg);
    let shifted = std::mem::take(&mut out.samples);
    generate(cfg, kernels, &shifted, bps, windows, scratch, &mut |kind, model_bits, scratch| {
        let fixed = fixed_bits(&kind, model_bits, wasted, bps);
        // The candidate must end up strictly smaller than the current best.
        let Some(cutoff) = out.subframe.bits.checked_sub(fixed).filter(|&c| c > 0) else {
            return;
        };
        if !residual_of(kernels, &kind, &shifted, &mut scratch.residual) {
            return;
        }
        let order = kind.order();
        let Some(rice_bits) =
            scratch.rice.choose(kernels, &scratch.residual, n, order, search, cutoff, &mut scratch.rice_tmp)
        else {
            return;
        };
        let bits = fixed + rice_bits;
        if bits < out.subframe.bits {
            out.subframe.kind = kind;
            out.subframe.bits = bits;
            std::mem::swap(&mut out.subframe.rice, &mut scratch.rice_tmp);
            std::mem::swap(&mut out.residual, &mut scratch.residual);
        }
    });
    out.samples = shifted;
}

/// Prepares `samples` and lists its candidates without evaluating them.
pub fn analyze_channel(
    samples: &[i32],
    bps: u32,
    cfg: &EncoderConfig,
    windows: &WindowSet,
    kernels: &dyn DspKernels,
    scratch: &mut ChannelScratch,
    plan: &mut ChannelPlan,
) {
    plan.candidates.clear();
    let prepared = prepare(samples, bps, &mut plan.samples);
    plan.constant = prepared.is_none();
    let Some((bps_shifted, wasted)) = prepared else {
        plan.bps = bps;
        plan.wasted = 0;
        return;
    };
    plan.bps = bps_shifted;
    plan.wasted = wasted;
    let candidates = &mut plan.candidates;
    generate(cfg, kernels, &plan.samples, bps_shifted, windows, scratch, &mut |kind, model_bits, _| {
        candidates.push(Candidate { kind, model_bits })
    });
}

/// Picks the first candidate of minimal size given each candidate's exact residual section size
/// (`None`: residual leaves i32) and sets `out`'s subframe kind (constant or verbatim baseline) and size; returns the
/// chosen candidate, which `code_channel` then codes. The size is final, so the stereo choice can be made first.
pub fn select_channel(plan: &ChannelPlan, rice_bits: &[Option<u64>], out: &mut ChannelResult) -> Option<usize> {
    debug_assert_eq!(rice_bits.len(), plan.candidates.len());
    let prepared = (!plan.constant).then_some((plan.bps, plan.wasted));
    init_result(out, prepared, plan.bps, plan.samples.len());
    if plan.constant {
        return None;
    }
    let mut best = None;
    for (i, (c, bits)) in plan.candidates.iter().zip(rice_bits).enumerate() {
        if let Some(r) = bits {
            let total = fixed_bits(&c.kind, c.model_bits, plan.wasted, plan.bps) + r;
            if total < out.subframe.bits {
                out.subframe.bits = total;
                best = Some(i);
            }
        }
    }
    best
}

/// Codes the candidate `select_channel` chose (or its baseline) into `out` on the CPU.
///
/// Panics if the CPU coding disagrees with the selected size: an evaluator must be exact.
pub fn code_channel(
    plan: &ChannelPlan,
    best: Option<usize>,
    cfg: &EncoderConfig,
    kernels: &dyn DspKernels,
    scratch: &mut ChannelScratch,
    out: &mut ChannelResult,
) {
    out.samples.clear();
    out.samples.extend_from_slice(&plan.samples);
    let Some(i) = best else {
        return;
    };
    let c = &plan.candidates[i];
    assert!(residual_of(kernels, &c.kind, &plan.samples, &mut out.residual), "evaluated candidate overflows");
    let rice = scratch
        .rice
        .choose(
            kernels,
            &out.residual,
            plan.samples.len(),
            c.kind.order(),
            partition_search(cfg),
            u64::MAX,
            &mut out.subframe.rice,
        )
        .expect("uncapped search returns a size");
    let total = fixed_bits(&c.kind, c.model_bits, plan.wasted, plan.bps) + rice;
    assert_eq!(total, out.subframe.bits, "evaluator size differs from CPU coding for {:?}", c.kind);
    out.subframe.kind = c.kind.clone();
}

/// Exact residual section size of every candidate of `plan`, computed on the CPU (reference evaluator).
pub fn evaluate_channel(
    plan: &ChannelPlan,
    cfg: &EncoderConfig,
    kernels: &dyn DspKernels,
    scratch: &mut ChannelScratch,
    out: &mut Vec<Option<u64>>,
) {
    out.clear();
    let n = plan.samples.len();
    for c in &plan.candidates {
        let bits = residual_of(kernels, &c.kind, &plan.samples, &mut scratch.residual)
            .then(|| {
                scratch.rice.choose(
                    kernels,
                    &scratch.residual,
                    n,
                    c.kind.order(),
                    partition_search(cfg),
                    u64::MAX,
                    &mut scratch.rice_tmp,
                )
            })
            .flatten();
        out.push(bits);
    }
}
