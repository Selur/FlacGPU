//! Frame encoder: channel assignment, subframe search and frame serialization.
//!
//! `encode` runs the whole search on the CPU. `analyze` + `finish` split it for batch evaluation: `analyze`
//! lists every channel's candidates, an evaluator computes their exact residual sizes, and `finish` selects
//! and writes. Both produce identical frames.

use super::config::{EncoderConfig, StereoSearch};
use super::kernels::DspKernels;
use super::predictor::{
    ChannelPlan, ChannelResult, ChannelScratch, WindowSet, analyze_channel, code_channel, encode_channel,
    evaluate_channel, select_channel,
};
use super::stereo;
use crate::bitstream::BitWriter;
use crate::format::ChannelAssignment;
use crate::format::frame::{FrameHeader, write_footer};

/// Encodes frames; holds per-thread scratch so steady-state encoding does not allocate.
pub struct FrameEncoder {
    cfg: EncoderConfig,
    kernels: &'static dyn DspKernels,
    windows: Option<WindowSet>,
    results: Vec<ChannelResult>,
    scratch: ChannelScratch,
    mid: Vec<i32>,
    side: Vec<i32>,
}

/// Stream parameters every frame repeats in its header.
#[derive(Clone, Copy, Debug)]
pub struct FrameFormat {
    pub sample_rate: u32,
    pub bits_per_sample: u32,
}

/// How a frame's channel assignment is decided.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AssignmentPlan {
    #[default]
    Independent,
    /// Pick the smallest pair of the four analysed signals (left, right, mid, side).
    Search,
    /// Already decided by estimate; only its two signals were analysed.
    Fixed(ChannelAssignment),
}

/// Analysis of one frame: per signal slot the candidates to evaluate.
#[derive(Clone, Debug, Default)]
pub struct FramePlan {
    pub block_size: usize,
    pub channels: usize,
    pub assignment: AssignmentPlan,
    /// Signal slots: channels for independent coding, `[left, right, mid, side]` for stereo.
    pub slots: Vec<ChannelPlan>,
    /// Slots that were analysed, in evaluation order.
    pub active: Vec<usize>,
}

impl FramePlan {
    /// Total candidates over the active slots (length of the cost list `finish` expects).
    pub fn candidate_count(&self) -> usize {
        self.active.iter().map(|&s| self.slots[s].candidates.len()).sum()
    }
}

impl FrameEncoder {
    pub fn new(cfg: EncoderConfig, kernels: &'static dyn DspKernels) -> Self {
        Self {
            cfg,
            kernels,
            windows: None,
            results: Vec::new(),
            scratch: ChannelScratch::default(),
            mid: Vec::new(),
            side: Vec::new(),
        }
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.cfg
    }

    fn prepare_windows(&mut self, n: usize) {
        if self.windows.as_ref().is_none_or(|w| w.block_size != n) {
            self.windows = Some(WindowSet::new(&self.cfg, n));
        }
    }

    fn encode_into(&mut self, slot: usize, samples: &[i32], bps: u32) {
        let windows = self.windows.as_ref().unwrap();
        encode_channel(samples, bps, &self.cfg, windows, self.kernels, &mut self.scratch, &mut self.results[slot]);
    }

    fn ensure_results(&mut self, needed: usize) {
        if self.results.len() < needed {
            self.results.resize_with(needed, ChannelResult::default);
        }
    }

    /// Appends one complete frame for `channels` (equal lengths) to `out`.
    pub fn encode(&mut self, channels: &[&[i32]], format: FrameFormat, frame_number: u64, out: &mut Vec<u8>) {
        let n = channels[0].len();
        debug_assert!(channels.iter().all(|c| c.len() == n));
        self.prepare_windows(n);
        let bps = format.bits_per_sample;
        let count = channels.len();
        let stereo_mode = if count == 2 { self.cfg.stereo } else { StereoSearch::Independent };
        self.ensure_results(if stereo_mode == StereoSearch::Independent { count } else { 4 });

        let (assignment, order): (ChannelAssignment, Vec<usize>) = match stereo_mode {
            StereoSearch::Independent => {
                for (ch, samples) in channels.iter().enumerate() {
                    self.encode_into(ch, samples, bps);
                }
                (ChannelAssignment::Independent, (0..count).collect())
            }
            StereoSearch::Exhaustive | StereoSearch::Estimate => {
                let (mut mid, mut side) = (std::mem::take(&mut self.mid), std::mem::take(&mut self.side));
                stereo::mid_side(channels[0], channels[1], &mut mid, &mut side);
                let inputs: [(&[i32], u32); 4] =
                    [(channels[0], bps), (channels[1], bps), (&mid, bps), (&side, bps + 1)];
                let mode = if stereo_mode == StereoSearch::Exhaustive {
                    for (slot, (samples, width)) in inputs.iter().enumerate() {
                        self.encode_into(slot, samples, *width);
                    }
                    stereo::pick(std::array::from_fn(|i| self.results[i].subframe.bits))
                } else {
                    let mode = stereo::estimate(channels[0], channels[1], &mid, &side);
                    for slot in stereo::sources(mode) {
                        self.encode_into(slot, inputs[slot].0, inputs[slot].1);
                    }
                    mode
                };
                self.mid = mid;
                self.side = side;
                (mode, stereo::sources(mode).to_vec())
            }
        };
        self.write(n, count, assignment, &order, format, frame_number, out);
    }

    /// Lists the candidates of every signal of a frame without evaluating them.
    pub fn analyze(&mut self, channels: &[&[i32]], format: FrameFormat, plan: &mut FramePlan) {
        let n = channels[0].len();
        debug_assert!(channels.iter().all(|c| c.len() == n));
        self.prepare_windows(n);
        let bps = format.bits_per_sample;
        let count = channels.len();
        let stereo_mode = if count == 2 { self.cfg.stereo } else { StereoSearch::Independent };
        plan.block_size = n;
        plan.channels = count;
        plan.active.clear();
        let slots = if stereo_mode == StereoSearch::Independent { count } else { 4 };
        plan.slots.resize_with(slots, ChannelPlan::default);
        let windows = self.windows.as_ref().unwrap();
        let mut run = |slot: usize, samples: &[i32], width: u32, plan: &mut FramePlan| {
            analyze_channel(samples, width, &self.cfg, windows, self.kernels, &mut self.scratch, &mut plan.slots[slot]);
            plan.active.push(slot);
        };
        match stereo_mode {
            StereoSearch::Independent => {
                plan.assignment = AssignmentPlan::Independent;
                for (ch, samples) in channels.iter().enumerate() {
                    run(ch, samples, bps, plan);
                }
            }
            StereoSearch::Exhaustive | StereoSearch::Estimate => {
                stereo::mid_side(channels[0], channels[1], &mut self.mid, &mut self.side);
                let inputs: [(&[i32], u32); 4] =
                    [(channels[0], bps), (channels[1], bps), (&self.mid, bps), (&self.side, bps + 1)];
                if stereo_mode == StereoSearch::Exhaustive {
                    plan.assignment = AssignmentPlan::Search;
                    for (slot, (samples, width)) in inputs.iter().enumerate() {
                        run(slot, samples, *width, plan);
                    }
                } else {
                    let mode = stereo::estimate(channels[0], channels[1], &self.mid, &self.side);
                    plan.assignment = AssignmentPlan::Fixed(mode);
                    for slot in stereo::sources(mode) {
                        run(slot, inputs[slot].0, inputs[slot].1, plan);
                    }
                }
            }
        }
    }

    /// Exact residual sizes of all candidates of `plan` on the CPU, in `finish` order.
    pub fn evaluate(&mut self, plan: &FramePlan, costs: &mut Vec<Option<u64>>) {
        costs.clear();
        let mut one = Vec::new();
        for &slot in &plan.active {
            evaluate_channel(&plan.slots[slot], &self.cfg, self.kernels, &mut self.scratch, &mut one);
            costs.extend_from_slice(&one);
        }
    }

    /// Selects every signal's subframe from the candidates' exact residual sizes (`costs` in the order of
    /// `plan.active` and each slot's candidates) and appends the frame to `out`.
    pub fn finish(
        &mut self,
        plan: &FramePlan,
        costs: &[Option<u64>],
        format: FrameFormat,
        frame_number: u64,
        out: &mut Vec<u8>,
    ) {
        debug_assert_eq!(costs.len(), plan.candidate_count());
        self.ensure_results(plan.slots.len());
        // Sizes first: the stereo choice needs only them, so only the signals that are written get coded.
        // A frame has at most 8 channels, or 4 stereo signals.
        let mut chosen = [None; 8];
        let mut pos = 0;
        for &slot in &plan.active {
            let c = &plan.slots[slot];
            let slice = &costs[pos..pos + c.candidates.len()];
            pos += c.candidates.len();
            chosen[slot] = select_channel(c, slice, &mut self.results[slot]);
        }
        let (assignment, order) = match plan.assignment {
            AssignmentPlan::Independent => (ChannelAssignment::Independent, (0..plan.channels).collect()),
            AssignmentPlan::Search => {
                let mode = stereo::pick(std::array::from_fn(|i| self.results[i].subframe.bits));
                (mode, stereo::sources(mode).to_vec())
            }
            AssignmentPlan::Fixed(mode) => (mode, stereo::sources(mode).to_vec()),
        };
        for &slot in &order {
            let c = &plan.slots[slot];
            code_channel(c, chosen[slot], &self.cfg, self.kernels, &mut self.scratch, &mut self.results[slot]);
        }
        self.write(plan.block_size, plan.channels, assignment, &order, format, frame_number, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        n: usize,
        channels: usize,
        assignment: ChannelAssignment,
        order: &[usize],
        format: FrameFormat,
        frame_number: u64,
        out: &mut Vec<u8>,
    ) {
        let mut w = BitWriter::from_vec(std::mem::take(out));
        let frame_start = w.bytes().len();
        FrameHeader {
            block_size: n as u32,
            sample_rate: format.sample_rate,
            channels: channels as u32,
            bits_per_sample: format.bits_per_sample,
            assignment,
            frame_number,
        }
        .write(&mut w);
        for &slot in order {
            let r = &self.results[slot];
            r.subframe.write(&mut w, &r.samples, &r.residual);
        }
        write_footer(&mut w, frame_start);
        *out = w.into_bytes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::kernels::ScalarKernels;

    fn signal(seed: u64, n: usize, amp: f64) -> Vec<i32> {
        let mut x = seed;
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let tone = amp * (i as f64 * 0.031).sin() + 0.4 * amp * (i as f64 * 0.0071).sin();
                tone as i32 + (x % 64) as i32 - 32
            })
            .collect()
    }

    #[test]
    fn batch_path_matches_direct_encoding() {
        let format = FrameFormat { sample_rate: 44100, bits_per_sample: 16 };
        for level in [0u8, 1, 2, 5, 8, 11] {
            let cfg = EncoderConfig::level(level).unwrap();
            let mut direct = FrameEncoder::new(cfg.clone(), &ScalarKernels);
            let mut batch = FrameEncoder::new(cfg, &ScalarKernels);
            for (n, chans) in [(4096usize, 2usize), (1000, 2), (4096, 1), (300, 3), (17, 2)] {
                let data: Vec<Vec<i32>> = (0..chans).map(|c| signal(c as u64 + 1, n, 9000.0)).collect();
                let mut silent = data.clone();
                silent[0].iter_mut().for_each(|s| *s = 5);
                for input in [&data, &silent] {
                    let slices: Vec<&[i32]> = input.iter().map(|c| c.as_slice()).collect();
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    direct.encode(&slices, format, 3, &mut a);
                    let mut plan = FramePlan::default();
                    let mut costs = Vec::new();
                    batch.analyze(&slices, format, &mut plan);
                    batch.evaluate(&plan, &mut costs);
                    batch.finish(&plan, &costs, format, 3, &mut b);
                    assert_eq!(a, b, "level {level} n {n} channels {chans}");
                }
            }
        }
    }
}

#[cfg(test)]
mod decode_tests {
    use super::*;
    use crate::decode::{StreamFormat, decode_frame};
    use crate::encoding::kernels::ScalarKernels;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A random signal: mixtures of tones, noise, steps, silence and extremes within `bits`.
    fn random_signal(rng: &mut Rng, n: usize, bits: u32) -> Vec<i32> {
        let max = (1i64 << (bits - 1)) - 1;
        let style = rng.below(6);
        let amp = (max as f64) * (rng.below(1000) as f64 / 1000.0);
        let freq = 0.001 + rng.below(1000) as f64 / 2000.0;
        let noise = 1 + rng.below(1 << (bits / 2)) as i64;
        let wasted = if rng.below(4) == 0 { rng.below(bits as u64 / 2) as u32 } else { 0 };
        (0..n)
            .map(|i| {
                let v = match style {
                    0 => amp * (i as f64 * freq).sin(),
                    1 => 0.0,
                    2 => {
                        if (i / 7) % 2 == 0 {
                            max as f64
                        } else {
                            -(max as f64) - 1.0
                        }
                    }
                    3 => amp * (i as f64 * freq).sin().signum(),
                    _ => amp * (i as f64 * freq).sin() + 0.3 * amp * (i as f64 * freq * 3.7).cos(),
                } as i64;
                let jitter =
                    if style == 1 || style == 2 { 0 } else { (rng.next() % (2 * noise as u64)) as i64 - noise };
                let s = (v + jitter).clamp(-max - 1, max);
                ((s >> wasted) << wasted).clamp(-max - 1, max) as i32
            })
            .collect()
    }

    #[test]
    fn random_frames_decode_to_input() {
        let mut rng = Rng(0xC0FF_EE00_1234_5678);
        for iteration in 0..400 {
            let level = rng.below(12) as u8;
            let bits = [8u32, 12, 16, 20, 24, 4, 17][rng.below(7) as usize];
            let channels = 1 + rng.below(8) as usize;
            let n = match rng.below(4) {
                0 => 1 + rng.below(40) as usize,
                1 => 4096,
                2 => 192 + rng.below(5000) as usize,
                _ => 16 + rng.below(300) as usize,
            };
            let sample_rate = [44100u32, 48000, 96000, 22050, 37, 192000, 700000][rng.below(7) as usize];
            let mut cfg = EncoderConfig::level(level).unwrap();
            cfg.block_size = n.max(16);
            let format = FrameFormat { sample_rate, bits_per_sample: bits };
            let data: Vec<Vec<i32>> = (0..channels).map(|_| random_signal(&mut rng, n, bits)).collect();
            let slices: Vec<&[i32]> = data.iter().map(|c| c.as_slice()).collect();
            let mut enc = FrameEncoder::new(cfg, &ScalarKernels);
            let mut out = Vec::new();
            enc.encode(&slices, format, iteration, &mut out);
            let stream = StreamFormat { sample_rate, channels: channels as u32, bits_per_sample: bits };
            let frame = decode_frame(&out, stream).unwrap_or_else(|e| {
                panic!("iteration {iteration} (level {level}, {bits} bit, {channels} ch, n {n}): {e}")
            });
            assert_eq!(frame.length, out.len(), "iteration {iteration}: frame length");
            assert_eq!(frame.number, iteration);
            assert_eq!(frame.channels, data, "iteration {iteration} (level {level}, {bits} bit, {channels} ch, n {n})");
        }
    }

    #[test]
    fn corrupted_frames_are_rejected_without_panic() {
        let mut rng = Rng(42);
        let cfg = EncoderConfig::level(5).unwrap();
        let format = FrameFormat { sample_rate: 44100, bits_per_sample: 16 };
        let data = [random_signal(&mut rng, 4096, 16), random_signal(&mut rng, 4096, 16)];
        let slices: Vec<&[i32]> = data.iter().map(|c| c.as_slice()).collect();
        let mut out = Vec::new();
        FrameEncoder::new(cfg, &ScalarKernels).encode(&slices, format, 0, &mut out);
        let stream = StreamFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
        for _ in 0..2000 {
            let mut bad = out.clone();
            match rng.below(3) {
                0 => {
                    let i = rng.below(bad.len() as u64) as usize;
                    bad[i] ^= 1 << rng.below(8);
                }
                1 => bad.truncate(rng.below(bad.len() as u64) as usize),
                _ => {
                    for _ in 0..8 {
                        let i = rng.below(bad.len() as u64) as usize;
                        bad[i] = rng.next() as u8;
                    }
                }
            }
            // Any corruption must be reported (CRC-16 covers the frame) and never panic.
            if bad != out {
                assert!(decode_frame(&bad, stream).is_err());
            }
        }
    }
}
