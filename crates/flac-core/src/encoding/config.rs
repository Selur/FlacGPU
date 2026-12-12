//! Encoder search configuration and compression level presets.

use super::window::Window;
use crate::format::{
    MAX_BLOCK_SIZE, MAX_LPC_ORDER, MAX_PARTITION_ORDER, MIN_BLOCK_SIZE, SUBSET_MAX_BLOCK_SIZE,
    SUBSET_MAX_BLOCK_SIZE_48K, SUBSET_MAX_LPC_ORDER_48K, SUBSET_MAX_PARTITION_ORDER, frame::sample_rate_code,
};
use crate::{Error, Result};

/// How the stereo channel assignment is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StereoSearch {
    /// Always left/right.
    Independent,
    /// Pick the mode from a fixed order-2 residual estimate, then encode two channels.
    Estimate,
    /// Encode left, right, mid and side exactly and pick the smallest pair.
    Exhaustive,
}

/// Which LPC orders are fully evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderSearch {
    /// Evaluate the `n` orders with the lowest Levinson-Durbin bit estimate.
    Estimate(u8),
    /// Evaluate every order from 1 to the maximum.
    Exhaustive,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EncoderConfig {
    pub level: u8,
    pub block_size: usize,
    /// Fixed predictor orders tried; empty when `min > max`.
    pub min_fixed_order: u32,
    pub max_fixed_order: u32,
    /// 0 disables LPC.
    pub max_lpc_order: usize,
    pub order_search: OrderSearch,
    pub windows: Vec<Window>,
    /// Additional lower coefficient precisions tried after the default one.
    pub precision_search: u32,
    pub stereo: StereoSearch,
    pub min_partition_order: u32,
    pub max_partition_order: u32,
    /// Exact Rice cost for every partition order instead of only for the estimated best one.
    pub exact_partition_search: bool,
    /// Variable blocking: each block of `block_size` may be split into halves up to this many times (0: fixed
    /// blocking). The split with the fewest bytes wins.
    pub variable_blocks: u32,
    /// Variable blocking: level of the cheaper encoder that chooses the split (`None`: every split is coded in
    /// full). Set from `split_scout_level`.
    pub split_scout: Option<u8>,
}

/// Default block size in samples.
pub const DEFAULT_BLOCK_SIZE: usize = 4096;
/// Highest compression level.
pub const MAX_LEVEL: u8 = 11;
/// Default compression level.
pub const DEFAULT_LEVEL: u8 = 8;
/// Level of the encoder that chooses the variable-blocking split at `level` (`None`: every split is coded in full).
/// From level 4 on level 0, which keeps about as much of the gain as level 3 at much lower cost (2026-12-11: 95-96 %
/// of the full-tree gain either way; 100 min `auto`: level 5 3.60 -> 2.61 s, level 8 4.79 -> 4.14 s; at levels
/// 9..=11 the full search dominates and both cost the same).
pub fn split_scout_level(level: u8) -> Option<u8> {
    (level > 3).then_some(0)
}
/// Smallest block a variable-blocking split may produce.
pub const MIN_SPLIT_BLOCK: usize = 64;
/// Most times a variable-blocking block may be halved (16384 down to 512).
pub const MAX_SPLIT_DEPTH: u32 = 5;
/// LPC orders per window evaluated with `make_fast`.
const FAST_ORDERS: u8 = 2;
/// Highest partition order with `make_fast`.
const FAST_MAX_PARTITION_ORDER: u32 = 6;

impl EncoderConfig {
    /// Preset for compression level 0..=11.
    pub fn level(level: u8) -> Option<Self> {
        use OrderSearch::*;
        use Window::*;
        if level > MAX_LEVEL {
            return None;
        }
        let tukey = Tukey(0.5);
        let (fixed, max_lpc, order_search, windows, precision_search, stereo, exact) = match level {
            0 => ((3, 2), 7, Estimate(1), vec![tukey], 0, StereoSearch::Estimate, false),
            1 => ((2, 2), 7, Estimate(1), vec![tukey], 0, StereoSearch::Estimate, false),
            2 => ((2, 2), 8, Estimate(1), vec![tukey], 0, StereoSearch::Exhaustive, false),
            3 => ((2, 2), 8, Estimate(2), vec![tukey], 0, StereoSearch::Exhaustive, false),
            4 => ((2, 2), 8, Estimate(2), vec![tukey, PartialTukey(2)], 0, StereoSearch::Exhaustive, false),
            5 => ((2, 2), 8, Estimate(3), vec![tukey, PartialTukey(2)], 0, StereoSearch::Exhaustive, false),
            6 => (
                (2, 2),
                12,
                Estimate(3),
                vec![tukey, PartialTukey(2), PunchoutTukey(3)],
                0,
                StereoSearch::Exhaustive,
                false,
            ),
            7 => (
                (2, 2),
                12,
                Estimate(4),
                vec![tukey, PartialTukey(2), PunchoutTukey(3)],
                1,
                StereoSearch::Exhaustive,
                false,
            ),
            8 => (
                (0, 4),
                12,
                Estimate(6),
                vec![tukey, PartialTukey(2), PunchoutTukey(3)],
                1,
                StereoSearch::Exhaustive,
                true,
            ),
            9 => (
                (0, 4),
                32,
                Estimate(8),
                vec![tukey, PartialTukey(2), PunchoutTukey(3)],
                2,
                StereoSearch::Exhaustive,
                true,
            ),
            10 => (
                (0, 4),
                32,
                Exhaustive,
                vec![tukey, PartialTukey(2), PunchoutTukey(3), Welch],
                2,
                StereoSearch::Exhaustive,
                true,
            ),
            _ => (
                (0, 4),
                32,
                Exhaustive,
                vec![tukey, PartialTukey(2), PartialTukey(3), PunchoutTukey(3), Welch, Hann],
                3,
                StereoSearch::Exhaustive,
                true,
            ),
        };
        Some(Self {
            level,
            block_size: DEFAULT_BLOCK_SIZE,
            min_fixed_order: fixed.0,
            max_fixed_order: fixed.1,
            max_lpc_order: max_lpc,
            order_search,
            windows,
            precision_search,
            stereo,
            min_partition_order: 0,
            max_partition_order: SUBSET_MAX_PARTITION_ORDER,
            exact_partition_search: exact,
            variable_blocks: 0,
            split_scout: None,
        })
    }

    /// `--fast`: a narrower search with most of the level's compression, at most 2 LPC orders per window, no
    /// coefficient precision search and partition orders up to 6 (libFLAC's `-r 6`). Windows, maximum LPC order,
    /// fixed predictors and stereo search stay as the level sets them.
    pub fn make_fast(&mut self) {
        self.order_search = match self.order_search {
            OrderSearch::Estimate(keep) => OrderSearch::Estimate(keep.min(FAST_ORDERS)),
            OrderSearch::Exhaustive => OrderSearch::Estimate(FAST_ORDERS),
        };
        self.precision_search = 0;
        self.max_partition_order = self.max_partition_order.min(FAST_MAX_PARTITION_ORDER);
        self.min_partition_order = self.min_partition_order.min(self.max_partition_order);
    }

    /// Checks format limits and, unless `lax`, the streamable subset.
    pub fn validate(&self, sample_rate: u32, lax: bool) -> Result<()> {
        if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&self.block_size) {
            return Err(Error::Unsupported(format!(
                "block size {} outside {MIN_BLOCK_SIZE}..={MAX_BLOCK_SIZE}",
                self.block_size
            )));
        }
        if self.max_lpc_order > MAX_LPC_ORDER {
            return Err(Error::Unsupported(format!("LPC order {} above {MAX_LPC_ORDER}", self.max_lpc_order)));
        }
        if self.max_fixed_order > 4 {
            return Err(Error::Unsupported(format!("fixed order {} above 4", self.max_fixed_order)));
        }
        if self.max_partition_order > MAX_PARTITION_ORDER || self.min_partition_order > self.max_partition_order {
            return Err(Error::Unsupported("invalid partition order range".into()));
        }
        if self.variable_blocks > 0
            && (self.variable_blocks > MAX_SPLIT_DEPTH
                || self.block_size % (1 << self.variable_blocks) != 0
                || self.block_size >> self.variable_blocks < MIN_SPLIT_BLOCK)
        {
            return Err(Error::Unsupported(format!(
                "block size {} cannot be split {} times into blocks of at least {MIN_SPLIT_BLOCK} samples",
                self.block_size, self.variable_blocks
            )));
        }
        if lax {
            return Ok(());
        }
        let low_rate = sample_rate <= 48000;
        if self.block_size > SUBSET_MAX_BLOCK_SIZE || (low_rate && self.block_size > SUBSET_MAX_BLOCK_SIZE_48K) {
            return Err(Error::NotSubset(format!("block size {} at {sample_rate} Hz", self.block_size)));
        }
        if low_rate && self.max_lpc_order > SUBSET_MAX_LPC_ORDER_48K {
            return Err(Error::NotSubset(format!("LPC order {} at {sample_rate} Hz", self.max_lpc_order)));
        }
        if self.max_partition_order > SUBSET_MAX_PARTITION_ORDER {
            return Err(Error::NotSubset(format!("partition order {}", self.max_partition_order)));
        }
        if sample_rate_code(sample_rate).0 == 0 {
            return Err(Error::NotSubset(format!("sample rate {sample_rate} Hz cannot be coded in frame headers")));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_fast_narrows_the_search() {
        for level in 0..=MAX_LEVEL {
            let normal = EncoderConfig::level(level).unwrap();
            let mut fast = normal.clone();
            fast.make_fast();
            assert_eq!(fast.precision_search, 0);
            assert!(fast.max_partition_order <= 6 && fast.min_partition_order <= fast.max_partition_order);
            match (normal.order_search, fast.order_search) {
                (OrderSearch::Estimate(n), OrderSearch::Estimate(f)) => assert_eq!(f, n.min(2)),
                (OrderSearch::Exhaustive, OrderSearch::Estimate(f)) => assert_eq!(f, 2),
                other => panic!("level {level}: {other:?}"),
            }
            assert_eq!(
                (fast.windows, fast.max_lpc_order, fast.stereo),
                (normal.windows, normal.max_lpc_order, normal.stereo)
            );
        }
    }
}
