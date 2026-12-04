//! Stereo decorrelation.

use super::fixed::order2_abs_sum;
use crate::format::ChannelAssignment;

/// Fills `mid = (l + r) >> 1` and `side = l - r`.
pub fn mid_side(left: &[i32], right: &[i32], mid: &mut Vec<i32>, side: &mut Vec<i32>) {
    mid.clear();
    side.clear();
    mid.extend(left.iter().zip(right).map(|(&l, &r)| ((l as i64 + r as i64) >> 1) as i32));
    side.extend(left.iter().zip(right).map(|(&l, &r)| (l as i64 - r as i64) as i32));
}

/// Picks the assignment with the smallest pair of costs `[left, right, mid, side]`; ties keep the earlier mode.
pub fn pick(costs: [u64; 4]) -> ChannelAssignment {
    let [l, r, m, s] = costs;
    let modes = [
        (l + r, ChannelAssignment::Independent),
        (l + s, ChannelAssignment::LeftSide),
        (s + r, ChannelAssignment::SideRight),
        (m + s, ChannelAssignment::MidSide),
    ];
    modes.iter().min_by_key(|(c, _)| *c).unwrap().1
}

/// Cheap assignment estimate from fixed order-2 residual magnitudes.
pub fn estimate(left: &[i32], right: &[i32], mid: &[i32], side: &[i32]) -> ChannelAssignment {
    pick([order2_abs_sum(left), order2_abs_sum(right), order2_abs_sum(mid), order2_abs_sum(side)])
}

/// Indices into `[left, right, mid, side]` of the two subframes written for `mode`.
pub fn sources(mode: ChannelAssignment) -> [usize; 2] {
    match mode {
        ChannelAssignment::Independent => [0, 1],
        ChannelAssignment::LeftSide => [0, 3],
        ChannelAssignment::SideRight => [3, 1],
        ChannelAssignment::MidSide => [2, 3],
    }
}
