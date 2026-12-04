//! CPU execution of the encoder kernels with runtime feature detection.

pub mod dispatch;
mod portable;
pub mod variants;

pub use dispatch::{CpuFeatures, CpuOptimization, select_kernels};
