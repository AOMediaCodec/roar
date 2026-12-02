// Copyright (c) 2026, Alliance for Open Media. All rights reserved
//
// This source code is subject to the terms of the BSD 3-Clause Clear License
// and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
// License was not distributed with this source code in the LICENSE file, you
// can obtain it at www.aomedia.org/license/software-license/bsd-3-c-c. If the
// Alliance for Open Media Patent License 1.0 was not distributed with this
// source code in the PATENTS file, you can obtain it at
// www.aomedia.org/license/patent.

#![forbid(unsafe_code)]

//! Processing blocks for OLR gain application.

use crate::common::audio_buffer::simd_utils::scalar_multiply_and_accumulate;
use crate::common::definitions::{OarError, PlanarBufferMut, MAX_OUTPUT_CHANNEL_COUNT};

fn get_overlap(
    first_sample: u64,
    last_sample: u64,
    start_sample: u64,
    num_samples: usize,
) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    let end_sample = start_sample + num_samples as u64;
    let overlay_start_sample = start_sample.max(first_sample);
    let overlay_end_sample = end_sample.min(last_sample);

    if overlay_start_sample < overlay_end_sample {
        let samples_start = (overlay_start_sample - start_sample) as usize;
        let samples_end = (overlay_end_sample - start_sample) as usize;
        let states_start = (overlay_start_sample - first_sample) as usize;
        let states_end = (overlay_end_sample - first_sample) as usize;
        Some((samples_start..samples_end, states_start..states_end))
    } else {
        None
    }
}

/// A processing block that applies constant speaker gains over its duration.
#[derive(Debug, Clone)]
pub struct FixedGainsBlock {
    first_sample: u64,
    last_sample: u64,
    gains: [f32; MAX_OUTPUT_CHANNEL_COUNT],
    num_gains: usize,
}

impl FixedGainsBlock {
    /// Creates a new `FixedGainsBlock` for the sample range `[start_sample, end_sample)`.
    ///
    /// # Arguments
    ///
    /// * `start_sample` - Inclusive global sample index where this block starts.
    /// * `end_sample` - Exclusive global sample index where this block ends.
    /// * `gains_slice` - Per-channel loudspeaker gains (`gains_slice.len() <=
    ///   MAX_OUTPUT_CHANNEL_COUNT`).
    pub fn new(start_sample: u64, end_sample: u64, gains_slice: &[f32]) -> Self {
        let num_gains = gains_slice.len();
        let mut gains = [0.0f32; MAX_OUTPUT_CHANNEL_COUNT];
        gains[..num_gains].copy_from_slice(gains_slice);
        FixedGainsBlock { first_sample: start_sample, last_sample: end_sample, gains, num_gains }
    }

    /// Accumulates constant-gain panned samples from `input` directly into `output`.
    ///
    /// # Arguments
    ///
    /// * `start_sample` - Global sample index corresponding to `input[0]`.
    /// * `input` - Mono input audio samples for the object channel (`input.len() >= num_samples`).
    /// * `num_samples` - Number of samples to process in the current frame.
    /// * `output` - Multi-channel planar output buffer to accumulate into.
    pub fn process(
        &mut self,
        start_sample: u64,
        input: &[f32],
        num_samples: usize,
        output: &mut PlanarBufferMut<'_, '_>,
    ) -> Result<(), OarError> {
        let (samples_range, _) =
            match get_overlap(self.first_sample, self.last_sample, start_sample, num_samples) {
                Some(r) => r,
                None => return Ok(()),
            };

        if output.num_channels() < self.num_gains || output.num_samples() < num_samples {
            return Err(OarError::InvalidParameter);
        }

        let in_slice = &input[samples_range.clone()];
        for i in 0..self.num_gains {
            let gain = self.gains[i];
            // Skip inactive output channels (such as LFE or unlit VBAP speakers) to avoid
            // redundant memory traffic and multiply-by-zero passes.
            if gain == 0.0 {
                continue;
            }
            let out_slice = &mut output.channel_mut(i)[samples_range.clone()];
            scalar_multiply_and_accumulate(gain, in_slice, out_slice);
        }

        Ok(())
    }
}

/// A processing block that linearly interpolates between two sets of gains.
#[derive(Debug, Clone)]
pub struct InterpGainsBlock {
    first_sample: u64,
    last_sample: u64,
    gains_start: [f32; MAX_OUTPUT_CHANNEL_COUNT],
    gains_end: [f32; MAX_OUTPUT_CHANNEL_COUNT],
    num_gains: usize,
}

impl InterpGainsBlock {
    /// Creates a new `InterpGainsBlock` for linearly ramping between `gains_start_opt` and
    /// `gains_end_opt` over `[start_sample, end_sample)`.
    ///
    /// # Arguments
    ///
    /// * `start_sample` - Inclusive global sample index where the gain transition starts.
    /// * `end_sample` - Exclusive global sample index where the gain transition ends.
    /// * `gains_start_opt` - Optional initial speaker gains at `start_sample` (defaults to zeros if
    ///   `None`).
    /// * `gains_end_opt` - Optional target speaker gains at `end_sample` (defaults to zeros if
    ///   `None`).
    /// * `num_gains` - Number of output channels to copy from the provided gain slices.
    pub fn new(
        start_sample: u64,
        end_sample: u64,
        gains_start_opt: Option<&[f32]>,
        gains_end_opt: Option<&[f32]>,
        num_gains: usize,
    ) -> Self {
        let mut gains_start = [0.0f32; MAX_OUTPUT_CHANNEL_COUNT];
        if let Some(gs) = gains_start_opt {
            gains_start[..num_gains].copy_from_slice(gs);
        }

        let mut gains_end = [0.0f32; MAX_OUTPUT_CHANNEL_COUNT];
        if let Some(ge) = gains_end_opt {
            gains_end[..num_gains].copy_from_slice(ge);
        }

        InterpGainsBlock {
            first_sample: start_sample,
            last_sample: end_sample,
            gains_start,
            gains_end,
            num_gains,
        }
    }

    fn process(
        &mut self,
        start_sample: u64,
        input: &[f32],
        num_samples: usize,
        output: &mut PlanarBufferMut<'_, '_>,
    ) -> Result<(), OarError> {
        let (samples_range, states_range) =
            match get_overlap(self.first_sample, self.last_sample, start_sample, num_samples) {
                Some(r) => r,
                None => return Ok(()),
            };

        if output.num_channels() < self.num_gains || output.num_samples() < num_samples {
            return Err(OarError::InvalidParameter);
        }

        let transition_len = (self.last_sample - self.first_sample) as f32;
        let inv_transition_len = if transition_len > 0.0 { 1.0 / transition_len } else { 0.0 };

        let in_slice = &input[samples_range.clone()];
        let state_start = states_range.start;

        for i in 0..self.num_gains {
            let g_start = self.gains_start[i];
            let g_end = self.gains_end[i];

            // Skip channels that remain completely silent across the entire transition.
            if g_start == 0.0 && g_end == 0.0 {
                continue;
            }

            let out_slice = &mut output.channel_mut(i)[samples_range.clone()];
            // When a channel's gain does not change across the transition, delegate to the
            // constant-gain SIMD routine instead of computing per-sample ramp weights.
            if g_start == g_end {
                scalar_multiply_and_accumulate(g_start, in_slice, out_slice);
            } else {
                let step = (g_end - g_start) * inv_transition_len;
                let base_gain = g_start + (state_start as f32) * step;
                for (k, (&inp, out)) in in_slice.iter().zip(out_slice.iter_mut()).enumerate() {
                    *out += inp * (base_gain + (k as f32) * step);
                }
            }
        }

        Ok(())
    }
}

/// Enum wrapping the concrete processing block types to avoid dynamic boxing.
#[derive(Debug, Clone)]
pub enum ProcessingBlockVariant {
    Fixed(FixedGainsBlock),
    Interp(InterpGainsBlock),
}

impl ProcessingBlockVariant {
    #[cfg(test)]
    pub fn first_sample(&self) -> u64 {
        match self {
            ProcessingBlockVariant::Fixed(b) => b.first_sample,
            ProcessingBlockVariant::Interp(b) => b.first_sample,
        }
    }

    /// Returns the exclusive end sample index of this processing block.
    pub fn last_sample(&self) -> u64 {
        match self {
            ProcessingBlockVariant::Fixed(b) => b.last_sample,
            ProcessingBlockVariant::Interp(b) => b.last_sample,
        }
    }

    /// Processes `input` over the overlapping sample range and accumulates into `output`.
    ///
    /// # Arguments
    ///
    /// * `start_sample` - Global sample index corresponding to `input[0]`.
    /// * `input` - Mono input audio samples for the object channel (`input.len() >= num_samples`).
    /// * `num_samples` - Number of samples to process in the current frame.
    /// * `output` - Multi-channel planar output buffer to accumulate into.
    pub fn process(
        &mut self,
        start_sample: u64,
        input: &[f32],
        num_samples: usize,
        output: &mut PlanarBufferMut<'_, '_>,
    ) -> Result<(), OarError> {
        match self {
            ProcessingBlockVariant::Fixed(b) => b.process(start_sample, input, num_samples, output),
            ProcessingBlockVariant::Interp(b) => {
                b.process(start_sample, input, num_samples, output)
            }
        }
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use crate::common::definitions::Samples;
    use googletest::prelude::*;

    const EPSILON: f32 = 1e-4;

    #[gtest]
    fn test_fixed_gains_block_applies_gains_to_overlapping_samples() {
        let mut block = FixedGainsBlock::new(0, 10, &[0.5, 0.2]);
        let input = [1.0, 1.0, 1.0, 1.0];
        let mut ch0 = [0.0; 4];
        let mut ch1 = [0.0; 4];
        let mut out_slices = [&mut ch0[..], &mut ch1[..]];
        let mut output =
            PlanarBufferMut::new(&mut out_slices, 2, Samples::new(4).unwrap()).unwrap();

        let result = block.process(0, &input, 4, &mut output);

        assert_ok!(result);
        expect_that!(ch0[0], near(0.5, EPSILON));
        expect_that!(ch0[1], near(0.5, EPSILON));
        expect_that!(ch0[2], near(0.5, EPSILON));
        expect_that!(ch0[3], near(0.5, EPSILON));
        expect_that!(ch1[0], near(0.2, EPSILON));
        expect_that!(ch1[1], near(0.2, EPSILON));
        expect_that!(ch1[2], near(0.2, EPSILON));
        expect_that!(ch1[3], near(0.2, EPSILON));
    }

    #[gtest]
    fn test_fixed_gains_block_no_overlap_does_not_modify_output() {
        let mut block = FixedGainsBlock::new(0, 10, &[0.5, 0.2]);
        let input = [1.0, 1.0, 1.0, 1.0];
        let mut ch0 = [0.0; 4];
        let mut ch1 = [0.0; 4];
        let mut out_slices = [&mut ch0[..], &mut ch1[..]];
        let mut output =
            PlanarBufferMut::new(&mut out_slices, 2, Samples::new(4).unwrap()).unwrap();

        let result = block.process(10, &input, 4, &mut output);

        assert_ok!(result);
        expect_true!(ch0.iter().all(|&v| v == 0.0));
        expect_true!(ch1.iter().all(|&v| v == 0.0));
    }

    #[gtest]
    fn test_fixed_gains_block_skips_zero_gain_channels_preserving_existing_output() {
        let mut block = FixedGainsBlock::new(0, 4, &[0.0, 0.5]);
        let input = [2.0, 2.0, 2.0, 2.0];
        let mut ch0 = [3.0; 4];
        let mut ch1 = [1.0; 4];
        let mut out_slices = [&mut ch0[..], &mut ch1[..]];
        let mut output =
            PlanarBufferMut::new(&mut out_slices, 2, Samples::new(4).unwrap()).unwrap();

        let result = block.process(0, &input, 4, &mut output);

        assert_ok!(result);
        expect_eq!(ch0, [3.0, 3.0, 3.0, 3.0]);
        expect_that!(ch1[0], near(2.0, EPSILON));
        expect_that!(ch1[1], near(2.0, EPSILON));
        expect_that!(ch1[2], near(2.0, EPSILON));
        expect_that!(ch1[3], near(2.0, EPSILON));
    }

    #[gtest]
    fn test_interp_gains_block_interpolates_gains_linearly() {
        let mut block = InterpGainsBlock::new(0, 10, Some(&[0.0]), Some(&[1.0]), 1);
        let input = [1.0; 5];
        let mut ch0 = [0.0; 5];
        let mut out_slices = [&mut ch0[..]];
        let mut output =
            PlanarBufferMut::new(&mut out_slices, 1, Samples::new(5).unwrap()).unwrap();

        let result = block.process(0, &input, 5, &mut output);

        assert_ok!(result);
        expect_that!(ch0[0], near(0.0, EPSILON));
        expect_that!(ch0[1], near(0.1, EPSILON));
        expect_that!(ch0[2], near(0.2, EPSILON));
        expect_that!(ch0[3], near(0.3, EPSILON));
        expect_that!(ch0[4], near(0.4, EPSILON));
    }

    #[gtest]
    fn test_interp_gains_block_merges_start_and_end_gains_and_skips_zero_channels() {
        let mut block =
            InterpGainsBlock::new(0, 4, Some(&[1.0, 0.0, 0.5]), Some(&[0.0, 0.0, 0.5]), 3);
        let input = [2.0, 2.0, 2.0, 2.0];
        let mut ch0 = [0.0; 4];
        let mut ch1 = [7.0; 4];
        let mut ch2 = [0.0; 4];
        let mut out_slices = [&mut ch0[..], &mut ch1[..], &mut ch2[..]];
        let mut output =
            PlanarBufferMut::new(&mut out_slices, 3, Samples::new(4).unwrap()).unwrap();

        let result = block.process(0, &input, 4, &mut output);

        assert_ok!(result);
        expect_that!(ch0[0], near(2.0, EPSILON));
        expect_that!(ch0[1], near(1.5, EPSILON));
        expect_that!(ch0[2], near(1.0, EPSILON));
        expect_that!(ch0[3], near(0.5, EPSILON));
        expect_eq!(ch1, [7.0, 7.0, 7.0, 7.0]);
        expect_that!(ch2[0], near(1.0, EPSILON));
        expect_that!(ch2[1], near(1.0, EPSILON));
        expect_that!(ch2[2], near(1.0, EPSILON));
        expect_that!(ch2[3], near(1.0, EPSILON));
    }
}
