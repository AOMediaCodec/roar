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

//! Metadata interpreter for OLR.

use crate::common::definitions::{
    OarError, PolarCoordinate, SampleRate, Samples, MAX_OUTPUT_CHANNEL_COUNT,
};
use crate::renderer::olr::gain_calculator::GainCalculator;
use crate::renderer::olr::processing_block::{
    FixedGainsBlock, InterpGainsBlock, ProcessingBlockVariant,
};
use std::sync::Arc;

/// Fixed-capacity stack buffer storing calculated loudspeaker gains for a single metadata block.
#[derive(Debug, Clone, Copy)]
struct GainsBuffer {
    gains: [f32; MAX_OUTPUT_CHANNEL_COUNT],
    len: usize,
}

impl GainsBuffer {
    fn new(len: usize) -> Self {
        GainsBuffer { gains: [0.0f32; MAX_OUTPUT_CHANNEL_COUNT], len }
    }
    fn as_slice(&self) -> &[f32] {
        &self.gains[..self.len]
    }
    fn as_slice_mut(&mut self) -> &mut [f32] {
        &mut self.gains[..self.len]
    }
}

/// Cached metadata and calculated loudspeaker gains from the most recently processed block.
#[derive(Debug, Clone, Copy)]
struct CachedBlock {
    end_sample: u64,
    coordinate: PolarCoordinate,
    gains: GainsBuffer,
}

/// Interprets object-based metadata and calculates output channel gains for rendering.
#[derive(Debug)]
pub struct InterpretObjectMetadata {
    gain_calculator: Arc<dyn GainCalculator>,
    last_block: Option<CachedBlock>,
}

impl InterpretObjectMetadata {
    /// Creates a new `InterpretObjectMetadata` instance.
    ///
    /// # Arguments
    ///
    /// * `gain_calculator` - Panning backend used to compute per-speaker gains from 3D positions.
    pub fn new(gain_calculator: Arc<dyn GainCalculator>) -> Self {
        InterpretObjectMetadata { gain_calculator, last_block: None }
    }

    /// Processes object metadata for a given object and time range, returning a processing block.
    ///
    /// # Arguments
    ///
    /// * `_sample_rate` - Audio engine sampling rate in Hz.
    /// * `coordinate` - Target 3D polar position of the object for this metadata block.
    /// * `start` - Inclusive global start sample index of the metadata block.
    /// * `duration` - Duration in samples over which the metadata block applies.
    pub fn process(
        &mut self,
        _sample_rate: SampleRate,
        coordinate: &PolarCoordinate,
        start: u64,
        duration: Samples,
    ) -> Result<Option<ProcessingBlockVariant>, OarError> {
        let end_sample = start + u32::from(duration) as u64;

        // Reuse the cached gains when the coordinate is unchanged; whether or not the block is
        // contiguous, unchanged gains never require ramp interpolation.
        if let Some(cached) = self.last_block.as_mut()
            && cached.coordinate == *coordinate
        {
            cached.end_sample = end_sample;
            if start == end_sample {
                return Ok(None);
            }
            return Ok(Some(ProcessingBlockVariant::Fixed(FixedGainsBlock::new(
                start,
                end_sample,
                cached.gains.as_slice(),
            ))));
        }

        let n = self.gain_calculator.gains_count();
        let mut new_gains = GainsBuffer::new(n);
        self.gain_calculator.calculate_gains(
            coordinate.azimuth(),
            coordinate.elevation(),
            coordinate.distance(),
            new_gains.as_slice_mut(),
        )?;

        let block = if start == end_sample {
            None
        } else if let Some(prev) = self.last_block.as_ref()
            && prev.end_sample == start
            && prev.gains.as_slice() != new_gains.as_slice()
        {
            Some(ProcessingBlockVariant::Interp(InterpGainsBlock::new(
                start,
                end_sample,
                Some(prev.gains.as_slice()),
                Some(new_gains.as_slice()),
                n,
            )))
        } else {
            // Emit a FixedGainsBlock on non-contiguous blocks or when distinct coordinates produce
            // identical gains (e.g., VogPanner), avoiding per-sample ramp interpolation.
            Some(ProcessingBlockVariant::Fixed(FixedGainsBlock::new(
                start,
                end_sample,
                new_gains.as_slice(),
            )))
        };

        self.last_block =
            Some(CachedBlock { end_sample, coordinate: *coordinate, gains: new_gains });
        Ok(block)
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use crate::common::definitions::{Degrees, Distance, OutputLayout, PolarCoordinate};
    use crate::renderer::olr::custom_gain_calculator::CustomGainCalculator;
    use crate::renderer::olr::gain_calculator::VogPanner;
    use googletest::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Test wrapper around a `GainCalculator` that counts `calculate_gains` invocations.
    #[derive(Debug)]
    struct CountingGainCalculator<T> {
        inner: T,
        calls: Arc<AtomicUsize>,
    }

    impl<T: GainCalculator> GainCalculator for CountingGainCalculator<T> {
        fn calculate_gains(
            &self,
            azimuth: Degrees,
            elevation: Degrees,
            distance: Distance,
            gains: &mut [f32],
        ) -> Result<(), OarError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.calculate_gains(azimuth, elevation, distance, gains)
        }

        fn gains_count(&self) -> usize {
            self.inner.gains_count()
        }

        fn speaker_indices(&self) -> &[usize] {
            self.inner.speaker_indices()
        }

        fn is_convex_hull(&self) -> bool {
            self.inner.is_convex_hull()
        }
    }

    #[gtest]
    fn test_interpret_object_metadata_first_block_returns_fixed_gains() {
        let mut interpreter = InterpretObjectMetadata::new(Arc::new(VogPanner));
        let coord = PolarCoordinate::new_from_floats(0.0, 0.0, 1.0).unwrap();

        let result = interpreter.process(
            SampleRate::new(48000).unwrap(),
            &coord,
            0,
            Samples::new(8).unwrap(),
        );

        let block_opt = result.unwrap();
        let block = block_opt.unwrap();
        expect_true!(matches!(block, ProcessingBlockVariant::Fixed(_)));
        expect_eq!(block.first_sample(), 0);
        expect_eq!(block.last_sample(), 8);
    }

    #[gtest]
    fn test_interpret_object_metadata_stationary_block_reuses_cached_gains() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calc = Arc::new(CountingGainCalculator {
            inner: CustomGainCalculator::new(OutputLayout::Stereo).unwrap(),
            calls: Arc::clone(&calls),
        });
        let mut interpreter = InterpretObjectMetadata::new(calc);
        let coord = PolarCoordinate::new_from_floats(30.0, 0.0, 1.0).unwrap();
        let samples_8 = Samples::new(8).unwrap();
        interpreter.process(SampleRate::new(48000).unwrap(), &coord, 0, samples_8).unwrap();

        let result = interpreter.process(SampleRate::new(48000).unwrap(), &coord, 8, samples_8);

        let block = result.unwrap().unwrap();
        expect_true!(matches!(block, ProcessingBlockVariant::Fixed(_)));
        expect_eq!(block.first_sample(), 8);
        expect_eq!(block.last_sample(), 16);
        expect_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[gtest]
    fn test_interpret_object_metadata_moving_after_stationary_block_returns_interp_gains() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calc = Arc::new(CountingGainCalculator {
            inner: CustomGainCalculator::new(OutputLayout::Stereo).unwrap(),
            calls: Arc::clone(&calls),
        });
        let mut interpreter = InterpretObjectMetadata::new(calc);
        let coord_left = PolarCoordinate::new_from_floats(30.0, 0.0, 1.0).unwrap();
        let coord_right = PolarCoordinate::new_from_floats(-30.0, 0.0, 1.0).unwrap();
        let sample_rate = SampleRate::new(48000).unwrap();
        let samples_8 = Samples::new(8).unwrap();
        interpreter.process(sample_rate, &coord_left, 0, samples_8).unwrap();
        interpreter.process(sample_rate, &coord_left, 8, samples_8).unwrap();

        let result = interpreter.process(sample_rate, &coord_right, 16, samples_8);

        let block = result.unwrap().unwrap();
        expect_true!(matches!(block, ProcessingBlockVariant::Interp(_)));
        expect_eq!(block.first_sample(), 16);
        expect_eq!(block.last_sample(), 24);
        expect_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[gtest]
    fn test_interpret_object_metadata_aligned_moving_block_returns_interp_gains() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calc = Arc::new(CountingGainCalculator {
            inner: CustomGainCalculator::new(OutputLayout::Stereo).unwrap(),
            calls: Arc::clone(&calls),
        });
        let mut interpreter = InterpretObjectMetadata::new(calc);
        let coord_left = PolarCoordinate::new_from_floats(30.0, 0.0, 1.0).unwrap();
        let coord_right = PolarCoordinate::new_from_floats(-30.0, 0.0, 1.0).unwrap();
        let samples_8 = Samples::new(8).unwrap();
        interpreter.process(SampleRate::new(48000).unwrap(), &coord_left, 0, samples_8).unwrap();

        let result =
            interpreter.process(SampleRate::new(48000).unwrap(), &coord_right, 8, samples_8);

        let block = result.unwrap().unwrap();
        expect_true!(matches!(block, ProcessingBlockVariant::Interp(_)));
        expect_eq!(block.first_sample(), 8);
        expect_eq!(block.last_sample(), 16);
        expect_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[gtest]
    fn test_interpret_object_metadata_moving_block_with_identical_gains_returns_fixed_gains() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calc = Arc::new(CountingGainCalculator { inner: VogPanner, calls: Arc::clone(&calls) });
        let mut interpreter = InterpretObjectMetadata::new(calc);
        let coord_left = PolarCoordinate::new_from_floats(30.0, 0.0, 1.0).unwrap();
        let coord_right = PolarCoordinate::new_from_floats(-30.0, 0.0, 1.0).unwrap();
        let samples_8 = Samples::new(8).unwrap();
        interpreter.process(SampleRate::new(48000).unwrap(), &coord_left, 0, samples_8).unwrap();

        let result =
            interpreter.process(SampleRate::new(48000).unwrap(), &coord_right, 8, samples_8);

        let block = result.unwrap().unwrap();
        expect_true!(matches!(block, ProcessingBlockVariant::Fixed(_)));
        expect_eq!(block.first_sample(), 8);
        expect_eq!(block.last_sample(), 16);
        expect_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[gtest]
    fn test_interpret_object_metadata_non_contiguous_moving_block_returns_fixed_gains() {
        let calc = Arc::new(CustomGainCalculator::new(OutputLayout::Stereo).unwrap());
        let mut interpreter = InterpretObjectMetadata::new(calc);
        let coord_left = PolarCoordinate::new_from_floats(30.0, 0.0, 1.0).unwrap();
        let coord_right = PolarCoordinate::new_from_floats(-30.0, 0.0, 1.0).unwrap();
        let samples_8 = Samples::new(8).unwrap();
        interpreter.process(SampleRate::new(48000).unwrap(), &coord_left, 0, samples_8).unwrap();

        let result =
            interpreter.process(SampleRate::new(48000).unwrap(), &coord_right, 16, samples_8);

        let block = result.unwrap().unwrap();
        expect_true!(matches!(block, ProcessingBlockVariant::Fixed(_)));
        expect_eq!(block.first_sample(), 16);
        expect_eq!(block.last_sample(), 24);
    }
}
