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

//! Higher-Order Ambisonic (HOA) encoder.
//!
//! Encodes mono input channels with spatial properties (azimuth, elevation, gain, distance)
//! into planar HOA representations using spherical harmonics.

pub mod associated_legendre_polynomials_generator;
use crate::common::audio_buffer::simd_utils::{
    ramp_multiply_and_accumulate, scalar_multiply_and_accumulate,
};
use crate::common::audio_buffer::AudioBuffer;
use crate::renderer::obr::common::ambisonic_utils::{
    acn_sequence, get_num_periphonic_components, sn3d_normalization,
};
use crate::renderer::obr::common::constants::NEGATIVE_120DB_IN_AMPLITUDE;
pub use associated_legendre_polynomials_generator::AssociatedLegendrePolynomialsGenerator;

use crate::common::definitions::{Degrees, Distance, LinearGain, Radians};

/// Parameters defining the spatial location and gain of a single audio source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleSourceParams {
    /// Linear volume gain factor.
    pub gain: LinearGain,
    /// Spatial azimuth angle.
    pub azimuth: Degrees,
    /// Spatial elevation angle.
    pub elevation: Degrees,
    /// Distance of the source from the listener.
    pub distance: Distance,
}

/// Current and target spatial parameters and cache state for an active audio source.
///
/// Used to cache stationary encoding columns across blocks and smoothly ramp spatial updates
/// across a single rendering block.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SourceState {
    /// Spatial parameters matching the column stored in `cached_columns` (when `column_valid`).
    current: SingleSourceParams,
    /// Target spatial parameters to reach by the end of the next rendered block.
    target: SingleSourceParams,
    /// True once `cached_columns` holds the encoding column for `current`.
    column_valid: bool,
    /// True when `target` changed since `cached_columns` was last updated.
    dirty: bool,
}

/// Spatial encoder for mapping mono inputs to Ambisonic channels.
///
/// Computes and applies a spherical harmonics encoding matrix to map spatialized inputs
/// to Higher-Order Ambisonics format. Guaranteed to be allocation-free on real-time loops.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbisonicEncoder {
    /// Maximum number of mono input source channels to encode.
    number_of_input_channels: usize,
    /// Number of periphonic Ambisonic output channels (`(ambisonic_order + 1)^2`).
    number_of_output_channels: usize,
    /// Target Ambisonic order of the encoded sound field.
    ambisonic_order: usize,
    /// Per-input-channel spatial and cache state (`None` if unconfigured).
    sources: Vec<Option<SourceState>>,
    /// False until the first call to `process_planar_audio_data()`. While false, `set_source()`
    /// snaps `current` to `target` instead of scheduling a ramp because no audio has been rendered
    /// yet, so there is no previously audible position to interpolate from.
    has_processed: bool,
    /// Generator for evaluating Associated Legendre Polynomials at a source's elevation.
    alp_generator: AssociatedLegendrePolynomialsGenerator,
    /// Cached spherical harmonic encoding column (`number_of_output_channels` floats) per input
    /// channel for its last rendered (`current`) parameters.
    cached_columns: Vec<f32>,
    /// Pre-allocated scratch buffer for computing an updated channel's target encoding column.
    scratch_target_column: Vec<f32>,
    /// Pre-allocated scratch buffer for Associated Legendre Polynomial values.
    scratch_alp_values: Vec<f32>,
}

impl AmbisonicEncoder {
    /// Constructs a new `AmbisonicEncoder` instance.
    ///
    /// # Parameters
    /// * `number_of_input_channels` - Number of mono input channels to encode (must be > 0).
    /// * `ambisonic_order` - Target Ambisonic order of the output sound field (must be > 0).
    pub fn new(number_of_input_channels: usize, ambisonic_order: usize) -> Self {
        assert!(number_of_input_channels > 0);
        assert!(ambisonic_order > 0);
        let number_of_output_channels = get_num_periphonic_components(ambisonic_order as i32);
        let alp_generator = AssociatedLegendrePolynomialsGenerator::new(ambisonic_order as i32);
        let num_alp = alp_generator.get_num_values();

        let mat_size = number_of_output_channels * number_of_input_channels;
        Self {
            number_of_input_channels,
            number_of_output_channels,
            ambisonic_order,
            sources: vec![None; number_of_input_channels],
            has_processed: false,
            alp_generator,
            cached_columns: vec![0.0; mat_size],
            scratch_target_column: vec![0.0; number_of_output_channels],
            scratch_alp_values: vec![0.0; num_alp],
        }
    }

    /// Returns whether two `SingleSourceParams` are equal within perceptual spatial tolerances.
    #[inline]
    fn params_equal(a: &SingleSourceParams, b: &SingleSourceParams) -> bool {
        if (a.gain.value() - b.gain.value()).abs() > 1e-6 {
            return false;
        }
        if (a.distance.value() - b.distance.value()).abs() > 1e-6 {
            return false;
        }
        if (a.elevation.value() - b.elevation.value()).abs() > 1e-3 {
            return false;
        }
        let delta = ((b.azimuth.value() - a.azimuth.value() + 540.0) % 360.0) - 180.0;
        delta.abs() <= 1e-3
    }

    /// Sets the spatial parameters of a single directional mono source channel.
    ///
    /// # Parameters
    /// * `input_channel` - Input channel index.
    /// * `gain` - Linear gain factor.
    /// * `azimuth` - Azimuth angle in degrees.
    /// * `elevation` - Elevation angle in degrees.
    /// * `distance` - Distance of the source.
    pub fn set_source(
        &mut self,
        input_channel: usize,
        gain: LinearGain,
        azimuth: Degrees,
        elevation: Degrees,
        distance: Distance,
    ) {
        assert!(input_channel < self.number_of_input_channels);

        let params = SingleSourceParams { gain, azimuth, elevation, distance };
        if let Some(prop) = &mut self.sources[input_channel] {
            if prop.target == params {
                return;
            }
            prop.target = params;
            prop.dirty = true;
            // Before any audio has been rendered there is no previously audible position to ramp
            // from, so snap to the new parameters immediately.
            if !self.has_processed {
                prop.current = params;
            }
        } else {
            self.sources[input_channel] = Some(SourceState {
                current: params,
                target: params,
                column_valid: false,
                dirty: true,
            });
        }
    }

    /// Processes planar audio data from `input_buffer` into encoded HOA format in `output_buffer`.
    ///
    /// # Parameters
    /// * `input_buffer` - Planar mono source audio channels (`number_of_input_channels`).
    /// * `output_buffer` - Planar Ambisonic output buffer (`number_of_output_channels`).
    pub fn process_planar_audio_data(
        &mut self,
        input_buffer: &AudioBuffer,
        output_buffer: &mut AudioBuffer,
    ) {
        assert_eq!(self.number_of_input_channels, input_buffer.num_channels());
        assert_eq!(self.number_of_output_channels, output_buffer.num_channels());
        assert_eq!(input_buffer.num_frames(), output_buffer.num_frames());

        let num_out = self.number_of_output_channels;
        output_buffer.clear();

        for in_ch in 0..self.number_of_input_channels {
            let Some(mut prop) = self.sources[in_ch] else {
                continue;
            };
            let col_start = in_ch * num_out;
            let col_end = col_start + num_out;
            let input_channel = input_buffer.channel(in_ch).as_slice();

            if prop.dirty {
                self.compute_column_into_target(&prop.target);
                let should_ramp =
                    prop.column_valid && !Self::params_equal(&prop.current, &prop.target);
                if should_ramp {
                    for (out_ch, (&start_gain, &end_gain)) in self.cached_columns
                        [col_start..col_end]
                        .iter()
                        .zip(self.scratch_target_column.iter())
                        .enumerate()
                    {
                        if start_gain == 0.0 && end_gain == 0.0 {
                            continue;
                        }
                        let mut out_ch_view = output_buffer.channel_mut(out_ch);
                        let output_channel = out_ch_view.as_mut_slice();
                        if start_gain == end_gain {
                            scalar_multiply_and_accumulate(end_gain, input_channel, output_channel);
                        } else {
                            ramp_multiply_and_accumulate(
                                start_gain,
                                end_gain,
                                input_channel,
                                output_channel,
                            );
                        }
                    }
                    self.cached_columns[col_start..col_end]
                        .copy_from_slice(&self.scratch_target_column);
                } else {
                    self.cached_columns[col_start..col_end]
                        .copy_from_slice(&self.scratch_target_column);
                    Self::accumulate_constant_column(
                        &self.cached_columns[col_start..col_end],
                        input_channel,
                        output_buffer,
                    );
                }
                prop.current = prop.target;
                prop.column_valid = true;
                prop.dirty = false;
                self.sources[in_ch] = Some(prop);
            } else {
                Self::accumulate_constant_column(
                    &self.cached_columns[col_start..col_end],
                    input_channel,
                    output_buffer,
                );
            }
        }

        // Audio has now been rendered; subsequent `set_source()` updates ramp from the previously
        // audible parameters.
        self.has_processed = true;
    }

    #[inline]
    fn accumulate_constant_column(
        column: &[f32],
        input_channel: &[f32],
        output_buffer: &mut AudioBuffer,
    ) {
        for (out_ch, &gain) in column.iter().enumerate() {
            if gain == 0.0 {
                continue;
            }
            let mut out_ch_view = output_buffer.channel_mut(out_ch);
            scalar_multiply_and_accumulate(gain, input_channel, out_ch_view.as_mut_slice());
        }
    }

    fn compute_column_into_target(&mut self, p: &SingleSourceParams) {
        if p.gain.value() < NEGATIVE_120DB_IN_AMPLITUDE {
            self.scratch_target_column.fill(0.0);
            return;
        }

        self.compute_sh_coeffs_into_target(p.azimuth, p.elevation);
        self.apply_within_head_damping_to_target(p.distance.value(), 0.1);
        let gain = p.gain.value();
        for coeff in &mut self.scratch_target_column {
            *coeff *= gain;
        }
    }

    fn compute_sh_coeffs_into_target(&mut self, azimuth: Degrees, elevation: Degrees) {
        let azimuth_rad = Radians::from(azimuth).value();
        let elevation_rad = Radians::from(elevation).value();

        self.alp_generator.generate_into(elevation_rad.sin(), &mut self.scratch_alp_values);

        for degree in 0..=self.ambisonic_order as i32 {
            for order in -degree..=degree {
                let idx = acn_sequence(degree, order) as usize;
                let angle = order as f32 * azimuth_rad;
                let last_term = if order >= 0 { angle.cos() } else { (-angle).sin() };
                let alp_idx = self.alp_generator.get_index(degree, order.abs());
                self.scratch_target_column[idx] = sn3d_normalization(degree, order)
                    * self.scratch_alp_values[alp_idx]
                    * last_term;
            }
        }
    }

    fn apply_within_head_damping_to_target(&mut self, distance: f32, normalized_head_radius: f32) {
        if normalized_head_radius <= 0.0 || distance >= normalized_head_radius {
            return;
        }
        let remapped = (distance / normalized_head_radius).clamp(0.0, 1.0);
        let mut damping_factor = remapped;
        for degree in 1..=self.ambisonic_order as i32 {
            for order in -degree..=degree {
                let idx = acn_sequence(degree, order) as usize;
                self.scratch_target_column[idx] *= damping_factor;
            }
            damping_factor *= remapped;
        }
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use googletest::prelude::*;

    const EPSILON: f32 = 1e-6;
    const BUFFER_SIZE: usize = 1;
    const NUMBER_OF_INPUT_CHANNELS: usize = 1;
    const AMBISONIC_ORDER: usize = 3;

    /// Helper to run an encoder test. It creates an encoder of order 3, sets a single source at
    /// the given azimuth and elevation, processes a 1-sample planar audio buffer containing 1.0,
    /// and verifies that the resulting periphonic (3D) Ambisonics coefficients match the expected
    /// values.  Expected coefficients match the SN3D-normalized Spherical Harmonics values for this
    /// direction, corresponding to the outputs from the C reference implementation.
    fn run_encoder_test(azimuth: f32, elevation: f32, expected_coefficients: &[f32]) {
        let mut encoder = AmbisonicEncoder::new(NUMBER_OF_INPUT_CHANNELS, AMBISONIC_ORDER);
        encoder.set_source(
            0,
            LinearGain::ONE,
            Degrees::new(azimuth).unwrap(),
            Degrees::new(elevation).unwrap(),
            Distance::ONE,
        );
        let mut input_buffer = AudioBuffer::new(NUMBER_OF_INPUT_CHANNELS, BUFFER_SIZE);
        input_buffer.channel_mut(0).as_mut_slice().fill(1.0);
        let num_out = get_num_periphonic_components(AMBISONIC_ORDER as i32);
        let mut output_buffer = AudioBuffer::new(num_out, BUFFER_SIZE);

        encoder.process_planar_audio_data(&input_buffer, &mut output_buffer);

        for ch in 0..num_out {
            expect_that!(output_buffer[ch][0], near(expected_coefficients[ch], EPSILON));
        }
    }

    #[gtest]
    fn test_one_sample_buffer_one_source_at_zero_degrees() {
        let expected = vec![
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            -0.5,
            0.0,
            0.8660254,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.61237244,
            0.0,
            0.7905694,
        ];

        run_encoder_test(0.0, 0.0, &expected);
    }

    /// Tests encoding a source at azimuth -45 degrees and elevation 30 degrees.
    #[gtest]
    fn test_one_sample_buffer_one_source_at_angled_position() {
        let expected = vec![
            1.0,
            -0.61237244,
            0.5,
            0.61237244,
            -0.6495191,
            -0.53033006,
            -0.125,
            0.53033006,
            0.0,
            -0.3630922,
            -0.72618437,
            -0.09375,
            -0.4375,
            0.09375,
            0.0,
            -0.3630922,
        ];

        run_encoder_test(-45.0, 30.0, &expected);
    }

    /// Tests encoding a source at azimuth 12 degrees and elevation 0 degrees.
    #[gtest]
    fn test_one_sample_buffer_one_source_at_small_azimuth() {
        let expected = vec![
            1.0,
            0.2079117,
            0.0,
            0.9781476,
            0.35224426,
            0.0,
            -0.5,
            0.0,
            0.79115355,
            0.46468505,
            0.0,
            -0.127_319_4,
            0.0,
            -0.5989906,
            0.0,
            0.6395841,
        ];

        run_encoder_test(12.0, 0.0, &expected);
    }

    /// Tests encoding a source at azimuth 120 degrees and elevation -90 degrees (directly down).
    #[gtest]
    fn test_one_sample_buffer_one_source_at_extreme_elevation() {
        let expected =
            vec![1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];

        run_encoder_test(120.0, -90.0, &expected);
    }

    /// A source position set after the source was created—but before any audio has been
    /// processed—must take effect from the first frame with no ramp from the previously set
    /// default position.
    #[gtest]
    fn pre_render_position_update_takes_effect_immediately() {
        let buffer_size = 64;
        let ambisonic_order = 1;
        let num_out = 4;
        let mut encoder = AmbisonicEncoder::new(NUMBER_OF_INPUT_CHANNELS, ambisonic_order);
        encoder.set_source(0, LinearGain::ONE, Degrees::ZERO, Degrees::ZERO, Distance::ONE);
        encoder.set_source(
            0,
            LinearGain::ONE,
            Degrees::new(90.0).unwrap(),
            Degrees::ZERO,
            Distance::ONE,
        );
        let mut input_buffer = AudioBuffer::new(NUMBER_OF_INPUT_CHANNELS, buffer_size);
        input_buffer.channel_mut(0).as_mut_slice().fill(1.0);
        let mut output_buffer = AudioBuffer::new(num_out, buffer_size);

        encoder.process_planar_audio_data(&input_buffer, &mut output_buffer);

        // First-order ACN/SN3D coefficients for azimuth 90, elevation 0: [1.0, 1.0, 0.0, 0.0].
        expect_that!(&output_buffer[0], each(near(1.0, EPSILON)));
        expect_that!(&output_buffer[1], each(near(1.0, EPSILON)));
        expect_that!(&output_buffer[2], each(near(0.0, EPSILON)));
        expect_that!(&output_buffer[3], each(near(0.0, EPSILON)));
    }

    /// Once audio has been processed, subsequent position updates must ramp across the next block
    /// from the previously audible position to the new target position.
    #[gtest]
    fn post_render_position_update_ramps_across_block() {
        let buffer_size = 64;
        let ambisonic_order = 1;
        let num_out = 4;
        let mut encoder = AmbisonicEncoder::new(NUMBER_OF_INPUT_CHANNELS, ambisonic_order);
        encoder.set_source(0, LinearGain::ONE, Degrees::ZERO, Degrees::ZERO, Distance::ONE);
        let mut input_buffer = AudioBuffer::new(NUMBER_OF_INPUT_CHANNELS, buffer_size);
        input_buffer.channel_mut(0).as_mut_slice().fill(1.0);
        let mut output_buffer = AudioBuffer::new(num_out, buffer_size);
        encoder.process_planar_audio_data(&input_buffer, &mut output_buffer);

        encoder.set_source(
            0,
            LinearGain::ONE,
            Degrees::new(90.0).unwrap(),
            Degrees::ZERO,
            Distance::ONE,
        );
        encoder.process_planar_audio_data(&input_buffer, &mut output_buffer);

        // First-order ACN/SN3D coefficients: front (0°) is [1, 0, 0, 1], left (90°) is
        // [1, 1, 0, 0].
        // Starts at front.
        expect_that!(output_buffer[0][0], near(1.0, EPSILON));
        expect_that!(output_buffer[1][0], near(0.0, EPSILON));
        expect_that!(output_buffer[2][0], near(0.0, EPSILON));
        expect_that!(output_buffer[3][0], near(1.0, EPSILON));
        // Ends at left.
        expect_that!(output_buffer[0][buffer_size - 1], near(1.0, EPSILON));
        expect_that!(output_buffer[1][buffer_size - 1], near(1.0, EPSILON));
        expect_that!(output_buffer[2][buffer_size - 1], near(0.0, EPSILON));
        expect_that!(output_buffer[3][buffer_size - 1], near(0.0, EPSILON));
    }

    /// Stationary sources across consecutive blocks reuse cached encoding columns and produce
    /// identical output, then ramp smoothly when updated on a subsequent block.
    #[gtest]
    fn stationary_source_across_blocks_reuses_cached_column_and_subsequently_ramps() {
        let buffer_size = 16;
        let ambisonic_order = 1;
        let num_out = 4;
        let mut encoder = AmbisonicEncoder::new(NUMBER_OF_INPUT_CHANNELS, ambisonic_order);
        encoder.set_source(
            0,
            LinearGain::ONE,
            Degrees::new(90.0).unwrap(),
            Degrees::ZERO,
            Distance::ONE,
        );
        let mut input_buffer = AudioBuffer::new(NUMBER_OF_INPUT_CHANNELS, buffer_size);
        input_buffer.channel_mut(0).as_mut_slice().fill(1.0);
        let mut out_block1 = AudioBuffer::new(num_out, buffer_size);
        let mut out_block2 = AudioBuffer::new(num_out, buffer_size);
        let mut out_block3 = AudioBuffer::new(num_out, buffer_size);

        encoder.process_planar_audio_data(&input_buffer, &mut out_block1);
        encoder.process_planar_audio_data(&input_buffer, &mut out_block2);
        encoder.set_source(0, LinearGain::ONE, Degrees::ZERO, Degrees::ZERO, Distance::ONE);
        encoder.process_planar_audio_data(&input_buffer, &mut out_block3);

        expect_that!(&out_block1[1], each(near(1.0, EPSILON)));
        expect_that!(&out_block2[1], each(near(1.0, EPSILON)));
        expect_that!(out_block3[1][0], near(1.0, EPSILON));
        expect_that!(out_block3[1][buffer_size - 1], near(0.0, EPSILON));
        expect_that!(out_block3[3][0], near(0.0, EPSILON));
        expect_that!(out_block3[3][buffer_size - 1], near(1.0, EPSILON));
    }

    #[gtest]
    fn multiple_source_updates_between_blocks_ramp_from_last_rendered_to_latest_target() {
        let buffer_size = 16;
        let ambisonic_order = 1;
        let num_out = 4;
        let mut encoder = AmbisonicEncoder::new(NUMBER_OF_INPUT_CHANNELS, ambisonic_order);
        encoder.set_source(0, LinearGain::ONE, Degrees::ZERO, Degrees::ZERO, Distance::ONE);
        let mut input_buffer = AudioBuffer::new(NUMBER_OF_INPUT_CHANNELS, buffer_size);
        input_buffer.channel_mut(0).as_mut_slice().fill(1.0);
        let mut out_block1 = AudioBuffer::new(num_out, buffer_size);
        let mut out_block2 = AudioBuffer::new(num_out, buffer_size);
        let mut out_block3 = AudioBuffer::new(num_out, buffer_size);

        encoder.process_planar_audio_data(&input_buffer, &mut out_block1);
        encoder.set_source(
            0,
            LinearGain::ONE,
            Degrees::new(45.0).unwrap(),
            Degrees::ZERO,
            Distance::ONE,
        );
        encoder.set_source(
            0,
            LinearGain::ONE,
            Degrees::new(90.0).unwrap(),
            Degrees::ZERO,
            Distance::ONE,
        );
        encoder.process_planar_audio_data(&input_buffer, &mut out_block2);
        encoder.process_planar_audio_data(&input_buffer, &mut out_block3);

        // Block 2 ramps from 0° ([1, 0, 0, 1]) directly to 90° ([1, 1, 0, 0]).
        expect_that!(out_block2[1][0], near(0.0, EPSILON));
        expect_that!(out_block2[1][buffer_size - 1], near(1.0, EPSILON));
        expect_that!(out_block2[3][0], near(1.0, EPSILON));
        expect_that!(out_block2[3][buffer_size - 1], near(0.0, EPSILON));
        // Block 3 stays stationary at 90°.
        expect_that!(&out_block3[1], each(near(1.0, EPSILON)));
        expect_that!(&out_block3[3], each(near(0.0, EPSILON)));
    }

    #[gtest]
    fn source_updated_and_reverted_before_render_stays_constant() {
        let buffer_size = 16;
        let ambisonic_order = 1;
        let num_out = 4;
        let mut encoder = AmbisonicEncoder::new(NUMBER_OF_INPUT_CHANNELS, ambisonic_order);
        encoder.set_source(0, LinearGain::ONE, Degrees::ZERO, Degrees::ZERO, Distance::ONE);
        let mut input_buffer = AudioBuffer::new(NUMBER_OF_INPUT_CHANNELS, buffer_size);
        input_buffer.channel_mut(0).as_mut_slice().fill(1.0);
        let mut out_block1 = AudioBuffer::new(num_out, buffer_size);
        let mut out_block2 = AudioBuffer::new(num_out, buffer_size);

        encoder.process_planar_audio_data(&input_buffer, &mut out_block1);
        encoder.set_source(
            0,
            LinearGain::ONE,
            Degrees::new(90.0).unwrap(),
            Degrees::ZERO,
            Distance::ONE,
        );
        encoder.set_source(0, LinearGain::ONE, Degrees::ZERO, Degrees::ZERO, Distance::ONE);
        encoder.process_planar_audio_data(&input_buffer, &mut out_block2);

        expect_that!(&out_block2[1], each(near(0.0, EPSILON)));
        expect_that!(&out_block2[3], each(near(1.0, EPSILON)));
    }
}
