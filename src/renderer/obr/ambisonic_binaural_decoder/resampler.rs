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

//! Rational audio sample rate resampler.
//!
//! Provides the resampler `Resampler` which uses a polyphase filter structure to convert
//! audio sample rates cleanly between different target rates.

use super::dsp_utils::generate_hann_window;
use crate::common::audio_buffer::AudioBuffer;
use crate::renderer::obr::common::constants::{EPSILON_FLOAT, MAX_SUPPORTED_NUM_FRAMES};
use crate::renderer::obr::common::misc_math::find_gcd;

const TRANSITION_BANDWIDTH_RATIO: usize = 13;

/// Polyphase rational sample rate converter with fixed source and destination rates.
///
/// Designs the polyphase FIR interpolating filter once at construction so the rate ratio and
/// per-channel history frame count remain immutable for the lifetime of the instance.
#[derive(Debug, Clone, PartialEq)]
pub struct Resampler {
    source_frequency: i32,
    destination_frequency: i32,
    up_rate: usize,
    down_rate: usize,
    time_modulo_up_rate: usize,
    last_processed_sample: usize,
    num_channels: usize,
    coeffs_per_phase: usize,
    transposed_filter_coeffs: Vec<f32>,
    state: AudioBuffer,
}

impl Resampler {
    /// Constructs a new `Resampler` configured for fixed `source_frequency` and
    /// `destination_frequency` rates.
    ///
    /// Filter coefficients and channel history state are allocated only when `source_frequency`
    /// and `destination_frequency` differ.
    ///
    /// # Arguments
    /// * `source_frequency` - Input sample rate in Hz (must be positive).
    /// * `destination_frequency` - Output sample rate in Hz (must be positive).
    /// * `num_channels` - Initial number of audio channels to process (must be positive).
    pub fn new(source_frequency: i32, destination_frequency: i32, num_channels: usize) -> Self {
        assert!(source_frequency > 0);
        assert!(destination_frequency > 0);
        assert!(num_channels > 0);
        assert!(
            Self::are_sample_rates_supported(source_frequency, destination_frequency),
            "Unsupported sample rate conversion: {} -> {}",
            source_frequency,
            destination_frequency
        );

        let gcd = find_gcd(destination_frequency, source_frequency) as usize;
        let up_rate = (destination_frequency as usize) / gcd;
        let down_rate = (source_frequency as usize) / gcd;

        let (coeffs_per_phase, transposed_filter_coeffs, state) = if up_rate == down_rate {
            (0, Vec::new(), AudioBuffer::new(0, 0))
        } else {
            let (coeffs_per_phase, transposed_filter_coeffs) =
                Self::generate_interpolating_filter(source_frequency, up_rate, down_rate);
            let state = AudioBuffer::new(num_channels, coeffs_per_phase - 1);
            (coeffs_per_phase, transposed_filter_coeffs, state)
        };

        Self {
            source_frequency,
            destination_frequency,
            up_rate,
            down_rate,
            time_modulo_up_rate: 0,
            last_processed_sample: 0,
            num_channels,
            coeffs_per_phase,
            transposed_filter_coeffs,
            state,
        }
    }

    /// Returns the fixed input sample rate in Hz.
    pub fn source_frequency(&self) -> i32 {
        self.source_frequency
    }

    /// Returns the fixed output sample rate in Hz.
    pub fn destination_frequency(&self) -> i32 {
        self.destination_frequency
    }

    /// Resamples `input` and writes the results into `output` with zero heap allocations.
    ///
    /// # Arguments
    /// * `input` - Planar input audio buffer with `self.num_channels` channels.
    /// * `output` - Planar output audio buffer sized between [`Self::get_next_output_length`] and
    ///   [`Self::get_max_output_length`] frames.
    pub fn process(&mut self, input: &AudioBuffer, output: &mut AudioBuffer) {
        assert_eq!(input.num_channels(), self.num_channels);
        let input_length = input.num_frames();
        assert!(output.num_frames() >= self.get_next_output_length(input_length));
        assert!(output.num_frames() <= self.get_max_output_length(input_length));
        assert_eq!(output.num_channels(), self.num_channels);

        if self.up_rate == self.down_rate {
            for channel in 0..self.num_channels {
                output.set_channel_enabled(channel, true);
                output
                    .channel_mut(channel)
                    .as_mut_slice()
                    .copy_from_slice(input.channel(channel).as_slice());
            }
            return;
        }

        let coeffs_per_phase = self.coeffs_per_phase;
        assert!(coeffs_per_phase > 0);
        let state_len = coeffs_per_phase - 1;
        let up_rate = self.up_rate;
        let down_rate = self.down_rate;
        // Precompute `down_rate / up_rate` and `down_rate % up_rate` once so the inner sample loop
        // advances phase with an addition and comparison instead of integer division per sample.
        let step_quotient = down_rate / up_rate;
        let step_remainder = down_rate % up_rate;
        let init_input_sample = self.last_processed_sample;
        let init_time_modulo = self.time_modulo_up_rate;
        assert!(init_time_modulo < up_rate);

        let filter_coefficients = self.transposed_filter_coeffs.as_slice();

        let mut final_input_sample = init_input_sample;
        let mut final_time_modulo = init_time_modulo;

        // Process channel-by-channel with direct slice borrows and a local register accumulator
        // preserving the exact left-to-right tap accumulation order for floating-point equivalence.
        for channel in 0..self.num_channels {
            output.set_channel_enabled(channel, true);
            let input_ch = input.channel(channel);
            let input_slice = input_ch.as_slice();
            let mut state_ch = self.state.channel_mut(channel);
            let state_slice = state_ch.as_mut_slice();
            let mut output_ch = output.channel_mut(channel);
            let output_slice = output_ch.as_mut_slice();

            let mut input_sample = init_input_sample;
            let mut time_modulo_up_rate = init_time_modulo;
            let mut output_sample = 0;

            // Leading boundary samples (`input_sample < state_len`) read oldest taps from
            // `state_slice` followed by `input_slice[0..=input_sample]`.
            while input_sample < input_length && input_sample < state_len {
                let phase_start = time_modulo_up_rate * coeffs_per_phase;
                let phase_coeffs =
                    &filter_coefficients[phase_start..phase_start + coeffs_per_phase];
                let state_taps = state_len - input_sample;
                let mut acc = 0.0_f32;
                for (&s, &c) in
                    state_slice[input_sample..state_len].iter().zip(&phase_coeffs[..state_taps])
                {
                    acc += s * c;
                }
                for (&x, &c) in input_slice[..=input_sample].iter().zip(&phase_coeffs[state_taps..])
                {
                    acc += x * c;
                }
                output_slice[output_sample] = acc;
                output_sample += 1;

                input_sample += step_quotient;
                time_modulo_up_rate += step_remainder;
                if time_modulo_up_rate >= up_rate {
                    time_modulo_up_rate -= up_rate;
                    input_sample += 1;
                }
            }

            // Steady-state samples (`input_sample >= state_len`) read a contiguous
            // `coeffs_per_phase`-sample window directly from `input_slice`.
            while input_sample < input_length {
                let phase_start = time_modulo_up_rate * coeffs_per_phase;
                let phase_coeffs =
                    &filter_coefficients[phase_start..phase_start + coeffs_per_phase];
                let win_start = input_sample - state_len;
                let mut acc = 0.0_f32;
                for (&x, &c) in input_slice[win_start..win_start + coeffs_per_phase]
                    .iter()
                    .zip(phase_coeffs.iter())
                {
                    acc += x * c;
                }
                output_slice[output_sample] = acc;
                output_sample += 1;

                input_sample += step_quotient;
                time_modulo_up_rate += step_remainder;
                if time_modulo_up_rate >= up_rate {
                    time_modulo_up_rate -= up_rate;
                    input_sample += 1;
                }
            }

            // Zero any unused trailing frame (when `output` is sized to `get_max_output_length`
            // rather than `get_next_output_length`) without double-zeroing computed samples.
            output_slice[output_sample..].fill(0.0);

            // Shift/update per-channel filter history while `input_slice` and `state_slice` remain
            // cache-resident.
            if input_length < state_len {
                let keep_len = state_len - input_length;
                state_slice.copy_within(input_length..state_len, 0);
                state_slice[keep_len..state_len].copy_from_slice(&input_slice[..input_length]);
            } else {
                let start_idx = input_length - state_len;
                state_slice[..state_len].copy_from_slice(&input_slice[start_idx..input_length]);
            }

            final_input_sample = input_sample;
            final_time_modulo = time_modulo_up_rate;
        }

        assert!(final_input_sample >= input_length);
        self.last_processed_sample = final_input_sample - input_length;
        self.time_modulo_up_rate = final_time_modulo;
    }

    /// Returns the maximum possible length of the resampled output block.
    ///
    /// # Arguments
    /// * `input_length` - Number of input frames per channel.
    pub fn get_max_output_length(&self, input_length: usize) -> usize {
        if self.up_rate == self.down_rate {
            return input_length;
        }
        assert!(self.down_rate > 0);
        (input_length * self.up_rate) / self.down_rate + 1
    }

    /// Returns the exact length of the next resampled output block.
    ///
    /// # Arguments
    /// * `input_length` - Number of input frames per channel.
    pub fn get_next_output_length(&self, input_length: usize) -> usize {
        if self.up_rate == self.down_rate {
            return input_length;
        }
        let max_len = self.get_max_output_length(input_length);
        if (self.time_modulo_up_rate + self.up_rate * self.last_processed_sample)
            >= ((input_length * self.up_rate) % self.down_rate)
        {
            if max_len > 0 {
                max_len - 1
            } else {
                0
            }
        } else {
            max_len
        }
    }

    /// Updates the number of audio channels processed by this resampler.
    ///
    /// Resizes the internal history buffer when `num_channels` changes and the sample rates
    /// differ. Because the sample rates (and thus per-channel history frame count and channel
    /// stride) are fixed at construction, existing channels' history is preserved and any newly
    /// added channels are zero-initialized.
    ///
    /// # Arguments
    /// * `num_channels` - Number of audio channels to process (must be positive).
    pub fn set_num_channels(&mut self, num_channels: usize) {
        assert!(num_channels > 0);
        if self.num_channels == num_channels {
            return;
        }
        self.num_channels = num_channels;
        if self.up_rate != self.down_rate {
            // `coeffs_per_phase` is fixed at construction, so `state`'s frame count and
            // 64-byte-aligned channel stride never change; `AudioBuffer::resize` keeps existing
            // channels in-place and zero-fills newly appended channels.
            self.state.resize(num_channels, self.coeffs_per_phase - 1);
        }
    }

    /// Returns whether the rate conversion from `source` to `destination` is supported.
    ///
    /// # Arguments
    /// * `source` - Input sample rate in Hz (must be positive).
    /// * `destination` - Output sample rate in Hz (must be positive).
    pub fn are_sample_rates_supported(source: i32, destination: i32) -> bool {
        assert!(source > 0 && destination > 0);
        let max_rate = source.max(destination) / find_gcd(source, destination);
        let mut filter_length = (max_rate as usize) * TRANSITION_BANDWIDTH_RATIO;
        filter_length += filter_length % 2;
        filter_length <= MAX_SUPPORTED_NUM_FRAMES
    }

    /// Resets the internal state and history buffers.
    pub fn reset_state(&mut self) {
        self.time_modulo_up_rate = 0;
        self.last_processed_sample = 0;
        self.state.clear();
    }

    fn generate_interpolating_filter(
        sample_rate: i32,
        up_rate: usize,
        down_rate: usize,
    ) -> (usize, Vec<f32>) {
        let max_rate = up_rate.max(down_rate);
        let cutoff_frequency = (sample_rate as f32) / (2 * max_rate) as f32;
        let mut filter_length = max_rate * TRANSITION_BANDWIDTH_RATIO;
        filter_length += filter_length % 2;

        let sinc_coeffs = Self::generate_sinc_filter(
            cutoff_frequency,
            sample_rate as f32,
            filter_length,
            up_rate,
        );

        // Pad out the filter length so that it can be arranged in polyphase fashion.
        // The polyphase decomposition has `up_rate` branches, so the per-branch
        // length must be derived from `up_rate`. Deriving it from `max_rate`
        // would drop the tail of the filter whenever `down_rate > up_rate`.
        let transposed_length = filter_length + up_rate - (filter_length % up_rate);
        let coeffs_per_phase = transposed_length / up_rate;
        let transposed_filter_coeffs =
            Self::arrange_filter_as_polyphase(&sinc_coeffs, up_rate, coeffs_per_phase);
        (coeffs_per_phase, transposed_filter_coeffs)
    }

    fn arrange_filter_as_polyphase(
        sinc_coeffs: &[f32],
        up_rate: usize,
        coeffs_per_phase: usize,
    ) -> Vec<f32> {
        let filter_length = sinc_coeffs.len();
        let mut dst = vec![0.0_f32; up_rate * coeffs_per_phase];
        for i in 0..up_rate {
            let phase_offset = i * coeffs_per_phase;
            for j in 0..coeffs_per_phase {
                let coeff_idx = phase_offset + (coeffs_per_phase - 1 - j);
                let tap_idx = j * up_rate + i;
                dst[coeff_idx] = if tap_idx < filter_length { sinc_coeffs[tap_idx] } else { 0.0 };
            }
        }
        dst
    }

    fn generate_sinc_filter(
        cutoff_frequency: f32,
        sample_rate: f32,
        filter_length: usize,
        up_rate: usize,
    ) -> Vec<f32> {
        assert!(sample_rate > 0.0);
        let angular_cutoff_frequency = std::f32::consts::TAU * cutoff_frequency / sample_rate;
        let half_filter_length = filter_length / 2;

        let mut coeffs = vec![0.0_f32; filter_length];
        generate_hann_window(true, filter_length, &mut coeffs);

        for (i, sample) in coeffs.iter_mut().enumerate() {
            if i == half_filter_length {
                *sample *= angular_cutoff_frequency;
            } else {
                let denominator = i as f32 - (half_filter_length as f32);
                assert!(denominator.abs() > EPSILON_FLOAT);
                *sample *= (angular_cutoff_frequency * denominator).sin() / denominator;
            }
        }

        let sum: f32 = coeffs.iter().sum();
        let normalizing_factor = (up_rate as f32) / sum;
        for value in coeffs.iter_mut() {
            *value *= normalizing_factor;
        }
        coeffs
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use crate::renderer::obr::common::constants::NUM_MONO_CHANNELS;
    use googletest::prelude::*;
    use rstest::rstest;

    #[gtest]
    fn test_resampler_identity_passthrough() {
        let mut r = Resampler::new(48000, 48000, 1);

        let mut input = AudioBuffer::new(1, 10);
        input.copy_from_2d(&[vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]]);

        let next_len = r.get_next_output_length(10);
        assert_eq!(next_len, 10);

        let mut output = AudioBuffer::new(1, 10);
        r.process(&input, &mut output);

        for i in 0..10 {
            expect_that!(output[0][i], eq(input[0][i]));
        }
    }

    #[gtest]
    fn test_resampler_supported_rates() {
        // Supported
        assert!(Resampler::are_sample_rates_supported(48000, 44100));
        assert!(Resampler::are_sample_rates_supported(16000, 48000));
        // Mismatched ratios requiring massive filter sizes should return false
        // e.g. 44100 to 44101 (gcd = 1, requires huge filter)
        assert!(!Resampler::are_sample_rates_supported(44100, 44101));
    }

    #[gtest]
    fn test_resampler_upsample_constant_dc_signal() {
        let mut r = Resampler::new(24000, 48000, 1); // 1:2 upsampling

        let input_len = 64;
        let mut input = AudioBuffer::new(1, input_len);
        input.copy_from_2d(&[vec![1.0; input_len]]);

        let next_len = r.get_next_output_length(input_len);
        let mut output = AudioBuffer::new(1, next_len);

        r.process(&input, &mut output);

        // Verify the middle of the buffer (to avoid filter boundary transient ripple effects)
        // is close to 1.0. Sinc interpolation of constant signal yields constant signal.
        let mid_start = next_len / 4;
        let mid_end = 3 * next_len / 4;
        for i in mid_start..mid_end {
            expect_that!(output[0][i], near(1.0, 0.02)); // 2% tolerance for boundary leakage /
                                                         // ripple
        }
    }

    const TONE_FREQUENCY_HZ: f32 = 1000.0;

    /// Helper to generate a sine wave with the given frequency, sample rate, and number of samples.
    fn generate_sine_wave(frequency_hz: f32, sample_rate: i32, num_samples: usize) -> AudioBuffer {
        let mut buffer = AudioBuffer::new(NUM_MONO_CHANNELS, num_samples);
        let mut ch = buffer.channel_mut(0);
        for (i, sample) in ch.as_mut_slice().iter_mut().enumerate() {
            let phase = (i as f32) * std::f32::consts::TAU / (sample_rate as f32) * frequency_hz;
            *sample = phase.sin();
        }
        buffer
    }

    /// Computes the sine wave amplitude from the RMS of the middle half of the buffer,
    /// skipping filter warm-up and tail transients.
    fn middle_half_sine_amplitude(buffer: &AudioBuffer) -> f64 {
        let begin = buffer.num_frames() / 4;
        let end = 3 * buffer.num_frames() / 4;
        let sum_squares: f64 =
            buffer.channel(0).as_slice()[begin..end].iter().map(|&s| (s as f64) * (s as f64)).sum();
        (2.0 * sum_squares / (end - begin) as f64).sqrt()
    }

    // Verifies that changing the sample rate does not change the volume of an audible (1 kHz)
    // tone: a sine wave with amplitude 1.0 in should still have amplitude ~1.0 out.
    #[rstest]
    #[case(44100, 48000)]
    #[case(48000, 44100)]
    #[case(88200, 48000)]
    #[case(96000, 48000)]
    #[case(176400, 48000)]
    #[case(192000, 48000)]
    #[case(48000, 96000)]
    #[case(48000, 32000)]
    #[googletest::test]
    fn passband_gain_is_unity_across_rate_pairs(
        #[case] source_rate: i32,
        #[case] destination_rate: i32,
    ) {
        assert!(Resampler::are_sample_rates_supported(source_rate, destination_rate));
        let input_length = (source_rate / 10) as usize;
        let input = generate_sine_wave(TONE_FREQUENCY_HZ, source_rate, input_length);
        let mut resampler = Resampler::new(source_rate, destination_rate, NUM_MONO_CHANNELS);
        let mut output =
            AudioBuffer::new(NUM_MONO_CHANNELS, resampler.get_next_output_length(input_length));

        resampler.process(&input, &mut output);

        // +-0.012 is roughly +-0.1 dB.
        let amplitude = middle_half_sine_amplitude(&output);
        expect_that!(amplitude, near(1.0, 0.012));
    }

    // Verifies that when converting to a lower sample rate, frequencies too high for the target
    // rate to represent (above half the target sample rate, the "Nyquist" limit) are filtered out
    // to near-silence rather than folding back ("aliasing") into the output as audible artifacts.
    // Each test tone sits at 1.5x the destination Nyquist frequency.
    #[rstest]
    #[case(96000, 48000, 36000.0)]
    #[case(192000, 48000, 72000.0)]
    #[case(88200, 44100, 33000.0)]
    #[case(88200, 48000, 36000.0)]
    #[googletest::test]
    fn downsampling_attenuates_above_destination_nyquist(
        #[case] source_rate: i32,
        #[case] destination_rate: i32,
        #[case] tone_frequency_hz: f32,
    ) {
        let input_length = (source_rate / 10) as usize;
        let input = generate_sine_wave(tone_frequency_hz, source_rate, input_length);
        let mut resampler = Resampler::new(source_rate, destination_rate, NUM_MONO_CHANNELS);
        let mut output =
            AudioBuffer::new(NUM_MONO_CHANNELS, resampler.get_next_output_length(input_length));

        resampler.process(&input, &mut output);

        // 0.02 is roughly -34 dB.
        let amplitude = middle_half_sine_amplitude(&output);
        expect_that!(amplitude, lt(0.02));
    }

    // Verifies that feeding audio to the resampler in small streaming chunks produces the exact
    // same output samples as resampling the entire buffer in a single call, confirming that the
    // resampler's internal history buffer (`self.state`, active length `coeffs_per_phase - 1`)
    // preserves continuity across chunk boundaries.
    #[rstest]
    // 2:1 downsampling (active state = 26 samples): chunk (16) is shorter than the filter state,
    // exercising the state-buffer shift-and-append path in `process`.
    #[case(96000, 48000, 16)]
    // 1:2 upsampling (active state = 13 samples): chunk (8) is shorter than the filter state.
    #[case(48000, 96000, 8)]
    // 4:1 downsampling (active state = 52 samples): chunk (160) is longer than the filter state,
    // exercising the full state-buffer overwrite path in `process`.
    #[case(192000, 48000, 160)]
    // Non-integer 160:147 upsampling (active state = 13 samples): chunk (63) > state.
    #[case(44100, 48000, 63)]
    // Non-integer 147:160 downsampling (active state = 14 samples): chunk (441) > state.
    #[case(48000, 44100, 441)]
    // 1:2 upsampling (active state = 13 samples): chunk (100) is longer than the filter state.
    #[case(48000, 96000, 100)]
    #[googletest::test]
    fn chunked_processing_matches_one_shot(
        #[case] source_rate: i32,
        #[case] destination_rate: i32,
        #[case] chunk_size: usize,
    ) {
        let input_length = 4410;
        let input = generate_sine_wave(TONE_FREQUENCY_HZ, source_rate, input_length);
        let mut one_shot = Resampler::new(source_rate, destination_rate, NUM_MONO_CHANNELS);
        let mut one_shot_output =
            AudioBuffer::new(NUM_MONO_CHANNELS, one_shot.get_next_output_length(input_length));
        let mut chunked = Resampler::new(source_rate, destination_rate, NUM_MONO_CHANNELS);
        let mut chunked_output = Vec::new();

        // Resample the entire input in a single pass as the reference output.
        one_shot.process(&input, &mut one_shot_output);
        // Resample the same input incrementally in `chunk_size` blocks, concatenating each block's
        // output into `chunked_output`.
        let mut offset = 0;
        while offset < input_length {
            let this_chunk = chunk_size.min(input_length - offset);
            let mut chunk = AudioBuffer::new(NUM_MONO_CHANNELS, this_chunk);
            chunk
                .channel_mut(0)
                .as_mut_slice()
                .copy_from_slice(&input.channel(0).as_slice()[offset..offset + this_chunk]);
            let mut chunk_output =
                AudioBuffer::new(NUM_MONO_CHANNELS, chunked.get_next_output_length(this_chunk));
            chunked.process(&chunk, &mut chunk_output);
            chunked_output.extend_from_slice(chunk_output.channel(0).as_slice());
            offset += this_chunk;
        }

        // The concatenated chunked output must match the one-shot output sample-for-sample.
        assert_eq!(one_shot_output.num_frames(), chunked_output.len());
        for (i, &actual) in chunked_output.iter().enumerate() {
            expect_that!(actual, near(one_shot_output[0][i], EPSILON_FLOAT));
        }
    }

    #[gtest]
    fn new_with_identity_sample_rates_retains_zero_capacity_buffers() {
        let resampler = Resampler::new(48000, 48000, 16);

        expect_that!(resampler.state.num_channels(), eq(0));
        expect_that!(resampler.state.num_frames(), eq(0));
        expect_true!(resampler.transposed_filter_coeffs.is_empty());
    }

    #[gtest]
    fn new_with_non_identity_rates_allocates_exact_filter_and_state_dimensions() {
        let resampler = Resampler::new(48000, 44100, 16);

        expect_that!(resampler.source_frequency(), eq(48000));
        expect_that!(resampler.destination_frequency(), eq(44100));
        expect_that!(resampler.state.num_channels(), eq(16));
        expect_that!(resampler.state.num_frames(), eq(14));
        expect_that!(resampler.transposed_filter_coeffs.len(), eq(2205));
    }

    #[gtest]
    fn set_num_channels_preserves_existing_history_and_zero_initializes_new_channels() {
        let mut resampler = Resampler::new(48000, 44100, 4);
        let mut input = AudioBuffer::new(4, 32);
        input.copy_from_2d(&[vec![1.0; 32], vec![2.0; 32], vec![3.0; 32], vec![4.0; 32]]);
        let mut output = AudioBuffer::new(4, resampler.get_next_output_length(32));
        resampler.process(&input, &mut output);

        resampler.set_num_channels(2);
        resampler.set_num_channels(6);

        expect_that!(resampler.state.num_channels(), eq(6));
        expect_that!(resampler.state.num_frames(), eq(14));
        expect_that!(resampler.state.channel(0).as_slice(), eq(&[1.0; 14][..]));
        expect_that!(resampler.state.channel(1).as_slice(), eq(&[2.0; 14][..]));
        for ch in 2..6 {
            expect_that!(resampler.state.channel(ch).as_slice(), eq(&[0.0; 14][..]));
        }
    }

    #[gtest]
    fn set_num_channels_on_identity_resampler_retains_zero_capacity_state() {
        let mut resampler = Resampler::new(48000, 48000, 2);

        resampler.set_num_channels(16);

        expect_that!(resampler.state.num_channels(), eq(0));
        expect_that!(resampler.state.num_frames(), eq(0));
        expect_true!(resampler.transposed_filter_coeffs.is_empty());
    }

    #[gtest]
    #[should_panic(expected = "Unsupported sample rate conversion")]
    fn new_panics_on_unsupported_sample_rate_ratio() {
        let _ = Resampler::new(44100, 44101, 1);
    }

    #[gtest]
    fn multi_channel_chunked_process_matches_independent_mono_and_zeros_trailing_frame() {
        let num_channels = 6;
        let total_frames = 320;
        let chunk_sizes = [8, 12, 100, 200];
        let mut multi_input = AudioBuffer::new(num_channels, total_frames);
        for ch in 0..num_channels {
            let freq = 400.0 + (ch as f32) * 350.0;
            let mono = generate_sine_wave(freq, 48000, total_frames);
            multi_input.channel_mut(ch).as_mut_slice().copy_from_slice(mono.channel(0).as_slice());
        }
        let mut multi_chunks = Vec::with_capacity(chunk_sizes.len());
        let mut mono_chunks: Vec<Vec<AudioBuffer>> = Vec::with_capacity(chunk_sizes.len());
        let mut offset = 0;
        for &chunk_len in &chunk_sizes {
            let mut multi_chunk = AudioBuffer::new(num_channels, chunk_len);
            let mut per_ch_chunks = Vec::with_capacity(num_channels);
            for ch in 0..num_channels {
                let slice = &multi_input.channel(ch).as_slice()[offset..offset + chunk_len];
                multi_chunk.channel_mut(ch).as_mut_slice().copy_from_slice(slice);
                let mut mono_chunk = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_len);
                mono_chunk.channel_mut(0).as_mut_slice().copy_from_slice(slice);
                per_ch_chunks.push(mono_chunk);
            }
            multi_chunks.push(multi_chunk);
            mono_chunks.push(per_ch_chunks);
            offset += chunk_len;
        }
        let mut multi = Resampler::new(48000, 44100, num_channels);
        let mut mono_resamplers: Vec<Resampler> =
            (0..num_channels).map(|_| Resampler::new(48000, 44100, NUM_MONO_CHANNELS)).collect();
        let mut multi_outs = Vec::with_capacity(chunk_sizes.len());
        let mut mono_outs: Vec<Vec<AudioBuffer>> = Vec::with_capacity(chunk_sizes.len());
        let mut next_lens = Vec::with_capacity(chunk_sizes.len());

        for (chunk_idx, &chunk_len) in chunk_sizes.iter().enumerate() {
            let next_len = multi.get_next_output_length(chunk_len);
            let max_len = multi.get_max_output_length(chunk_len);
            // Size outputs to `max_len` with sentinels so any trailing frame must be zeroed.
            let mut multi_out = AudioBuffer::new(num_channels, max_len);
            multi_out.fill(99.0);
            multi.process(&multi_chunks[chunk_idx], &mut multi_out);

            let mut per_ch_outs = Vec::with_capacity(num_channels);
            for (ch, mono_r) in mono_resamplers.iter_mut().enumerate() {
                let mut mono_out = AudioBuffer::new(NUM_MONO_CHANNELS, max_len);
                mono_out.fill(-77.0);
                mono_r.process(&mono_chunks[chunk_idx][ch], &mut mono_out);
                per_ch_outs.push(mono_out);
            }
            next_lens.push(next_len);
            multi_outs.push(multi_out);
            mono_outs.push(per_ch_outs);
        }

        for chunk_idx in 0..chunk_sizes.len() {
            let next_len = next_lens[chunk_idx];
            for ch in 0..num_channels {
                expect_that!(
                    multi_outs[chunk_idx].channel(ch).as_slice(),
                    eq(mono_outs[chunk_idx][ch].channel(0).as_slice())
                );
                for &trailing in &multi_outs[chunk_idx].channel(ch).as_slice()[next_len..] {
                    expect_that!(trailing, eq(0.0));
                }
            }
        }
    }

    #[gtest]
    fn process_handles_zero_length_input_without_corrupting_state_and_zeros_trailing_frame() {
        let num_channels = 2;
        let first_len = 64;
        let second_len = 96;
        let mut first_chunk = AudioBuffer::new(num_channels, first_len);
        let mut second_chunk = AudioBuffer::new(num_channels, second_len);
        for ch in 0..num_channels {
            let sine =
                generate_sine_wave(500.0 + (ch as f32) * 300.0, 48000, first_len + second_len);
            first_chunk
                .channel_mut(ch)
                .as_mut_slice()
                .copy_from_slice(&sine.channel(0).as_slice()[..first_len]);
            second_chunk
                .channel_mut(ch)
                .as_mut_slice()
                .copy_from_slice(&sine.channel(0).as_slice()[first_len..]);
        }
        let empty_input = AudioBuffer::new(num_channels, 0);
        let mut resampler = Resampler::new(48000, 44100, num_channels);
        let mut reference = Resampler::new(48000, 44100, num_channels);
        let mut first_out =
            AudioBuffer::new(num_channels, resampler.get_next_output_length(first_len));
        let mut ref_first_out =
            AudioBuffer::new(num_channels, reference.get_next_output_length(first_len));
        let empty_next_len = resampler.get_next_output_length(0);
        let empty_max_len = resampler.get_max_output_length(0);
        let mut empty_exact_out = AudioBuffer::new(num_channels, empty_next_len);
        let mut empty_max_out = AudioBuffer::new(num_channels, empty_max_len);
        empty_max_out.fill(42.0);
        let mut second_out = AudioBuffer::new(num_channels, 0);
        let mut ref_second_out = AudioBuffer::new(num_channels, 0);

        resampler.process(&first_chunk, &mut first_out);
        resampler.process(&empty_input, &mut empty_exact_out);
        resampler.process(&empty_input, &mut empty_max_out);
        second_out.resize(num_channels, resampler.get_next_output_length(second_len));
        resampler.process(&second_chunk, &mut second_out);

        reference.process(&first_chunk, &mut ref_first_out);
        ref_second_out.resize(num_channels, reference.get_next_output_length(second_len));
        reference.process(&second_chunk, &mut ref_second_out);

        expect_that!(empty_next_len, eq(0));
        expect_that!(empty_max_len, eq(1));
        for ch in 0..num_channels {
            expect_that!(empty_max_out.channel(ch).as_slice(), eq(&[0.0][..]));
            expect_that!(
                first_out.channel(ch).as_slice(),
                eq(ref_first_out.channel(ch).as_slice())
            );
            expect_that!(
                second_out.channel(ch).as_slice(),
                eq(ref_second_out.channel(ch).as_slice())
            );
        }
    }

    #[gtest]
    fn process_enables_pre_disabled_output_channels_and_zeros_trailing_frame() {
        let num_channels = 3;
        // 160 frames at 48000 -> 44100 produces exactly 147 samples with a max length of 148,
        // guaranteeing one trailing unused frame on the initial call.
        let input_len = 160;
        let mut input = AudioBuffer::new(num_channels, input_len);
        for ch in 0..num_channels {
            let sine = generate_sine_wave(300.0 + (ch as f32) * 250.0, 48000, input_len);
            input.channel_mut(ch).as_mut_slice().copy_from_slice(sine.channel(0).as_slice());
        }
        let mut resampler = Resampler::new(48000, 44100, num_channels);
        let mut reference = Resampler::new(48000, 44100, num_channels);
        let next_len = resampler.get_next_output_length(input_len);
        let max_len = resampler.get_max_output_length(input_len);
        let mut output = AudioBuffer::new(num_channels, max_len);
        output.fill(88.0);
        output.set_channel_enabled(0, false);
        output.set_channel_enabled(2, false);
        let mut expected = AudioBuffer::new(num_channels, max_len);
        expected.fill(-55.0);

        resampler.process(&input, &mut output);
        reference.process(&input, &mut expected);

        expect_that!(next_len, eq(147));
        expect_that!(max_len, eq(148));
        for ch in 0..num_channels {
            expect_true!(output.is_channel_enabled(ch));
            expect_that!(output.channel(ch).as_slice(), eq(expected.channel(ch).as_slice()));
            expect_that!(output.channel(ch).as_slice()[next_len], eq(0.0));
        }
    }

    #[gtest]
    fn identity_process_enables_pre_disabled_output_channels() {
        let num_channels = 2;
        let input_len = 32;
        let mut input = AudioBuffer::new(num_channels, input_len);
        input.copy_from_2d(&[vec![0.25; input_len], vec![-0.75; input_len]]);
        let mut resampler = Resampler::new(48000, 48000, num_channels);
        let mut output = AudioBuffer::new(num_channels, input_len);
        output.fill(99.0);
        output.set_channel_enabled(0, false);
        output.set_channel_enabled(1, false);

        resampler.process(&input, &mut output);

        for ch in 0..num_channels {
            expect_true!(output.is_channel_enabled(ch));
            expect_that!(output.channel(ch).as_slice(), eq(input.channel(ch).as_slice()));
        }
    }
}
