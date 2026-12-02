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

//! Stereo partitioned FFT overlap-add FIR (finite impulse response) convolution filter.
//!
//! Breaks up long binaural FIR filter kernels into fixed-size frequency-domain partitions so
//! convolution runs with single-block latency.

use super::dsp_utils::{
    ceil_to_multiple_of_frames_per_buffer, freq_domain_stereo_convolution_accumulate,
};
use super::fft_manager::FftManager;
use crate::common::audio_buffer::{AudioBuffer, ChannelView, ChannelViewMut};
use crate::renderer::obr::common::constants::NUM_MONO_CHANNELS;

/// Stereo overlap-add partitioned FFT convolving filter.
///
/// Convolves a single frequency-domain input stream against a pair of time-domain FIR filter
/// **kernels** (the left- and right-ear impulse responses, such as spherical-harmonic HRIRs) while
/// sharing one frequency-domain input delay line across both ears.
///
/// To keep processing latency equal to one input block (`frames_per_buffer`) even for long
/// impulse responses, each kernel is split into consecutive `frames_per_buffer`-sample segments
/// called **partitions** (`P = ceil(kernel_len / frames_per_buffer)`). Each partition is
/// zero-padded, pre-scaled by `1 / fft_size`, and transformed into an `fft_size`-point spectrum at
/// construction. On every block, the filter stores the incoming input spectrum in a `P`-slot
/// circular delay line and accumulates the pointwise complex products of the `P` most recent input
/// blocks with the corresponding `P` left and right kernel partitions.
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionedFftFilter {
    /// Number of points in the FFT (double the next power-of-two of `frames_per_buffer`),
    /// defining the length of each frequency-domain spectrum.
    fft_size: usize,
    /// Number of partitions (`ceil(kernel_len / frames_per_buffer)`) convolved per block.
    num_partitions: usize,
    /// Frequency-domain spectra for each partition of the Left-ear kernel, pre-scaled by
    /// `1.0 / fft_size`.
    kernel_l_freq_partitions: AudioBuffer,
    /// Frequency-domain spectra for each partition of the Right-ear kernel, pre-scaled by
    /// `1.0 / fft_size`.
    kernel_r_freq_partitions: AudioBuffer,
    /// Ring-buffer index into `input_freq_history` pointing to the slot for the next input block.
    curr_front_buffer: usize,
    /// Circular history buffer storing the frequency-domain spectra of the last `num_partitions`
    /// input blocks, shared across both ears.
    input_freq_history: AudioBuffer,
}

impl PartitionedFftFilter {
    /// Constructs a fixed-size stereo filter from the Left- and Right-ear time-domain kernels.
    ///
    /// # Parameters
    /// * `kernel_l` - Left-ear time-domain FIR impulse response (must be non-empty).
    /// * `kernel_r` - Right-ear time-domain FIR impulse response (must match `kernel_l.size()`).
    /// * `frames_per_buffer` - Number of time-domain samples per input block (must be in
    ///   `1..=fft_size / 2`).
    /// * `fft_manager` - FFT manager providing the configured `fft_size` and forward transforms.
    pub fn new(
        kernel_l: &ChannelView<'_>,
        kernel_r: &ChannelView<'_>,
        frames_per_buffer: usize,
        fft_manager: &mut FftManager,
    ) -> Self {
        let fft_size = fft_manager.get_fft_size();
        assert!(frames_per_buffer > 0 && frames_per_buffer <= fft_size / 2);
        assert!(kernel_l.size() > 0);
        assert_eq!(kernel_l.size(), kernel_r.size());

        let filter_size = ceil_to_multiple_of_frames_per_buffer(kernel_l.size(), frames_per_buffer);
        let num_partitions = filter_size / frames_per_buffer;
        let mut temp_kernel_chunk_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, frames_per_buffer);
        let mut kernel_l_freq_partitions = AudioBuffer::new(num_partitions, fft_size);
        let mut kernel_r_freq_partitions = AudioBuffer::new(num_partitions, fft_size);

        Self::transform_kernel_into_freq_buffer(
            kernel_l,
            frames_per_buffer,
            fft_size,
            num_partitions,
            &mut temp_kernel_chunk_buffer,
            &mut kernel_l_freq_partitions,
            fft_manager,
        );
        Self::transform_kernel_into_freq_buffer(
            kernel_r,
            frames_per_buffer,
            fft_size,
            num_partitions,
            &mut temp_kernel_chunk_buffer,
            &mut kernel_r_freq_partitions,
            fft_manager,
        );

        // `AudioBuffer::new` zero-initializes its backing storage, so no `.clear()` pass is needed.
        Self {
            fft_size,
            num_partitions,
            kernel_l_freq_partitions,
            kernel_r_freq_partitions,
            curr_front_buffer: 0,
            input_freq_history: AudioBuffer::new(num_partitions, fft_size),
        }
    }

    /// Performs fused stereo frequency-domain partitioned convolution of `input` against both Left
    /// and Right ear filter kernels, accumulating the results into `accumulator_l` and
    /// `accumulator_r`.
    ///
    /// Inserts `input` once into the shared circular frequency-domain delay line and reads each
    /// historical input partition once to accumulate both ears simultaneously. Does not perform
    /// IFFT or overlap-add.
    ///
    /// # Parameters
    /// * `input` - Frequency-domain input spectrum (`fft_size` samples long).
    /// * `accumulator_l` - Left-ear frequency-domain accumulator (`fft_size` samples long).
    /// * `accumulator_r` - Right-ear frequency-domain accumulator (`fft_size` samples long).
    pub fn filter_and_accumulate(
        &mut self,
        input: &ChannelView<'_>,
        accumulator_l: &mut ChannelViewMut<'_>,
        accumulator_r: &mut ChannelViewMut<'_>,
    ) {
        assert_eq!(input.size(), self.fft_size);
        assert_eq!(accumulator_l.size(), self.fft_size);
        assert_eq!(accumulator_r.size(), self.fft_size);
        {
            let mut dest = self.input_freq_history.channel_mut(self.curr_front_buffer);
            dest.as_mut_slice().copy_from_slice(input.as_slice());
        }

        let acc_l_slice = accumulator_l.as_mut_slice();
        let acc_r_slice = accumulator_r.as_mut_slice();
        // Split the circular delay-line traversal into two contiguous index ranges
        // (`curr_front_buffer..num_partitions` and `0..curr_front_buffer`) to avoid integer
        // modulo division on every partition iteration.
        let first_part_len = self.num_partitions - self.curr_front_buffer;
        for i in 0..first_part_len {
            let src_in = self.input_freq_history.channel(self.curr_front_buffer + i);
            let kernel_l = self.kernel_l_freq_partitions.channel(i);
            let kernel_r = self.kernel_r_freq_partitions.channel(i);
            freq_domain_stereo_convolution_accumulate(
                src_in.as_slice(),
                kernel_l.as_slice(),
                kernel_r.as_slice(),
                acc_l_slice,
                acc_r_slice,
            );
        }
        for i in first_part_len..self.num_partitions {
            let src_in = self.input_freq_history.channel(i - first_part_len);
            let kernel_l = self.kernel_l_freq_partitions.channel(i);
            let kernel_r = self.kernel_r_freq_partitions.channel(i);
            freq_domain_stereo_convolution_accumulate(
                src_in.as_slice(),
                kernel_l.as_slice(),
                kernel_r.as_slice(),
                acc_l_slice,
                acc_r_slice,
            );
        }

        self.curr_front_buffer = if self.curr_front_buffer == 0 {
            self.num_partitions - 1
        } else {
            self.curr_front_buffer - 1
        };
    }

    /// Slices a time-domain `kernel` into `num_partitions` chunks, pre-scales each sample by
    /// `1.0 / fft_size` to absorb the inverse FFT normalization factor, and transforms each chunk
    /// into `out_freq_buffer`.
    fn transform_kernel_into_freq_buffer(
        kernel: &ChannelView<'_>,
        frames_per_buffer: usize,
        fft_size: usize,
        num_partitions: usize,
        temp_kernel_chunk_buffer: &mut AudioBuffer,
        out_freq_buffer: &mut AudioBuffer,
        fft_manager: &mut FftManager,
    ) {
        // Pre-scaling the kernel by `1.0 / fft_size` (an exact power of two) eliminates per-bin
        // scaling multiplications inside the real-time partition convolution loop while preserving
        // IEEE-754 mantissa precision.
        let scale = 1.0 / (fft_size as f32);
        let kernel_slice = kernel.as_slice();
        for partition in 0..num_partitions {
            assert!(partition * frames_per_buffer <= kernel.size());
            let offset = partition * frames_per_buffer;
            let num_frames_to_copy = (kernel.size() - offset).min(frames_per_buffer);

            {
                let mut padded = temp_kernel_chunk_buffer.channel_mut(0);
                let slice = padded.as_mut_slice();
                for (dst_sample, &src_sample) in slice[..num_frames_to_copy]
                    .iter_mut()
                    .zip(&kernel_slice[offset..offset + num_frames_to_copy])
                {
                    *dst_sample = src_sample * scale;
                }
                slice[num_frames_to_copy..frames_per_buffer].fill(0.0);
            }

            let src = temp_kernel_chunk_buffer.channel(0);
            let mut dst = out_freq_buffer.channel_mut(partition);
            fft_manager.freq_from_time_domain(&src, &mut dst);
        }
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {
    use super::*;
    use crate::renderer::obr::common::constants::NUM_STEREO_CHANNELS;
    use crate::renderer::obr::common::misc_math::next_pow_two;
    use googletest::prelude::*;

    const FFT_EPSILON: f32 = 1e-3;
    const BASE_FILTER_LENGTH: usize = 32;

    /// Test harness managing stereo frequency accumulation, IFFT, and overlap-add for unit
    /// testing `PartitionedFftFilter`.
    struct TestStereoFilterRunner {
        filter: PartitionedFftFilter,
        freq_accumulator_l: AudioBuffer,
        freq_accumulator_r: AudioBuffer,
        filtered_time_buffers_l: AudioBuffer,
        filtered_time_buffers_r: AudioBuffer,
        temp_zeropad_buffer: AudioBuffer,
        buffer_selector: usize,
        chunk_size: usize,
        frames_per_buffer: usize,
    }

    impl TestStereoFilterRunner {
        fn new(filter: PartitionedFftFilter, frames_per_buffer: usize) -> Self {
            let fft_size = filter.fft_size;
            let chunk_size = fft_size / 2;
            Self {
                filter,
                freq_accumulator_l: AudioBuffer::new(NUM_MONO_CHANNELS, fft_size),
                freq_accumulator_r: AudioBuffer::new(NUM_MONO_CHANNELS, fft_size),
                filtered_time_buffers_l: AudioBuffer::new(NUM_STEREO_CHANNELS, fft_size),
                filtered_time_buffers_r: AudioBuffer::new(NUM_STEREO_CHANNELS, fft_size),
                temp_zeropad_buffer: AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size),
                buffer_selector: 0,
                chunk_size,
                frames_per_buffer,
            }
        }

        fn overlap_add(
            time_buffers: &AudioBuffer,
            curr_buffer: usize,
            prev_buffer: usize,
            frames_per_buffer: usize,
            chunk_size: usize,
            temp_zeropad_buffer: &mut AudioBuffer,
            output: &mut ChannelViewMut<'_>,
        ) {
            let curr = time_buffers.channel(curr_buffer);
            let prev = time_buffers.channel(prev_buffer);
            let curr_slice = curr.as_slice();
            let prev_slice = prev.as_slice();

            if frames_per_buffer == chunk_size {
                let out_slice = output.as_mut_slice();
                for ((out, &c), &p) in out_slice[..chunk_size]
                    .iter_mut()
                    .zip(curr_slice.iter())
                    .zip(prev_slice[chunk_size..].iter())
                {
                    *out = c + p;
                }
            } else {
                let mut temp_ch = temp_zeropad_buffer.channel_mut(0);
                let temp_slice = temp_ch.as_mut_slice();
                for ((temp, &c), &p) in temp_slice[..frames_per_buffer]
                    .iter_mut()
                    .zip(curr_slice.iter())
                    .zip(prev_slice[frames_per_buffer..].iter())
                {
                    *temp = c + p;
                }
                output.as_mut_slice().copy_from_slice(&temp_slice[..frames_per_buffer]);
            }
        }

        fn filter_and_get_output(
            &mut self,
            input: &ChannelView<'_>,
            fft_manager: &mut FftManager,
            output_l: &mut ChannelViewMut<'_>,
            output_r: &mut ChannelViewMut<'_>,
        ) {
            self.freq_accumulator_l.clear();
            self.freq_accumulator_r.clear();
            let mut acc_l = self.freq_accumulator_l.channel_mut(0);
            let mut acc_r = self.freq_accumulator_r.channel_mut(0);
            self.filter.filter_and_accumulate(input, &mut acc_l, &mut acc_r);

            self.buffer_selector = (self.buffer_selector + 1) % NUM_STEREO_CHANNELS;
            let acc_l_src = self.freq_accumulator_l.channel(0);
            let mut time_l_dst = self.filtered_time_buffers_l.channel_mut(self.buffer_selector);
            fft_manager.time_from_freq_domain(&acc_l_src, &mut time_l_dst);
            let acc_r_src = self.freq_accumulator_r.channel(0);
            let mut time_r_dst = self.filtered_time_buffers_r.channel_mut(self.buffer_selector);
            fft_manager.time_from_freq_domain(&acc_r_src, &mut time_r_dst);

            let curr_buffer = self.buffer_selector;
            let prev_buffer = (self.buffer_selector + 1) % NUM_STEREO_CHANNELS;
            Self::overlap_add(
                &self.filtered_time_buffers_l,
                curr_buffer,
                prev_buffer,
                self.frames_per_buffer,
                self.chunk_size,
                &mut self.temp_zeropad_buffer,
                output_l,
            );
            Self::overlap_add(
                &self.filtered_time_buffers_r,
                curr_buffer,
                prev_buffer,
                self.frames_per_buffer,
                self.chunk_size,
                &mut self.temp_zeropad_buffer,
                output_r,
            );
        }
    }

    // ===== Helper Functions for Tests =====

    fn generate_dirac_impulse_filter(delay_samples: usize, output: &mut [f32]) {
        output.fill(0.0);
        if delay_samples < output.len() {
            output[delay_samples] = 1.0;
        }
    }

    fn generate_increasing_signal(output: &mut [f32]) {
        let len_f32 = output.len() as f32;
        for (i, out) in output.iter_mut().enumerate() {
            *out = (i as f32) / len_f32 * 2.0 - 1.0;
        }
    }

    fn generate_saw_tooth_signal(tooth_length_samples: usize, output: &mut [f32]) {
        assert!(tooth_length_samples > 0);
        let tooth_length_f32 = tooth_length_samples as f32;
        for (i, out) in output.iter_mut().enumerate() {
            *out = ((i % tooth_length_samples) as f32) / tooth_length_f32 * 2.0 - 1.0;
        }
    }

    // ===== Test Cases =====

    /// Verifies that `filter_and_accumulate` adds onto existing left and right accumulators rather
    /// than overwriting them.
    #[gtest]
    fn filter_and_accumulate_accumulates_onto_existing_accumulators() {
        let buffer_size = 16;
        let mut fft_manager = FftManager::new(buffer_size);
        let fft_size = fft_manager.get_fft_size();
        let mut kernel_l = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_size);
        let mut kernel_r = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_size);
        kernel_l.channel_mut(0).as_mut_slice()[0] = 1.0;
        kernel_r.channel_mut(0).as_mut_slice()[0] = -2.0;
        let mut filter = PartitionedFftFilter::new(
            &kernel_l.channel(0),
            &kernel_r.channel(0),
            buffer_size,
            &mut fft_manager,
        );
        let mut input_time = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_size);
        input_time.channel_mut(0).as_mut_slice()[0] = 2.0;
        let mut input_freq = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        fft_manager.freq_from_time_domain(&input_time.channel(0), &mut input_freq.channel_mut(0));
        let mut acc_l_baseline = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut acc_r_baseline = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let initial_offset_l = 7.5;
        let initial_offset_r = -3.25;
        let mut acc_l_with_initial = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut acc_r_with_initial = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        acc_l_with_initial.channel_mut(0).as_mut_slice().fill(initial_offset_l);
        acc_r_with_initial.channel_mut(0).as_mut_slice().fill(initial_offset_r);

        filter.filter_and_accumulate(
            &input_freq.channel(0),
            &mut acc_l_baseline.channel_mut(0),
            &mut acc_r_baseline.channel_mut(0),
        );
        filter.filter_and_accumulate(
            &input_freq.channel(0),
            &mut acc_l_with_initial.channel_mut(0),
            &mut acc_r_with_initial.channel_mut(0),
        );

        for (&base, &with_init) in acc_l_baseline
            .channel(0)
            .as_slice()
            .iter()
            .zip(acc_l_with_initial.channel(0).as_slice())
        {
            expect_that!(with_init, near(base + initial_offset_l, FFT_EPSILON));
        }
        for (&base, &with_init) in acc_r_baseline
            .channel(0)
            .as_slice()
            .iter()
            .zip(acc_r_with_initial.channel(0).as_slice())
        {
            expect_that!(with_init, near(base + initial_offset_r, FFT_EPSILON));
        }
    }

    /// Verifies that the filter handles various non-power-of-two buffer and filter lengths.
    #[gtest]
    fn filter_with_non_pow2_buffer_and_filter_lengths_produces_expected_gain_ramp() {
        let min_non_pow_two = 13;
        let max_non_pow_two = 41;
        let mut buffer_length = min_non_pow_two;

        while buffer_length <= max_non_pow_two {
            let mut filter_length = BASE_FILTER_LENGTH;
            while filter_length <= 3 * BASE_FILTER_LENGTH {
                let mut kernel_l = AudioBuffer::new(NUM_MONO_CHANNELS, filter_length);
                let mut kernel_r = AudioBuffer::new(NUM_MONO_CHANNELS, filter_length);
                generate_increasing_signal(kernel_l.channel_mut(0).as_mut_slice());
                for i in 0..filter_length {
                    let val =
                        (kernel_l.channel(0).as_slice()[i] + 1.0) * (filter_length as f32) / 8.0;
                    kernel_l.channel_mut(0).as_mut_slice()[i] = val;
                    kernel_r.channel_mut(0).as_mut_slice()[i] = -0.5 * val;
                }
                let mut fft_manager = FftManager::new(buffer_length);
                let filter = PartitionedFftFilter::new(
                    &kernel_l.channel(0),
                    &kernel_r.channel(0),
                    buffer_length,
                    &mut fft_manager,
                );
                let mut runner = TestStereoFilterRunner::new(filter, buffer_length);
                let mut signal_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_length);
                generate_dirac_impulse_filter(0, signal_buffer.channel_mut(0).as_mut_slice());
                let mut output_l = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_length);
                let mut output_r = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_length);
                let mut freq_domain_buffer =
                    AudioBuffer::new(NUM_MONO_CHANNELS, next_pow_two(buffer_length) * 2);
                fft_manager.freq_from_time_domain(
                    &signal_buffer.channel(0),
                    &mut freq_domain_buffer.channel_mut(0),
                );
                let mut output_signal_l = Vec::new();
                let mut output_signal_r = Vec::new();

                runner.filter_and_get_output(
                    &freq_domain_buffer.channel(0),
                    &mut fft_manager,
                    &mut output_l.channel_mut(0),
                    &mut output_r.channel_mut(0),
                );
                output_signal_l.extend_from_slice(output_l.channel(0).as_slice());
                output_signal_r.extend_from_slice(output_r.channel(0).as_slice());
                while output_signal_l.len() < kernel_l.num_frames() {
                    freq_domain_buffer.clear();
                    output_l.clear();
                    output_r.clear();
                    runner.filter_and_get_output(
                        &freq_domain_buffer.channel(0),
                        &mut fft_manager,
                        &mut output_l.channel_mut(0),
                        &mut output_r.channel_mut(0),
                    );
                    output_signal_l.extend_from_slice(output_l.channel(0).as_slice());
                    output_signal_r.extend_from_slice(output_r.channel(0).as_slice());
                }

                for i in 0..kernel_l.num_frames() {
                    expect_that!(output_signal_l[i], near(kernel_l.channel(0).as_slice()[i], 4e-5));
                    expect_that!(output_signal_r[i], near(kernel_r.channel(0).as_slice()[i], 4e-5));
                }
                filter_length += BASE_FILTER_LENGTH;
            }
            buffer_length += 2;
        }
    }

    /// Verifies exact filtering output with a non-power-of-two buffer size (15).
    #[gtest]
    fn filter_with_non_pow2_buffer_size_matches_ideal_output() {
        let buffer_size = 15;
        let kernel =
            vec![1.0, 3.0, 0.0, 2.0, 5.0, 1.0, 3.0, 2.0, 0.0, 4.0, 1.0, 3.0, 0.0, 2.0, 1.0, 2.0];
        let signal =
            vec![2.0, 3.0, 3.0, 4.0, 0.0, 0.0, 2.0, 1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 0.0, 2.0];
        let ideal_output = vec![
            2.0, 9.0, 12.0, 17.0, 28.0, 23.0, 34.0, 43.0, 24.0, 37.0, 40.0, 43.0, 57.0, 49.0, 50.0,
            57.0, 65.0, 57.0, 60.0, 61.0, 47.0, 74.0, 59.0, 55.0, 48.0, 62.0, 51.0, 69.0, 51.0,
            54.0, 55.0, 56.0, 45.0, 43.0, 33.0, 24.0, 40.0, 16.0, 31.0, 11.0, 22.0, 8.0, 12.0, 2.0,
            4.0,
        ];
        let mut kernel_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, kernel.len());
        kernel_buffer.channel_mut(0).as_mut_slice().copy_from_slice(&kernel);
        let mut signal_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, signal.len());
        signal_buffer.channel_mut(0).as_mut_slice().copy_from_slice(&signal);
        let mut output_l = AudioBuffer::new(NUM_MONO_CHANNELS, signal.len());
        let mut output_r = AudioBuffer::new(NUM_MONO_CHANNELS, signal.len());
        let mut output_signal_l = Vec::with_capacity(kernel.len() + signal.len() * 3);
        let mut output_signal_r = Vec::with_capacity(kernel.len() + signal.len() * 3);
        let mut fft_manager = FftManager::new(buffer_size);
        let filter = PartitionedFftFilter::new(
            &kernel_buffer.channel(0),
            &kernel_buffer.channel(0),
            buffer_size,
            &mut fft_manager,
        );
        let mut runner = TestStereoFilterRunner::new(filter, buffer_size);
        let mut freq_domain_buffer = AudioBuffer::new(1, next_pow_two(buffer_size) * 2);

        fft_manager.freq_from_time_domain(
            &signal_buffer.channel(0),
            &mut freq_domain_buffer.channel_mut(0),
        );
        runner.filter_and_get_output(
            &freq_domain_buffer.channel(0),
            &mut fft_manager,
            &mut output_l.channel_mut(0),
            &mut output_r.channel_mut(0),
        );
        output_signal_l.extend_from_slice(output_l.channel(0).as_slice());
        output_signal_r.extend_from_slice(output_r.channel(0).as_slice());

        runner.filter_and_get_output(
            &freq_domain_buffer.channel(0),
            &mut fft_manager,
            &mut output_l.channel_mut(0),
            &mut output_r.channel_mut(0),
        );
        output_signal_l.extend_from_slice(output_l.channel(0).as_slice());
        output_signal_r.extend_from_slice(output_r.channel(0).as_slice());

        signal_buffer.clear();
        fft_manager.freq_from_time_domain(
            &signal_buffer.channel(0),
            &mut freq_domain_buffer.channel_mut(0),
        );
        runner.filter_and_get_output(
            &freq_domain_buffer.channel(0),
            &mut fft_manager,
            &mut output_l.channel_mut(0),
            &mut output_r.channel_mut(0),
        );
        output_signal_l.extend_from_slice(output_l.channel(0).as_slice());
        output_signal_r.extend_from_slice(output_r.channel(0).as_slice());

        for (sample, &expected) in ideal_output.iter().enumerate() {
            expect_that!(output_signal_l[sample], near(expected, FFT_EPSILON));
            expect_that!(output_signal_r[sample], near(expected, FFT_EPSILON));
        }
    }

    /// Verifies that the filter output is invariant across different internal FFT/partition sizes.
    #[gtest]
    fn filter_with_different_partition_sizes_produces_identical_output() {
        let fft_sizes = [32, 64, 128];
        let max_fft_size = fft_sizes[fft_sizes.len() - 1];
        let mut kernel_l = AudioBuffer::new(NUM_MONO_CHANNELS, max_fft_size);
        let mut kernel_r = AudioBuffer::new(NUM_MONO_CHANNELS, max_fft_size);
        let mut signal_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, max_fft_size);
        for i in 0..max_fft_size {
            kernel_l.channel_mut(0).as_mut_slice()[i] = ((i as i32) % 13 - 7) as f32;
            kernel_r.channel_mut(0).as_mut_slice()[i] = ((i as i32) % 11 - 5) as f32;
            signal_buffer.channel_mut(0).as_mut_slice()[i] = ((i as i32) % 17 - 9) as f32;
        }
        let mut output_signal_l = vec![Vec::new(); fft_sizes.len()];
        let mut output_signal_r = vec![Vec::new(); fft_sizes.len()];

        for (fft_idx, &current_fft_size) in fft_sizes.iter().enumerate() {
            let chunk_size = current_fft_size / 2;
            let mut fft_manager = FftManager::new(chunk_size);
            let filter = PartitionedFftFilter::new(
                &kernel_l.channel(0),
                &kernel_r.channel(0),
                chunk_size,
                &mut fft_manager,
            );
            let mut runner = TestStereoFilterRunner::new(filter, chunk_size);
            let mut output_chunk_l = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size);
            let mut output_chunk_r = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size);
            let mut freq_domain_buffer = AudioBuffer::new(1, current_fft_size);

            for chunk in 0..(max_fft_size / chunk_size) {
                let mut signal_block = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size);
                let src_slice = &signal_buffer.channel(0).as_slice()
                    [(chunk * chunk_size)..(chunk * chunk_size + chunk_size)];
                signal_block.channel_mut(0).as_mut_slice().copy_from_slice(src_slice);

                fft_manager.freq_from_time_domain(
                    &signal_block.channel(0),
                    &mut freq_domain_buffer.channel_mut(0),
                );
                runner.filter_and_get_output(
                    &freq_domain_buffer.channel(0),
                    &mut fft_manager,
                    &mut output_chunk_l.channel_mut(0),
                    &mut output_chunk_r.channel_mut(0),
                );
                output_signal_l[fft_idx].extend_from_slice(output_chunk_l.channel(0).as_slice());
                output_signal_r[fft_idx].extend_from_slice(output_chunk_r.channel(0).as_slice());
            }
        }

        for i in 1..fft_sizes.len() {
            for (&s0, &si) in output_signal_l[0].iter().zip(&output_signal_l[i]) {
                expect_that!(s0, near(si, FFT_EPSILON));
            }
            for (&s0, &si) in output_signal_r[0].iter().zip(&output_signal_r[i]) {
                expect_that!(s0, near(si, FFT_EPSILON));
            }
        }
    }

    /// Verifies exact filtering output with standard power-of-two sizes.
    #[gtest]
    fn filter_with_standard_pow2_size_matches_ideal_output() {
        let buffer_size = 32;
        let kernel = vec![
            1.0, 3.0, 0.0, 2.0, 5.0, 1.0, 3.0, 2.0, 0.0, 4.0, 1.0, 3.0, 0.0, 2.0, 1.0, 2.0, 2.0,
            1.0, 0.0, 3.0, 5.0, 2.0, 3.0, 0.0, 1.0, 4.0, 2.0, 0.0, 1.0, 0.0, 2.0, 1.0,
        ];
        let signal = vec![
            2.0, 1.0, 3.0, 3.0, 2.0, 4.0, 2.0, 1.0, 3.0, 4.0, 5.0, 3.0, 2.0, 2.0, 5.0, 4.0, 5.0,
            3.0, 3.0, 4.0, 0.0, 0.0, 2.0, 1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 0.0, 2.0, 1.0,
        ];
        let ideal = vec![
            2.0, 7.0, 6.0, 16.0, 23.0, 23.0, 42.0, 36.0, 38.0, 62.0, 51.0, 66.0, 67.0, 72.0, 88.0,
            90.0, 90.0, 95.0, 104.0, 118.0, 127.0, 113.0, 123.0, 131.0, 116.0, 144.0, 119.0, 126.0,
            138.0, 138.0, 153.0, 142.0, 130.0, 125.0, 137.0, 142.0, 121.0, 113.0, 99.0, 112.0,
            84.0, 89.0, 68.0, 66.0, 74.0, 54.0, 54.0, 59.0, 53.0, 42.0, 42.0, 26.0, 32.0, 28.0,
            18.0, 15.0, 19.0, 9.0, 12.0, 5.0, 4.0, 4.0, 1.0,
        ];
        let mut kernel_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, kernel.len());
        kernel_buffer.channel_mut(0).as_mut_slice().copy_from_slice(&kernel);
        let mut signal_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, signal.len());
        signal_buffer.channel_mut(0).as_mut_slice().copy_from_slice(&signal);
        let mut output_l = AudioBuffer::new(NUM_MONO_CHANNELS, kernel.len());
        let mut output_r = AudioBuffer::new(NUM_MONO_CHANNELS, kernel.len());
        let mut output_signal_l = Vec::with_capacity(kernel.len() + signal.len());
        let mut output_signal_r = Vec::with_capacity(kernel.len() + signal.len());
        let mut fft_manager = FftManager::new(buffer_size);
        let filter = PartitionedFftFilter::new(
            &kernel_buffer.channel(0),
            &kernel_buffer.channel(0),
            buffer_size,
            &mut fft_manager,
        );
        let mut runner = TestStereoFilterRunner::new(filter, buffer_size);
        let mut freq_domain_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_size * 2);

        fft_manager.freq_from_time_domain(
            &signal_buffer.channel(0),
            &mut freq_domain_buffer.channel_mut(0),
        );
        runner.filter_and_get_output(
            &freq_domain_buffer.channel(0),
            &mut fft_manager,
            &mut output_l.channel_mut(0),
            &mut output_r.channel_mut(0),
        );
        output_signal_l.extend_from_slice(output_l.channel(0).as_slice());
        output_signal_r.extend_from_slice(output_r.channel(0).as_slice());

        signal_buffer.clear();
        fft_manager.freq_from_time_domain(
            &signal_buffer.channel(0),
            &mut freq_domain_buffer.channel_mut(0),
        );
        runner.filter_and_get_output(
            &freq_domain_buffer.channel(0),
            &mut fft_manager,
            &mut output_l.channel_mut(0),
            &mut output_r.channel_mut(0),
        );
        output_signal_l.extend_from_slice(output_l.channel(0).as_slice());
        output_signal_r.extend_from_slice(output_r.channel(0).as_slice());

        for (sample, &expected) in ideal.iter().enumerate() {
            expect_that!(output_signal_l[sample], near(expected, FFT_EPSILON));
            expect_that!(output_signal_r[sample], near(expected, FFT_EPSILON));
        }
    }

    /// Verifies that zero input to the filter yields zero output on both ears.
    #[gtest]
    fn filter_with_zero_input_produces_zero_output() {
        let chunk_size = 16;
        let kernel =
            vec![1.0, 3.0, 0.0, 2.0, 5.0, 1.0, 3.0, 2.0, 0.0, 4.0, 1.0, 3.0, 0.0, 2.0, 1.0, 2.0];
        let mut kernel_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, kernel.len());
        kernel_buffer.channel_mut(0).as_mut_slice().copy_from_slice(&kernel);
        let mut output_signal_l = Vec::with_capacity(kernel.len() * 2);
        let mut output_signal_r = Vec::with_capacity(kernel.len() * 2);
        let mut fft_manager = FftManager::new(chunk_size);
        let filter = PartitionedFftFilter::new(
            &kernel_buffer.channel(0),
            &kernel_buffer.channel(0),
            chunk_size,
            &mut fft_manager,
        );
        let mut runner = TestStereoFilterRunner::new(filter, chunk_size);
        let mut output_chunk_l = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size);
        let mut output_chunk_r = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size);
        let zero_signal = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size);
        let mut freq_domain_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, chunk_size * 2);

        for _ in 0..(2 * kernel.len() / chunk_size) {
            fft_manager.freq_from_time_domain(
                &zero_signal.channel(0),
                &mut freq_domain_buffer.channel_mut(0),
            );
            runner.filter_and_get_output(
                &freq_domain_buffer.channel(0),
                &mut fft_manager,
                &mut output_chunk_l.channel_mut(0),
                &mut output_chunk_r.channel_mut(0),
            );
            output_signal_l.extend_from_slice(output_chunk_l.channel(0).as_slice());
            output_signal_r.extend_from_slice(output_chunk_r.channel(0).as_slice());
        }

        for &sample in &output_signal_l {
            expect_that!(sample, eq(0.0));
        }
        for &sample in &output_signal_r {
            expect_that!(sample, eq(0.0));
        }
    }

    /// Verifies that distinct delayed Dirac impulse kernels delay Left and Right outputs
    /// independently.
    #[gtest]
    fn filter_with_delayed_dirac_impulses_delays_left_and_right_independently() {
        let filter_size = 32;
        let num_blocks = 4;
        let signal_size = filter_size * num_blocks;
        let delay_l = 16;
        let delay_r = 8;
        let mut test_signal = AudioBuffer::new(NUM_MONO_CHANNELS, signal_size);
        generate_saw_tooth_signal(5, test_signal.channel_mut(0).as_mut_slice());
        let mut kernel_l = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size);
        let mut kernel_r = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size);
        generate_dirac_impulse_filter(delay_l, kernel_l.channel_mut(0).as_mut_slice());
        generate_dirac_impulse_filter(delay_r, kernel_r.channel_mut(0).as_mut_slice());
        let mut fft_manager = FftManager::new(filter_size);
        let fft_filter = PartitionedFftFilter::new(
            &kernel_l.channel(0),
            &kernel_r.channel(0),
            filter_size,
            &mut fft_manager,
        );
        let mut runner = TestStereoFilterRunner::new(fft_filter, filter_size);
        let mut filtered_signal_l = Vec::with_capacity(signal_size);
        let mut filtered_signal_r = Vec::with_capacity(signal_size);
        let mut filtered_block_l = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size);
        let mut filtered_block_r = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size);
        let mut freq_domain_buffer = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size * 2);

        for b in 0..num_blocks {
            let mut signal_block = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size);
            let src_slice = &test_signal.channel(0).as_slice()
                [(b * filter_size)..(b * filter_size + filter_size)];
            signal_block.channel_mut(0).as_mut_slice().copy_from_slice(src_slice);

            fft_manager.freq_from_time_domain(
                &signal_block.channel(0),
                &mut freq_domain_buffer.channel_mut(0),
            );
            runner.filter_and_get_output(
                &freq_domain_buffer.channel(0),
                &mut fft_manager,
                &mut filtered_block_l.channel_mut(0),
                &mut filtered_block_r.channel_mut(0),
            );
            filtered_signal_l.extend_from_slice(filtered_block_l.channel(0).as_slice());
            filtered_signal_r.extend_from_slice(filtered_block_r.channel(0).as_slice());
        }

        for &val in filtered_signal_l.iter().take(delay_l) {
            expect_that!(val, near(0.0, 1e-5));
        }
        for (&f_val, &t_val) in
            filtered_signal_l[delay_l..].iter().zip(test_signal.channel(0).as_slice())
        {
            expect_that!(f_val, near(t_val, 1e-5));
        }
        for &val in filtered_signal_r.iter().take(delay_r) {
            expect_that!(val, near(0.0, 1e-5));
        }
        for (&f_val, &t_val) in
            filtered_signal_r[delay_r..].iter().zip(test_signal.channel(0).as_slice())
        {
            expect_that!(f_val, near(t_val, 1e-5));
        }
    }

    /// Verifies that distinct Left and Right kernels convolve independently across multiple
    /// partitions while sharing one frequency-domain input delay line.
    #[gtest]
    fn filter_and_accumulate_convolves_distinct_left_and_right_kernels_across_partitions() {
        let buffer_size = 16;
        let filter_size = 32;
        let mut fft_manager = FftManager::new(buffer_size);
        let fft_size = fft_manager.get_fft_size();
        let mut kernel_l = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size);
        let mut kernel_r = AudioBuffer::new(NUM_MONO_CHANNELS, filter_size);
        kernel_l.channel_mut(0).as_mut_slice()[0] = 2.0;
        kernel_l.channel_mut(0).as_mut_slice()[buffer_size] = 0.5;
        kernel_r.channel_mut(0).as_mut_slice()[0] = -1.5;
        kernel_r.channel_mut(0).as_mut_slice()[buffer_size] = 3.0;
        let mut stereo_filter = PartitionedFftFilter::new(
            &kernel_l.channel(0),
            &kernel_r.channel(0),
            buffer_size,
            &mut fft_manager,
        );
        let mut input_time = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_size);
        input_time.channel_mut(0).as_mut_slice()[0] = 4.0;
        let mut input_freq = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        fft_manager.freq_from_time_domain(&input_time.channel(0), &mut input_freq.channel_mut(0));
        let silence_time = AudioBuffer::new(NUM_MONO_CHANNELS, buffer_size);
        let mut silence_freq = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        fft_manager
            .freq_from_time_domain(&silence_time.channel(0), &mut silence_freq.channel_mut(0));
        let mut acc_l_block1 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut acc_r_block1 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut out_l_block1 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut out_r_block1 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut acc_l_block2 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut acc_r_block2 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut out_l_block2 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);
        let mut out_r_block2 = AudioBuffer::new(NUM_MONO_CHANNELS, fft_size);

        stereo_filter.filter_and_accumulate(
            &input_freq.channel(0),
            &mut acc_l_block1.channel_mut(0),
            &mut acc_r_block1.channel_mut(0),
        );
        fft_manager
            .time_from_freq_domain(&acc_l_block1.channel(0), &mut out_l_block1.channel_mut(0));
        fft_manager
            .time_from_freq_domain(&acc_r_block1.channel(0), &mut out_r_block1.channel_mut(0));
        stereo_filter.filter_and_accumulate(
            &silence_freq.channel(0),
            &mut acc_l_block2.channel_mut(0),
            &mut acc_r_block2.channel_mut(0),
        );
        fft_manager
            .time_from_freq_domain(&acc_l_block2.channel(0), &mut out_l_block2.channel_mut(0));
        fft_manager
            .time_from_freq_domain(&acc_r_block2.channel(0), &mut out_r_block2.channel_mut(0));

        expect_that!(out_l_block1.channel(0).as_slice()[0], near(8.0, FFT_EPSILON));
        expect_that!(out_r_block1.channel(0).as_slice()[0], near(-6.0, FFT_EPSILON));
        expect_that!(out_l_block2.channel(0).as_slice()[0], near(2.0, FFT_EPSILON));
        expect_that!(out_r_block2.channel(0).as_slice()[0], near(12.0, FFT_EPSILON));
    }
}
