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

//! Digital signal processing (DSP) utilities.
//!
//! Provides small helper functions (buffer padding alignment, windowing function generation,
//! and frequency-domain complex multiply-accumulate routines) used by the binaural decoder and
//! resampler components.

/// Rounds the given size up to the next integer multiple of the frame block size.
///
/// # Parameters
/// * `size` - Number of samples to round up (returns `frames_per_buffer` when `size == 0`).
/// * `frames_per_buffer` - Block size multiple (must be `> 0`).
pub fn ceil_to_multiple_of_frames_per_buffer(size: usize, frames_per_buffer: usize) -> usize {
    assert!(frames_per_buffer > 0);
    let remainder = size % frames_per_buffer;
    if remainder == 0 {
        size.max(frames_per_buffer)
    } else {
        size + frames_per_buffer - remainder
    }
}

/// Generates a symmetric (`full_window = true`) or half-period (`full_window = false`) Hann window
/// of `window_length` samples into the prefix of `buffer`.
///
/// # Parameters
/// * `full_window` - When `true`, generates a full raised-cosine period returning to `0.0` at
///   `window_length - 1`; when `false`, generates only the rising half-window.
/// * `window_length` - Number of window coefficients to write (`<= buffer.len()`).
/// * `buffer` - Destination slice receiving the generated window coefficients.
pub fn generate_hann_window(full_window: bool, window_length: usize, buffer: &mut [f32]) {
    assert!(window_length <= buffer.len());
    if window_length <= 1 {
        if window_length == 1 {
            buffer[0] = 1.0;
        }
        return;
    }
    let full_window_scaling_factor = std::f32::consts::TAU / (window_length as f32 - 1.0);
    let half_window_scaling_factor = std::f32::consts::TAU / (2.0 * window_length as f32 - 1.0);
    let scaling_factor =
        if full_window { full_window_scaling_factor } else { half_window_scaling_factor };
    for (i, value) in buffer.iter_mut().enumerate().take(window_length) {
        *value = 0.5 * (1.0 - (scaling_factor * i as f32).cos());
    }
}

/// Performs fused stereo pointwise complex multiplication of a single canonical frequency-domain
/// `input` spectrum against both Left and Right pre-scaled filter spectra (`kernel_l` and
/// `kernel_r`), accumulating into `output_l` and `output_r`.
///
/// All slices must have the same even `fft_size >= 2` in canonical layout: index `0` holds the
/// purely real DC bin, index `1` holds the purely real Nyquist bin, and `2..fft_size` stores
/// interleaved `[re, im]` complex pairs. Because `kernel_l` and `kernel_r` are pre-scaled by
/// `1.0 / fft_size` at filter initialization time, the inner loop requires no per-bin scaling
/// factor and lowers directly to FMA instructions. Fusing both ears reads each `input` partition
/// bin once into registers for both accumulations, halving memory read traffic on the input
/// frequency delay line.
///
/// # Parameters
/// * `input` - Shared canonical frequency-domain input slice of length `fft_size`.
/// * `kernel_l` - Left-ear pre-scaled canonical frequency-domain filter slice of length `fft_size`.
/// * `kernel_r` - Right-ear pre-scaled canonical frequency-domain filter slice of length
///   `fft_size`.
/// * `output_l` - Left-ear canonical frequency-domain accumulator slice of length `fft_size`.
/// * `output_r` - Right-ear canonical frequency-domain accumulator slice of length `fft_size`.
#[inline]
pub fn freq_domain_stereo_convolution_accumulate(
    input: &[f32],
    kernel_l: &[f32],
    kernel_r: &[f32],
    output_l: &mut [f32],
    output_r: &mut [f32],
) {
    let fft_size = input.len();
    assert!(fft_size >= 2 && fft_size.is_multiple_of(2));
    assert_eq!(kernel_l.len(), fft_size);
    assert_eq!(kernel_r.len(), fft_size);
    assert_eq!(output_l.len(), fft_size);
    assert_eq!(output_r.len(), fft_size);

    let inp = &input[..fft_size];
    let kl = &kernel_l[..fft_size];
    let kr = &kernel_r[..fft_size];
    let out_l = &mut output_l[..fft_size];
    let out_r = &mut output_r[..fft_size];

    let in_dc = inp[0];
    let in_nyq = inp[1];
    out_l[0] += in_dc * kl[0];
    out_l[1] += in_nyq * kl[1];
    out_r[0] += in_dc * kr[0];
    out_r[1] += in_nyq * kr[1];

    for ((((in_chunk, kl_chunk), kr_chunk), out_l_chunk), out_r_chunk) in inp[2..]
        .chunks_exact(2)
        .zip(kl[2..].chunks_exact(2))
        .zip(kr[2..].chunks_exact(2))
        .zip(out_l[2..].chunks_exact_mut(2))
        .zip(out_r[2..].chunks_exact_mut(2))
    {
        let re_in = in_chunk[0];
        let im_in = in_chunk[1];

        let re_kl = kl_chunk[0];
        let im_kl = kl_chunk[1];
        out_l_chunk[0] += re_in * re_kl - im_in * im_kl;
        out_l_chunk[1] += re_in * im_kl + im_in * re_kl;

        let re_kr = kr_chunk[0];
        let im_kr = kr_chunk[1];
        out_r_chunk[0] += re_in * re_kr - im_in * im_kr;
        out_r_chunk[1] += re_in * im_kr + im_in * re_kr;
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_ceil_to_multiple_of_frames_per_buffer() {
        expect_eq!(ceil_to_multiple_of_frames_per_buffer(0, 4), 4);
        expect_eq!(ceil_to_multiple_of_frames_per_buffer(3, 4), 4);
        expect_eq!(ceil_to_multiple_of_frames_per_buffer(4, 4), 4);
        expect_eq!(ceil_to_multiple_of_frames_per_buffer(5, 4), 8);
    }

    #[gtest]
    fn test_generate_hann_window_full() {
        let mut buffer = [0.0; 5];

        generate_hann_window(true, 5, &mut buffer);

        expect_near!(buffer[0], 0.0, 1e-6);
        expect_near!(buffer[2], 1.0, 1e-6);
        expect_near!(buffer[4], 0.0, 1e-6);
        expect_near!(buffer[1], buffer[3], 1e-6);
    }

    #[gtest]
    fn test_generate_hann_window_half() {
        let mut buffer = [0.0; 5];

        generate_hann_window(false, 5, &mut buffer);

        expect_near!(buffer[0], 0.0, 1e-6);
        expect_gt!(buffer[1], 0.0);
        expect_lt!(buffer[4], 1.0);
    }

    #[gtest]
    fn freq_domain_stereo_convolution_accumulate_accumulates_dc_nyquist_and_complex_bins() {
        // [DC=2.0, Nyq=4.0, (1.0 + 2.0i), (3.0 - 1.0i)]
        let input = [2.0, 4.0, 1.0, 2.0, 3.0, -1.0];
        let kernel_l = [0.5, 1.5, 3.0, 4.0, 2.0, 3.0];
        let kernel_r = [2.0, 0.25, -1.0, 2.0, -2.0, 1.0];
        let mut output_l = [1.0, 2.0, 0.0, 0.0, 2.0, 1.0];
        let mut output_r = [0.5, 1.0, 1.0, -1.0, -1.0, 0.5];

        freq_domain_stereo_convolution_accumulate(
            &input,
            &kernel_l,
            &kernel_r,
            &mut output_l,
            &mut output_r,
        );

        // Left: DC = 1 + 1 = 2, Nyq = 2 + 6 = 8,
        // Bin 1 = (1*3 - 2*4) + (1*4 + 2*3)i = -5 + 10i,
        // Bin 2 = (2 + 1i) + (3*2 - (-1)*3) + (3*3 + (-1)*2)i = 11 + 8i.
        expect_eq!(output_l, [2.0, 8.0, -5.0, 10.0, 11.0, 8.0]);
        // Right: DC = 0.5 + 4 = 4.5, Nyq = 1 + 1 = 2,
        // Bin 1 = (1 - 1i) + (1*(-1) - 2*2) + (1*2 + 2*(-1))i = -4 - 1i,
        // Bin 2 = (-1 + 0.5i) + (3*(-2) - (-1)*1) + (3*1 + (-1)*(-2))i = -6 + 5.5i.
        expect_eq!(output_r, [4.5, 2.0, -4.0, -1.0, -6.0, 5.5]);
    }
}
