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

//! Ambisonic rendering utilities.
//!
//! Provides conversion functions between channels, degree, order, and normalization
//! constants for spherical harmonics.

use super::misc_math::factorial;

/// Precomputed Schmidt semi-normalized (`SN3D`) normalization factors for `degree <= 4`,
/// indexed by `[degree][order.abs()]`: `1.0` when `order == 0`, otherwise
/// `sqrt(2 * (degree - |order|)! / (degree + |order|)!)`.
const SN3D_NORM_LUT: [[f32; 5]; 5] = [
    [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32],
    [1.0_f32, 1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32],
    [1.0_f32, 5.773502588e-01_f32, 2.886751294e-01_f32, 0.0_f32, 0.0_f32],
    [1.0_f32, 4.082483053e-01_f32, 1.290994436e-01_f32, 5.270462856e-02_f32, 0.0_f32],
    [1.0_f32, 3.162277639e-01_f32, 7.453560084e-02_f32, 1.992047764e-02_f32, 7.042952348e-03_f32],
];

/// Computes the Ambisonic Channel Number (ACN) sequence index from a degree and order.
///
/// # Parameters
/// * `degree` - Non-negative spherical harmonic degree `l >= 0`.
/// * `order` - Spherical harmonic order `m` in `-degree..=degree`.
#[inline]
pub fn acn_sequence(degree: i32, order: i32) -> i32 {
    assert!(degree >= 0);
    assert!(-degree <= order && order <= degree);
    degree * degree + degree + order
}

/// Computes the normalization factor for Schmidt semi-normalized harmonics (`sn3d`).
///
/// # Parameters
/// * `degree` - Non-negative spherical harmonic degree `l >= 0`.
/// * `order` - Spherical harmonic order `m` in `-degree..=degree`.
#[inline]
pub fn sn3d_normalization(degree: i32, order: i32) -> f32 {
    assert!(degree >= 0);
    assert!(-degree <= order && order <= degree);
    if order == 0 {
        return 1.0;
    }
    let abs_order = order.unsigned_abs() as usize;
    let degree_usize = degree as usize;
    if degree_usize < SN3D_NORM_LUT.len() {
        return SN3D_NORM_LUT[degree_usize][abs_order];
    }
    (2.0 * factorial(degree - order.abs()) / factorial(degree + order.abs())).sqrt()
}

/// Returns the number of spherical harmonics components for a periphonic Ambisonic
/// sound field of `ambisonic_order`.
pub fn get_num_periphonic_components(ambisonic_order: i32) -> usize {
    ((ambisonic_order + 1) * (ambisonic_order + 1)) as usize
}

/// Returns the number of periphonic spherical harmonics (SH) components for a
/// particular Ambisonic order.
pub fn get_num_nth_order_periphonic_components(ambisonic_order: i32) -> usize {
    if ambisonic_order == 0 {
        1
    } else {
        get_num_periphonic_components(ambisonic_order)
            - get_num_periphonic_components(ambisonic_order - 1)
    }
}

/// Returns whether the given channel count corresponds to a valid Ambisonic order configuration.
pub fn is_valid_ambisonic_order(num_channels: usize) -> bool {
    if num_channels == 0 {
        return false;
    }
    let sqrt_num_channels = (num_channels as f64).sqrt() as usize;
    num_channels == sqrt_num_channels * sqrt_num_channels
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_acn_sequence() {
        expect_eq!(acn_sequence(0, 0), 0); // W
        expect_eq!(acn_sequence(1, -1), 1); // Y
        expect_eq!(acn_sequence(1, 0), 2); // Z
        expect_eq!(acn_sequence(1, 1), 3); // X
        expect_eq!(acn_sequence(2, -2), 4); // V
        expect_eq!(acn_sequence(2, 2), 8); // R
    }

    #[gtest]
    fn test_sn3d_normalization() {
        expect_near!(sn3d_normalization(0, 0), 1.0, 1e-6);
        expect_near!(sn3d_normalization(1, 0), 1.0, 1e-6);
        expect_near!(sn3d_normalization(1, 1), 1.0, 1e-6);
        expect_near!(sn3d_normalization(2, 1), (1.0 / 3.0_f32).sqrt(), 1e-6);
        expect_near!(sn3d_normalization(2, -2), (1.0 / 12.0_f32).sqrt(), 1e-6);
        expect_near!(sn3d_normalization(3, 3), (1.0 / 360.0_f32).sqrt(), 1e-6);
        expect_near!(sn3d_normalization(4, -4), (1.0 / 20160.0_f32).sqrt(), 1e-6);
        expect_near!(sn3d_normalization(5, 1), (1.0 / 15.0_f32).sqrt(), 1e-6);
    }

    #[gtest]
    fn test_get_num_periphonic_components() {
        expect_eq!(get_num_periphonic_components(0), 1);
        expect_eq!(get_num_periphonic_components(1), 4);
        expect_eq!(get_num_periphonic_components(2), 9);
        expect_eq!(get_num_periphonic_components(3), 16);
    }

    #[gtest]
    fn test_get_num_nth_order_periphonic_components() {
        expect_eq!(get_num_nth_order_periphonic_components(0), 1);
        expect_eq!(get_num_nth_order_periphonic_components(1), 3);
        expect_eq!(get_num_nth_order_periphonic_components(2), 5);
        expect_eq!(get_num_nth_order_periphonic_components(3), 7);
    }

    #[gtest]
    fn test_is_valid_ambisonic_order() {
        expect_true!(is_valid_ambisonic_order(1));
        expect_true!(is_valid_ambisonic_order(4));
        expect_true!(is_valid_ambisonic_order(9));
        expect_true!(is_valid_ambisonic_order(16));
        expect_false!(is_valid_ambisonic_order(0));
        expect_false!(is_valid_ambisonic_order(2));
        expect_false!(is_valid_ambisonic_order(5));
    }
}
