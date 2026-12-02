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

//! Associated Legendre Polynomials (ALP) generator.
//!
//! Provides `AssociatedLegendrePolynomialsGenerator` to compute non-negative-order Associated
//! Legendre Polynomials without Condon-Shortley phase for SN3D Ambisonic encoding.

use crate::renderer::obr::common::misc_math::double_factorial;

/// Recurrence-based Associated Legendre Polynomials (ALP) generator.
///
/// Computes non-negative-order (`0 <= order <= degree`) Associated Legendre Polynomials without
/// the `(-1)^m` Condon-Shortley phase factor, matching the SN3D spherical harmonic convention used
/// by `AmbisonicEncoder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssociatedLegendrePolynomialsGenerator {
    max_degree: i32,
}

impl AssociatedLegendrePolynomialsGenerator {
    /// Constructs a new `AssociatedLegendrePolynomialsGenerator` instance.
    ///
    /// # Parameters
    /// * `max_degree` - Maximum spherical harmonic degree `l >= 0` to generate.
    pub fn new(max_degree: i32) -> Self {
        assert!(max_degree >= 0);
        Self { max_degree }
    }

    /// Returns the number of polynomial values this generator computes (`(l + 1)(l + 2) / 2`).
    pub fn get_num_values(&self) -> usize {
        (((self.max_degree + 1) * (self.max_degree + 2)) / 2) as usize
    }

    /// Checks index validity for `(degree, order)`.
    fn check_index_validity(&self, degree: i32, order: i32) {
        assert!(degree >= 0 && degree <= self.max_degree);
        assert!(order >= 0 && order <= degree);
    }

    /// Computes the 1D index into the output slice corresponding to the `(degree, order)` pair.
    ///
    /// # Parameters
    /// * `degree` - Spherical harmonic degree `0 <= degree <= max_degree`.
    /// * `order` - Non-negative spherical harmonic order `0 <= order <= degree`.
    #[inline]
    pub fn get_index(&self, degree: i32, order: i32) -> usize {
        self.check_index_validity(degree, order);
        let res_usize = ((degree * (degree + 1)) / 2 + order) as usize;
        assert!(res_usize < self.get_num_values());
        res_usize
    }

    /// Computes the un-phased ALP for `(degree, order)` at `x` assuming prerequisites in `values`.
    fn compute_value(&self, degree: i32, order: i32, x: f32, values: &[f32]) -> f32 {
        self.check_index_validity(degree, order);
        if degree == 0 && order == 0 {
            1.0
        } else if degree == 1 && order == 0 {
            x
        } else if degree == order {
            // Without the `(-1)^m` Condon-Shortley phase factor, `P_m^m(x) = (2m - 1)!! *
            // (1 - x^2)^(m / 2)` is strictly non-negative, avoiding a post-pass sign flip.
            let one_minus_x_sq = 1.0 - x * x;
            let even_pow = one_minus_x_sq.powi(degree / 2);
            let odd_factor = if degree & 1 != 0 { one_minus_x_sq.sqrt() } else { 1.0_f32 };
            odd_factor * double_factorial(2 * degree - 1) * even_pow
        } else if order == degree - 1 {
            x * (2 * degree - 1) as f32 * values[self.get_index(degree - 1, degree - 1)]
        } else {
            ((2 * degree - 1) as f32 * x * values[self.get_index(degree - 1, order)]
                - (degree - 1 + order) as f32 * values[self.get_index(degree - 2, order)])
                / (degree - order) as f32
        }
    }

    /// Generates the associated Legendre polynomials into a pre-allocated slice.
    ///
    /// # Parameters
    /// * `x` - Input parameter in the range `[-1.0, 1.0]`.
    /// * `values` - Output slice of length at least `get_num_values()` to store the polynomials.
    pub fn generate_into(&self, x: f32, values: &mut [f32]) {
        let num_vals = self.get_num_values();
        assert!(values.len() >= num_vals);

        values[self.get_index(0, 0)] = self.compute_value(0, 0, x, values);
        if self.max_degree >= 1 {
            let idx = self.get_index(1, 0);
            values[idx] = self.compute_value(1, 0, x, values);
        }

        for degree in 2..=self.max_degree {
            let idx = self.get_index(degree, 0);
            values[idx] = self.compute_value(degree, 0, x, values);
        }

        for degree in 1..=self.max_degree {
            let idx = self.get_index(degree, degree);
            values[idx] = self.compute_value(degree, degree, x, values);
        }

        for degree in 2..=self.max_degree {
            let order = degree - 1;
            let idx = self.get_index(degree, order);
            values[idx] = self.compute_value(degree, order, x, values);
        }

        for degree in 3..=self.max_degree {
            for order in 1..=degree - 2 {
                let idx = self.get_index(degree, order);
                values[idx] = self.compute_value(degree, order, x, values);
            }
        }
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use googletest::prelude::*;

    const EPSILON: f32 = 1e-5;

    fn generate_expected_values_fourth_degree(x: f32) -> Vec<f32> {
        vec![
            1.0,                                                            // (0, 0)
            x,                                                              // (1, 0)
            (1.0 - x * x).sqrt(),                                           // (1, 1)
            0.5 * (3.0 * x * x - 1.0),                                      // (2, 0)
            3.0 * x * (1.0 - x * x).sqrt(),                                 // (2, 1)
            3.0 * (1.0 - x * x),                                            // (2, 2)
            0.5 * (5.0 * x.powi(3) - 3.0 * x),                              // (3, 0)
            3.0 / 2.0 * (5.0 * x * x - 1.0) * (1.0 - x * x).sqrt(),         // (3, 1)
            15.0 * x * (1.0 - x * x),                                       // (3, 2)
            15.0 * (1.0 - x * x).powf(1.5),                                 // (3, 3)
            1.0 / 8.0 * (35.0 * x.powi(4) - 30.0 * x * x + 3.0),            // (4, 0)
            5.0 / 2.0 * (7.0 * x.powi(3) - 3.0 * x) * (1.0 - x * x).sqrt(), // (4, 1)
            15.0 / 2.0 * (7.0 * x * x - 1.0) * (1.0 - x * x),               // (4, 2)
            105.0 * x * (1.0 - x * x).powf(1.5),                            // (4, 3)
            105.0 * (1.0 - x * x).powi(2),                                  // (4, 4)
        ]
    }

    #[gtest]
    fn get_index_returns_contiguous_indices_for_non_negative_orders() {
        let max_degree = 5;
        let alp_generator = AssociatedLegendrePolynomialsGenerator::new(max_degree);
        let mut last_index = -1;

        for degree in 0..=max_degree {
            for order in 0..=degree {
                let index = alp_generator.get_index(degree, order) as i32;
                expect_that!(last_index + 1, eq(index));
                last_index = index;
            }
        }
    }

    #[gtest]
    fn generate_into_sets_zeroth_element_to_one_across_degrees() {
        let max_degree = 10;

        for max_deg in 0..=max_degree {
            let alp_generator = AssociatedLegendrePolynomialsGenerator::new(max_deg);
            let mut x = -1.0;
            while x <= 1.0 {
                let mut values = vec![0.0; alp_generator.get_num_values()];
                alp_generator.generate_into(x, &mut values);
                expect_that!(values[0], near(1.0, EPSILON));
                x += 0.2;
            }
        }
    }

    #[gtest]
    fn generate_into_matches_fourth_degree_unphased_polynomials() {
        let alp_generator = AssociatedLegendrePolynomialsGenerator::new(4);
        let mut x = -1.0;

        while x <= 1.0 {
            let mut generated_values = vec![0.0; alp_generator.get_num_values()];
            let expected_values = generate_expected_values_fourth_degree(x);

            alp_generator.generate_into(x, &mut generated_values);

            assert_eq!(expected_values.len(), generated_values.len());
            for i in 0..expected_values.len() {
                expect_that!(generated_values[i], near(expected_values[i], EPSILON));
            }
            x += 0.05;
        }
    }
}
