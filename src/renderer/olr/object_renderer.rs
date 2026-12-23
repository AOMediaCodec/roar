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

//! OLR renderer backend.
//!
//! This module implements the `ObjectRenderer`, which is the primary backend
//! responsible for taking object-based audio inputs, applying dynamic panning
//! gains (via VBAP or DBAP), and rendering them to a target loudspeaker layout.

use crate::common::definitions::{
    AudioElementConfig, OarError, ObjectPosition, OutputLayout, PlanarBufferMut, PlanarBufferRef,
    SampleRate, Samples,
};
use crate::renderer::audio_renderer_api::AudioRenderer;
use crate::renderer::olr::block_processing_channel::BlockProcessingChannel;
#[cfg(test)]
use crate::renderer::olr::custom_gain_calculator::CustomGainCalculator;
use crate::renderer::olr::gain_calculator::GainCalculator;
use std::sync::Arc;

/// Represents a registered object-based audio element and its per-object processing channels.
#[derive(Debug)]
struct ObjectElement {
    id: u32,
    channels: Vec<BlockProcessingChannel>,
}

/// Primary renderer for object-based audio.
///
/// `ObjectRenderer` processes object-based audio elements, applying panning
/// gains computed by a `GainCalculator` (which uses VBAP or DBAP depending on layout)
/// to generate multi-channel loudspeaker signals.
#[derive(Debug)]
pub struct ObjectRenderer {
    gain_calculator: Arc<dyn GainCalculator>,
    sample_rate: SampleRate,
    elements: Vec<ObjectElement>,
    max_block_size: usize,
    output_channels: usize,
    offset: u64,
}

impl ObjectRenderer {
    #[cfg(test)]
    /// Creates a new `ObjectRenderer` for the specified target output layout.
    ///
    /// # Arguments
    ///
    /// * `output_layout` - The target loudspeaker layout.
    /// * `sample_rate` - The audio engine sampling rate.
    /// * `max_block_size` - The maximum number of samples per channel in a single render call.
    ///
    /// # Errors
    ///
    /// Returns `OarError::InvalidParameter` if the speaker layout is unsupported.
    pub fn new(
        output_layout: OutputLayout,
        sample_rate: SampleRate,
        max_block_size: Samples,
    ) -> Result<Self, OarError> {
        let gain_calculator = Arc::new(CustomGainCalculator::new(output_layout)?);
        Self::with_gain_calculator(output_layout, sample_rate, max_block_size, gain_calculator)
    }

    /// Reuses immutable geometry from the owning rendering context only.
    pub(crate) fn with_gain_calculator(
        output_layout: OutputLayout,
        sample_rate: SampleRate,
        max_block_size: Samples,
        gain_calculator: Arc<dyn GainCalculator>,
    ) -> Result<Self, OarError> {
        let output_channels = gain_calculator.gains_count();
        if output_channels != output_layout.channels().get() {
            return Err(OarError::InvalidParameter);
        }
        Ok(ObjectRenderer {
            gain_calculator,
            sample_rate,
            elements: Vec::new(),
            max_block_size: max_block_size.value() as usize,
            output_channels,
            offset: 0,
        })
    }
}

impl AudioRenderer for ObjectRenderer {
    fn add_element(&mut self, id: u32, config: &AudioElementConfig) -> Result<(), OarError> {
        match config {
            AudioElementConfig::ObjectBased(cfg) => {
                let mut channels = Vec::with_capacity(cfg.num_objects().get());
                for _ in 0..cfg.num_objects().get() {
                    channels.push(BlockProcessingChannel::new(Arc::clone(&self.gain_calculator)));
                }
                // Maintain elements sorted by ascending ID so `render()` maps planar input
                // channels in a deterministic order without a separate HashMap or ID-index vector.
                match self.elements.iter().position(|e| e.id >= id) {
                    Some(pos) if self.elements[pos].id == id => {
                        self.elements[pos].channels = channels;
                    }
                    Some(pos) => {
                        self.elements.insert(pos, ObjectElement { id, channels });
                    }
                    None => {
                        self.elements.push(ObjectElement { id, channels });
                    }
                }
                Ok(())
            }
            _ => Err(OarError::NotSupported),
        }
    }

    fn update_element_positions(
        &mut self,
        id: u32,
        positions: &ObjectPosition,
        duration: Samples,
    ) -> Result<(), OarError> {
        if let Some(element) = self.elements.iter_mut().find(|e| e.id == id) {
            match positions {
                ObjectPosition::Polar(polar_coords) => {
                    for (channel, &coord) in element.channels.iter_mut().zip(polar_coords.iter()) {
                        channel.add_metadata(self.sample_rate, coord, duration)?;
                    }
                    Ok(())
                }
                _ => Err(OarError::NotSupported), // OLR only supports constant polar positions
            }
        } else {
            Err(OarError::InvalidParameter)
        }
    }

    fn render(
        &mut self,
        inputs: PlanarBufferRef<'_, '_>,
        output: &mut PlanarBufferMut<'_, '_>,
    ) -> Result<(), OarError> {
        if inputs.num_channels() == 0 || output.num_channels() == 0 {
            return Err(OarError::InvalidParameter);
        }

        let samples = inputs.num_samples();
        if samples == 0 || samples > self.max_block_size {
            return Err(OarError::InvalidParameter);
        }

        if output.num_channels() != self.output_channels || output.num_samples() != samples {
            return Err(OarError::InvalidParameter);
        }

        output.fill(0.0);

        let mut global_chan_idx = 0;
        for element in &mut self.elements {
            for channel in &mut element.channels {
                if global_chan_idx >= inputs.num_channels() {
                    return Err(OarError::InvalidParameter);
                }
                let input_channel = inputs.channel(global_chan_idx);
                global_chan_idx += 1;

                channel.process(self.sample_rate, self.offset, input_channel, output)?;
            }
        }

        self.offset += samples as u64;
        Ok(())
    }
}

// ===== Tests =====

#[cfg(test)]
mod test {

    use super::*;
    use crate::common::definitions::{ObjectBasedConfig, PolarCoordinate};
    use googletest::prelude::*;

    const EPSILON: f32 = 1e-4;

    #[gtest]
    fn test_object_renderer_adds_valid_object_based_element() {
        let mut rdr = ObjectRenderer::new(
            OutputLayout::Stereo,
            SampleRate::new(48000).unwrap(),
            Samples::new(8).unwrap(),
        )
        .unwrap();
        let config = AudioElementConfig::ObjectBased(ObjectBasedConfig::new(1, None).unwrap());

        assert_ok!(rdr.add_element(10, &config));
    }

    #[gtest]
    fn test_object_renderer_rejects_channel_based_element() {
        let mut rdr = ObjectRenderer::new(
            OutputLayout::Stereo,
            SampleRate::new(48000).unwrap(),
            Samples::new(8).unwrap(),
        )
        .unwrap();
        let config_cb =
            AudioElementConfig::ChannelBased(crate::common::definitions::ChannelBasedConfig {
                layout: crate::common::definitions::InputLayout::Stereo,
                downmix_info: None,
                rendering_config: None,
            });

        expect_that!(rdr.add_element(11, &config_cb), eq(Err(OarError::NotSupported)));
    }

    #[gtest]
    fn test_object_renderer_renders_correct_gains_for_stereo() {
        let mut rdr = ObjectRenderer::new(
            OutputLayout::Stereo,
            SampleRate::new(48000).unwrap(),
            Samples::new(8).unwrap(),
        )
        .unwrap();
        let config = AudioElementConfig::ObjectBased(ObjectBasedConfig::new(1, None).unwrap());
        rdr.add_element(10, &config).unwrap();
        let positions =
            ObjectPosition::Polar(vec![PolarCoordinate::new_from_floats(0.0, 0.0, 1.0).unwrap()]);
        rdr.update_element_positions(10, &positions, Samples::new(8).unwrap()).unwrap();

        let input_data = [10.0f32; 8];
        let inputs = [&input_data[..]];
        let mut output = [0.0f32; 16];
        let (chunks, _) = output.as_chunks_mut::<8>();
        let (left, right) = chunks.split_at_mut(1);
        let mut out_slices = [&mut left[0][..], &mut right[0][..]];
        let mut out_planar =
            PlanarBufferMut::new(&mut out_slices, 2, Samples::new(8).unwrap()).unwrap();
        let validated_inputs = PlanarBufferRef::new(&inputs, 1, Samples::new(8).unwrap()).unwrap();

        assert_ok!(rdr.render(validated_inputs, &mut out_planar));

        for i in 0..8 {
            expect_that!(output[i], near(7.071068f32, EPSILON)); // L
            expect_that!(output[8 + i], near(7.071068f32, EPSILON)); // R
        }
    }

    #[gtest]
    fn test_object_renderer_advances_offset() {
        let mut rdr = ObjectRenderer::new(
            OutputLayout::Stereo,
            SampleRate::new(48000).unwrap(),
            Samples::new(8).unwrap(),
        )
        .unwrap();
        let config = AudioElementConfig::ObjectBased(ObjectBasedConfig::new(1, None).unwrap());
        rdr.add_element(10, &config).unwrap();
        let positions =
            ObjectPosition::Polar(vec![PolarCoordinate::new_from_floats(0.0, 0.0, 1.0).unwrap()]);
        rdr.update_element_positions(10, &positions, Samples::new(8).unwrap()).unwrap();

        let input_data = [10.0f32; 8];
        let inputs = [&input_data[..]];
        let mut output = [0.0f32; 16];
        let (chunks, _) = output.as_chunks_mut::<8>();
        let (left, right) = chunks.split_at_mut(1);
        let mut out_slices = [&mut left[0][..], &mut right[0][..]];
        let mut out_planar =
            PlanarBufferMut::new(&mut out_slices, 2, Samples::new(8).unwrap()).unwrap();
        let validated_inputs = PlanarBufferRef::new(&inputs, 1, Samples::new(8).unwrap()).unwrap();
        rdr.render(validated_inputs, &mut out_planar).unwrap();

        expect_eq!(rdr.offset, 8);
    }

    #[gtest]
    fn test_object_renderer_orders_elements_by_ascending_id_when_added_out_of_order() {
        let sample_rate = SampleRate::new(48000).unwrap();
        let samples_4 = Samples::new(4).unwrap();
        let mut rdr = ObjectRenderer::new(OutputLayout::Stereo, sample_rate, samples_4).unwrap();
        let config = AudioElementConfig::ObjectBased(ObjectBasedConfig::new(1, None).unwrap());
        rdr.add_element(20, &config).unwrap();
        rdr.add_element(10, &config).unwrap();
        let pos_left =
            ObjectPosition::Polar(vec![PolarCoordinate::new_from_floats(30.0, 0.0, 1.0).unwrap()]);
        let pos_right =
            ObjectPosition::Polar(vec![PolarCoordinate::new_from_floats(-30.0, 0.0, 1.0).unwrap()]);
        rdr.update_element_positions(10, &pos_left, samples_4).unwrap();
        rdr.update_element_positions(20, &pos_right, samples_4).unwrap();
        let input_ch0_for_id10 = [2.0f32; 4];
        let input_ch1_for_id20 = [5.0f32; 4];
        let inputs = [&input_ch0_for_id10[..], &input_ch1_for_id20[..]];
        let validated_inputs = PlanarBufferRef::new(&inputs, 2, samples_4).unwrap();
        let mut left_out = [0.0f32; 4];
        let mut right_out = [0.0f32; 4];
        let mut out_slices = [&mut left_out[..], &mut right_out[..]];
        let mut out_planar = PlanarBufferMut::new(&mut out_slices, 2, samples_4).unwrap();

        let result = rdr.render(validated_inputs, &mut out_planar);

        assert_ok!(result);
        expect_that!(left_out[0], near(2.0f32, EPSILON));
        expect_that!(left_out[1], near(2.0f32, EPSILON));
        expect_that!(left_out[2], near(2.0f32, EPSILON));
        expect_that!(left_out[3], near(2.0f32, EPSILON));
        expect_that!(right_out[0], near(5.0f32, EPSILON));
        expect_that!(right_out[1], near(5.0f32, EPSILON));
        expect_that!(right_out[2], near(5.0f32, EPSILON));
        expect_that!(right_out[3], near(5.0f32, EPSILON));
    }
}
