/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at www.aomedia.org/license/software-license/bsd-3-c-c. If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * www.aomedia.org/license/patent.
 */
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "absl/strings/str_format.h"
#include "equivalence_testing/test_helpers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "include/roar.h"

namespace roar_equivalence_testing {
namespace {

using ::testing::FloatNear;
using ::testing::NotNull;
using ::testing::Pointwise;

// Tolerable error levels between C liboar and Rust ROAR. Loudspeaker (OLR)
// uses 1e-6; binaural (OBR) FFT convolution over multiple summed objects uses
// 2e-6, matching `head_tracking_tests.cc`.
constexpr float kLoudspeakerEpsilon = 1e-6f;
constexpr float kBinauralEpsilon = 2e-6f;
constexpr uint32_t kSamplesPerChannel = 512;
constexpr uint32_t kSampleRate = 48000;

// Describes an object-based audio element with an explicit ID and per-frame
// polar position schedule.
struct PerFrameObjectElement {
  uint32_t id;
  uint32_t num_objects;
  float base_frequency;
  // Indexed as `[frame][object_idx]`; every inner vector must have size
  // `num_objects`.
  std::vector<std::vector<roar_polar_t>> frames;
};

// Returns true if any sample in `samples` is non-zero.
bool HasNonZeroSample(const std::vector<float>& samples) {
  return std::any_of(samples.begin(), samples.end(),
                     [](float sample) { return sample != 0.0f; });
}

// Runs an OAR-vs-ROAR equivalence test that registers `elements` in the given
// order and interleaves per-frame position metadata updates with `render()`.
//
// Parameters:
// - `layout`: Target loudspeaker or binaural output layout.
// - `elements`: Object-based elements and their per-frame position schedules;
//   all elements must have the same number of frames.
// - `error_message`: Diagnostic context printed on assertion failures.
void RunPerFrameObjectEquivalenceTest(
    roar_layout_t layout, const std::vector<PerFrameObjectElement>& elements,
    std::string_view error_message) {
  ASSERT_FALSE(elements.empty()) << error_message;
  const size_t num_frames = elements[0].frames.size();
  ASSERT_GT(num_frames, 0u) << error_message;

  roar_config_t config = {};
  config.target_layout = layout;
  config.samples_per_channel = kSamplesPerChannel;
  config.sampling_rate = kSampleRate;

  using OarPtr = std::unique_ptr<roar_t, decltype(&oar_destroy)>;
  OarPtr oar(oar_create(&config), oar_destroy);
  ASSERT_THAT(oar, NotNull()) << error_message;

  RoarPtr roar(roar_create(&config));
  ASSERT_THAT(roar, NotNull()) << error_message;

  const int c_group_id = oar_add_audio_group(oar.get());
  ASSERT_GE(c_group_id, 0) << error_message;
  const int r_group_id = roar_add_audio_group(roar.get());
  ASSERT_GE(r_group_id, 0) << error_message;

  std::vector<std::vector<float>> input_buffers;
  input_buffers.reserve(elements.size());
  for (const auto& elem : elements) {
    ASSERT_EQ(elem.frames.size(), num_frames) << error_message;

    roar_audio_element_config_t elem_cfg = {};
    elem_cfg.type = ck_roar_object_based;
    elem_cfg.obc.num_objects = elem.num_objects;

    ASSERT_EQ(oar_add_audio_element(oar.get(), c_group_id, elem.id, &elem_cfg),
              0)
        << error_message;
    ASSERT_EQ(
        roar_add_audio_element(roar.get(), r_group_id, elem.id, &elem_cfg), 0)
        << error_message;

    input_buffers.push_back(GetInputData(kSamplesPerChannel, elem.num_objects,
                                         kSampleRate, elem.base_frequency));
  }

  const uint32_t c_output_channels =
      oar_get_number_of_output_channels(oar.get());
  const uint32_t r_output_channels =
      roar_get_number_of_output_channels(roar.get());
  ASSERT_EQ(c_output_channels, r_output_channels) << error_message;

  auto c_output = GetOutputBuffer(kSamplesPerChannel, c_output_channels);
  roar_audio_block_t c_output_block = {};
  c_output_block.channels = c_output_channels;
  c_output_block.samples_per_channel = kSamplesPerChannel;
  c_output_block.data = c_output.data();

  auto r_output = GetOutputBuffer(kSamplesPerChannel, r_output_channels);
  roar_audio_block_t r_output_block = {};
  r_output_block.channels = r_output_channels;
  r_output_block.samples_per_channel = kSamplesPerChannel;
  r_output_block.data = r_output.data();

  for (size_t frame = 0; frame < num_frames; ++frame) {
    for (size_t i = 0; i < elements.size(); ++i) {
      const auto& elem = elements[i];
      ASSERT_EQ(elem.frames[frame].size(), elem.num_objects)
          << error_message << " at frame " << frame;

      roar_metadata_t metadata =
          CreateObjectMetadata(elem.frames[frame], kSamplesPerChannel);
      ASSERT_EQ(
          oar_update_audio_element_metadata(oar.get(), elem.id, &metadata), 0)
          << error_message << " at frame " << frame;
      ASSERT_EQ(
          roar_update_audio_element_metadata(roar.get(), elem.id, &metadata), 0)
          << error_message << " at frame " << frame;

      roar_audio_block_t input_block = {};
      input_block.channels = elem.num_objects;
      input_block.samples_per_channel = kSamplesPerChannel;
      input_block.data = input_buffers[i].data();

      ASSERT_EQ(oar_update_audio_element_data(oar.get(), elem.id, &input_block),
                0)
          << error_message << " at frame " << frame;
      ASSERT_EQ(
          roar_update_audio_element_data(roar.get(), elem.id, &input_block), 0)
          << error_message << " at frame " << frame;
    }

    ASSERT_EQ(oar_render(oar.get(), &c_output_block), 0)
        << error_message << " at frame " << frame;
    ASSERT_EQ(roar_render(roar.get(), &r_output_block), 0)
        << error_message << " at frame " << frame;

    const float epsilon = (layout == ck_roar_layout_binaural)
                              ? kBinauralEpsilon
                              : kLoudspeakerEpsilon;
    EXPECT_TRUE(HasNonZeroSample(c_output))
        << error_message << " produced unexpected silence at frame " << frame;
    EXPECT_THAT(c_output, Pointwise(FloatNear(epsilon), r_output))
        << error_message << " at frame " << frame;

    std::fill(c_output.begin(), c_output.end(), 0.0f);
    std::fill(r_output.begin(), r_output.end(), 0.0f);
  }
}

// Verifies OAR/ROAR parity across every CustomGainCalculator distance regime:
// pure DBAP (0.0), Zone 1 (0.25), Zone 1/2 boundary (0.5), Zone 2 (0.7),
// Zone 3 (0.95), pure VBAP (1.0), and clamped far-field (2.5).
TEST(ObjectPanningTest, DistanceZones_RenderEquivalentlyAcrossLayouts) {
  const std::vector<roar_layout_t> layouts = GetAllLoudspeakerLayouts();
  const std::vector<float> distances = {0.0f,  0.25f, 0.5f, 0.7f,
                                        0.95f, 1.0f,  2.5f};

  for (auto layout : layouts) {
    for (float distance : distances) {
      const PerFrameObjectElement elem = {
          .id = 0,
          .num_objects = 1,
          .base_frequency = 220.0f,
          .frames = {{{35.0f, 15.0f, distance}}, {{35.0f, 15.0f, distance}}},
      };
      const std::string context = absl::StrFormat(
          "DistanceZones (layout=%d, distance=%.2f)", layout, distance);

      RunPerFrameObjectEquivalenceTest(layout, {elem}, context);
    }
  }
}

// Verifies rear-hemisphere azimuth mirroring on open (non-convex-hull) layouts
// versus closed layouts across pure DBAP, blended, and pure VBAP distances,
// including elevated rear sources that trigger asymmetric upper-layer mapping.
TEST(ObjectPanningTest,
     OpenLayoutRearAzimuths_RenderEquivalentlyAcrossDistanceZones) {
  const std::vector<roar_layout_t> layouts = GetAllLoudspeakerLayouts();
  const std::vector<float> azimuths = {90.0f,   91.0f,   135.0f, 180.0f,
                                       -180.0f, -135.0f, -91.0f, -90.0f};
  const std::vector<float> distances = {0.0f, 0.5f, 1.0f};
  const std::vector<float> elevations = {0.0f, 30.0f};

  for (auto layout : layouts) {
    for (float elevation : elevations) {
      for (float distance : distances) {
        std::vector<std::vector<roar_polar_t>> frames;
        frames.reserve(azimuths.size());
        for (float azimuth : azimuths) {
          frames.push_back({{azimuth, elevation, distance}});
        }
        const PerFrameObjectElement elem = {
            .id = 0,
            .num_objects = 1,
            .base_frequency = 240.0f,
            .frames = frames,
        };
        const std::string context = absl::StrFormat(
            "OpenLayoutRearAzimuths (layout=%d, el=%.1f, dist=%.2f)", layout,
            elevation, distance);

        RunPerFrameObjectEquivalenceTest(layout, {elem}, context);
      }
    }
  }
}

// Verifies layerwise vertical panning, exact layer matches, and out-of-layer
// distance projection (`distance *= cos(elevation)`, including ±90° poles
// collapsing into the pure DBAP branch).
TEST(ObjectPanningTest,
     ElevationProjectionAndLayerTransitions_RenderEquivalently) {
  const std::vector<roar_layout_t> layouts = GetAllLoudspeakerLayouts();
  const std::vector<float> elevations = {-90.0f, -30.0f, 0.0f, 15.0f,
                                         30.0f,  60.0f,  90.0f};
  const std::vector<float> distances = {0.5f, 1.0f};

  for (auto layout : layouts) {
    for (float distance : distances) {
      std::vector<std::vector<roar_polar_t>> frames;
      frames.reserve(elevations.size());
      for (float elevation : elevations) {
        frames.push_back({{40.0f, elevation, distance}});
      }
      const PerFrameObjectElement elem = {
          .id = 0,
          .num_objects = 1,
          .base_frequency = 260.0f,
          .frames = frames,
      };
      const std::string context = absl::StrFormat(
          "ElevationProjection (layout=%d, dist=%.2f)", layout, distance);

      RunPerFrameObjectEquivalenceTest(layout, {elem}, context);
    }
  }
}

// Verifies interleaved per-frame stationary repeats (gain cache hits), abrupt
// moves across disjoint speakers (ramp interpolation with channel fade-in,
// fade-out, and silent channels), VBAP-to-DBAP transitions, returning to prior
// coordinates, and identical-gain fallback on Mono (VogPanner).
TEST(ObjectPanningTest,
     PerFrameStationaryAndMovingTransitions_RenderEquivalently) {
  const std::vector<roar_layout_t> layouts = GetAllLoudspeakerLayouts();
  const roar_polar_t pos_a = {/*azimuth=*/30.0f, /*elevation=*/0.0f,
                              /*distance=*/1.0f};
  const roar_polar_t pos_b = {/*azimuth=*/-135.0f, /*elevation=*/35.0f,
                              /*distance=*/1.0f};
  const roar_polar_t pos_c = {/*azimuth=*/45.0f, /*elevation=*/0.0f,
                              /*distance=*/0.0f};
  const roar_polar_t pos_d = {/*azimuth=*/-60.0f, /*elevation=*/20.0f,
                              /*distance=*/0.7f};
  const PerFrameObjectElement elem = {
      .id = 0,
      .num_objects = 1,
      .base_frequency = 300.0f,
      .frames = {{pos_a},
                 {pos_a},
                 {pos_a},
                 {pos_b},
                 {pos_b},
                 {pos_c},
                 {pos_c},
                 {pos_a},
                 {pos_d}},
  };

  for (auto layout : layouts) {
    const std::string context =
        absl::StrFormat("StationaryAndMovingTransitions (layout=%d)", layout);

    RunPerFrameObjectEquivalenceTest(layout, {elem}, context);
  }
}

// Verifies multi-element object accumulation when multiple 2-object elements
// are registered with non-monotonic element IDs and updated independently
// across static, far-field moving, elevated, and near-field trajectories.
TEST(ObjectPanningTest,
     MultipleObjectElementsOutOfOrderIds_RenderEquivalently) {
  const std::vector<roar_layout_t> layouts = GetAllOutputLayouts();
  const std::vector<PerFrameObjectElement> elements = {
      {
          .id = 30,
          .num_objects = 2,
          .base_frequency = 200.0f,
          .frames =
              {
                  {{30.0f, 0.0f, 1.0f}, {-30.0f, 0.0f, 1.0f}},
                  {{30.0f, 0.0f, 1.0f}, {-30.0f, 0.0f, 1.0f}},
                  {{90.0f, 15.0f, 1.0f}, {-90.0f, -10.0f, 1.0f}},
                  {{150.0f, 30.0f, 1.0f}, {-150.0f, 30.0f, 1.0f}},
                  {{150.0f, 30.0f, 1.0f}, {-150.0f, 30.0f, 1.0f}},
                  {{0.0f, 0.0f, 1.0f}, {180.0f, 0.0f, 1.0f}},
              },
      },
      {
          .id = 10,
          .num_objects = 2,
          .base_frequency = 260.0f,
          .frames =
              {
                  {{0.0f, 0.0f, 0.0f}, {45.0f, 0.0f, 0.25f}},
                  {{20.0f, 10.0f, 0.5f}, {-45.0f, 15.0f, 0.7f}},
                  {{60.0f, 25.0f, 0.95f}, {-110.0f, 35.0f, 1.0f}},
                  {{60.0f, 25.0f, 0.95f}, {-110.0f, 35.0f, 1.0f}},
                  {{-30.0f, 0.0f, 0.0f}, {120.0f, 0.0f, 0.4f}},
                  {{10.0f, 45.0f, 0.8f}, {-10.0f, -20.0f, 1.0f}},
              },
      },
      {
          .id = 40,
          .num_objects = 2,
          .base_frequency = 320.0f,
          .frames =
              {
                  {{-120.0f, 45.0f, 1.0f}, {120.0f, 45.0f, 1.0f}},
                  {{-120.0f, 45.0f, 1.0f}, {120.0f, 45.0f, 1.0f}},
                  {{-120.0f, 45.0f, 1.0f}, {120.0f, 45.0f, 1.0f}},
                  {{-60.0f, 0.0f, 0.6f}, {60.0f, 0.0f, 0.6f}},
                  {{-60.0f, 0.0f, 0.6f}, {60.0f, 0.0f, 0.6f}},
                  {{0.0f, 90.0f, 1.0f}, {0.0f, -90.0f, 1.0f}},
              },
      },
      {
          .id = 20,
          .num_objects = 2,
          .base_frequency = 380.0f,
          .frames =
              {
                  {{15.0f, -15.0f, 0.7f}, {-15.0f, 20.0f, 0.3f}},
                  {{-75.0f, 30.0f, 1.0f}, {75.0f, 0.0f, 0.0f}},
                  {{-75.0f, 30.0f, 1.0f}, {75.0f, 0.0f, 0.0f}},
                  {{135.0f, 10.0f, 0.95f}, {-135.0f, 10.0f, 0.95f}},
                  {{0.0f, 0.0f, 0.5f}, {90.0f, 30.0f, 1.0f}},
                  {{15.0f, -15.0f, 0.7f}, {-15.0f, 20.0f, 0.3f}},
              },
      },
  };

  for (auto layout : layouts) {
    const std::string context = absl::StrFormat(
        "MultipleObjectElementsOutOfOrderIds (layout=%d)", layout);

    RunPerFrameObjectEquivalenceTest(layout, elements, context);
  }
}

}  // namespace
}  // namespace roar_equivalence_testing
