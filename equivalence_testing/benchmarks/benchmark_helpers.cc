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

#include "equivalence_testing/benchmarks/benchmark_helpers.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/types/span.h"
#include "equivalence_testing/test_helpers.h"
#include "include/roar.h"

namespace roar_equivalence_testing {
namespace {

float WrapAzimuth(float deg) {
  while (deg > 180.0f) deg -= 360.0f;
  while (deg < -180.0f) deg += 360.0f;
  return deg;
}

// Builds a `num_steps`-frame trajectory of object pairs cycling through the
// supplied `elevations` and `distances` tables.
std::vector<std::vector<roar_metadata_t>> CreateMovingObjectPairTrajectory(
    size_t num_pairs, size_t num_steps, absl::Span<const float> elevations,
    absl::Span<const float> distances, uint32_t frame_size) {
  ABSL_CHECK_GT(num_steps, 0u);
  ABSL_CHECK(!elevations.empty());
  ABSL_CHECK(!distances.empty());

  const float step_deg = 360.0f / static_cast<float>(num_steps);
  // Stagger the second object in each pair so paired objects move out of phase.
  const size_t el_offset = elevations.size() / 2;
  constexpr size_t kDistOffset = 3;

  std::vector<std::vector<roar_metadata_t>> trajectory;
  trajectory.reserve(num_steps);
  for (size_t step = 0; step < num_steps; ++step) {
    std::vector<roar_metadata_t> step_metadatas;
    step_metadatas.reserve(num_pairs);
    for (size_t i = 0; i < num_pairs; ++i) {
      const float az0 = WrapAzimuth(10.0f * i + step_deg * step);
      const float az1 = WrapAzimuth(-10.0f * i - step_deg * step);
      const float el0 = elevations[(step + i) % elevations.size()];
      const float el1 = elevations[(step + i + el_offset) % elevations.size()];
      const float dist0 = distances[(step + i) % distances.size()];
      const float dist1 =
          distances[(step + i + kDistOffset) % distances.size()];
      const std::vector<roar_polar_t> positions = {
          {.azimuth = az0, .elevation = el0, .distance = dist0},
          {.azimuth = az1, .elevation = el1, .distance = dist1},
      };
      step_metadatas.push_back(CreateObjectMetadata(positions, frame_size));
    }
    trajectory.push_back(std::move(step_metadatas));
  }
  return trajectory;
}

}  // namespace

std::unique_ptr<RendererInstance> RendererInstance::Create(
    RendererEngine engine, const roar_config_t& config) {
  roar_t* handle = (engine == RendererEngine::kOar) ? oar_create(&config)
                                                    : roar_create(&config);
  if (!handle) {
    return nullptr;
  }
  return std::unique_ptr<RendererInstance>(
      new RendererInstance(engine, handle));
}

RendererInstance::RendererInstance(RendererEngine engine, roar_t* handle)
    : engine_(engine), handle_(handle) {}

RendererInstance::~RendererInstance() {
  if (handle_ != nullptr) {
    if (engine_ == RendererEngine::kOar) {
      oar_destroy(handle_);
    } else {
      roar_destroy(handle_);
    }
  }
}

int RendererInstance::AddAudioGroup() {
  return (engine_ == RendererEngine::kOar) ? oar_add_audio_group(handle_)
                                           : roar_add_audio_group(handle_);
}

int RendererInstance::AddAudioElement(
    uint32_t gid, uint32_t id, const roar_audio_element_config_t& config) {
  return (engine_ == RendererEngine::kOar)
             ? oar_add_audio_element(handle_, gid, id, &config)
             : roar_add_audio_element(handle_, gid, id, &config);
}

int RendererInstance::UpdateAudioElementMetadata(
    uint32_t id, const roar_metadata_t& metadata) {
  return (engine_ == RendererEngine::kOar)
             ? oar_update_audio_element_metadata(handle_, id, &metadata)
             : roar_update_audio_element_metadata(handle_, id, &metadata);
}

int RendererInstance::UpdateMetadata(uint32_t gid,
                                     const roar_metadata_t& metadata) {
  return (engine_ == RendererEngine::kOar)
             ? oar_update_metadata(handle_, gid, &metadata)
             : roar_update_metadata(handle_, gid, &metadata);
}

int RendererInstance::EnableHeadTracking(bool enable) {
  return (engine_ == RendererEngine::kOar)
             ? oar_enable_head_tracking(handle_, enable ? 1 : 0)
             : roar_enable_head_tracking(handle_, enable ? 1 : 0);
}

int RendererInstance::SetMetadataUnitToProcess(roar_metadata_type_t type,
                                               uint32_t samples) {
  return (engine_ == RendererEngine::kOar)
             ? oar_set_metadata_unit_to_process(handle_, type, samples)
             : roar_set_metadata_unit_to_process(handle_, type, samples);
}

int RendererInstance::UpdateAudioElementData(uint32_t id,
                                             roar_audio_block_t* data) {
  return (engine_ == RendererEngine::kOar)
             ? oar_update_audio_element_data(handle_, id, data)
             : roar_update_audio_element_data(handle_, id, data);
}

int RendererInstance::Render(roar_audio_block_t* output) {
  return (engine_ == RendererEngine::kOar) ? oar_render(handle_, output)
                                           : roar_render(handle_, output);
}

AudioBlock AudioBlock::CreateInput(uint32_t channels,
                                   uint32_t samples_per_channel,
                                   uint32_t sample_rate) {
  AudioBlock ab;
  ab.data = GetInputData(samples_per_channel, channels, sample_rate);
  ab.block = {
      .data = ab.data.data(),
      .channels = channels,
      .samples_per_channel = samples_per_channel,
  };
  return ab;
}

AudioBlock AudioBlock::CreateOutput(uint32_t channels,
                                    uint32_t samples_per_channel) {
  AudioBlock ab;
  ab.data = GetOutputBuffer(samples_per_channel, channels);
  ab.block = {
      .data = ab.data.data(),
      .channels = channels,
      .samples_per_channel = samples_per_channel,
  };
  return ab;
}

roar_audio_element_config_t CreateChannelConfig(roar_layout_t layout) {
  roar_audio_element_config_t cfg = {};
  cfg.type = ck_roar_channel_based;
  cfg.cbc.layout = layout;
  return cfg;
}

roar_audio_element_config_t CreateAmbisonicConfig(roar_hoa_t order) {
  roar_audio_element_config_t cfg = {};
  cfg.type = ck_roar_scene_based;
  cfg.sbc.order = order;
  return cfg;
}

roar_audio_element_config_t CreateObjectConfig(uint32_t num_objects) {
  roar_audio_element_config_t cfg = {};
  cfg.type = ck_roar_object_based;
  cfg.obc.num_objects = num_objects;
  return cfg;
}

void AddWorldLockedParameter(roar_audio_element_config_t& config) {
  config.parameters.flags |=
      ROAR_PARAMETER_SET_FLAG_IAMF_ELEMENT_RENDERING_CONFIG;
  config.parameters.element_rendering_config.headphones_rendering_mode =
      ck_roar_world_locked;
  config.parameters.element_rendering_config.binaural_filter_profile =
      ck_roar_ambient;
}

std::vector<roar_metadata_t> CreateObjectPairMetadatas(size_t num_pairs,
                                                       uint32_t frame_size) {
  std::vector<roar_metadata_t> metadatas;
  metadatas.reserve(num_pairs);
  for (size_t i = 0; i < num_pairs; ++i) {
    const float azimuth0 = 10.0f * i;
    const float azimuth1 = -azimuth0;
    std::vector<roar_polar_t> positions = {
        {.azimuth = azimuth0, .elevation = 0.0f, .distance = 1.0f},
        {.azimuth = azimuth1, .elevation = 0.0f, .distance = 1.0f},
    };
    metadatas.push_back(CreateObjectMetadata(positions, frame_size));
  }
  return metadatas;
}

std::vector<roar_metadata_t> CreateHeadRotationMetadatas(uint32_t frame_size) {
  struct Rotation {
    float w, x, y, z;
  };
  const std::vector<Rotation> rotations = {
      {1.0f, 0.0f, 0.0f, 0.0f},
      {0.7071068f, 0.0f, 0.7071068f, 0.0f},
      {0.7071068f, 0.7071068f, 0.0f, 0.0f},
      {0.7071068f, 0.0f, 0.0f, 0.7071068f},
      {-0.7f, 0.3f, -0.2f, 0.6f},
  };
  std::vector<roar_metadata_t> metadata_list;
  metadata_list.reserve(rotations.size());
  for (const auto& rot : rotations) {
    roar_metadata_t meta = {};
    meta.type = ck_roar_metadata_head_rotation;
    meta.head_rotation.w = rot.w;
    meta.head_rotation.x = rot.x;
    meta.head_rotation.y = rot.y;
    meta.head_rotation.z = rot.z;
    meta.duration = frame_size;
    metadata_list.push_back(meta);
  }
  return metadata_list;
}

std::vector<std::vector<roar_metadata_t>>
CreateMovingObjectPairTrajectoryUnitDistance(size_t num_pairs, size_t num_steps,
                                             uint32_t frame_size) {
  // Keep elevations within [0, 30] degrees (the 9.1.6 speaker layer bounds) so
  // unit distance is not projected by cos(elevation) into blended VBAP+DBAP.
  static constexpr float kElevations[] = {0.0f,  7.5f,  15.0f, 22.5f,
                                          30.0f, 22.5f, 15.0f, 7.5f};
  static constexpr float kDistances[] = {1.0f};
  return CreateMovingObjectPairTrajectory(num_pairs, num_steps, kElevations,
                                          kDistances, frame_size);
}

std::vector<std::vector<roar_metadata_t>>
CreateMovingObjectPairTrajectoryVaryingDistance(size_t num_pairs,
                                                size_t num_steps,
                                                uint32_t frame_size) {
  static constexpr float kElevations[] = {0.0f,  15.0f, 30.0f, 45.0f,
                                          30.0f, 15.0f, 0.0f,  -15.0f};
  // Sweeps pure DBAP (0.0), Zone 1 (0.25), Zone 1/2 boundary (0.5), Zone 2
  // (0.7), Zone 3 (0.95), and pure VBAP (1.0).
  static constexpr float kDistances[] = {0.0f,  0.25f, 0.5f, 0.7f,
                                         0.95f, 1.0f,  0.7f, 0.25f};
  return CreateMovingObjectPairTrajectory(num_pairs, num_steps, kElevations,
                                          kDistances, frame_size);
}

std::vector<roar_metadata_t> CreateAnimatedObjectPairMetadatas(
    size_t num_pairs, uint32_t duration) {
  std::vector<roar_metadata_t> metadatas;
  metadatas.reserve(num_pairs);
  for (size_t i = 0; i < num_pairs; ++i) {
    const float az0_start = -120.0f + 15.0f * static_cast<float>(i % 8);
    const float az0_end = 120.0f - 10.0f * static_cast<float>(i % 8);
    const std::vector<roar_animated_polar_t> positions = {
        {
            .animation_type = ck_roar_animation_type_linear,
            .azimuth = {.start = az0_start, .end = az0_end},
            .elevation = {.start = -15.0f, .end = 45.0f},
            .distance = {.start = 0.2f, .end = 1.0f},
        },
        {
            .animation_type = ck_roar_animation_type_linear,
            .azimuth = {.start = -az0_start, .end = -az0_end},
            .elevation = {.start = 45.0f, .end = -15.0f},
            .distance = {.start = 1.0f, .end = 0.2f},
        },
    };
    metadatas.push_back(CreateAnimatedObjectMetadata(positions, duration));
  }
  return metadatas;
}

bool HasNonZeroSample(absl::Span<const float> samples) {
  return std::any_of(samples.begin(), samples.end(),
                     [](float sample) { return sample != 0.0f; });
}

std::vector<uint32_t> SetupObjectElements(
    RendererInstance& renderer, int group_id, size_t num_pairs,
    const roar_audio_element_config_t& element_cfg,
    roar_audio_block_t* input_block,
    absl::Span<const roar_metadata_t> metadatas) {
  if (!metadatas.empty()) {
    ABSL_CHECK_EQ(metadatas.size(), num_pairs);
  }

  std::vector<uint32_t> element_ids;
  element_ids.reserve(num_pairs);

  for (size_t i = 0; i < num_pairs; ++i) {
    const uint32_t element_id = 10 + i;
    ABSL_CHECK_EQ(renderer.AddAudioElement(group_id, element_id, element_cfg),
                  0);
    if (!metadatas.empty()) {
      ABSL_CHECK_EQ(
          renderer.UpdateAudioElementMetadata(element_id, metadatas[i]), 0);
    }
    if (input_block != nullptr) {
      ABSL_CHECK_EQ(renderer.UpdateAudioElementData(element_id, input_block),
                    0);
    }
    element_ids.push_back(element_id);
  }
  return element_ids;
}

}  // namespace roar_equivalence_testing
