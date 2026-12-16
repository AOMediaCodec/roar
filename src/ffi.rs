// Copyright (c) 2026, Alliance for Open Media. All rights reserved
//
// This source code is subject to the terms of the BSD 3-Clause Clear License
// and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
// License was not distributed with this source code in the LICENSE file, you
// can obtain it at www.aomedia.org/license/software-license/bsd-3-c-c. If the
// Alliance for Open Media Patent License 1.0 was not distributed with this
// source code in the PATENTS file, you can obtain it at
// www.aomedia.org/license/patent.

//! C API for Rust Open Audio Renderer (ROAR)
//!
//! All `#[unsafe(no_mangle)] extern "C"` functions live here and nowhere else.
//! Every function is a thin dispatcher that validates raw pointer arguments,
//! delegates to pure-safe functions, and converts `Result` back to C-style error codes.
//! Fallible functions wrap their execution inside `std::panic::catch_unwind`, while infallible
//! getters return directly after null-pointer validation.
//!
//! # Handle Representation Invariant
//!
//! Every live, non-null `*mut roar_t` returned by `roar_create` (and not yet passed to
//! `roar_destroy`) was produced by `Box::into_raw(Box::new(FfiWrapper { .. }))` and therefore
//! points to a single live, properly aligned, initialized `FfiWrapper` allocation valid for reads
//! and writes of `size_of::<FfiWrapper>()` bytes.

use crate::c_types::{
    roar_audio_block_t, roar_audio_element_config_t, roar_config_t, roar_metadata_t,
    roar_metadata_type_t, roar_t,
};
use crate::common::definitions::{
    Decibels, GroupId, OarError, PlanarBufferMut, PlanarBufferRef, Samples,
    MAX_OUTPUT_CHANNEL_COUNT, ROAR_STATUS_OK,
};
use std::os::raw::c_int;

/// Maximum number of active elements whose channel slice tables are constructed on the stack
/// during `roar_render` without heap allocation.
const MAX_STACK_RENDER_ELEMENTS: usize = 16;

/// Maximum total input channels across all active elements whose slice references are stored on
/// the stack during `roar_render` without heap allocation.
const MAX_STACK_RENDER_CHANNELS: usize = 32;

/// Pre-allocated planar sample storage for a single registered audio element across FFI blocks.
///
/// Allocating `data` once when the element is added via `roar_add_audio_element` avoids
/// per-block heap allocations and deallocations in `roar_update_audio_element_data` and
/// `roar_render`.
struct ElementInputBuffer {
    /// Unique identifier of the registered audio element.
    id: u32,
    /// Number of input channels configured for this element.
    channels: usize,
    /// Contiguous planar audio samples of length `channels * samples_per_channel`.
    data: Vec<f32>,
    /// Whether fresh input samples have been supplied for the upcoming `roar_render` call.
    present: bool,
}

impl ElementInputBuffer {
    /// Creates a pre-allocated planar input buffer for an audio element.
    ///
    /// Reserves capacity for `channels * samples_per_channel` samples without zero-filling so that
    /// the first `roar_update_audio_element_data` call writes the buffer only once.
    ///
    /// # Arguments
    /// * `id` - Unique identifier of the audio element.
    /// * `channels` - Number of input channels for the element.
    /// * `samples_per_channel` - Number of samples per channel per render block.
    fn new(id: u32, channels: usize, samples_per_channel: usize) -> Self {
        Self {
            id,
            channels,
            data: Vec::with_capacity(channels * samples_per_channel),
            present: false,
        }
    }

    /// Copies planar samples from `src` into the pre-allocated buffer and marks the element as
    /// present for the next render pass.
    ///
    /// # Arguments
    /// * `src` - Contiguous planar sample slice of length `self.channels * samples_per_channel`.
    fn store_planar_samples(&mut self, src: &[f32]) {
        debug_assert!(
            src.len() <= self.data.capacity(),
            "planar sample slice length {} exceeds pre-allocated capacity {}",
            src.len(),
            self.data.capacity()
        );
        // Clearing and extending into the pre-reserved capacity copies `src` in a single `memcpy`
        // without an initial zero-fill pass and without reallocating across subsequent blocks.
        self.data.clear();
        self.data.extend_from_slice(src);
        self.present = true;
    }
}

/// Populates `channel_slices` with per-channel sample slices for every present element in `inputs`.
///
/// # Arguments
/// * `inputs` - Registered element input buffers to scan for `present` entries.
/// * `samples_len` - Number of samples per channel in each planar buffer.
/// * `channel_slices` - Destination slice whose length equals the total channel count across all
///   present elements.
fn fill_channel_slices<'a>(
    inputs: &'a [ElementInputBuffer],
    samples_len: usize,
    channel_slices: &mut [&'a [f32]],
) {
    let mut channel_offset = 0;
    for entry in inputs.iter().filter(|e| e.present) {
        for (slot, chunk) in channel_slices[channel_offset..channel_offset + entry.channels]
            .iter_mut()
            .zip(entry.data.chunks_exact(samples_len))
        {
            *slot = chunk;
        }
        channel_offset += entry.channels;
    }
    debug_assert_eq!(
        channel_offset,
        channel_slices.len(),
        "filled channel count {channel_offset} did not match destination length {}",
        channel_slices.len()
    );
}

/// Builds `(element_id, PlanarBufferRef)` descriptors in `input_refs` for every present element in
/// `inputs`, borrowing per-channel slices from `channel_slices`.
///
/// # Arguments
/// * `inputs` - Registered element input buffers to scan for `present` entries.
/// * `channel_slices` - Per-channel slices previously populated by `fill_channel_slices`.
/// * `expected_samples` - Frame size in samples per channel configured on the renderer.
/// * `input_refs` - Destination slice whose length equals the number of present elements.
fn fill_input_refs<'a, 'b>(
    inputs: &[ElementInputBuffer],
    channel_slices: &'b [&'a [f32]],
    expected_samples: Samples,
    input_refs: &mut [(u32, PlanarBufferRef<'a, 'b>)],
) -> Result<(), OarError> {
    let mut slice_offset = 0;
    for (dst, entry) in input_refs.iter_mut().zip(inputs.iter().filter(|e| e.present)) {
        let elem_slices = &channel_slices[slice_offset..slice_offset + entry.channels];
        let buf_ref = PlanarBufferRef::new(elem_slices, entry.channels, expected_samples)?;
        *dst = (entry.id, buf_ref);
        slice_offset += entry.channels;
    }
    debug_assert_eq!(
        slice_offset,
        channel_slices.len(),
        "consumed channel slice count {slice_offset} did not match available length {}",
        channel_slices.len()
    );
    Ok(())
}

/// Opaque FFI state backing a `roar_t` handle, pairing the core `RoarRenderer` with persistent
/// per-element planar input buffers.
struct FfiWrapper {
    /// Core Rust audio renderer.
    renderer: crate::renderer::RoarRenderer,
    /// Pre-allocated planar input buffers for each registered audio element.
    // Safety invariant: `inputs` contains at most one entry per element ID, and an entry with
    // `(id, channels)` exists in `inputs` if and only if `renderer.element_channels(id)` returns
    // `Some(channels)`. Maintained by `roar_create`, `roar_add_audio_element`, and
    // `roar_remove_audio_element`.
    inputs: Vec<ElementInputBuffer>,
}

impl FfiWrapper {
    /// Registers a pre-allocated planar input buffer for element `id`.
    ///
    /// Maintains `FfiWrapper::inputs`'s safety invariant when called immediately after
    /// `renderer.add_element` succeeds.
    ///
    /// # Arguments
    /// * `id` - Unique identifier of the newly added audio element.
    /// * `channels` - Number of channels required by the element configuration.
    fn add_element_buffer(&mut self, id: u32, channels: usize) {
        let samples_per_channel = self.renderer.config().samples_per_channel().value() as usize;
        self.inputs.push(ElementInputBuffer::new(id, channels, samples_per_channel));
    }

    /// Removes the pre-allocated planar input buffer for element `id`, if present.
    ///
    /// Maintains `FfiWrapper::inputs`'s safety invariant when called immediately after
    /// `renderer.remove_element` succeeds.
    ///
    /// # Arguments
    /// * `id` - Unique identifier of the audio element being removed.
    fn remove_element_buffer(&mut self, id: u32) {
        if let Some(pos) = self.inputs.iter().position(|entry| entry.id == id) {
            self.inputs.remove(pos);
        }
    }

    /// Returns a mutable reference to the pre-allocated input buffer for element `id`.
    ///
    /// # Arguments
    /// * `id` - Unique identifier of the target audio element.
    fn element_buffer_mut(&mut self, id: u32) -> Option<&mut ElementInputBuffer> {
        self.inputs.iter_mut().find(|entry| entry.id == id)
    }

    /// Returns whether at least one registered element has input samples queued for the next
    /// `roar_render` call.
    fn has_present_inputs(&self) -> bool {
        self.inputs.iter().any(|entry| entry.present)
    }

    /// Clears the `present` flag on all registered element buffers after a render attempt while
    /// retaining each element's heap allocation for subsequent blocks.
    fn clear_present_flags(&mut self) {
        for entry in &mut self.inputs {
            entry.present = false;
        }
    }

    /// Renders one block of audio from the currently `present` element buffers into a pre-zeroed
    /// `out_buf` and unconditionally resets all `present` flags before returning.
    ///
    /// # Arguments
    /// * `out_buf` - Validated, pre-zeroed mutable planar output buffer receiving the rendered
    ///   audio frame.
    fn render_present_inputs(
        &mut self,
        out_buf: &mut PlanarBufferMut<'_, '_>,
    ) -> Result<(), OarError> {
        let render_result = self.render_present_inputs_inner(out_buf);
        self.clear_present_flags();
        render_result
    }

    /// Constructs per-channel slice tables and invokes `RoarRenderer::render_into_zeroed` for all
    /// currently `present` elements.
    ///
    /// Uses stack-allocated slice and descriptor arrays for standard configurations
    /// (`<= MAX_STACK_RENDER_ELEMENTS` and `<= MAX_STACK_RENDER_CHANNELS`), falling back to heap
    /// allocation only for larger mixes.
    fn render_present_inputs_inner(
        &mut self,
        out_buf: &mut PlanarBufferMut<'_, '_>,
    ) -> Result<(), OarError> {
        let expected_samples = self.renderer.config().samples_per_channel();
        let samples_len = expected_samples.value() as usize;

        let mut present_elements = 0usize;
        let mut total_present_channels = 0usize;
        for entry in &self.inputs {
            if entry.present {
                present_elements += 1;
                total_present_channels += entry.channels;
            }
        }

        let empty_ref = PlanarBufferRef::new(&[], 0, expected_samples)?;

        // Construct per-channel slice references and `PlanarBufferRef` descriptors on the stack
        // for standard configurations (`<= 16` elements and `<= 32` total channels) to avoid
        // per-block heap allocations during real-time rendering.
        if present_elements <= MAX_STACK_RENDER_ELEMENTS
            && total_present_channels <= MAX_STACK_RENDER_CHANNELS
        {
            let mut channel_slices: [&[f32]; MAX_STACK_RENDER_CHANNELS] =
                [&[]; MAX_STACK_RENDER_CHANNELS];
            fill_channel_slices(
                &self.inputs,
                samples_len,
                &mut channel_slices[..total_present_channels],
            );

            let mut input_refs: [(u32, PlanarBufferRef<'_, '_>); MAX_STACK_RENDER_ELEMENTS] =
                [(0, empty_ref); MAX_STACK_RENDER_ELEMENTS];
            fill_input_refs(
                &self.inputs,
                &channel_slices[..total_present_channels],
                expected_samples,
                &mut input_refs[..present_elements],
            )?;

            self.renderer.render_into_zeroed(&input_refs[..present_elements], out_buf)
        } else {
            let mut channel_slices: Vec<&[f32]> = vec![&[]; total_present_channels];
            fill_channel_slices(&self.inputs, samples_len, &mut channel_slices);

            let mut input_refs: Vec<(u32, PlanarBufferRef<'_, '_>)> =
                vec![(0, empty_ref); present_elements];
            fill_input_refs(&self.inputs, &channel_slices, expected_samples, &mut input_refs)?;

            self.renderer.render_into_zeroed(&input_refs, out_buf)
        }
    }
}

/// Converts a `roar_audio_block_t` into a validated, zero-initialized `PlanarBufferMut`.
///
/// Zero-writes `output_block.data` before forming `&mut [f32]` so C callers may pass
/// uninitialized output buffers without triggering Rust undefined behavior; `roar_render` then
/// delegates to `RoarRenderer::render_into_zeroed` to avoid a second zeroing pass.
///
/// # Safety
/// When `output_block.data` is non-null and properly aligned for `f32`,
/// `output_block.channels` is in `1..=MAX_OUTPUT_CHANNEL_COUNT`, and
/// `(output_block.channels as usize) * (samples.value() as usize) * size_of::<f32>() <=
/// isize::MAX`, the caller must guarantee that:
/// - `output_block.data` points within a single live allocation (without address-space wraparound)
///   valid for reads and writes of at least
///   `(output_block.channels as usize) * (samples.value() as usize)` consecutive `f32` elements
///   (which may be uninitialized on entry), and that allocation remains live for the entire
///   lifetime `'a`.
/// - That memory region is disjoint from `output_block` and `slices_array` and is not accessed
///   through any other pointer or reference for the entire lifetime `'a`.
///
/// If these preconditions hold and this function returns `Ok(_)`, all
/// `(output_block.channels as usize) * (samples.value() as usize)` `f32` elements starting at
/// `output_block.data` have been initialized to `0.0f32`.
unsafe fn block_to_planar_buffer_mut<'a, 'b>(
    output_block: &'a mut roar_audio_block_t,
    slices_array: &'b mut [&'a mut [f32]; MAX_OUTPUT_CHANNEL_COUNT],
    samples: Samples,
) -> Result<PlanarBufferMut<'a, 'b>, OarError> {
    let out_channels = output_block.channels as usize;
    if output_block.data.is_null()
        || !output_block.data.is_aligned()
        || out_channels == 0
        || out_channels > MAX_OUTPUT_CHANNEL_COUNT
    {
        return Err(OarError::InvalidParameter);
    }
    output_block.samples_per_channel = samples.value();
    let samples_usize = samples.value() as usize;
    let total_samples = out_channels
        .checked_mul(samples_usize)
        .filter(|&total| total <= isize::MAX as usize / std::mem::size_of::<f32>())
        .ok_or(OarError::InvalidParameter)?;
    // SAFETY:
    // - `output_block.data` was verified non-null and aligned for `f32`, `out_channels` is in
    //   `1..=MAX_OUTPUT_CHANNEL_COUNT`, and `total_samples * size_of::<f32>() <= isize::MAX`.
    // - By this function's `# Safety` precondition, `output_block.data` points within a single
    //   live allocation (without address-space wraparound) valid for writes of `total_samples`
    //   consecutive `f32` elements, disjoint from `output_block` and `slices_array`, and not
    //   accessed through any other pointer or reference for `'a`.
    // - Postcondition: all `total_samples * size_of::<f32>()` bytes are initialized to `0u8`,
    //   which is the valid IEEE-754 bit pattern for `+0.0f32`.
    unsafe { std::ptr::write_bytes(output_block.data, 0, total_samples) };
    // SAFETY:
    // - `output_block.data` is non-null and aligned for `f32`, and
    //   `total_samples * size_of::<f32>() <= isize::MAX`.
    // - By `# Safety`, `output_block.data` points within a single live allocation (without
    //   address-space wraparound) valid for reads and writes of `total_samples` consecutive `f32`
    //   elements that remains live and unaliased (disjoint from `output_block` and `slices_array`
    //   and not accessed through any other pointer or reference) for the entire lifetime `'a`.
    // - By the `write_bytes` postcondition immediately above, all `total_samples` elements are
    //   initialized valid `f32` values (`0.0f32`).
    let full_slice = unsafe { std::slice::from_raw_parts_mut(output_block.data, total_samples) };
    for (slot, chunk) in slices_array.iter_mut().zip(full_slice.chunks_exact_mut(samples_usize)) {
        *slot = chunk;
    }
    PlanarBufferMut::new(&mut slices_array[..out_channels], out_channels, samples)
}

/// Creates a new ROAR renderer object.
///
/// Returns a pointer to the created `roar_t` object on success, or `null_mut()` on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `config` points to a valid, initialized `roar_config_t` structure.
/// - The pointer is safe to read for the duration of this function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_create(config: *const roar_config_t) -> *mut roar_t {
    std::panic::catch_unwind(|| {
        if config.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: We checked that `config` is not null. The caller guarantees that `config`
        // points to a valid, initialized `roar_config_t` structure.
        let config_ref = unsafe { &*config };
        let oar_config = match crate::common::definitions::Config::try_from(*config_ref) {
            Ok(c) => c,
            Err(_) => return std::ptr::null_mut(),
        };
        let renderer = match crate::renderer::RoarRenderer::create(&oar_config) {
            Ok(r) => r,
            Err(_) => return std::ptr::null_mut(),
        };
        let wrapper = FfiWrapper { renderer, inputs: Vec::new() };
        // Box the wrapper and return it as a `roar_t` pointer.
        Box::into_raw(Box::new(wrapper)) as *mut roar_t
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Destroys a ROAR renderer object.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid ROAR object returned by `roar_create`, or is null.
/// - The object has not been destroyed already and is not accessed concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_destroy(roar: *mut roar_t) {
    let _ = std::panic::catch_unwind(|| {
        if roar.is_null() {
            return;
        }
        // SAFETY: The caller guarantees `roar` is a valid pointer returned by `roar_create`
        // and has not been destroyed yet.
        unsafe {
            // Cast `roar_t` to its real type, `FfiWrapper`, and reconstruct the Box for
            // deallocation.
            let _ = Box::from_raw(roar as *mut FfiWrapper);
        }
    });
}

/// Adds a new audio group to the renderer.
///
/// Returns the group ID (0 or 1) on success, or a negative error code (e.g. `-22` for invalid
/// param, `-12` for out of memory, `-16` if group limit reached) on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_add_audio_group(roar: *mut roar_t) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        match wrapper.renderer.add_audio_group() {
            Ok(new_id) => new_id as c_int,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Adds a new audio element to the renderer.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param,
/// `-12` for out of memory) on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
/// - `config` points to a readable, aligned `roar_audio_element_config_t` structure whose `r#type`,
///   `parameters.flags`, active `config` union variant, and any `parameters` sub-structs enabled in
///   `parameters.flags` are initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_add_audio_element(
    roar: *mut roar_t,
    gid: u32,
    id: u32,
    config: *const roar_audio_element_config_t,
) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() || config.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        // SAFETY: We checked that `config` is not null. The caller guarantees that `config` points
        // to an aligned `roar_audio_element_config_t` whose active fields are initialized.
        let safe_config = match unsafe { roar_audio_element_config_t::from_raw(config) } {
            Ok(c) => c,
            Err(e) => return e.into(),
        };

        let group_id = match GroupId::try_from(gid) {
            Ok(id) => id,
            Err(e) => return e.into(),
        };

        let channels = safe_config.channels().get();
        match wrapper.renderer.add_element(group_id, id, &safe_config) {
            Ok(()) => {
                wrapper.add_element_buffer(id, channels);
                ROAR_STATUS_OK
            }
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Removes an audio element from the renderer.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` if element not
/// found or invalid param) on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_remove_audio_element(roar: *mut roar_t, id: u32) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        match wrapper.renderer.remove_element(id) {
            Ok(()) => {
                wrapper.remove_element_buffer(id);
                ROAR_STATUS_OK
            }
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Updates metadata parameters for an audio element.
///
/// Supported metadata types:
/// - **Object positions** (`roar_metadata_object_positions_t`): 3D spatial coordinates supported
///   only on object-based audio elements.
///   - Duration must be specified. A value `<= 0` means the update will be silently dropped.
/// - **Gain** (`roar_metadata_gain_t`): Dynamic gain adjustment supported on all audio element
///   types.
///   - Duration must be specified. A value `<= 0` means the update will be silently dropped.
/// - **IAMF downmix mode** (`roar_metadata_iamf_downmix_mode_t`): Advisory metadata hint that takes
///   effect only when the element's current rendering path has a downmix consumer
///   (`DownmixRenderer`). When the element's current rendering path has no downmix consumer (such
///   as EAR fallback, OLR, or binaural OBR), the update is accepted and ignored (`ROAR_STATUS_OK`).
///   - Duration is optional. A value `<= 0` means the update will persist indefinitely (until a new
///     update is provided).
///
/// To update head rotation (which is always applied globally), use `roar_update_metadata` instead.
///
/// # Arguments
/// * `roar` - Pointer to the ROAR object.
/// * `id` - Unique element identifier (searched across all audio groups).
/// * `metadata` - Metadata payload to apply to the element.
///
/// # Returns
/// - `ROAR_STATUS_OK` (`0`) on success. For advisory metadata
///   (`ck_roar_metadata_iamf_downmix_mode`), `0` means "accepted" and also covers updates ignored
///   because the element's current rendering path has no downmix consumer.
/// - `-22` (`OarError::InvalidParameter`) for null pointers, invalid parameters, a non-existent
///   element `id`, or an invalid `mode` value (outside `{0, 1, 2, 4, 5, 6}`) when the element's
///   current rendering path has a downmix consumer.
/// - `-95` (`OarError::NotSupported`) for unknown metadata types, or non-advisory metadata
///   unsupported by the target element (e.g., object positions on a non-object element).
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
/// - `metadata` points to a readable, aligned `roar_metadata_t` structure for the duration of this
///   call whose `r#type`, `duration`, and active `value` union payload (and active nested union
///   fields) are initialized.
/// - When `metadata.r#type == ck_roar_metadata_gain`, `metadata.value.gain.param_type ==
///   ck_roar_param_multiple`, `metadata.duration > 0`, and `metadata.value.gain.value.gain_array`
///   is non-null and aligned for `f32`, `gain_array` points to a single live allocated object
///   containing at least `metadata.duration as usize` consecutive, properly initialized `f32`
///   elements (`(metadata.duration as usize) * size_of::<f32>()` bytes) without address-space
///   wraparound, valid for reads and not mutated concurrently for the duration of this call.
/// - When `metadata.r#type == ck_roar_metadata_object_positions`, `metadata.duration > 0`,
///   `metadata.value.object_positions.num_objects <= ROAR_MAX_NUMBER_OF_OBJECTS`, and `(param_type,
///   position_type)` selects a supported variant (`ck_roar_param_constant` or
///   `ck_roar_param_animated` paired with `ck_roar_polar` or `ck_roar_cartesian`), the first
///   `num_objects` entries of the active `positions` union array are initialized and valid for
///   reads for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_update_audio_element_metadata(
    roar: *mut roar_t,
    id: u32,
    metadata: *const roar_metadata_t,
) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() || metadata.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        if wrapper.renderer.element_channels(id).is_none() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: We checked that `metadata` is not null. The caller guarantees that `metadata`
        // points to a readable, aligned `roar_metadata_t` structure with initialized active fields
        // for the duration of this call.
        let meta_ref = unsafe { &*metadata };
        let meta_type = meta_ref.r#type;

        if meta_type == (roar_metadata_type_t::ck_roar_metadata_gain as u32) {
            // C liboar ignores gain updates with duration <= 0.
            if meta_ref.duration <= 0 {
                return ROAR_STATUS_OK;
            }
            let duration = match Samples::new(meta_ref.duration as u32) {
                Ok(s) => s,
                Err(e) => return e.into(),
            };
            // SAFETY: `meta_type` was verified to be `ck_roar_metadata_gain` and `duration > 0`.
            // The caller guarantees that `meta_ref.value.gain` has initialized active union fields
            // and, when `param_type == ck_roar_param_multiple` and `gain_array` is non-null and
            // aligned, `gain_array` points to a single live allocation of at least `duration`
            // consecutive, initialized `f32` elements valid for reads and not mutated concurrently
            // for the duration of this call.
            let gain = match unsafe { meta_ref.to_gain() } {
                Ok(g) => g,
                Err(e) => return e.into(),
            };
            // SAFETY: `meta_type` was verified to be `ck_roar_metadata_gain`, so `value.gain.id`
            // is initialized. Reading via pointer projection avoids copying inactive union padding.
            let gain_id = unsafe { (&raw const meta_ref.value.gain.id).read() };
            match wrapper.renderer.update_element_gain(id, gain_id, &gain, duration) {
                Ok(()) => ROAR_STATUS_OK,
                Err(e) => e.into(),
            }
        } else if meta_type == (roar_metadata_type_t::ck_roar_metadata_object_positions as u32) {
            // C liboar ignores position updates with duration <= 0.
            if meta_ref.duration <= 0 {
                return ROAR_STATUS_OK;
            }
            let duration = match Samples::new(meta_ref.duration as u32) {
                Ok(s) => s,
                Err(e) => return e.into(),
            };
            // SAFETY: `meta_type` was verified to be `ck_roar_metadata_object_positions` and
            // `duration > 0`. The caller guarantees that `meta_ref.value.object_positions` has
            // initialized header fields and that the first `num_objects` entries of the active
            // `positions` union array are initialized and valid for reads for the duration of this
            // call.
            let positions = match unsafe { meta_ref.to_positions() } {
                Ok(p) => p,
                Err(e) => return e.into(),
            };
            match wrapper.renderer.update_element_positions(id, &positions, duration) {
                Ok(()) => ROAR_STATUS_OK,
                Err(e) => e.into(),
            }
        } else if meta_type == (roar_metadata_type_t::ck_roar_metadata_iamf_downmix_mode as u32) {
            // Downmix mode metadata is advisory: when the element's active rendering path has no
            // downmix consumer, accept and ignore the update without validating `mode`.
            match wrapper.renderer.element_has_downmix_consumer(id) {
                Ok(true) => {}
                Ok(false) => return ROAR_STATUS_OK,
                Err(e) => return e.into(),
            }
            // C liboar treats downmix mode updates with duration <= 0 as infinite
            // (block-persisting).
            let duration = if meta_ref.duration <= 0 {
                None
            } else {
                match Samples::new(meta_ref.duration as u32) {
                    Ok(s) => Some(s),
                    Err(e) => return e.into(),
                }
            };
            let mode = match meta_ref.to_downmix_mode() {
                Ok(m) => m,
                Err(e) => return e.into(),
            };
            match wrapper.renderer.update_element_downmix_mode(id, mode, duration) {
                Ok(()) => ROAR_STATUS_OK,
                Err(e) => e.into(),
            }
        } else {
            OarError::NotSupported.into()
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Updates audio element data blocks for rendering.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param
/// / alignment / dimension mismatch) on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with exclusive access (no concurrent access and disjoint from `data`
///   and `(*data).data`) for the duration of this call.
/// - `data` is either null, misaligned for `roar_audio_block_t`, or points to a live, initialized
///   `roar_audio_block_t` valid for reads, disjoint from `roar`, and not mutated through any
///   access path for the duration of this call.
/// - When `roar`, `data`, and `(*data).data` are non-null, `data` is aligned for
///   `roar_audio_block_t`, `(*data).data` is aligned for `f32`, `id` is a registered audio
///   element, `(*data).channels == roar_get_number_of_audio_element_channels(roar, id)`, and
///   `(*data).samples_per_channel == roar_get_samples_per_channel(roar)`, `(*data).data` points
///   within a single live allocation (without address-space wraparound) containing at least
///   `channels * samples_per_channel` consecutive, initialized `f32` elements valid for reads,
///   disjoint from `roar`, and not mutated through any access path for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_update_audio_element_data(
    roar: *mut roar_t,
    id: u32,
    data: *mut roar_audio_block_t,
) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() || data.is_null() || !data.is_aligned() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: `roar` was checked non-null above. By `# Safety` and the module Handle
        // Representation Invariant, it points to a live, properly aligned, initialized
        // `FfiWrapper` valid for reads and writes with exclusive access (disjoint from `data` and
        // `(*data).data`) for the duration of this call.
        let wrapper = unsafe { &mut *roar.cast::<FfiWrapper>() };
        let expected_samples = wrapper.renderer.config().samples_per_channel().value() as usize;
        let Some(entry) = wrapper.element_buffer_mut(id) else {
            return OarError::InvalidParameter.into();
        };
        let expected_channels = entry.channels;

        // SAFETY: `data` was checked non-null and aligned above. By `# Safety`, it points to a
        // live, initialized `roar_audio_block_t` valid for reads, disjoint from `roar`, and not
        // mutated through any access path for the duration of this call.
        let block = unsafe { &*data };
        // SAFETY: By `FfiWrapper::inputs`'s safety invariant, `entry` exists if and only if `id`
        // is a registered audio element and `expected_channels` equals
        // `roar_get_number_of_audio_element_channels(roar, id)`, while `expected_samples` equals
        // `roar_get_samples_per_channel(roar)`. By `# Safety`, when `block.data` is non-null and
        // aligned for `f32` and the block dimensions match `(expected_channels, expected_samples)`,
        // `block.data` points within a single live allocation (without address-space wraparound)
        // containing at least `expected_channels * expected_samples` consecutive, initialized `f32`
        // elements valid for reads, disjoint from `roar` and from `entry.data` (a private heap
        // allocation owned by `FfiWrapper` and never exposed across FFI), and unmutated through any
        // access path for the lifetime of `src` (which ends before this function returns).
        let src = match unsafe { block.as_planar_slice(expected_channels, expected_samples) } {
            Ok(s) => s,
            Err(e) => return e.into(),
        };

        entry.store_planar_samples(src);
        ROAR_STATUS_OK
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Sets the metadata unit processing size in samples.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param,
/// `-95` for unsupported metadata type) on failure.
///
/// Matching liboar, only object positions metadata type is supported.
///
/// # Arguments
/// * `roar` - Pointer to the ROAR object.
/// * `r#type` - Raw `roar_metadata_type_t` discriminant (`u32`) accepted as an integer across FFI
///   so out-of-range C enum values return `ck_roar_error_notsup` without undefined behavior.
/// * `samples` - Sub-block processing unit in samples; must be in `1..=samples_per_channel`.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a properly aligned, validly initialized object and that no aliasing accesses
///   occur for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_set_metadata_unit_to_process(
    roar: *mut roar_t,
    r#type: u32,
    samples: u32,
) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        if r#type != (roar_metadata_type_t::ck_roar_metadata_object_positions as u32) {
            return OarError::NotSupported.into();
        }
        let Ok(samples) = Samples::new(samples) else {
            return OarError::InvalidParameter.into();
        };
        // SAFETY: `roar` was verified non-null above. The caller guarantees that `roar` points to a
        // properly aligned, validly initialized `FfiWrapper` and that no aliasing accesses occur
        // for the duration of this call, satisfying `&mut` validity and exclusivity.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        match wrapper.renderer.set_object_position_metadata_unit_to_process(samples) {
            Ok(()) => ROAR_STATUS_OK,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Updates metadata parameters for an audio group.
///
/// Supported metadata and value constraints:
/// - **Head rotation** (`ck_roar_metadata_head_rotation`):
///   - Quaternion `w, x, y, z` representing head orientation.
///   - Expected to be a unit quaternion (sum of squares is 1.0).
///   - Uses the ADM object coordinate system to orient the listener's head.
///   - Note: Duration is not used.
/// - **Gain** (`ck_roar_metadata_gain`):
///   - Gain in dB, applied to all channels in the group.
///   - Duration must be specified. A value <= 0 means the update will be silently dropped!
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param,
/// `-16` if head tracking is disabled, `-95` for unsupported metadata type) on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
/// - `metadata` points to a readable, aligned `roar_metadata_t` structure for the duration of this
///   call whose `r#type`, `duration`, and active `value` union payload (and active nested union
///   fields) are initialized.
/// - When `metadata.r#type == ck_roar_metadata_gain`, `metadata.value.gain.param_type ==
///   ck_roar_param_multiple`, `metadata.duration > 0`, and `metadata.value.gain.value.gain_array`
///   is non-null and aligned for `f32`, `gain_array` points to a single live allocated object
///   containing at least `metadata.duration as usize` consecutive, properly initialized `f32`
///   elements (`(metadata.duration as usize) * size_of::<f32>()` bytes) without address-space
///   wraparound, valid for reads and not mutated concurrently for the duration of this call.
/// - When `metadata.r#type == ck_roar_metadata_object_positions`, `metadata.duration > 0`,
///   `metadata.value.object_positions.num_objects <= ROAR_MAX_NUMBER_OF_OBJECTS`, and `(param_type,
///   position_type)` selects a supported variant (`ck_roar_param_constant` or
///   `ck_roar_param_animated` paired with `ck_roar_polar` or `ck_roar_cartesian`), the first
///   `num_objects` entries of the active `positions` union array are initialized and valid for
///   reads for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_update_metadata(
    roar: *mut roar_t,
    gid: u32,
    metadata: *const roar_metadata_t,
) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() || metadata.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        // SAFETY: We checked that `metadata` is not null. The caller guarantees that `metadata`
        // points to a readable, aligned `roar_metadata_t` structure with initialized active fields
        // for the duration of this call.
        let meta_ref = unsafe { &*metadata };

        let group_id = match GroupId::try_from(gid) {
            Ok(id) => id,
            Err(e) => return e.into(),
        };

        if !wrapper.renderer.has_group(group_id) {
            return OarError::InvalidParameter.into();
        }

        if meta_ref.r#type == (roar_metadata_type_t::ck_roar_metadata_gain as u32) {
            // C liboar ignores group gain updates with duration <= 0.
            if meta_ref.duration <= 0 {
                return ROAR_STATUS_OK;
            }
            // SAFETY: `meta_ref.r#type` was verified to be `ck_roar_metadata_gain` and
            // `duration > 0`. The caller guarantees that `meta_ref.value.gain` has initialized
            // active union fields and, when `param_type == ck_roar_param_multiple` and
            // `gain_array` is non-null and aligned, `gain_array` points to a single live allocation
            // of at least `duration` consecutive, initialized `f32` elements valid for reads and
            // not mutated concurrently for the duration of this call.
            let gain = match unsafe { meta_ref.to_gain() } {
                Ok(g) => g,
                Err(e) => return e.into(),
            };
            let duration = match Samples::new(meta_ref.duration as u32) {
                Ok(s) => s,
                Err(e) => return e.into(),
            };
            match wrapper.renderer.update_group_gain(group_id, &gain, duration) {
                Ok(()) => ROAR_STATUS_OK,
                Err(e) => e.into(),
            }
        } else if meta_ref.r#type == (roar_metadata_type_t::ck_roar_metadata_head_rotation as u32) {
            if !wrapper.renderer.head_tracking_enabled {
                // Returns `ck_roar_error_busy` if head tracking is disabled.
                return OarError::Busy.into();
            }
            match meta_ref.to_head_rotation() {
                Ok(q) => {
                    if let Err(e) = wrapper.renderer.set_head_rotation(q) {
                        return e.into();
                    }
                }
                Err(e) => return e.into(),
            }
            ROAR_STATUS_OK
        } else {
            OarError::NotSupported.into()
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Renders all active audio elements and writes results to planar outputs.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid
/// parameters, or sub-renderer errors) on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with exclusive access (no concurrent access and disjoint from `output`
///   and `(*output).data`) for the duration of this call.
/// - `output` is either null, misaligned for `roar_audio_block_t`, or points to a live,
///   initialized `roar_audio_block_t` valid for reads and writes with exclusive access (no
///   concurrent access and disjoint from `roar` and `(*output).data`) for the duration of this
///   call.
/// - When `roar`, `output`, and `(*output).data` are non-null, `output` is aligned for
///   `roar_audio_block_t`, `(*output).data` is aligned for `f32`,
///   `(*output).channels == roar_get_number_of_output_channels(roar)`, and
///   `(*output).samples_per_channel >= roar_get_samples_per_channel(roar)`, `(*output).data`
///   points within a single live allocation (without address-space wraparound) valid for exclusive
///   reads and writes of at least `channels * roar_get_samples_per_channel(roar)` consecutive
///   `f32` elements (which may be uninitialized on entry), disjoint from `roar` and `output`, and
///   remaining live and unaccessed through any other pointer or reference for the duration of this
///   call.
///
/// If these preconditions hold and this function returns `ROAR_STATUS_OK`, all
/// `roar_get_number_of_output_channels(roar) * roar_get_samples_per_channel(roar)` `f32` elements
/// starting at `(*output).data` are initialized with the rendered planar samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_render(roar: *mut roar_t, output: *mut roar_audio_block_t) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() || output.is_null() || !output.is_aligned() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: `roar` was checked non-null above. By `# Safety` and the module Handle
        // Representation Invariant, it points to a live, properly aligned, initialized
        // `FfiWrapper` valid for reads and writes with exclusive access (disjoint from `output`
        // and `(*output).data`) for the duration of this call.
        let wrapper = unsafe { &mut *roar.cast::<FfiWrapper>() };

        // SAFETY: `output` was checked non-null and aligned above. By `# Safety`, it points to a
        // live, initialized `roar_audio_block_t` valid for reads and writes with exclusive access
        // (disjoint from `roar` and `(*output).data`) for the duration of this call.
        let output_block = unsafe { &mut *output };
        let expected_samples = wrapper.renderer.config().samples_per_channel().value();
        let expected_channels = wrapper.renderer.config().output_layout().channels().get() as u32;
        if output_block.data.is_null()
            || output_block.channels != expected_channels
            || output_block.samples_per_channel < expected_samples
            || !wrapper.has_present_inputs()
        {
            return OarError::InvalidParameter.into();
        }

        let mut slices_array: [&mut [f32]; MAX_OUTPUT_CHANNEL_COUNT] =
            std::array::from_fn(|_| &mut [] as &mut [f32]);
        // SAFETY: `output_block.data` was verified non-null and `output_block.channels ==
        // expected_channels` and `output_block.samples_per_channel >= expected_samples` were
        // validated above. By `# Safety`, when `output_block.data` is aligned for `f32`, it points
        // within a single live allocation (without address-space wraparound) valid for exclusive
        // reads and writes of at least `expected_channels * expected_samples` consecutive `f32`
        // elements (possibly uninitialized on entry), disjoint from `roar`, `output_block`, and
        // local `slices_array`, and remaining live and unaccessed through any other pointer for
        // the lifetime of `out_buf` (which ends before `roar_render` returns).
        let mut out_buf = match unsafe {
            block_to_planar_buffer_mut(
                output_block,
                &mut slices_array,
                wrapper.renderer.config().samples_per_channel(),
            )
        } {
            Ok(r) => r,
            Err(e) => return e.into(),
        };

        match wrapper.render_present_inputs(&mut out_buf) {
            Ok(()) => ROAR_STATUS_OK,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Enables/disables the loudness processor.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param)
/// on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_enable_loudness_processor(roar: *mut roar_t, enable: c_int) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        let enable_bool = enable != 0;
        match wrapper.renderer.enable_loudness_processor(enable_bool) {
            Ok(()) => ROAR_STATUS_OK,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Configures loudness adjustments for a group.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param/
/// group ID) on failure.
///
/// # Arguments
/// * `roar` - Pointer to the ROAR object.
/// * `gid` - The group ID to configure.
/// * `loudness` - The current loudness of the group, in dB.
/// * `target_loudness` - The target loudness for the group, in dB.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_set_loudness(
    roar: *mut roar_t,
    gid: u32,
    loudness: f32,
    target_loudness: f32,
) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        let group_id = match GroupId::try_from(gid) {
            Ok(id) => id,
            Err(e) => return e.into(),
        };
        let loudness = match Decibels::new(loudness) {
            Ok(l) => l,
            Err(e) => return e.into(),
        };
        let target_loudness = match Decibels::new(target_loudness) {
            Ok(l) => l,
            Err(e) => return e.into(),
        };
        match wrapper.renderer.set_loudness(group_id, loudness, target_loudness) {
            Ok(()) => ROAR_STATUS_OK,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Enables/disables the dynamics limiter.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param)
/// on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_enable_limiter(roar: *mut roar_t, enable: c_int) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        let enable_bool = enable != 0;
        match wrapper.renderer.enable_limiter(enable_bool) {
            Ok(()) => ROAR_STATUS_OK,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Flushes the limiter's look-ahead delay buffer and resets limiter state.
///
/// On return, `output.samples_per_channel` is set to the number of flushed samples (`0` if the
/// limiter is disabled or has zero delay).
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param)
/// on failure.
///
/// # Arguments
/// * `roar` - Pointer to the ROAR object.
/// * `output` - Output audio block whose `data` buffer must hold at least `output_channels *
///   roar_get_limiter_delay(roar)` floats when the limiter is enabled.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with exclusive access (disjoint from `output` and `(*output).data`)
///   for the duration of this call.
/// - `output` is either null or points to a properly aligned, live, initialized
///   `roar_audio_block_t` valid for reads and writes with exclusive access (disjoint from `roar`
///   and `(*output).data`) for the duration of this call (`output.data` may also be null).
/// - If `roar`, `output`, and `output.data` are non-null, `output.data` is aligned for `f32`,
///   `output.channels == roar_get_number_of_output_channels(roar)`, and the limiter is enabled
///   with non-zero delay (`roar_get_limiter_delay(roar) > 0`), `output.data` points within a
///   single live allocation (without address-space wraparound) valid for exclusive reads and
///   writes of at least `output.channels as usize * roar_get_limiter_delay(roar) as usize`
///   consecutive `f32` elements (which may be uninitialized on entry; `output.samples_per_channel`
///   is ignored on entry), disjoint from `roar` and `output`, and remaining live and unaccessed
///   through any other pointer or reference for the duration of this call.
/// - Neither `roar` nor `output` (nor its `data` buffer) is accessed or modified concurrently by
///   any other thread for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_flush(roar: *mut roar_t, output: *mut roar_audio_block_t) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() || output.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: We checked that `roar` is not null. The caller guarantees `roar` points to a
        // valid, initialized ROAR object with exclusive access for the duration of this call.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        // SAFETY: We checked that `output` is not null. The caller guarantees `output` points to a
        // valid, initialized `roar_audio_block_t` with exclusive access for the duration of this
        // call.
        let output_block = unsafe { &mut *output };
        let out_channels = wrapper.renderer.config().output_layout().channels().get();

        if output_block.data.is_null()
            || output_block.channels as usize != out_channels
            || out_channels > MAX_OUTPUT_CHANNEL_COUNT
        {
            return OarError::InvalidParameter.into();
        }

        let delay = wrapper.renderer.limiter_delay();
        if !wrapper.renderer.is_limiter_enabled() || delay == 0 {
            output_block.samples_per_channel = 0;
            return ROAR_STATUS_OK;
        }

        let delay_samples = match Samples::new(delay as u32) {
            Ok(s) => s,
            Err(e) => return e.into(),
        };

        let mut slices_array: [&mut [f32]; MAX_OUTPUT_CHANNEL_COUNT] =
            std::array::from_fn(|_| &mut [] as &mut [f32]);
        // SAFETY: `output_block.data` was checked non-null, `output_block.channels == out_channels
        // <= MAX_OUTPUT_CHANNEL_COUNT`, and the limiter is enabled with `delay > 0`. By `# Safety`,
        // when `output_block.data` is aligned for `f32`, it points within a single live allocation
        // (without address-space wraparound) valid for exclusive reads and writes of at least
        // `output_block.channels as usize * delay` consecutive `f32` elements, disjoint from
        // `roar`, `output_block`, and local `slices_array`, and remaining live and unaccessed
        // through any other pointer for the lifetime of `out_buf` (which ends before `roar_flush`
        // returns).
        let mut out_buf = match unsafe {
            block_to_planar_buffer_mut(output_block, &mut slices_array, delay_samples)
        } {
            Ok(r) => r,
            Err(e) => return e.into(),
        };

        match wrapper.renderer.flush(&mut out_buf) {
            Ok(flushed) => {
                output_block.samples_per_channel = flushed as u32;
                ROAR_STATUS_OK
            }
            Err(e) => {
                output_block.samples_per_channel = 0;
                e.into()
            }
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Sets the peak limiter threshold in dBFS.
///
/// Values outside `[-60.0, 0.0]` dBFS are clamped to that range. Can be called before or after
/// `roar_enable_limiter`, and between `roar_render` calls without resetting delay buffers.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param)
/// on failure.
///
/// # Arguments
/// * `roar` - Pointer to the ROAR object.
/// * `threshold_db` - Target threshold in dBFS; must be finite.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a valid, initialized ROAR object created by `roar_create`
///   that is not accessed or modified concurrently for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_set_limiter_threshold(roar: *mut roar_t, threshold_db: f32) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: We checked that `roar` is not null. The caller guarantees `roar` points to a
        // valid, initialized ROAR object with exclusive access for the duration of this call.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        let threshold = match Decibels::new(threshold_db) {
            Ok(t) => t,
            Err(e) => return e.into(),
        };
        match wrapper.renderer.set_limiter_threshold(threshold) {
            Ok(()) => ROAR_STATUS_OK,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Returns the limiter look-ahead delay in samples per channel, or `0` if `roar` is null.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with no concurrent mutation for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_get_limiter_delay(roar: *const roar_t) -> c_int {
    if roar.is_null() {
        return 0;
    }
    // SAFETY: `roar` was checked non-null above. By the `# Safety` precondition, it points to a
    // live, properly aligned, initialized `FfiWrapper` created by `roar_create` with no
    // concurrent mutation for the duration of this call.
    let wrapper = unsafe { &*roar.cast::<FfiWrapper>() };
    wrapper.renderer.limiter_delay() as c_int
}

/// Enables/disables listener head tracking.
///
/// Returns `ROAR_STATUS_OK` (0) on success, or a negative error code (e.g. `-22` for invalid param,
/// `-95` if layout not Binaural) on failure.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` points to a valid, initialized ROAR object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_enable_head_tracking(roar: *mut roar_t, enable: c_int) -> c_int {
    std::panic::catch_unwind(|| {
        if roar.is_null() {
            return OarError::InvalidParameter.into();
        }
        // SAFETY: The caller guarantees `roar` points to a valid FfiWrapper.
        let wrapper = unsafe { &mut *(roar as *mut FfiWrapper) };
        let enable_bool = enable != 0;
        match wrapper.renderer.enable_head_tracking(enable_bool) {
            Ok(()) => ROAR_STATUS_OK,
            Err(e) => e.into(),
        }
    })
    .unwrap_or(OarError::InvalidParameter.into())
}

/// Returns the samples per channel for the renderer.
///
/// Returns the samples per channel value on success, or 0 if `roar` is invalid/null.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with no concurrent mutation for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_get_samples_per_channel(roar: *const roar_t) -> u32 {
    if roar.is_null() {
        return 0;
    }
    // SAFETY: `roar` was checked non-null above. By the `# Safety` precondition, it points to a
    // live, properly aligned, initialized `FfiWrapper` created by `roar_create` with no
    // concurrent mutation for the duration of this call.
    let wrapper = unsafe { &*roar.cast::<FfiWrapper>() };
    wrapper.renderer.config().samples_per_channel().value()
}

/// Returns the sampling rate for the renderer.
///
/// Returns the sampling rate value on success, or 0 if `roar` is invalid/null.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with no concurrent mutation for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_get_sampling_rate(roar: *const roar_t) -> u32 {
    if roar.is_null() {
        return 0;
    }
    // SAFETY: `roar` was checked non-null above. By the `# Safety` precondition, it points to a
    // live, properly aligned, initialized `FfiWrapper` created by `roar_create` with no
    // concurrent mutation for the duration of this call.
    let wrapper = unsafe { &*roar.cast::<FfiWrapper>() };
    wrapper.renderer.config().sample_rate().value()
}

/// Returns the channel count for a given audio element ID.
///
/// Returns the channel count on success, or 0 if `roar` is invalid/null or element not found.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with no concurrent mutation for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_get_number_of_audio_element_channels(
    roar: *const roar_t,
    id: u32,
) -> u32 {
    if roar.is_null() {
        return 0;
    }
    // SAFETY: `roar` was checked non-null above. By the `# Safety` precondition, it points to a
    // live, properly aligned, initialized `FfiWrapper` created by `roar_create` with no
    // concurrent mutation for the duration of this call.
    let wrapper = unsafe { &*roar.cast::<FfiWrapper>() };
    wrapper.renderer.element_channels(id).map_or(0, |c| c.get() as u32)
}

/// Returns the output channel count for the renderer.
///
/// Returns the output channel count on success, or 0 if `roar` is invalid/null.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with no concurrent mutation for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_get_number_of_output_channels(roar: *const roar_t) -> u32 {
    if roar.is_null() {
        return 0;
    }
    // SAFETY: `roar` was checked non-null above. By the `# Safety` precondition, it points to a
    // live, properly aligned, initialized `FfiWrapper` created by `roar_create` with no
    // concurrent mutation for the duration of this call.
    let wrapper = unsafe { &*roar.cast::<FfiWrapper>() };
    wrapper.renderer.config().output_layout().channels().get() as u32
}

/// Returns the total count of registered audio elements.
///
/// Returns the total element count on success, or 0 if `roar` is invalid/null.
///
/// # Safety
///
/// The caller must guarantee that:
/// - `roar` is either null or points to a live, initialized ROAR object created by `roar_create`
///   and not yet destroyed, with no concurrent mutation for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_get_number_of_audio_elements(roar: *const roar_t) -> u32 {
    if roar.is_null() {
        return 0;
    }
    // SAFETY: `roar` was checked non-null above. By the `# Safety` precondition, it points to a
    // live, properly aligned, initialized `FfiWrapper` created by `roar_create` with no
    // concurrent mutation for the duration of this call.
    let wrapper = unsafe { &*roar.cast::<FfiWrapper>() };
    wrapper.renderer.number_of_audio_elements() as u32
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::c_types::{
        roar_audio_element_config_union_t, roar_audio_element_rendering_config_t,
        roar_audio_element_type_t, roar_binaural_filter_profile_t, roar_channel_based_config_t,
        roar_downmix_info_t, roar_headphones_rendering_mode_t, roar_layout_t, roar_parameter_set_t,
    };
    use googletest::prelude::*;

    /// RAII guard for an owned `roar_t` handle in unit tests so assertions never leak memory.
    struct OwnedRoar {
        // Safety invariant: `ptr` is non-null, was returned by `roar_create`, is uniquely owned by
        // this `OwnedRoar` instance, and has not yet been passed to `roar_destroy`.
        ptr: *mut roar_t,
    }

    impl OwnedRoar {
        fn create(config: &roar_config_t) -> Result<Self> {
            // SAFETY: `config` is a Rust `&roar_config_t` reference, so it is non-null, properly
            // aligned, points to an initialized `roar_config_t`, and remains readable and
            // unmutated for the duration of `roar_create`.
            let ptr = unsafe { roar_create(config) };
            verify_false!(ptr.is_null())?;
            Ok(Self { ptr })
        }

        fn ptr(&self) -> *mut roar_t {
            self.ptr
        }

        /// Returns a shared reference to the underlying `FfiWrapper` for test assertions.
        fn wrapper(&self) -> &FfiWrapper {
            // SAFETY: By `OwnedRoar`'s safety invariant and the module Handle Representation
            // Invariant, `self.ptr` is non-null and points to a live, properly aligned,
            // initialized `FfiWrapper` valid for reads and uniquely owned by `self`. Because
            // `OwnedRoar` is `!Sync` and `Drop::drop` takes `&mut self`, no safe code can mutate
            // or destroy the `FfiWrapper` while the returned `&FfiWrapper` is live (and `unsafe`
            // FFI callers via `ptr()` must uphold exclusive access and thus cannot overlap with
            // this reference).
            unsafe { &*self.ptr.cast::<FfiWrapper>() }
        }
    }

    impl Drop for OwnedRoar {
        fn drop(&mut self) {
            // SAFETY: By `OwnedRoar`'s safety invariant, `self.ptr` was returned by `roar_create`,
            // is uniquely owned, and has not been destroyed yet. `Drop::drop` takes `&mut self`,
            // guaranteeing exclusive (non-concurrent) access while `roar_destroy` runs once.
            unsafe { roar_destroy(self.ptr) };
        }
    }

    fn create_channel_element_config(layout: roar_layout_t) -> roar_audio_element_config_t {
        roar_audio_element_config_t {
            r#type: roar_audio_element_type_t::ck_roar_channel_based as i32,
            config: roar_audio_element_config_union_t {
                cbc: roar_channel_based_config_t { layout: layout as i32 },
            },
            parameters: roar_parameter_set_t {
                flags: 0,
                downmix_info: roar_downmix_info_t { mode: 0, weight_index: 0 },
                element_rendering_config: roar_audio_element_rendering_config_t {
                    headphones_rendering_mode:
                        roar_headphones_rendering_mode_t::ck_roar_world_locked_restricted as u32,
                    binaural_filter_profile: roar_binaural_filter_profile_t::ck_roar_ambient as u32,
                },
            },
        }
    }

    #[gtest]
    fn roar_update_and_render_reuses_preallocated_element_buffer_across_blocks() -> Result<()> {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_stereo as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` with exclusive access for this call.
        let gid = unsafe { roar_add_audio_group(roar.ptr()) };
        verify_that!(gid, ge(0))?;
        let element_cfg = create_channel_element_config(roar_layout_t::ck_roar_layout_stereo);
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        let add_res = unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 7, &element_cfg) };
        verify_that!(add_res, eq(ROAR_STATUS_OK))?;
        let initial_ptr = roar.wrapper().inputs[0].data.as_ptr();
        let mut block1_samples = [0.25f32, 0.5, -0.25, -0.5, 0.1, 0.2, -0.1, -0.2];
        let mut block1 = roar_audio_block_t {
            data: block1_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 4,
        };
        let mut block2_samples = [-0.75f32, 0.125, 0.625, -0.375, 0.5, -0.25, 0.25, -0.5];
        let mut block2 = roar_audio_block_t {
            data: block2_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 4,
        };
        let mut output_samples = [0.0f32; 8];
        let mut output_block = roar_audio_block_t {
            data: output_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 4,
        };

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // block1` is aligned, initialized, readable, and unmutated; `block1.data` points to
        // `block1_samples`, a single live, `f32`-aligned stack array of `2 * 4 = 8` initialized
        // `f32` elements (no wraparound) valid for reads and unmutated for this call;
        // `roar.ptr()`, `block1`, and `block1_samples` are mutually disjoint.
        let update1_res = unsafe { roar_update_audio_element_data(roar.ptr(), 7, &mut block1) };
        let present_after_update = roar.wrapper().inputs[0].present;
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // output_block` is aligned, initialized, and valid for exclusive reads and writes;
        // `output_block.data` points to `output_samples`, a single live, `f32`-aligned stack array
        // valid for exclusive reads and writes of `2 * 4 = 8` `f32` elements (no wraparound);
        // `roar.ptr()`, `output_block`, and `output_samples` are mutually disjoint and remain live
        // for this call.
        let render1_res = unsafe { roar_render(roar.ptr(), &mut output_block) };
        let rendered_block1 = output_samples;
        let present_after_render = roar.wrapper().inputs[0].present;
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // block2` is aligned, initialized, readable, and unmutated; `block2.data` points to
        // `block2_samples`, a single live, `f32`-aligned stack array of `2 * 4 = 8` initialized
        // `f32` elements (no wraparound) valid for reads and unmutated for this call;
        // `roar.ptr()`, `block2`, and `block2_samples` are mutually disjoint.
        let update2_res = unsafe { roar_update_audio_element_data(roar.ptr(), 7, &mut block2) };
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // output_block` is aligned, initialized, and valid for exclusive reads and writes;
        // `output_block.data` points to `output_samples`, a single live, `f32`-aligned stack array
        // valid for exclusive reads and writes of `2 * 4 = 8` `f32` elements (no wraparound);
        // `roar.ptr()`, `output_block`, and `output_samples` are mutually disjoint and remain live
        // for this call.
        let render2_res = unsafe { roar_render(roar.ptr(), &mut output_block) };
        let rendered_block2 = output_samples;
        let final_ptr = roar.wrapper().inputs[0].data.as_ptr();

        expect_that!(update1_res, eq(ROAR_STATUS_OK));
        expect_true!(present_after_update);
        expect_that!(render1_res, eq(ROAR_STATUS_OK));
        expect_that!(rendered_block1, eq([0.25f32, 0.5, -0.25, -0.5, 0.1, 0.2, -0.1, -0.2]));
        expect_false!(present_after_render);
        expect_that!(update2_res, eq(ROAR_STATUS_OK));
        expect_that!(render2_res, eq(ROAR_STATUS_OK));
        expect_that!(rendered_block2, eq([-0.75f32, 0.125, 0.625, -0.375, 0.5, -0.25, 0.25, -0.5]));
        expect_that!(final_ptr, eq(initial_ptr));
        Ok(())
    }

    #[gtest]
    fn roar_remove_audio_element_removes_preallocated_input_buffer() -> Result<()> {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_stereo as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` with exclusive access for this call.
        let gid = unsafe { roar_add_audio_group(roar.ptr()) };
        verify_that!(gid, ge(0))?;
        let element_cfg = create_channel_element_config(roar_layout_t::ck_roar_layout_stereo);
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        let add_res = unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 10, &element_cfg) };
        verify_that!(add_res, eq(ROAR_STATUS_OK))?;
        let len_after_add = roar.wrapper().inputs.len();

        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` with exclusive access for this call.
        let remove_res = unsafe { roar_remove_audio_element(roar.ptr(), 10) };
        let len_after_remove = roar.wrapper().inputs.len();

        expect_that!(len_after_add, eq(1));
        expect_that!(remove_res, eq(ROAR_STATUS_OK));
        expect_that!(len_after_remove, eq(0));
        Ok(())
    }

    #[gtest]
    fn roar_render_with_uninitialized_output_buffer_writes_expected_samples() -> Result<()> {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_stereo as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` and exclusively owned by this test for this call.
        let gid = unsafe { roar_add_audio_group(roar.ptr()) };
        verify_that!(gid, ge(0))?;
        let element_cfg = create_channel_element_config(roar_layout_t::ck_roar_layout_stereo);
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        let add_res = unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 1, &element_cfg) };
        verify_that!(add_res, eq(ROAR_STATUS_OK))?;
        let mut input_samples = [0.25f32, 0.5, -0.25, -0.5, 0.125, -0.125, 0.75, -0.75];
        let mut input_block = roar_audio_block_t {
            data: input_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 4,
        };
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // input_block` is aligned, initialized, readable, and unmutated; `input_block.data` points
        // to `input_samples`, a single live, `f32`-aligned stack array of `2 * 4 = 8` initialized
        // `f32` elements (no wraparound) valid for reads and unmutated for this call; `roar.ptr()`,
        // `input_block`, and `input_samples` are mutually disjoint.
        let update_res = unsafe { roar_update_audio_element_data(roar.ptr(), 1, &mut input_block) };
        verify_that!(update_res, eq(ROAR_STATUS_OK))?;
        let mut uninit_output = std::mem::MaybeUninit::<[f32; 8]>::uninit();
        let mut output_block = roar_audio_block_t {
            data: uninit_output.as_mut_ptr().cast::<f32>(),
            channels: 2,
            // Pass a larger capacity than `config.samples_per_channel` to verify clamping.
            samples_per_channel: 8,
        };

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&mut output_block` is aligned, initialized, and valid for exclusive reads and writes;
        // `output_block.data` points to `uninit_output`, a single live, `f32`-aligned stack
        // allocation valid for exclusive reads and writes of `2 * 4 = 8` `f32` elements
        // (`channels * roar_get_samples_per_channel(roar)`); `roar.ptr()`, `output_block`, and
        // `uninit_output` are mutually disjoint and remain live for the duration of this call.
        let render_res = unsafe { roar_render(roar.ptr(), &mut output_block) };

        verify_that!(render_res, eq(ROAR_STATUS_OK))?;
        // SAFETY: Verified `render_res == ROAR_STATUS_OK` above; by `roar_render`'s `# Safety`
        // postcondition, all `2 * 4 = 8` `f32` elements of `uninit_output` are now initialized.
        let rendered = unsafe { uninit_output.assume_init() };
        expect_that!(output_block.samples_per_channel, eq(4));
        expect_that!(rendered, eq([0.25f32, 0.5, -0.25, -0.5, 0.125, -0.125, 0.75, -0.75]));
        Ok(())
    }

    #[gtest]
    fn roar_render_exceeding_stack_element_limit_uses_heap_fallback() -> Result<()> {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_mono as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` with exclusive access for this call.
        let gid = unsafe { roar_add_audio_group(roar.ptr()) };
        verify_that!(gid, ge(0))?;
        let element_cfg = create_channel_element_config(roar_layout_t::ck_roar_layout_mono);
        // 17 mono elements exceed `MAX_STACK_RENDER_ELEMENTS` (16) while staying within
        // `MAX_STACK_RENDER_CHANNELS` (32), exercising the element-limit check independently.
        let element_count: u32 = (MAX_STACK_RENDER_ELEMENTS + 1) as u32;
        let mut input_samples = [0.0625f32, -0.0625, 0.125, -0.125];
        let mut input_block = roar_audio_block_t {
            data: input_samples.as_mut_ptr(),
            channels: 1,
            samples_per_channel: 4,
        };
        for id in 0..element_count {
            // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
            // `&element_cfg` is a reference to a fully initialized stack
            // `roar_audio_element_config_t` (readable and aligned for this call).
            let add_res =
                unsafe { roar_add_audio_element(roar.ptr(), gid as u32, id, &element_cfg) };
            verify_that!(add_res, eq(ROAR_STATUS_OK))?;
            // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
            // input_block` is aligned, initialized, readable, and unmutated; `input_block.data`
            // points to `input_samples`, a single live, `f32`-aligned stack array of `1 * 4 = 4`
            // initialized `f32` elements (no wraparound) valid for reads and unmutated for this
            // call; `roar.ptr()`, `input_block`, and `input_samples` are mutually disjoint.
            let update_res =
                unsafe { roar_update_audio_element_data(roar.ptr(), id, &mut input_block) };
            verify_that!(update_res, eq(ROAR_STATUS_OK))?;
        }
        let mut output_samples = [0.0f32; 4];
        let mut output_block = roar_audio_block_t {
            data: output_samples.as_mut_ptr(),
            channels: 1,
            samples_per_channel: 4,
        };

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // output_block` is aligned, initialized, and valid for exclusive reads and writes;
        // `output_block.data` points to `output_samples`, a single live, `f32`-aligned stack array
        // valid for exclusive reads and writes of `1 * 4 = 4` `f32` elements (no wraparound);
        // `roar.ptr()`, `output_block`, and `output_samples` are mutually disjoint and remain live
        // for this call.
        let render_res = unsafe { roar_render(roar.ptr(), &mut output_block) };
        let any_present_after_render = roar.wrapper().inputs.iter().any(|e| e.present);

        expect_that!(render_res, eq(ROAR_STATUS_OK));
        expect_false!(any_present_after_render);
        // 17 mono elements summed into mono passthrough output.
        expect_that!(output_samples, eq([1.0625f32, -1.0625, 2.125, -2.125]));
        Ok(())
    }

    #[gtest]
    fn roar_render_exceeding_stack_channel_limit_uses_heap_fallback() -> Result<()> {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_7154 as i32,
            samples_per_channel: 2,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` with exclusive access for this call.
        let gid = unsafe { roar_add_audio_group(roar.ptr()) };
        verify_that!(gid, ge(0))?;
        // Two 17-channel (7.1.5.4) elements total 34 channels, exceeding
        // `MAX_STACK_RENDER_CHANNELS` (32) while staying within `MAX_STACK_RENDER_ELEMENTS` (16).
        let element_cfg = create_channel_element_config(roar_layout_t::ck_roar_layout_7154);
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        verify_that!(
            unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 1, &element_cfg) },
            eq(ROAR_STATUS_OK)
        )?;
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        verify_that!(
            unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 2, &element_cfg) },
            eq(ROAR_STATUS_OK)
        )?;
        let mut input1_samples = [0.25f32; 34];
        let mut input1_block = roar_audio_block_t {
            data: input1_samples.as_mut_ptr(),
            channels: 17,
            samples_per_channel: 2,
        };
        let mut input2_samples = [0.5f32; 34];
        let mut input2_block = roar_audio_block_t {
            data: input2_samples.as_mut_ptr(),
            channels: 17,
            samples_per_channel: 2,
        };
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // input1_block` is aligned, initialized, readable, and unmutated; `input1_block.data`
        // points to `input1_samples`, a single live, `f32`-aligned stack array of `17 * 2 = 34`
        // initialized `f32` elements (no wraparound) valid for reads and unmutated for this call;
        // `roar.ptr()`, `input1_block`, and `input1_samples` are mutually disjoint.
        verify_that!(
            unsafe { roar_update_audio_element_data(roar.ptr(), 1, &mut input1_block) },
            eq(ROAR_STATUS_OK)
        )?;
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // input2_block` is aligned, initialized, readable, and unmutated; `input2_block.data`
        // points to `input2_samples`, a single live, `f32`-aligned stack array of `17 * 2 = 34`
        // initialized `f32` elements (no wraparound) valid for reads and unmutated for this call;
        // `roar.ptr()`, `input2_block`, and `input2_samples` are mutually disjoint.
        verify_that!(
            unsafe { roar_update_audio_element_data(roar.ptr(), 2, &mut input2_block) },
            eq(ROAR_STATUS_OK)
        )?;
        let mut output_samples = [0.0f32; 34];
        let mut output_block = roar_audio_block_t {
            data: output_samples.as_mut_ptr(),
            channels: 17,
            samples_per_channel: 2,
        };

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // output_block` is aligned, initialized, and valid for exclusive reads and writes;
        // `output_block.data` points to `output_samples`, a single live, `f32`-aligned stack array
        // valid for exclusive reads and writes of `17 * 2 = 34` `f32` elements (no wraparound);
        // `roar.ptr()`, `output_block`, and `output_samples` are mutually disjoint and remain live
        // for this call.
        let render_res = unsafe { roar_render(roar.ptr(), &mut output_block) };
        let any_present_after_render = roar.wrapper().inputs.iter().any(|e| e.present);

        expect_that!(render_res, eq(ROAR_STATUS_OK));
        expect_false!(any_present_after_render);
        expect_that!(output_samples, eq([0.75f32; 34]));
        Ok(())
    }

    #[gtest]
    fn roar_render_with_missing_element_input_returns_invalid_parameter_and_clears_present_flags(
    ) -> Result<()> {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_stereo as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` with exclusive access for this call.
        let gid = unsafe { roar_add_audio_group(roar.ptr()) };
        verify_that!(gid, ge(0))?;
        let element_cfg = create_channel_element_config(roar_layout_t::ck_roar_layout_stereo);
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        verify_that!(
            unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 1, &element_cfg) },
            eq(ROAR_STATUS_OK)
        )?;
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        verify_that!(
            unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 2, &element_cfg) },
            eq(ROAR_STATUS_OK)
        )?;
        let mut input_samples = [0.25f32; 8];
        let mut input_block = roar_audio_block_t {
            data: input_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 4,
        };
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // input_block` is aligned, initialized, readable, and unmutated; `input_block.data` points
        // to `input_samples`, a single live, `f32`-aligned stack array of `2 * 4 = 8` initialized
        // `f32` elements (no wraparound) valid for reads and unmutated for this call; `roar.ptr()`,
        // `input_block`, and `input_samples` are mutually disjoint.
        verify_that!(
            unsafe { roar_update_audio_element_data(roar.ptr(), 1, &mut input_block) },
            eq(ROAR_STATUS_OK)
        )?;
        let mut output_samples = [0.0f32; 8];
        let mut output_block = roar_audio_block_t {
            data: output_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 4,
        };

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // output_block` is aligned, initialized, and valid for exclusive reads and writes;
        // `output_block.data` points to `output_samples`, a single live, `f32`-aligned stack array
        // valid for exclusive reads and writes of `2 * 4 = 8` `f32` elements (no wraparound);
        // `roar.ptr()`, `output_block`, and `output_samples` are mutually disjoint and remain live
        // for this call.
        let render_res = unsafe { roar_render(roar.ptr(), &mut output_block) };
        let any_present_after_render = roar.wrapper().inputs.iter().any(|e| e.present);

        expect_that!(render_res, eq(OarError::InvalidParameter.into()));
        expect_false!(any_present_after_render);
        Ok(())
    }

    #[gtest]
    fn roar_update_audio_element_data_with_mismatched_samples_returns_invalid_parameter(
    ) -> Result<()> {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_stereo as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        // SAFETY: By `OwnedRoar`'s safety invariant, `roar.ptr()` points to a live, initialized
        // `roar_t` created by `roar_create` with exclusive access for this call.
        let gid = unsafe { roar_add_audio_group(roar.ptr()) };
        verify_that!(gid, ge(0))?;
        let element_cfg = create_channel_element_config(roar_layout_t::ck_roar_layout_stereo);
        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access;
        // `&element_cfg` is a reference to a fully initialized stack `roar_audio_element_config_t`
        // (readable and aligned for this call).
        verify_that!(
            unsafe { roar_add_audio_element(roar.ptr(), gid as u32, 1, &element_cfg) },
            eq(ROAR_STATUS_OK)
        )?;
        let mut input_samples = [0.25f32; 16];
        let mut mismatched_block = roar_audio_block_t {
            data: input_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 8,
        };

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // mismatched_block` is aligned, initialized, readable, disjoint from `roar.ptr()`, and
        // unmutated for this call; `mismatched_block.samples_per_channel` (8) !=
        // `roar_get_samples_per_channel(roar)` (4), so `roar_update_audio_element_data`'s
        // `# Safety` buffer precondition is vacuously satisfied (and `input_samples` is also a
        // live, `f32`-aligned stack array of `2 * 8 = 16` initialized `f32` elements).
        let update_res =
            unsafe { roar_update_audio_element_data(roar.ptr(), 1, &mut mismatched_block) };
        let present = roar.wrapper().inputs[0].present;

        expect_that!(update_res, eq(OarError::InvalidParameter.into()));
        expect_false!(present);
        Ok(())
    }

    #[gtest]
    fn roar_update_audio_element_data_with_misaligned_block_returns_invalid_parameter() -> Result<()>
    {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_stereo as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        let mut aligned_storage = [std::mem::MaybeUninit::<roar_audio_block_t>::zeroed(); 2];
        // Advancing a `roar_audio_block_t`-aligned pointer (alignment >= 4) by 1 byte produces a
        // pointer at `addr % align == 1`, which is guaranteed misaligned for `roar_audio_block_t`.
        let misaligned_block =
            aligned_storage.as_mut_ptr().cast::<u8>().wrapping_add(1).cast::<roar_audio_block_t>();
        verify_false!(misaligned_block.is_aligned())?;

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s safety invariant with exclusive access for
        // this call; `misaligned_block` is misaligned for `roar_audio_block_t` (guaranteed by
        // offsetting a `roar_audio_block_t`-aligned array by 1 byte and verified above), which is
        // explicitly permitted by `roar_update_audio_element_data`'s `# Safety` contract.
        let update_res = unsafe { roar_update_audio_element_data(roar.ptr(), 1, misaligned_block) };

        expect_that!(update_res, eq(OarError::InvalidParameter.into()));
        Ok(())
    }

    #[gtest]
    fn roar_update_audio_element_data_with_unknown_element_returns_invalid_parameter() -> Result<()>
    {
        let config = roar_config_t {
            target_layout: roar_layout_t::ck_roar_layout_stereo as i32,
            samples_per_channel: 4,
            sampling_rate: 48000,
        };
        let roar = OwnedRoar::create(&config)?;
        let mut input_samples = [0.25f32; 8];
        let mut input_block = roar_audio_block_t {
            data: input_samples.as_mut_ptr(),
            channels: 2,
            samples_per_channel: 4,
        };

        // SAFETY: `roar.ptr()` satisfies `OwnedRoar`'s invariant with exclusive access; `&mut
        // input_block` is aligned, initialized, readable, disjoint from `roar.ptr()`, and
        // unmutated for this call; element 99 is not registered, so
        // `roar_update_audio_element_data`'s `# Safety` buffer precondition is vacuously satisfied
        // (and `input_samples` is also a live, `f32`-aligned stack array of `2 * 4 = 8`
        // initialized `f32` elements).
        let update_res =
            unsafe { roar_update_audio_element_data(roar.ptr(), 99, &mut input_block) };

        expect_that!(update_res, eq(OarError::InvalidParameter.into()));
        Ok(())
    }
}
