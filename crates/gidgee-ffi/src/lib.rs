//! Zero-unwind `#![no_std]` C11 ABI bindings (`libgidgee_ffi.a` / `libgidgee_ffi.so`) for `gidgee`,
//! enabling pure C11 engines and unmodified C++ `nfrechette/acl` v2.2.0 test suites to interoperate
//! bidirectionally with `gidgee`.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::pedantic)]
#![allow(clippy::must_use_candidate)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

use core::mem::{align_of, offset_of, size_of};
use gidgee::{
    CompressedDatabaseView, CompressedTracksView, DecompressionContext, GidgeeError,
    SampleLoopingPolicy, SampleRoundingPolicy, TrackType8, TrackWriter,
};
use mulga::glam::{Quat, Vec3};

pub const GD_OK: i32 = 0;
pub const GD_ERR_NULL_PTR: i32 = -1;
pub const GD_ERR_BUFFER_TOO_SMALL: i32 = -2;
pub const GD_ERR_INVALID_TAG: i32 = -3;
pub const GD_ERR_UNSUPPORTED_VERSION: i32 = -4;
pub const GD_ERR_HASH_MISMATCH: i32 = -5;
pub const GD_ERR_CORRUPTED_HEADER: i32 = -6;
pub const GD_ERR_INVALID_ARGS: i32 = -7;
pub const GD_ERR_TRACK_TYPE_MISMATCH: i32 = -8;
pub const GD_ERR_DATABASE_MISMATCH: i32 = -9;
pub const GD_ERR_NON_TOPOLOGICAL: i32 = -10;

/// Header metadata summary matching `GdTracksInfo` in `gidgee_ffi.h` (`28` bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct GdTracksInfo {
    pub byte_size: u32,
    pub payload_hash: u32,
    pub num_tracks: u32,
    pub num_samples: u32,
    pub sample_rate: f32,
    pub duration: f32,
    pub version: u16,
    pub track_type: u8,
    pub has_scale: u8,
}

/// POD 10-float transform layout matching `GdVqv` in `gidgee_ffi.h` (`40` bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GdVqv {
    pub rotation: [f32; 4],
    pub translation: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for GdVqv {
    #[inline]
    fn default() -> Self {
        Self {
            rotation: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

/// Compression tuning parameters matching `GdCompressOptions` in `gidgee_ffi.h` (`20` bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GdCompressOptions {
    pub precision: f32,
    pub shell_distance: f32,
    pub ideal_segment_samples: u32,
    pub level: u8,
    pub rotation_format: u8,
    pub translation_format: u8,
    pub scale_format: u8,
    pub strip_keyframes: u8,
    pub optimize_loops: u8,
    pub reserved: [u8; 2],
}

impl Default for GdCompressOptions {
    #[inline]
    fn default() -> Self {
        Self {
            precision: 0.0001,
            shell_distance: 1.0,
            ideal_segment_samples: 16,
            level: 100,         // Automatic
            rotation_format: 5, // QuatfDropLargestVariable
            translation_format: 1,
            scale_format: 1,
            strip_keyframes: 0,
            optimize_loops: 1,
            reserved: [0; 2],
        }
    }
}

// Compile-time Rust <-> C11 ABI struct layout assertions
const _: () = {
    assert!(size_of::<GdTracksInfo>() == 28);
    assert!(align_of::<GdTracksInfo>() == 4);
    assert!(offset_of!(GdTracksInfo, byte_size) == 0);
    assert!(offset_of!(GdTracksInfo, payload_hash) == 4);
    assert!(offset_of!(GdTracksInfo, num_tracks) == 8);
    assert!(offset_of!(GdTracksInfo, num_samples) == 12);
    assert!(offset_of!(GdTracksInfo, sample_rate) == 16);
    assert!(offset_of!(GdTracksInfo, duration) == 20);
    assert!(offset_of!(GdTracksInfo, version) == 24);
    assert!(offset_of!(GdTracksInfo, track_type) == 26);
    assert!(offset_of!(GdTracksInfo, has_scale) == 27);

    assert!(size_of::<GdVqv>() == 40);
    assert!(align_of::<GdVqv>() == 4);
    assert!(offset_of!(GdVqv, rotation) == 0);
    assert!(offset_of!(GdVqv, translation) == 16);
    assert!(offset_of!(GdVqv, scale) == 28);

    assert!(size_of::<GdCompressOptions>() == 20);
    assert!(align_of::<GdCompressOptions>() == 4);
};

#[inline]
const fn map_err(err: GidgeeError) -> i32 {
    match err {
        GidgeeError::BufferTooSmall { .. } | GidgeeError::OutputBufferTooSmall { .. } => {
            GD_ERR_BUFFER_TOO_SMALL
        }
        GidgeeError::InvalidTag(_) => GD_ERR_INVALID_TAG,
        GidgeeError::UnsupportedVersion(_) => GD_ERR_UNSUPPORTED_VERSION,
        GidgeeError::HashMismatch { .. } => GD_ERR_HASH_MISMATCH,
        GidgeeError::CorruptedHeader(_) => GD_ERR_CORRUPTED_HEADER,
        GidgeeError::TrackTypeMismatch => GD_ERR_TRACK_TYPE_MISMATCH,
        GidgeeError::DatabaseMismatch => GD_ERR_DATABASE_MISMATCH,
        GidgeeError::NonTopologicalParent { .. } => GD_ERR_NON_TOPOLOGICAL,
        GidgeeError::InvalidTrackCount
        | GidgeeError::InvalidSampleCount
        | GidgeeError::InvalidSampleRate
        | GidgeeError::UninitializedContext
        | GidgeeError::TrackIndexOutOfBounds { .. } => GD_ERR_INVALID_ARGS,
    }
}

#[inline]
const fn parse_looping(raw: i32) -> Option<SampleLoopingPolicy> {
    match raw {
        0 => Some(SampleLoopingPolicy::Clamp),
        1 => Some(SampleLoopingPolicy::Wrap),
        2 => Some(SampleLoopingPolicy::AsCompressed),
        _ => None,
    }
}

struct UnalignedGdVqvWriter {
    base_ptr: *mut u8,
    cap: usize,
    default_scale: f32,
}

impl TrackWriter for UnalignedGdVqvWriter {
    #[inline]
    fn write_rotation(&mut self, track_index: u32, rotation: Quat) {
        let idx = track_index as usize;
        if idx < self.cap {
            let arr = rotation.to_array();
            let bytes = bytemuck::bytes_of(&arr);
            // SAFETY: `base_ptr` is caller-validated for `cap * 40` writable bytes; byte copy
            // handles unaligned `GdVqv*` destinations safely under Miri Stacked & Tree Borrows.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.base_ptr.add(idx * 40), 16);
            }
        }
    }

    #[inline]
    fn write_translation(&mut self, track_index: u32, translation: Vec3) {
        let idx = track_index as usize;
        if idx < self.cap {
            let arr = translation.to_array();
            let bytes = bytemuck::bytes_of(&arr);
            // SAFETY: offset `idx * 40 + 16 .. + 28` lies within `cap * 40` writable bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.base_ptr.add(idx * 40 + 16),
                    12,
                );
            }
        }
    }

    #[inline]
    fn write_scale(&mut self, track_index: u32, scale: Vec3) {
        let idx = track_index as usize;
        if idx < self.cap {
            let arr = if scale == Vec3::ZERO && self.default_scale == 0.0 {
                [0.0; 3]
            } else {
                scale.to_array()
            };
            let bytes = bytemuck::bytes_of(&arr);
            // SAFETY: offset `idx * 40 + 28 .. + 40` lies within `cap * 40` writable bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.base_ptr.add(idx * 40 + 28),
                    12,
                );
            }
        }
    }
}

struct SingleGdVqvWriter {
    pose: GdVqv,
}

impl TrackWriter for SingleGdVqvWriter {
    #[inline]
    fn write_rotation(&mut self, _track_index: u32, rotation: Quat) {
        self.pose.rotation = rotation.to_array();
    }
    #[inline]
    fn write_translation(&mut self, _track_index: u32, translation: Vec3) {
        self.pose.translation = translation.to_array();
    }
    #[inline]
    fn write_scale(&mut self, _track_index: u32, scale: Vec3) {
        self.pose.scale = scale.to_array();
    }
}

struct UnalignedScalarWriter {
    base_ptr: *mut u8,
    cap_floats: usize,
}

impl UnalignedScalarWriter {
    #[inline]
    fn write_slice(&mut self, start_float: usize, vals: &[f32]) {
        if start_float.saturating_add(vals.len()) <= self.cap_floats {
            let bytes = bytemuck::cast_slice::<f32, u8>(vals);
            // SAFETY: `start_float * 4 .. + bytes.len()` lies within `cap_floats * 4` writable bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.base_ptr.add(start_float * 4),
                    bytes.len(),
                );
            }
        }
    }
}

impl TrackWriter for UnalignedScalarWriter {
    #[inline]
    fn write_float1(&mut self, track_index: u32, value: f32) {
        self.write_slice(track_index as usize, &[value]);
    }
    #[inline]
    fn write_float2(&mut self, track_index: u32, value: [f32; 2]) {
        self.write_slice((track_index as usize) * 2, &value);
    }
    #[inline]
    fn write_float3(&mut self, track_index: u32, value: [f32; 3]) {
        self.write_slice((track_index as usize) * 3, &value);
    }
    #[inline]
    fn write_float4(&mut self, track_index: u32, value: [f32; 4]) {
        self.write_slice((track_index as usize) * 4, &value);
    }
    #[inline]
    fn write_vector4(&mut self, track_index: u32, value: mulga::glam::Vec4) {
        self.write_slice((track_index as usize) * 4, &value.to_array());
    }
}

/// Populates default ACL v2.2.0 compression options into `out_opts` (unaligned-safe).
///
/// # Safety
/// If `out_opts` is non-null, it must point to at least `sizeof(GdCompressOptions)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn gd_compress_options_init(out_opts: *mut GdCompressOptions) {
    if !out_opts.is_null() {
        // SAFETY: `write_unaligned` supports arbitrary byte alignment on non-null `out_opts`.
        unsafe {
            core::ptr::write_unaligned(out_opts, GdCompressOptions::default());
        }
    }
}

/// Validates an ACL `compressed_tracks` byte buffer (`0xac11ac11`) and optionally populates `out_info`.
///
/// # Safety
/// `buf` must be valid for `len` readable bytes. If non-null, `out_info` must be valid for
/// `sizeof(GdTracksInfo)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn gd_validate_tracks(
    buf: *const u8,
    len: usize,
    check_hash: i32,
    out_info: *mut GdTracksInfo,
) -> i32 {
    if buf.is_null() {
        return GD_ERR_NULL_PTR;
    }
    if isize::try_from(len).is_err() {
        return GD_ERR_INVALID_ARGS;
    }
    // SAFETY: `buf` is non-null, `u8` has alignment 1, and `len <= isize::MAX`.
    let slice = unsafe { core::slice::from_raw_parts(buf, len) };
    match CompressedTracksView::from_bytes(slice, check_hash != 0) {
        Ok(view) => {
            if !out_info.is_null() {
                #[allow(clippy::cast_possible_truncation)]
                let info = GdTracksInfo {
                    byte_size: view.as_bytes().len() as u32,
                    payload_hash: view.payload_hash(),
                    num_tracks: view.num_tracks(),
                    num_samples: view.num_samples(),
                    sample_rate: view.sample_rate(),
                    duration: view.duration(),
                    version: view.version() as u16,
                    track_type: view.track_type() as u8,
                    has_scale: u8::from(view.has_scale()),
                };
                // SAFETY: `write_unaligned` safely writes `GdTracksInfo` to non-null `out_info`.
                unsafe {
                    core::ptr::write_unaligned(out_info, info);
                }
            }
            GD_OK
        }
        Err(e) => map_err(e),
    }
}

struct SliceGdVqvWriter<'a> {
    poses: &'a mut [GdVqv],
    has_scale: bool,
    init_scale: [f32; 3],
}

impl TrackWriter for SliceGdVqvWriter<'_> {
    #[inline]
    fn skip_all_scales(&self) -> bool {
        !self.has_scale
    }
    #[inline]
    fn write_rotation(&mut self, track_index: u32, rotation: Quat) {
        if let Some(p) = self.poses.get_mut(track_index as usize) {
            p.rotation = rotation.to_array();
            if !self.has_scale {
                p.scale = self.init_scale;
            }
        }
    }
    #[inline]
    fn write_rotations_4(&mut self, base_track: u32, rotations: [Quat; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].rotation = rotations[0].to_array();
            dst[1].rotation = rotations[1].to_array();
            dst[2].rotation = rotations[2].to_array();
            dst[3].rotation = rotations[3].to_array();
            if !self.has_scale {
                let s = self.init_scale;
                dst[0].scale = s;
                dst[1].scale = s;
                dst[2].scale = s;
                dst[3].scale = s;
            }
        }
    }
    #[inline]
    fn write_translation(&mut self, track_index: u32, translation: Vec3) {
        if let Some(p) = self.poses.get_mut(track_index as usize) {
            p.translation = translation.to_array();
        }
    }
    #[inline]
    fn write_translations_4(&mut self, base_track: u32, translations: [Vec3; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].translation = translations[0].to_array();
            dst[1].translation = translations[1].to_array();
            dst[2].translation = translations[2].to_array();
            dst[3].translation = translations[3].to_array();
        }
    }
    #[inline]
    fn write_scale(&mut self, track_index: u32, scale: Vec3) {
        if let Some(p) = self.poses.get_mut(track_index as usize) {
            p.scale = scale.to_array();
        }
    }
}

/// Decompresses all transform tracks at `sample_time` into `out_poses` with zero heap allocations.
///
/// # Safety
/// `buf` must be valid for `len` readable bytes, and `out_poses` must be valid for
/// `out_pose_cap * sizeof(GdVqv)` writable bytes (any byte alignment is supported).
#[no_mangle]
pub unsafe extern "C" fn gd_decompress_vqvf(
    buf: *const u8,
    len: usize,
    sample_time: f32,
    rounding_policy: i32,
    looping_policy: i32,
    out_poses: *mut GdVqv,
    out_pose_cap: usize,
) -> i32 {
    if buf.is_null() || (out_poses.is_null() && out_pose_cap > 0) {
        return GD_ERR_NULL_PTR;
    }
    if isize::try_from(len).is_err()
        || out_pose_cap
            .checked_mul(40)
            .is_none_or(|b| isize::try_from(b).is_err())
    {
        return GD_ERR_INVALID_ARGS;
    }
    let Some(rounding) = SampleRoundingPolicy::from_i32(rounding_policy) else {
        return GD_ERR_INVALID_ARGS;
    };
    let Some(looping) = parse_looping(looping_policy) else {
        return GD_ERR_INVALID_ARGS;
    };
    // SAFETY: `buf` is non-null and valid for `len` bytes (`u8` alignment 1).
    let slice = unsafe { core::slice::from_raw_parts(buf, len) };
    let view = match CompressedTracksView::from_bytes(slice, false) {
        Ok(v) => v,
        Err(e) => return map_err(e),
    };
    let n = view.num_tracks() as usize;
    if out_pose_cap < n {
        return GD_ERR_BUFFER_TOO_SMALL;
    }
    let has_scale = view.has_scale();
    let init_scale = if view.track_type() == TrackType8::Vqf {
        0.0
    } else {
        view.default_scale_scalar()
    };
    let aligned = (out_poses as usize).trailing_zeros() >= 2;
    if aligned {
        // SAFETY: `out_poses` is non-null, 4-byte aligned, and valid for `n <= out_pose_cap` elements.
        let poses = unsafe { core::slice::from_raw_parts_mut(out_poses, n) };
        let mut writer = SliceGdVqvWriter {
            poses,
            has_scale,
            init_scale: [init_scale; 3],
        };
        return match view.decompress_at(sample_time, rounding, looping, &mut writer) {
            Ok(()) => GD_OK,
            Err(e) => map_err(e),
        };
    }

    let base_ptr = out_poses.cast::<u8>();
    if !has_scale {
        let def_scale_arr = [init_scale; 3];
        let def_scale_bytes = bytemuck::bytes_of(&def_scale_arr);
        for i in 0..n {
            // SAFETY: `i < n <= out_pose_cap`, so `i * 40 + 28 .. + 40` is valid and writable.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    def_scale_bytes.as_ptr(),
                    base_ptr.add(i * 40 + 28),
                    12,
                );
            }
        }
    }
    let mut writer = UnalignedGdVqvWriter {
        base_ptr,
        cap: out_pose_cap,
        default_scale: init_scale,
    };
    match view.decompress_at(sample_time, rounding, looping, &mut writer) {
        Ok(()) => GD_OK,
        Err(e) => map_err(e),
    }
}

/// Decompresses all transform tracks paired with an optional streaming `CompressedDatabase` (`0xac11db01`).
///
/// # Safety
/// `tracks_buf`, `db_buf`, and `out_poses` must be valid for their respective byte counts.
#[no_mangle]
pub unsafe extern "C" fn gd_decompress_vqvf_with_database(
    tracks_buf: *const u8,
    tracks_len: usize,
    db_buf: *const u8,
    db_len: usize,
    medium_loaded: i32,
    low_loaded: i32,
    sample_time: f32,
    rounding_policy: i32,
    out_poses: *mut GdVqv,
    out_pose_cap: usize,
) -> i32 {
    if tracks_buf.is_null() || db_buf.is_null() || (out_poses.is_null() && out_pose_cap > 0) {
        return GD_ERR_NULL_PTR;
    }
    if isize::try_from(tracks_len).is_err()
        || isize::try_from(db_len).is_err()
        || out_pose_cap
            .checked_mul(40)
            .is_none_or(|b| isize::try_from(b).is_err())
    {
        return GD_ERR_INVALID_ARGS;
    }
    let Some(rounding) = SampleRoundingPolicy::from_i32(rounding_policy) else {
        return GD_ERR_INVALID_ARGS;
    };
    // SAFETY: both byte pointers are non-null with alignment 1.
    let t_slice = unsafe { core::slice::from_raw_parts(tracks_buf, tracks_len) };
    // SAFETY: `db_buf` is non-null and valid for `db_len` bytes.
    let d_slice = unsafe { core::slice::from_raw_parts(db_buf, db_len) };
    let view = match CompressedTracksView::from_bytes(t_slice, false) {
        Ok(v) => v,
        Err(e) => return map_err(e),
    };
    let db_view = match CompressedDatabaseView::from_bytes(d_slice, false) {
        Ok(d) => d.with_active_tiers(medium_loaded != 0, low_loaded != 0),
        Err(e) => return map_err(e),
    };
    let n = view.num_tracks() as usize;
    if out_pose_cap < n {
        return GD_ERR_BUFFER_TOO_SMALL;
    }
    let init_scale = if view.track_type() == TrackType8::Vqf {
        0.0
    } else {
        view.default_scale_scalar()
    };
    let base_ptr = out_poses.cast::<u8>();
    let init_arr = [
        0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, init_scale, init_scale, init_scale,
    ];
    let flat = bytemuck::bytes_of(&init_arr);
    for i in 0..n {
        // SAFETY: `i < n <= out_pose_cap`.
        unsafe {
            core::ptr::copy_nonoverlapping(flat.as_ptr(), base_ptr.add(i * 40), 40);
        }
    }
    let mut ctx = DecompressionContext::new();
    if let Err(e) = ctx.initialize_with_database(view, db_view) {
        return map_err(e);
    }
    if let Err(e) = ctx.seek(sample_time, rounding) {
        return map_err(e);
    }
    let mut writer = UnalignedGdVqvWriter {
        base_ptr,
        cap: out_pose_cap,
        default_scale: init_scale,
    };
    match ctx.decompress_tracks(&mut writer) {
        Ok(()) => GD_OK,
        Err(e) => map_err(e),
    }
}

/// Decompresses a single bone `track_index` into `out_pose` with zero heap allocations.
///
/// # Safety
/// `buf` must be valid for `len` readable bytes, and `out_pose` must point to `40` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn gd_decompress_track_vqvf(
    buf: *const u8,
    len: usize,
    track_index: u32,
    sample_time: f32,
    rounding_policy: i32,
    out_pose: *mut GdVqv,
) -> i32 {
    if buf.is_null() || out_pose.is_null() {
        return GD_ERR_NULL_PTR;
    }
    if isize::try_from(len).is_err() {
        return GD_ERR_INVALID_ARGS;
    }
    let Some(rounding) = SampleRoundingPolicy::from_i32(rounding_policy) else {
        return GD_ERR_INVALID_ARGS;
    };
    // SAFETY: `buf` is non-null with alignment 1.
    let slice = unsafe { core::slice::from_raw_parts(buf, len) };
    let view = match CompressedTracksView::from_bytes(slice, false) {
        Ok(v) => v,
        Err(e) => return map_err(e),
    };
    let init_scale = if view.track_type() == TrackType8::Vqf {
        0.0
    } else {
        view.default_scale_scalar()
    };
    let mut writer = SingleGdVqvWriter {
        pose: GdVqv {
            rotation: [0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 0.0],
            scale: [init_scale; 3],
        },
    };
    if let Err(e) = view.decompress_track_at(
        track_index,
        sample_time,
        rounding,
        SampleLoopingPolicy::AsCompressed,
        &mut writer,
    ) {
        return map_err(e);
    }
    // SAFETY: `write_unaligned` handles arbitrary byte alignment of `out_pose`.
    unsafe {
        core::ptr::write_unaligned(out_pose, writer.pose);
    }
    GD_OK
}

/// Decompresses all scalar tracks at `sample_time` into `out_floats` with zero heap allocations.
///
/// # Safety
/// `buf` must be valid for `len` readable bytes, and `out_floats` must be valid for
/// `out_float_cap * sizeof(float)` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn gd_decompress_scalarf(
    buf: *const u8,
    len: usize,
    sample_time: f32,
    rounding_policy: i32,
    out_floats: *mut f32,
    out_float_cap: usize,
) -> i32 {
    if buf.is_null() || (out_floats.is_null() && out_float_cap > 0) {
        return GD_ERR_NULL_PTR;
    }
    if isize::try_from(len).is_err()
        || out_float_cap
            .checked_mul(4)
            .is_none_or(|b| isize::try_from(b).is_err())
    {
        return GD_ERR_INVALID_ARGS;
    }
    let Some(rounding) = SampleRoundingPolicy::from_i32(rounding_policy) else {
        return GD_ERR_INVALID_ARGS;
    };
    // SAFETY: `buf` is non-null with alignment 1.
    let slice = unsafe { core::slice::from_raw_parts(buf, len) };
    let view = match CompressedTracksView::from_bytes(slice, false) {
        Ok(v) => v,
        Err(e) => return map_err(e),
    };
    let comps = view.track_type().scalar_components();
    if comps == 0 {
        return GD_ERR_TRACK_TYPE_MISMATCH;
    }
    let Some(required) = (view.num_tracks() as usize).checked_mul(comps) else {
        return GD_ERR_CORRUPTED_HEADER;
    };
    if out_float_cap < required {
        return GD_ERR_BUFFER_TOO_SMALL;
    }
    if (out_floats as usize).trailing_zeros() >= 2 {
        // SAFETY: `out_floats` is non-null, 4-byte aligned, and valid for `required <= out_float_cap` `f32`s.
        let slice_out = unsafe { core::slice::from_raw_parts_mut(out_floats, required) };
        let mut writer = gidgee::SliceScalarWriter::new(slice_out);
        return match view.decompress_at(
            sample_time,
            rounding,
            SampleLoopingPolicy::AsCompressed,
            &mut writer,
        ) {
            Ok(()) => GD_OK,
            Err(e) => map_err(e),
        };
    }
    let mut writer = UnalignedScalarWriter {
        base_ptr: out_floats.cast::<u8>(),
        cap_floats: out_float_cap,
    };
    match view.decompress_at(
        sample_time,
        rounding,
        SampleLoopingPolicy::AsCompressed,
        &mut writer,
    ) {
        Ok(()) => GD_OK,
        Err(e) => map_err(e),
    }
}

/// Compresses sample-major `GdVqv` poses into an ACL v2.2.0 `compressed_tracks` binary in `out_buf`.
///
/// # Safety
/// All non-null pointers must be valid for their declared element/byte counts. Unaligned input and
/// output pointers are supported safely.
#[cfg(feature = "alloc")]
#[no_mangle]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn gd_compress_vqvf(
    samples_pose_major: *const GdVqv,
    parent_indices: *const u32,
    num_tracks: u32,
    num_samples: u32,
    sample_rate: f32,
    track_type: u8,
    opts: *const GdCompressOptions,
    out_buf: *mut u8,
    out_cap: usize,
    out_written: *mut usize,
) -> i32 {
    use alloc::vec::Vec;
    use gidgee::{
        compress_transform_tracks, CompressionLevel8, CompressionSettings, RotationFormat8,
        TrackArrayTransformf, TrackDescTransformf, VectorFormat8, INVALID_TRACK_INDEX,
    };
    use mulga::{Vq, Vqs, Vqv};

    if out_written.is_null()
        || (num_tracks > 0 && num_samples > 0 && samples_pose_major.is_null())
        || (out_buf.is_null() && out_cap > 0)
    {
        return GD_ERR_NULL_PTR;
    }
    let Some(ttype) = TrackType8::from_u8(track_type) else {
        return GD_ERR_TRACK_TYPE_MISMATCH;
    };
    let options = if opts.is_null() {
        GdCompressOptions::default()
    } else {
        // SAFETY: `read_unaligned` safely reads `GdCompressOptions` from non-null `opts`.
        unsafe { core::ptr::read_unaligned(opts) }
    };
    let Some(rot_fmt) = RotationFormat8::from_u8(options.rotation_format) else {
        return GD_ERR_INVALID_ARGS;
    };
    let Some(trans_fmt) = VectorFormat8::from_u8(options.translation_format) else {
        return GD_ERR_INVALID_ARGS;
    };
    let Some(scale_fmt) = VectorFormat8::from_u8(options.scale_format) else {
        return GD_ERR_INVALID_ARGS;
    };
    let Some(level) = CompressionLevel8::from_u8(options.level) else {
        return GD_ERR_INVALID_ARGS;
    };

    if (num_tracks > 0 && num_samples == 0) || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return GD_ERR_INVALID_ARGS;
    }
    let nt = num_tracks as usize;
    let ns = if num_tracks == 0 {
        0_usize
    } else {
        num_samples as usize
    };
    if nt
        .checked_mul(size_of::<TrackDescTransformf>())
        .is_none_or(|b| isize::try_from(b).is_err())
        || (!parent_indices.is_null()
            && nt
                .checked_mul(size_of::<u32>())
                .is_none_or(|b| isize::try_from(b).is_err()))
    {
        return GD_ERR_INVALID_ARGS;
    }
    let Some(total) = nt.checked_mul(ns).filter(|t| {
        t.checked_mul(40)
            .is_some_and(|b| isize::try_from(b).is_ok())
    }) else {
        return GD_ERR_INVALID_ARGS;
    };
    if isize::try_from(out_cap).is_err() {
        return GD_ERR_INVALID_ARGS;
    }

    let mut descs = Vec::with_capacity(nt);
    for i in 0..nt {
        let parent = if parent_indices.is_null() {
            INVALID_TRACK_INDEX
        } else {
            // SAFETY: `parent_indices` is non-null and valid for `nt` `u32` elements.
            unsafe { core::ptr::read_unaligned(parent_indices.add(i)) }
        };
        #[allow(clippy::cast_possible_truncation)]
        descs.push(TrackDescTransformf {
            output_index: i as u32,
            parent_index: parent,
            precision: options.precision.max(1.0e-7),
            shell_distance: options.shell_distance.max(1.0e-4),
            ..TrackDescTransformf::default()
        });
    }

    let mut raw_poses = Vec::with_capacity(total);
    for idx in 0..total {
        // SAFETY: `samples_pose_major` is non-null and valid for `total` `GdVqv` elements.
        let p = unsafe { core::ptr::read_unaligned(samples_pose_major.add(idx)) };
        let q = gidgee::safe_unit_quat(Quat::from_array(p.rotation));
        let tr = Vec3::from_array(p.translation);
        let sc = Vec3::from_array(p.scale);
        raw_poses.push((tr, q, sc));
    }

    let array_res = match ttype {
        TrackType8::Vqvf => {
            let vqvs: Vec<Vqv> = raw_poses
                .iter()
                .map(|&(tr, q, sc)| Vqv::new(tr, q, sc))
                .collect();
            TrackArrayTransformf::from_vqvf(nt, ns, sample_rate, descs, vqvs)
        }
        TrackType8::Vqf => {
            let vqs_rigid: Vec<Vq> = raw_poses
                .iter()
                .map(|&(tr, q, _)| Vq::from_parts(tr.into(), q))
                .collect();
            TrackArrayTransformf::from_vqf(nt, ns, sample_rate, descs, &vqs_rigid)
        }
        TrackType8::Vqsf => {
            let vqss: Vec<Vqs> = raw_poses
                .iter()
                .map(|&(tr, q, sc)| Vqs::from_parts(tr, q, sc.x))
                .collect();
            TrackArrayTransformf::from_vqsf(nt, ns, sample_rate, descs, &vqss)
        }
        _ => return GD_ERR_TRACK_TYPE_MISMATCH,
    };
    let track_array = match array_res {
        Ok(a) => a,
        Err(e) => return map_err(e),
    };

    let settings = CompressionSettings {
        level,
        rotation_format: rot_fmt,
        translation_format: trans_fmt,
        scale_format: scale_fmt,
        ideal_num_samples_per_segment: options.ideal_segment_samples.clamp(4, 31),
        strip_keyframes: options.strip_keyframes != 0,
        optimize_loops: options.optimize_loops != 0,
        ..CompressionSettings::default()
    };

    let (compressed, _stats) = match compress_transform_tracks(&track_array, &settings) {
        Ok(res) => res,
        Err(e) => return map_err(e),
    };
    let bytes = compressed.as_bytes();
    // SAFETY: `write_unaligned` handles arbitrary byte alignment of `out_written`.
    unsafe {
        core::ptr::write_unaligned(out_written, bytes.len());
    }
    if out_cap < bytes.len() || out_buf.is_null() {
        return GD_ERR_BUFFER_TOO_SMALL;
    }
    // SAFETY: `out_buf` is non-null and valid for `out_cap >= bytes.len()` writable bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    }
    GD_OK
}

/// Compresses sample-major scalar track lanes into an ACL v2.2.0 `compressed_tracks` binary.
///
/// # Safety
/// All non-null pointers must be valid for their declared element/byte counts.
#[cfg(feature = "alloc")]
#[no_mangle]
pub unsafe extern "C" fn gd_compress_scalarf(
    samples_major: *const f32,
    num_tracks: u32,
    num_samples: u32,
    sample_rate: f32,
    track_type: u8,
    precision: f32,
    out_buf: *mut u8,
    out_cap: usize,
    out_written: *mut usize,
) -> i32 {
    use alloc::vec::Vec;
    use gidgee::{
        compress_scalar_tracks, CompressionSettings, TrackArrayScalarf, TrackDescScalarf,
    };

    if out_written.is_null()
        || (num_tracks > 0 && num_samples > 0 && samples_major.is_null())
        || (out_buf.is_null() && out_cap > 0)
    {
        return GD_ERR_NULL_PTR;
    }
    let Some(ttype) = TrackType8::from_u8(track_type) else {
        return GD_ERR_TRACK_TYPE_MISMATCH;
    };
    let comps = ttype.scalar_components();
    if comps == 0 {
        return GD_ERR_TRACK_TYPE_MISMATCH;
    }
    if (num_tracks > 0 && num_samples == 0)
        || !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !precision.is_finite()
        || precision < 0.0
    {
        return GD_ERR_INVALID_ARGS;
    }
    let nt = num_tracks as usize;
    let ns = if num_tracks == 0 {
        0_usize
    } else {
        num_samples as usize
    };
    if nt
        .checked_mul(size_of::<TrackDescScalarf>())
        .is_none_or(|b| isize::try_from(b).is_err())
    {
        return GD_ERR_INVALID_ARGS;
    }
    let Some(total_floats) = nt
        .checked_mul(ns)
        .and_then(|v| v.checked_mul(comps))
        .filter(|t| t.checked_mul(4).is_some_and(|b| isize::try_from(b).is_ok()))
    else {
        return GD_ERR_INVALID_ARGS;
    };
    if isize::try_from(out_cap).is_err() {
        return GD_ERR_INVALID_ARGS;
    }
    let mut data = Vec::with_capacity(total_floats);
    for idx in 0..total_floats {
        // SAFETY: `samples_major` is non-null and valid for `total_floats` `f32` elements.
        let v = unsafe { core::ptr::read_unaligned(samples_major.add(idx)) };
        data.push(v);
    }
    let mut descs = Vec::with_capacity(nt);
    for i in 0..nt {
        #[allow(clippy::cast_possible_truncation)]
        descs.push(TrackDescScalarf {
            output_index: i as u32,
            precision,
            ..TrackDescScalarf::default()
        });
    }
    let track_array = match TrackArrayScalarf::new(ttype, nt, ns, sample_rate, descs, data) {
        Ok(a) => a,
        Err(e) => return map_err(e),
    };
    let (compressed, _stats) =
        match compress_scalar_tracks(&track_array, &CompressionSettings::default()) {
            Ok(res) => res,
            Err(e) => return map_err(e),
        };
    let bytes = compressed.as_bytes();
    // SAFETY: `out_written` is non-null.
    unsafe {
        core::ptr::write_unaligned(out_written, bytes.len());
    }
    if out_cap < bytes.len() || out_buf.is_null() {
        return GD_ERR_BUFFER_TOO_SMALL;
    }
    // SAFETY: `out_buf` is non-null and valid for `out_cap >= bytes.len()` writable bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    }
    GD_OK
}

#[cfg(test)]
mod ffi_miri_and_abi_tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines, clippy::cast_ptr_alignment)]
    fn miri_unaligned_and_null_pointers_are_safe_across_gidgee_ffi() {
        // Null checks
        unsafe {
            gd_compress_options_init(core::ptr::null_mut());
            assert_eq!(
                gd_validate_tracks(core::ptr::null(), 0, 1, core::ptr::null_mut()),
                GD_ERR_NULL_PTR
            );
            assert_eq!(
                gd_decompress_vqvf(core::ptr::null(), 0, 0.0, 0, 0, core::ptr::null_mut(), 1),
                GD_ERR_NULL_PTR
            );
            let mut dummy_written = 0_usize;
            let mut dummy_out = [0_u8; 64];
            assert_eq!(
                gd_compress_vqvf(
                    core::ptr::null(),
                    core::ptr::null(),
                    u32::MAX,
                    0,
                    30.0,
                    TrackType8::Vqvf as u8,
                    core::ptr::null(),
                    dummy_out.as_mut_ptr(),
                    dummy_out.len(),
                    &raw mut dummy_written,
                ),
                GD_ERR_INVALID_ARGS
            );
            assert_eq!(
                gd_compress_scalarf(
                    core::ptr::null(),
                    u32::MAX,
                    0,
                    30.0,
                    TrackType8::Float1f as u8,
                    1.0e-4,
                    dummy_out.as_mut_ptr(),
                    dummy_out.len(),
                    &raw mut dummy_written,
                ),
                GD_ERR_INVALID_ARGS
            );
        }

        // Unaligned (+1 byte offset!) input & output buffers under Miri Stacked/Tree Borrows
        let mut raw_opts_arena = [0_u8; 32];
        let mut raw_info_arena = [0_u8; 40];
        let mut raw_pose_in_arena = [0_u8; 40 * 4 + 8];
        let mut raw_out_buf_arena = [0_u8; 1024];
        let mut raw_pose_out_arena = [0_u8; 40 * 2 + 8];

        unsafe {
            let unaligned_opts = raw_opts_arena
                .as_mut_ptr()
                .add(1)
                .cast::<GdCompressOptions>();
            gd_compress_options_init(unaligned_opts);
            let opts_read = core::ptr::read_unaligned(unaligned_opts);
            assert_eq!(opts_read.rotation_format, 5);

            // Populate 2 bones x 2 samples at +1 byte misalignment
            let in_poses_ptr = raw_pose_in_arena.as_mut_ptr().add(1).cast::<GdVqv>();
            for i in 0..4 {
                #[allow(clippy::cast_precision_loss)]
                let angle = (i as f32) * 0.25;
                let q = Quat::from_rotation_y(angle).to_array();
                let pose = GdVqv {
                    rotation: q,
                    translation: [angle, 1.0, -0.5],
                    scale: [1.0, 1.0, 1.0],
                };
                core::ptr::write_unaligned(in_poses_ptr.add(i), pose);
            }
            let parents = [u32::MAX, 0_u32];
            let mut written: usize = 0;
            let rc = gd_compress_vqvf(
                in_poses_ptr,
                parents.as_ptr(),
                2,
                2,
                30.0,
                TrackType8::Vqvf as u8,
                unaligned_opts,
                raw_out_buf_arena.as_mut_ptr().add(1),
                1000,
                &raw mut written,
            );
            assert_eq!(rc, GD_OK);
            assert!(written > 32);

            let unaligned_info = raw_info_arena.as_mut_ptr().add(1).cast::<GdTracksInfo>();
            assert_eq!(
                gd_validate_tracks(
                    raw_out_buf_arena.as_ptr().add(1),
                    written,
                    1,
                    unaligned_info
                ),
                GD_OK
            );
            let info = core::ptr::read_unaligned(unaligned_info);
            assert_eq!(info.num_tracks, 2);
            assert_eq!(info.num_samples, 2);

            let unaligned_out_poses = raw_pose_out_arena.as_mut_ptr().add(1).cast::<GdVqv>();
            assert_eq!(
                gd_decompress_vqvf(
                    raw_out_buf_arena.as_ptr().add(1),
                    written,
                    0.0,
                    0,
                    0,
                    unaligned_out_poses,
                    2
                ),
                GD_OK
            );
            let p0 = core::ptr::read_unaligned(unaligned_out_poses);
            assert!((p0.translation[1] - 1.0).abs() < 1.0e-3);
        }

        // Scalar compress + decompress roundtrip
        let scalar_in = [0.25_f32, -0.5, 0.75, -1.0, 1.25, -1.5];
        let mut scalar_buf = [0_u8; 256];
        let mut scalar_written = 0_usize;
        let mut scalar_out = [0.0_f32; 2];
        unsafe {
            assert_eq!(
                gd_compress_scalarf(
                    scalar_in.as_ptr(),
                    2,
                    3,
                    30.0,
                    TrackType8::Float1f as u8,
                    1.0e-4,
                    scalar_buf.as_mut_ptr(),
                    scalar_buf.len(),
                    &raw mut scalar_written
                ),
                GD_OK
            );
            assert_eq!(
                gd_decompress_scalarf(
                    scalar_buf.as_ptr(),
                    scalar_written,
                    1.0 / 30.0,
                    0,
                    scalar_out.as_mut_ptr(),
                    2
                ),
                GD_OK
            );
            assert!((scalar_out[0] - 0.75).abs() < 1.0e-3);
            assert!((scalar_out[1] - (-1.0)).abs() < 1.0e-3);
        }
    }
}
