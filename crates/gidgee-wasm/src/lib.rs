//! WebAssembly SIMD128 (`wasm32-unknown-unknown`) bindings for `gidgee` animation compression,
//! zero-allocation decompression, and skeletal skinning via `mulga`.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]

use gidgee::{
    compress_scalar_tracks, compress_transform_tracks, CompressedTracksView, CompressionLevel8,
    CompressionSettings, DecompressionContext, RotationFormat8, SampleLoopingPolicy,
    SampleRoundingPolicy, SliceScalarWriter, SliceVqvWriter, TrackArrayScalarf,
    TrackArrayTransformf, TrackDescScalarf, TrackDescTransformf, TrackType8, VectorFormat8,
    INVALID_TRACK_INDEX,
};
use mulga::glam::{Mat4, Quat, Vec3};
use mulga::Vqv;
use wasm_bindgen::prelude::*;

/// Returns the `gidgee` crate version paired with its ACL binary protocol version.
#[must_use]
#[wasm_bindgen(js_name = gidgeeVersionInfo)]
pub fn gidgee_version_info() -> String {
    format!("{} (acl 2.2.0 / v13)", env!("CARGO_PKG_VERSION"))
}

/// Validates an ACL v2.2.0 `compressed_tracks` binary buffer (`0xac11ac11`) and returns
/// `[num_tracks, num_samples, track_type, version, byte_size, payload_hash]`.
///
/// # Errors
/// Returns [`JsError`] if the binary buffer fails header, bounds, or FNV-1a hash validation.
#[wasm_bindgen(js_name = validateTracksWasm)]
pub fn validate_tracks_wasm(bytes: &[u8]) -> Result<Box<[u32]>, JsError> {
    let view =
        CompressedTracksView::from_bytes(bytes, true).map_err(|e| JsError::new(&e.to_string()))?;
    #[allow(clippy::cast_possible_truncation)]
    let stats = [
        view.num_tracks(),
        view.num_samples(),
        u32::from(view.track_type() as u8),
        u32::from(view.version() as u16),
        view.as_bytes().len() as u32,
        view.payload_hash(),
    ];
    Ok(Box::from(stats))
}

/// Compresses flat sample-major `10`-float (`[rx, ry, rz, rw, tx, ty, tz, sx, sy, sz]`) bone poses
/// into an ACL v2.2.0 `compressed_tracks` binary (`Uint8Array`).
///
/// # Errors
/// Returns [`JsError`] if input buffer lengths, parent indices, or format options are invalid.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen(js_name = compressVqvfWasm)]
pub fn compress_vqvf_wasm(
    qvv_10f_sample_major: &[f32],
    parents: &[u32],
    num_tracks: usize,
    num_samples: usize,
    sample_rate: f32,
    rotation_format: u8,
    precision: f32,
    strip_keyframes: bool,
) -> Result<Box<[u8]>, JsError> {
    let expected = num_tracks
        .checked_mul(num_samples)
        .and_then(|v| v.checked_mul(10))
        .ok_or_else(|| JsError::new("pose buffer size overflow"))?;
    if qvv_10f_sample_major.len() < expected {
        return Err(JsError::new("qvv_10f_sample_major slice too short"));
    }
    if !parents.is_empty() && parents.len() < num_tracks {
        return Err(JsError::new("parents slice shorter than num_tracks"));
    }
    let rot_fmt = RotationFormat8::from_u8(rotation_format)
        .ok_or_else(|| JsError::new("invalid rotation_format8"))?;

    let mut descs = Vec::with_capacity(num_tracks);
    for i in 0..num_tracks {
        let p = if parents.is_empty() {
            INVALID_TRACK_INDEX
        } else {
            parents[i]
        };
        #[allow(clippy::cast_possible_truncation)]
        descs.push(TrackDescTransformf {
            output_index: i as u32,
            parent_index: p,
            precision: precision.max(1.0e-7),
            ..TrackDescTransformf::default()
        });
    }

    let total_poses = num_tracks * num_samples;
    let mut poses = Vec::with_capacity(total_poses);
    for idx in 0..total_poses {
        let base = idx * 10;
        let s = &qvv_10f_sample_major[base..base + 10];
        let q = mulga::QuatExt::normalize_deterministic(Quat::from_xyzw(s[0], s[1], s[2], s[3]));
        let tr = Vec3::new(s[4], s[5], s[6]);
        let sc = Vec3::new(s[7], s[8], s[9]);
        poses.push(Vqv::new(tr, q, sc));
    }

    let array = TrackArrayTransformf::from_vqvf(num_tracks, num_samples, sample_rate, descs, poses)
        .map_err(|e| JsError::new(&e.to_string()))?;
    let settings = CompressionSettings {
        level: CompressionLevel8::Automatic,
        rotation_format: rot_fmt,
        translation_format: VectorFormat8::Vector3fVariable,
        scale_format: VectorFormat8::Vector3fVariable,
        strip_keyframes,
        ..CompressionSettings::default()
    };
    let (buf, _stats) =
        compress_transform_tracks(&array, &settings).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(buf.as_bytes().into())
}

/// Decompresses an ACL v2.2.0 transform buffer at `sample_time` directly into `out_qvv_10f`
/// (`10` floats per track: `[rx, ry, rz, rw, tx, ty, tz, sx, sy, sz]`) without exposing
/// alignment assumptions on `Float32Array.subarray` views.
///
/// # Errors
/// Returns [`JsError`] if `sample_time` is non-finite, `out_qvv_10f` is undersized, or the buffer is invalid.
#[wasm_bindgen(js_name = decompressVqvfInto)]
pub fn decompress_vqvf_into(
    bytes: &[u8],
    sample_time: f32,
    rounding_policy: i32,
    looping_policy: i32,
    out_qvv_10f: &mut [f32],
) -> Result<(), JsError> {
    if !sample_time.is_finite() {
        return Err(JsError::new("sample_time must be finite"));
    }
    let rounding = SampleRoundingPolicy::from_i32(rounding_policy)
        .ok_or_else(|| JsError::new("invalid rounding_policy"))?;
    let looping = match looping_policy {
        0 => SampleLoopingPolicy::Clamp,
        1 => SampleLoopingPolicy::Wrap,
        _ => SampleLoopingPolicy::AsCompressed,
    };
    let view =
        CompressedTracksView::from_bytes(bytes, false).map_err(|e| JsError::new(&e.to_string()))?;
    let n = view.num_tracks() as usize;
    let needed = n
        .checked_mul(10)
        .ok_or_else(|| JsError::new("output size overflow"))?;
    if out_qvv_10f.len() < needed {
        return Err(JsError::new("out_qvv_10f slice too small"));
    }

    let def_scale = if view.track_type() == TrackType8::Vqf {
        0.0
    } else {
        view.default_scale_scalar()
    };
    let mut poses = vec![Vqv::new(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(def_scale)); n];
    let mut ctx = DecompressionContext::new();
    ctx.initialize(view);
    ctx.set_looping_policy(looping);
    ctx.seek(sample_time, rounding)
        .map_err(|e| JsError::new(&e.to_string()))?;
    let mut writer = SliceVqvWriter::new(&mut poses);
    ctx.decompress_tracks(&mut writer)
        .map_err(|e| JsError::new(&e.to_string()))?;

    for (i, p) in poses.iter().enumerate() {
        let dst = &mut out_qvv_10f[i * 10..(i + 1) * 10];
        let q = p.rotation.to_array();
        let t = Vec3::from(p.translation).to_array();
        let s = Vec3::from(p.scale).to_array();
        dst[0..4].copy_from_slice(&q);
        dst[4..7].copy_from_slice(&t);
        dst[7..10].copy_from_slice(&s);
    }
    Ok(())
}

/// Decompresses an ACL v2.2.0 transform buffer at `sample_time` into a newly allocated `Float32Array`.
///
/// # Errors
/// Returns [`JsError`] if `sample_time` is non-finite or the compressed buffer is invalid.
#[wasm_bindgen(js_name = decompressVqvfWasm)]
pub fn decompress_vqvf_wasm(
    bytes: &[u8],
    sample_time: f32,
    rounding_policy: i32,
) -> Result<Box<[f32]>, JsError> {
    let view =
        CompressedTracksView::from_bytes(bytes, false).map_err(|e| JsError::new(&e.to_string()))?;
    let needed = (view.num_tracks() as usize)
        .checked_mul(10)
        .ok_or_else(|| JsError::new("output size overflow"))?;
    let mut out = vec![0.0_f32; needed];
    decompress_vqvf_into(bytes, sample_time, rounding_policy, 2, &mut out)?;
    Ok(out.into_boxed_slice())
}

/// Compresses flat sample-major scalar track data into an ACL v2.2.0 `compressed_tracks` binary.
///
/// # Errors
/// Returns [`JsError`] if `track_type` is not scalar or `data` is undersized.
#[wasm_bindgen(js_name = compressScalarfWasm)]
pub fn compress_scalarf_wasm(
    data: &[f32],
    num_tracks: usize,
    num_samples: usize,
    sample_rate: f32,
    track_type: u8,
    precision: f32,
) -> Result<Box<[u8]>, JsError> {
    let ttype = TrackType8::from_u8(track_type)
        .ok_or_else(|| JsError::new("invalid scalar track_type8"))?;
    let comps = ttype.scalar_components();
    if comps == 0 {
        return Err(JsError::new("track_type is not scalar"));
    }
    let needed = num_tracks
        .checked_mul(num_samples)
        .and_then(|v| v.checked_mul(comps))
        .ok_or_else(|| JsError::new("scalar buffer overflow"))?;
    if data.len() < needed {
        return Err(JsError::new("scalar input slice too short"));
    }
    if !precision.is_finite() || precision < 0.0 {
        return Err(JsError::new("precision must be finite and >= 0"));
    }
    let mut descs = Vec::with_capacity(num_tracks);
    for i in 0..num_tracks {
        #[allow(clippy::cast_possible_truncation)]
        descs.push(TrackDescScalarf {
            output_index: i as u32,
            precision,
            ..TrackDescScalarf::default()
        });
    }
    let array = TrackArrayScalarf::new(
        ttype,
        num_tracks,
        num_samples,
        sample_rate,
        descs,
        data[..needed].to_vec(),
    )
    .map_err(|e| JsError::new(&e.to_string()))?;
    let (buf, _stats) = compress_scalar_tracks(&array, &CompressionSettings::default())
        .map_err(|e| JsError::new(&e.to_string()))?;
    Ok(buf.as_bytes().into())
}

/// Decompresses an ACL v2.2.0 scalar buffer at `sample_time` directly into `out_floats`.
///
/// # Errors
/// Returns [`JsError`] if `sample_time` is non-finite, `out_floats` is undersized, or the buffer is invalid.
#[wasm_bindgen(js_name = decompressScalarfInto)]
pub fn decompress_scalarf_into(
    bytes: &[u8],
    sample_time: f32,
    rounding_policy: i32,
    out_floats: &mut [f32],
) -> Result<(), JsError> {
    if !sample_time.is_finite() {
        return Err(JsError::new("sample_time must be finite"));
    }
    let rounding = SampleRoundingPolicy::from_i32(rounding_policy)
        .ok_or_else(|| JsError::new("invalid rounding_policy"))?;
    let view =
        CompressedTracksView::from_bytes(bytes, false).map_err(|e| JsError::new(&e.to_string()))?;
    let comps = view.track_type().scalar_components();
    if comps == 0 {
        return Err(JsError::new("buffer is not a scalar clip"));
    }
    let needed = (view.num_tracks() as usize)
        .checked_mul(comps)
        .ok_or_else(|| JsError::new("scalar output overflow"))?;
    if out_floats.len() < needed {
        return Err(JsError::new("out_floats slice too small"));
    }
    let mut ctx = DecompressionContext::new();
    ctx.initialize(view);
    ctx.seek(sample_time, rounding)
        .map_err(|e| JsError::new(&e.to_string()))?;
    let mut writer = SliceScalarWriter::new(&mut out_floats[..needed]);
    ctx.decompress_tracks(&mut writer)
        .map_err(|e| JsError::new(&e.to_string()))
}

/// Decompresses an ACL v2.2.0 transform clip and immediately evaluates world + skinning `4x4`
/// matrices into `out_skin_mat4_16f` (`16` floats per bone) via `mulga::Vqv::try_eval_hierarchy_to_mat4`.
///
/// # Errors
/// Returns [`JsError`] if the clip, parent table, or output slice is invalid.
#[wasm_bindgen(js_name = decompressAndSkinHierarchyInto)]
pub fn decompress_and_skin_hierarchy_into(
    bytes: &[u8],
    sample_time: f32,
    parents_i32: &[i32],
    inv_bind_16f: &[f32],
    out_skin_mat4_16f: &mut [f32],
) -> Result<(), JsError> {
    let view =
        CompressedTracksView::from_bytes(bytes, false).map_err(|e| JsError::new(&e.to_string()))?;
    let n = view.num_tracks() as usize;
    let needed16 = n
        .checked_mul(16)
        .ok_or_else(|| JsError::new("matrix buffer overflow"))?;
    if parents_i32.len() != n || out_skin_mat4_16f.len() < needed16 {
        return Err(JsError::new("hierarchy slice length mismatch"));
    }
    if !inv_bind_16f.is_empty() && inv_bind_16f.len() < needed16 {
        return Err(JsError::new("inv_bind_16f slice too small"));
    }

    let mut poses = vec![Vqv::IDENTITY; n];
    let mut ctx = DecompressionContext::new();
    ctx.initialize(view);
    ctx.seek(sample_time, SampleRoundingPolicy::None)
        .map_err(|e| JsError::new(&e.to_string()))?;
    let mut writer = SliceVqvWriter::new(&mut poses);
    ctx.decompress_tracks(&mut writer)
        .map_err(|e| JsError::new(&e.to_string()))?;

    let mut parents_usize = Vec::with_capacity(n);
    for (idx, &p) in parents_i32.iter().enumerate() {
        if idx == 0 {
            parents_usize.push(0);
        } else {
            let pu = usize::try_from(p)
                .map_err(|_| JsError::new("non-root bone has negative parent index"))?;
            parents_usize.push(pu);
        }
    }
    let has_neg_scale = poses
        .iter()
        .any(|qvv| qvv.scale.x < 0.0 || qvv.scale.y < 0.0 || qvv.scale.z < 0.0);
    let mut world_poses = vec![Vqv::IDENTITY; n];
    let mut skin = vec![Mat4::IDENTITY; n];
    Vqv::try_eval_hierarchy_to_mat4(
        &parents_usize,
        &poses,
        &mut world_poses,
        &mut skin,
        has_neg_scale,
    )
    .map_err(|e| JsError::new(&e.to_string()))?;
    if !inv_bind_16f.is_empty() {
        for (i, m) in skin.iter_mut().enumerate() {
            let inv_bind = Mat4::from_cols_slice(&inv_bind_16f[i * 16..(i + 1) * 16]);
            *m *= inv_bind;
        }
    }

    for (i, m) in skin.iter().enumerate() {
        out_skin_mat4_16f[i * 16..(i + 1) * 16].copy_from_slice(&m.to_cols_array());
    }
    Ok(())
}

/// Deterministic PRNG stress & throughput benchmark harness (enabled only with `--features stress-bench`).
#[cfg(feature = "stress-bench")]
#[must_use]
#[wasm_bindgen(js_name = runAclStressBenchWasm)]
pub fn run_acl_stress_bench_wasm(num_clips: u32, seed: u32) -> Box<[f64]> {
    let mut rng_state = u64::from(seed) | 1;
    let mut next_f32 = || -> f32 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        #[allow(clippy::cast_precision_loss)]
        let u = ((rng_state & 0x00FF_FFFF) as f32) / 16_777_215.0;
        u * 2.0 - 1.0
    };

    let mut worst_shell_err = 0.0_f64;
    let mut total_compressed_bytes = 0_usize;
    let mut total_seeks = 0_usize;

    for _ in 0..num_clips {
        let nt = 8_usize;
        let ns = 24_usize;
        let mut descs = Vec::with_capacity(nt);
        for b in 0..nt {
            #[allow(clippy::cast_possible_truncation)]
            descs.push(TrackDescTransformf {
                output_index: b as u32,
                parent_index: if b == 0 {
                    INVALID_TRACK_INDEX
                } else {
                    (b - 1) as u32
                },
                precision: 0.0005,
                shell_distance: 1.0,
                ..TrackDescTransformf::default()
            });
        }
        let base_axes: Vec<Vec3> = (0..nt)
            .map(|_| Vec3::new(next_f32(), next_f32(), next_f32()).normalize_or_zero())
            .collect();
        let mut samples = Vec::with_capacity(nt * ns);
        for s in 0..ns {
            #[allow(clippy::cast_precision_loss)]
            let phase = (s as f32) * 0.08;
            for (b, &ax) in base_axes.iter().enumerate() {
                let axis = if ax.length_squared() > 0.1 {
                    ax
                } else {
                    Vec3::Y
                };
                let q = mulga::QuatExt::normalize_deterministic(Quat::from_axis_angle(axis, phase));
                #[allow(clippy::cast_precision_loss)]
                let tr = Vec3::new((b as f32) * 0.3 + phase * 0.2, -phase * 0.1, 0.5);
                samples.push(Vqv::new(tr, q, Vec3::ONE));
            }
        }
        let Ok(arr) = TrackArrayTransformf::from_vqvf(nt, ns, 30.0, descs, samples) else {
            continue;
        };
        let Ok((buf, stats)) = compress_transform_tracks(&arr, &CompressionSettings::default())
        else {
            continue;
        };
        worst_shell_err = worst_shell_err.max(f64::from(stats.max_error));
        total_compressed_bytes += buf.len();

        let Ok(view) = buf.as_view() else {
            continue;
        };
        let mut ctx = DecompressionContext::new();
        ctx.initialize(view);
        let mut out = vec![Vqv::IDENTITY; nt];
        for step in 0..16 {
            #[allow(clippy::cast_precision_loss)]
            let t = (step as f32) * 0.04;
            if ctx.seek(t, SampleRoundingPolicy::None).is_ok() {
                let mut w = SliceVqvWriter::new(&mut out);
                if ctx.decompress_tracks(&mut w).is_ok() {
                    total_seeks += 1;
                }
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    Box::from([
        worst_shell_err,
        total_compressed_bytes as f64,
        total_seeks as f64,
    ])
}

#[cfg(test)]
mod wasm_slice_and_miri_tests {
    use super::*;

    #[test]
    fn unaligned_f32_subviews_and_undersized_buffers_never_panic() {
        // Offset by 1 f32 from an aligned Vec<f32> to guarantee non-16-byte alignment (`Float32Array.subarray(1)`).
        let mut backing = vec![0.0_f32; 65];
        let start = usize::from((backing.as_ptr() as usize).is_multiple_of(16));
        let sub_f32 = &mut backing[start..start + 60];
        assert!(!(sub_f32.as_ptr() as usize).is_multiple_of(16));
        for pose in sub_f32.as_chunks_mut::<10>().0 {
            *pose = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0, 1.0];
        }
        let parents = [u32::MAX, 0_u32];
        let bin = compress_vqvf_wasm(sub_f32, &parents, 2, 3, 30.0, 5, 1.0e-4, false)
            .expect("compress ok");

        #[cfg(target_arch = "wasm32")]
        {
            let mut short = [0.0_f32; 19];
            assert!(decompress_vqvf_into(&bin, 0.0, 0, 0, &mut short).is_err());
            let mut full = [0.0_f32; 20];
            assert!(decompress_vqvf_into(&bin, f32::NAN, 0, 0, &mut full).is_err());
        }

        // Valid 4-byte-aligned (non-16-byte-aligned) write + hierarchy skinning succeed
        let mut out_backing = [0.0_f32; 25];
        let out_start = usize::from((out_backing.as_ptr() as usize).is_multiple_of(16));
        let out_f32 = &mut out_backing[out_start..out_start + 20];
        assert!(!(out_f32.as_ptr() as usize).is_multiple_of(16));
        decompress_vqvf_into(&bin, 0.02, 0, 0, out_f32).expect("decompress ok");
        assert!((out_f32[4] - 1.0).abs() < 1.0e-3);
    }
}
