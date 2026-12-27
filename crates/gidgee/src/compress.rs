//! 100% safe, ACL v2.2.0 binary-compatible (`0xac11ac11`, `version = 13`) transform and scalar
//! track compressors built on `mulga`, plus `CompressedDatabaseBuf` (`0xac11db01`) tier splitting.
#![allow(clippy::similar_names)]

use alloc::vec;
use alloc::vec::Vec;
use bytemuck::{cast_slice, cast_slice_mut, Pod, Zeroable};
use glam::{Quat, Vec3};
use mulga::{QuatExt, ScalarExt, Vqv};

use crate::bitstream::{
    align_to, bit_rate_to_segment_format_bits, encode_dropped_component, fnv1a_32,
    pack_quat_drop_largest_words, pack_quat_drop_w_words, pack_scalar_unsigned,
    quat_extract_kept_lanes, quat_restore_dropped, safe_unit_quat, unpack_scalar_unsigned,
    write_bits_be_u32, write_raw_f32_be, K_BIT_RATE_NUM_BITS, K_HIGHEST_BIT_RATE,
};
use crate::decompress::{
    CompressedDatabaseView, CompressedTracksView, DecompressionContext, SliceScalarWriter,
    SliceVqvWriter,
};
use crate::track_array::{
    CompressionSettings, ShellTransformMetric, TrackArrayScalarf, TrackArrayTransformf,
    TrackDescTransformf,
};
use crate::types::{
    AlgorithmType8, BufferTag32, CompressedTracksVersion16, CompressionLevel8, GidgeeError,
    OutputStats, RotationFormat8, SampleRoundingPolicy, ScalarFormat8, TrackType8, VectorFormat8,
    INVALID_TRACK_INDEX,
};

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct Aligned16Words([u32; 4]);

/// 16-byte aligned owned buffer holding an ACL v2.2.0 `compressed_tracks` binary (`0xac11ac11`),
/// directly usable by both `gidgee` and C++ `acl::make_compressed_tracks`.
#[must_use]
#[derive(Clone, Debug)]
pub struct CompressedTracksBuf {
    words: Vec<Aligned16Words>,
    byte_len: usize,
}

impl CompressedTracksBuf {
    fn from_raw_vec(raw: &[u8]) -> Self {
        let byte_len = raw.len();
        let num_blocks = byte_len.div_ceil(16).max(2);
        let mut words = vec![Aligned16Words::default(); num_blocks];
        let flat: &mut [u8] = cast_slice_mut(&mut words);
        flat[..byte_len].copy_from_slice(raw);
        Self { words, byte_len }
    }

    /// Returns the 16-byte aligned `compressed_tracks` byte slice (`0..size`).
    #[must_use]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        let flat: &[u8] = cast_slice(&self.words);
        &flat[..self.byte_len]
    }

    /// Validates and returns a zero-copy [`CompressedTracksView`].
    ///
    /// # Errors
    /// Returns [`GidgeeError`] only if validation fails.
    #[inline]
    pub fn as_view(&self) -> Result<CompressedTracksView<'_>, GidgeeError> {
        CompressedTracksView::from_bytes(self.as_bytes(), true)
    }

    /// Serialized payload length in bytes.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` when `len == 0`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }
}

/// 16-byte aligned owned buffer holding a streaming `CompressedDatabase` binary (`0xac11db01`).
#[must_use]
#[derive(Clone, Debug)]
pub struct CompressedDatabaseBuf {
    words: Vec<Aligned16Words>,
    byte_len: usize,
}

impl CompressedDatabaseBuf {
    fn from_raw_vec(raw: &[u8]) -> Self {
        let byte_len = raw.len();
        let num_blocks = byte_len.div_ceil(16).max(2);
        let mut words = vec![Aligned16Words::default(); num_blocks];
        let flat: &mut [u8] = cast_slice_mut(&mut words);
        flat[..byte_len].copy_from_slice(raw);
        Self { words, byte_len }
    }

    /// Returns the 16-byte aligned database byte slice (`0..size`).
    #[must_use]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        let flat: &[u8] = cast_slice(&self.words);
        &flat[..self.byte_len]
    }

    /// Validates and returns a zero-copy [`CompressedDatabaseView`].
    ///
    /// # Errors
    /// Returns [`GidgeeError`] only if validation fails.
    #[inline]
    pub fn as_view(&self) -> Result<CompressedDatabaseView<'_>, GidgeeError> {
        CompressedDatabaseView::from_bytes(self.as_bytes(), true)
    }

    /// Serialized database length in bytes.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` when `len == 0`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }
}

#[inline]
fn push_u32_le(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_u16_le(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn push_f32_le(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn pad_to_align(buf: &mut Vec<u8>, base_offset: usize, align: usize) {
    let rel = buf.len() - base_offset;
    let aligned = align_to(rel, align).unwrap_or(rel);
    buf.resize(base_offset + aligned, 0);
}

fn seal_raw_buffer(body: &[u8]) -> Vec<u8> {
    #[allow(clippy::cast_possible_truncation)]
    let total_size = (8 + body.len()) as u32;
    let hash = fnv1a_32(body);
    let mut out = Vec::with_capacity(8 + body.len());
    push_u32_le(&mut out, total_size);
    push_u32_le(&mut out, hash);
    out.extend_from_slice(body);
    out
}

/// Compresses a [`TrackArrayScalarf`] (`Float1f..Vector4f`) into an ACL v2.2.0 `compressed_tracks` buffer.
///
/// # Errors
/// Returns [`GidgeeError`] if input dimensions or settings are invalid.
#[allow(clippy::too_many_lines)]
pub fn compress_scalar_tracks(
    tracks: &TrackArrayScalarf,
    settings: &CompressionSettings,
) -> Result<(CompressedTracksBuf, OutputStats), GidgeeError> {
    let num_tracks = tracks.num_tracks();
    let raw_num_samples = tracks.num_samples();
    let comps = tracks.track_type().scalar_components();
    if comps == 0 {
        return Err(GidgeeError::TrackTypeMismatch);
    }

    let is_wrap_optimized = if settings.optimize_loops && num_tracks > 0 && raw_num_samples > 1 {
        let last_s = raw_num_samples - 1;
        let mut wraps = true;
        'loop_chk: for (t, desc) in tracks.descriptions().iter().enumerate() {
            let first = tracks.sample_lanes(0, t);
            let last = tracks.sample_lanes(last_s, t);
            let prec = desc.precision.max(0.0);
            for k in 0..comps {
                let diff = (first[k] - last[k]).abs();
                if !diff.is_finite() || diff > prec {
                    wraps = false;
                    break 'loop_chk;
                }
            }
        }
        wraps
    } else {
        false
    };
    let num_samples = if is_wrap_optimized {
        raw_num_samples - 1
    } else {
        raw_num_samples
    };

    let mut meta = Vec::with_capacity(num_tracks);
    let mut const_bytes = Vec::new();
    let mut range_bytes = Vec::new();
    let mut track_rates = Vec::with_capacity(num_tracks);
    let mut track_mins = vec![[0.0_f32; 4]; num_tracks];
    let mut track_exts = vec![[0.0_f32; 4]; num_tracks];
    let mut track_norms: Vec<Vec<[f32; 4]>> = Vec::with_capacity(num_tracks);
    let mut max_error = 0.0_f32;

    for (t, desc) in tracks.descriptions().iter().enumerate() {
        let mut mn = if num_samples == 0 {
            [0.0_f32; 4]
        } else {
            [f32::INFINITY; 4]
        };
        let mut mx = if num_samples == 0 {
            [0.0_f32; 4]
        } else {
            [f32::NEG_INFINITY; 4]
        };
        for s in 0..num_samples {
            let lanes = tracks.sample_lanes(s, t);
            for k in 0..comps {
                mn[k] = mn[k].min(lanes[k]);
                mx[k] = mx[k].max(lanes[k]);
            }
        }
        let mut max_span = 0.0_f32;
        let mut ext = [0.0_f32; 4];
        let mut ext_overflow = false;
        for k in 0..comps {
            ext[k] = (mx[k] - mn[k]).max(0.0);
            if !ext[k].is_finite() {
                ext_overflow = true;
            }
            max_span = max_span.max(ext[k]);
        }
        track_mins[t] = mn;
        track_exts[t] = ext;

        // Upstream ACL v2.2.0 `compact.scalar.h` + `track_range.h`:
        // A scalarf track is constant iff every active component has `|extent| < desc.precision`.
        // (When `precision == 0.0`, `|extent| < 0.0` is false, matching ACL's lossless behavior.)
        let is_constant = num_samples == 0
            || (!ext_overflow && ext[..comps].iter().all(|&e| e.abs() < desc.precision));

        if is_constant {
            meta.push(0_u8);
            track_rates.push(0_u8);
            track_norms.push(Vec::new());
            // Upstream ACL `write_track_data_impl.h` writes `sample[0]` as the constant value.
            let sample0: &[f32] = if num_samples > 0 {
                tracks.sample_lanes(0, t)
            } else {
                &[0.0_f32; 4]
            };
            for &val in sample0.iter().take(comps) {
                push_f32_le(&mut const_bytes, val);
            }
            max_error = max_error.max(max_span);
        } else if ext_overflow || settings.scalar_format == ScalarFormat8::ScalarfFull {
            meta.push(K_HIGHEST_BIT_RATE);
            track_rates.push(K_HIGHEST_BIT_RATE);
            track_norms.push(Vec::new());
        } else {
            // Upstream ACL v2.2.0 `normalize.scalar.h`:
            // `(value - range_min) / range_extent`, clamped `<= 1.0`, zeroed where `extent < 1e-9`.
            let mut norms = Vec::with_capacity(num_samples);
            for s in 0..num_samples {
                let lanes = tracks.sample_lanes(s, t);
                let mut nv = [0.0_f32; 4];
                for k in 0..comps {
                    if ext[k] < 1.0e-9_f32 {
                        nv[k] = 0.0;
                    } else {
                        nv[k] = ((lanes[k] - mn[k]) / ext[k]).clamp(0.0, 1.0);
                    }
                }
                norms.push(nv);
            }

            // Upstream ACL v2.2.0 `quantize.scalar.h`:
            // Start at `k_highest_bit_rate` (24 = raw f32) and scan downward `23..=1`,
            // breaking on the first bit rate whose reconstructed error exceeds `desc.precision`.
            let mut best_bit_rate = K_HIGHEST_BIT_RATE;
            let mut best_err = 0.0_f32;
            for bit_rate in (1..K_HIGHEST_BIT_RATE).rev() {
                let nb = K_BIT_RATE_NUM_BITS[bit_rate as usize];
                #[allow(clippy::cast_precision_loss)]
                let max_val = ((1_u32 << nb) - 1) as f32;
                let inv_max_val = 1.0_f32 / max_val;

                let mut is_error_too_high = false;
                let mut worst_at_br = 0.0_f32;
                'samples: for (s, nv) in norms.iter().enumerate().take(num_samples) {
                    let raw = tracks.sample_lanes(s, t);
                    for k in 0..comps {
                        let packed = (nv[k] * max_val).round_symmetric();
                        let decayed_norm = packed * inv_max_val;
                        let decayed = (decayed_norm * ext[k]) + mn[k];
                        let delta = (raw[k] - decayed).abs();
                        if !delta.is_finite() || delta > desc.precision {
                            is_error_too_high = true;
                            break 'samples;
                        }
                        worst_at_br = worst_at_br.max(delta);
                    }
                }
                if is_error_too_high {
                    break;
                }
                best_bit_rate = bit_rate;
                best_err = worst_at_br;
            }

            if best_bit_rate == K_HIGHEST_BIT_RATE {
                best_err = 0.0;
            }
            max_error = max_error.max(best_err);
            meta.push(best_bit_rate);
            track_rates.push(best_bit_rate);
            track_norms.push(norms);
            if best_bit_rate < K_HIGHEST_BIT_RATE {
                for &val in mn.iter().take(comps) {
                    push_f32_le(&mut range_bytes, val);
                }
                for &val in ext.iter().take(comps) {
                    push_f32_le(&mut range_bytes, val);
                }
            }
        }
    }

    let bits_per_frame: usize = track_rates
        .iter()
        .map(|&br| usize::from(K_BIT_RATE_NUM_BITS[br as usize]) * comps)
        .sum();
    let total_anim_bits = bits_per_frame * num_samples;
    let exact_anim_len = total_anim_bits.div_ceil(8);
    let mut anim_bytes = vec![0_u8; exact_anim_len + 8];
    let mut bo = 0_usize;
    #[allow(clippy::needless_range_loop)]
    for s in 0..num_samples {
        for t in 0..num_tracks {
            let br = track_rates[t];
            if br == 0 {
                continue;
            }
            if br == K_HIGHEST_BIT_RATE {
                let lanes = tracks.sample_lanes(s, t);
                for &v in lanes.iter().take(comps) {
                    write_raw_f32_be(&mut anim_bytes, bo, v);
                    bo += 32;
                }
            } else {
                let nb = K_BIT_RATE_NUM_BITS[br as usize];
                let nv = track_norms[t][s];
                for &norm in nv.iter().take(comps) {
                    let q = pack_scalar_unsigned(norm, nb);
                    write_bits_be_u32(&mut anim_bytes, bo, q, nb);
                    bo += usize::from(nb);
                }
            }
        }
    }
    // Upstream ACL `compress.scalar.impl.h`: `animated_values_size = (animated_num_bits + 7) / 8`
    // (unaligned) followed by exactly 15 bytes of tail slack when no optional metadata is present.
    anim_bytes.truncate(exact_anim_len);

    let mut body = Vec::new();
    // tracks_header (24 B)
    push_u32_le(&mut body, BufferTag32::CompressedTracks as u32);
    push_u16_le(&mut body, CompressedTracksVersion16::LATEST as u16);
    body.push(AlgorithmType8::UniformlySampled as u8);
    body.push(tracks.track_type() as u8);
    #[allow(clippy::cast_possible_truncation)]
    {
        push_u32_le(&mut body, num_tracks as u32);
        push_u32_le(
            &mut body,
            if num_tracks != 0 {
                num_samples as u32
            } else {
                0
            },
        );
    }
    push_f32_le(
        &mut body,
        if num_tracks != 0 {
            tracks.sample_rate()
        } else {
            0.0
        },
    );
    let misc_packed = u32::from(is_wrap_optimized) << 30;
    push_u32_le(&mut body, misc_packed);

    // scalar_tracks_header (20 B at body offset 24 == buffer offset 32)
    let sth_body_off = body.len();
    let meta_off = 20_usize;
    let const_off = align_to(meta_off + meta.len(), 4)
        .ok_or(GidgeeError::CorruptedHeader("scalar const_off overflow"))?;
    let range_off = align_to(const_off + const_bytes.len(), 4)
        .ok_or(GidgeeError::CorruptedHeader("scalar range_off overflow"))?;
    let anim_off = align_to(range_off + range_bytes.len(), 4)
        .ok_or(GidgeeError::CorruptedHeader("scalar anim_off overflow"))?;

    #[allow(clippy::cast_possible_truncation)]
    {
        push_u32_le(&mut body, bits_per_frame as u32);
        push_u32_le(&mut body, meta_off as u32);
        push_u32_le(&mut body, const_off as u32);
        push_u32_le(&mut body, range_off as u32);
        push_u32_le(&mut body, anim_off as u32);
    }
    body.extend_from_slice(&meta);
    pad_to_align(&mut body, sth_body_off, 4);
    body.extend_from_slice(&const_bytes);
    pad_to_align(&mut body, sth_body_off, 4);
    body.extend_from_slice(&range_bytes);
    pad_to_align(&mut body, sth_body_off, 4);
    body.extend_from_slice(&anim_bytes);
    // ACL v2.2.0 appends exactly 15 bytes of tail slack for 16-byte unaligned SIMD bit loads.
    body.extend_from_slice(&[0_u8; 15]);

    let sealed = seal_raw_buffer(&body);
    let buf = CompressedTracksBuf::from_raw_vec(&sealed);

    let _ = buf.as_view()?;
    let _ = SliceScalarWriter::new(&mut []);

    let raw_size_bytes = num_tracks * num_samples * comps * 4;
    let compressed_size_bytes = buf.len();
    #[allow(clippy::cast_precision_loss)]
    let compression_ratio = if compressed_size_bytes > 0 {
        (raw_size_bytes as f32) / (compressed_size_bytes as f32)
    } else {
        1.0
    };
    Ok((
        buf,
        OutputStats {
            raw_size_bytes,
            compressed_size_bytes,
            database_size_bytes: 0,
            compression_ratio,
            max_error,
        },
    ))
}

/// Compresses a [`TrackArrayTransformf`] (`Vqvf`/`Qvvf`, `Vqf`, or `Vqsf`) into an ACL v2.2.0
/// `compressed_tracks` binary (`0xac11ac11`, `version = 13`).
///
/// # Errors
/// Returns [`GidgeeError`] if input dimensions or settings are invalid.
pub fn compress_transform_tracks(
    tracks: &TrackArrayTransformf,
    settings: &CompressionSettings,
) -> Result<(CompressedTracksBuf, OutputStats), GidgeeError> {
    let (buf, _opt_db, stats) = compress_transform_internal(tracks, settings, false)?;
    Ok((buf, stats))
}

/// Compresses a [`TrackArrayTransformf`] and splits medium/low importance interior keyframes into
/// a companion [`CompressedDatabaseBuf`] (`0xac11db01`).
///
/// # Errors
/// Returns [`GidgeeError`] if input dimensions or settings are invalid.
pub fn compress_transform_tracks_with_database(
    tracks: &TrackArrayTransformf,
    settings: &CompressionSettings,
) -> Result<(CompressedTracksBuf, CompressedDatabaseBuf, OutputStats), GidgeeError> {
    let (buf, opt_db, stats) = compress_transform_internal(tracks, settings, true)?;
    let db = opt_db.ok_or(GidgeeError::CorruptedHeader("missing database output"))?;
    Ok((buf, db, stats))
}

#[derive(Clone)]
struct SegmentWork {
    start_sample: usize,
    num_samples: usize,
    rot_dropped_comp: Vec<u8>,    // len = num_anim_r
    rot_kept: Vec<Vec<[f32; 3]>>, // [ar_idx][local_s]
    rot_rates: Vec<u8>,           // bit-rate index 0..=24
    trans_rates: Vec<u8>,
    scale_rates: Vec<u8>,
    rot_seg_range: Vec<[u8; 6]>,
    trans_seg_range: Vec<[u8; 6]>,
    scale_seg_range: Vec<[u8; 6]>,
    tier0_mask: u32,
    med_mask: u32,
    low_mask: u32,
}

#[allow(clippy::too_many_lines)]
fn compress_transform_internal(
    tracks: &TrackArrayTransformf,
    settings: &CompressionSettings,
    split_database: bool,
) -> Result<
    (
        CompressedTracksBuf,
        Option<CompressedDatabaseBuf>,
        OutputStats,
    ),
    GidgeeError,
> {
    let num_tracks = tracks.num_tracks();
    let raw_num_samples = tracks.num_samples();
    let ttype = tracks.track_type();
    let has_scale = ttype != TrackType8::Vqf;
    let has_uniform_scale = ttype == TrackType8::Vqsf;
    let rot_fmt = settings.rotation_format;
    let trans_fmt = settings.translation_format;
    let scale_fmt = settings.scale_format;
    let descs = tracks.descriptions();

    let all_raw_formats = rot_fmt == RotationFormat8::QuatfFull
        && trans_fmt == VectorFormat8::Vector3fFull
        && (!has_scale || scale_fmt == VectorFormat8::Vector3fFull);
    let is_wrap_optimized =
        if settings.optimize_loops && !all_raw_formats && num_tracks > 0 && raw_num_samples > 1 {
            let mut obj_first = vec![Vqv::IDENTITY; num_tracks];
            let mut obj_last = vec![Vqv::IDENTITY; num_tracks];
            ShellTransformMetric::local_to_object_space(
                tracks.pose_at(0),
                descs,
                has_scale,
                &mut obj_first,
            );
            ShellTransformMetric::local_to_object_space(
                tracks.pose_at(raw_num_samples - 1),
                descs,
                has_scale,
                &mut obj_last,
            );
            (0..num_tracks).all(|b| {
                let err = ShellTransformMetric::calculate_shell_error(
                    obj_first[b],
                    obj_last[b],
                    descs[b].shell_distance,
                    has_scale,
                );
                err.is_finite() && err <= descs[b].precision.max(0.0)
            })
        } else {
            false
        };
    let num_samples = if is_wrap_optimized {
        raw_num_samples - 1
    } else {
        raw_num_samples
    };

    // 1. Classify sub-tracks: 0 = default, 1 = constant, 2 = animated
    let mut rot_types = vec![0_u8; num_tracks];
    let mut trans_types = vec![0_u8; num_tracks];
    let mut scale_types = vec![0_u8; num_tracks];

    let mut const_rots: Vec<Quat> = Vec::new();
    let mut const_trans: Vec<Vec3> = Vec::new();
    let mut const_scales: Vec<Vec3> = Vec::new();

    let mut anim_rot_bones: Vec<usize> = Vec::new();
    let mut anim_trans_bones: Vec<usize> = Vec::new();
    let mut anim_scale_bones: Vec<usize> = Vec::new();

    for (b, desc) in descs.iter().enumerate() {
        let thresh = desc.constant_threshold.max(1.0e-7);
        let p0 = if num_samples > 0 {
            tracks.pose_at(0)[b]
        } else {
            Vqv::IDENTITY
        };
        let q0 = safe_unit_quat(p0.rotation);
        let t0 = Vec3::from(p0.translation);
        let s0 = Vec3::from(p0.scale);

        let mut r_is_def = true;
        let mut r_is_const = true;
        let mut t_is_def = true;
        let mut t_is_const = true;
        let mut s_is_def = true;
        let mut s_is_const = true;

        for s in 0..num_samples {
            let p = tracks.pose_at(s)[b];
            let q = safe_unit_quat(p.rotation);
            let tr = Vec3::from(p.translation);
            let sc = Vec3::from(p.scale);

            if (1.0 - q.dot(Quat::IDENTITY).abs()) > thresh {
                r_is_def = false;
            }
            if (1.0 - q.dot(q0).abs()) > thresh {
                r_is_const = false;
            }
            if tr.abs().max_element() > thresh {
                t_is_def = false;
            }
            if (tr - t0).abs().max_element() > thresh {
                t_is_const = false;
            }
            if has_scale {
                if (sc - Vec3::ONE).abs().max_element() > thresh {
                    s_is_def = false;
                }
                if (sc - s0).abs().max_element() > thresh {
                    s_is_const = false;
                }
            }
        }

        if num_samples <= 1 {
            r_is_const = true;
            t_is_const = true;
            s_is_const = true;
        }

        if r_is_def {
            rot_types[b] = 0;
        } else if r_is_const {
            rot_types[b] = 1;
            const_rots.push(q0);
        } else {
            rot_types[b] = 2;
            anim_rot_bones.push(b);
        }

        if t_is_def {
            trans_types[b] = 0;
        } else if t_is_const {
            trans_types[b] = 1;
            const_trans.push(t0);
        } else {
            trans_types[b] = 2;
            anim_trans_bones.push(b);
        }

        if has_scale {
            if s_is_def {
                scale_types[b] = 0;
            } else if s_is_const {
                scale_types[b] = 1;
                const_scales.push(s0);
            } else {
                scale_types[b] = 2;
                anim_scale_bones.push(b);
            }
        }
    }

    let num_anim_r = anim_rot_bones.len();
    let num_anim_t = anim_trans_bones.len();
    let num_anim_s = anim_scale_bones.len();
    let num_anim_var = (if rot_fmt.is_variable() {
        num_anim_r.next_multiple_of(4)
    } else {
        0
    }) + (if trans_fmt == VectorFormat8::Vector3fVariable {
        num_anim_t
    } else {
        0
    }) + (if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
        num_anim_s
    } else {
        0
    });

    // 2. Partition into segments (cap at 31 samples/segment so `sample_indices` fits u32)
    let seg_cap = (settings.ideal_num_samples_per_segment as usize).clamp(4, 31);
    let max_seg = (settings.max_num_samples_per_segment as usize).clamp(seg_cap, 31);
    let mut seg_bounds: Vec<(usize, usize)> = Vec::new();
    if num_samples == 0 {
        seg_bounds.push((0, 0));
    } else if num_samples <= max_seg {
        seg_bounds.push((0, num_samples));
    } else {
        // Match ACL v2.2.0 `split_samples_per_segment` (`segment.transform.h:65-128`):
        // evenly redistribute trailing partial-segment samples across preceding segments
        // whenever total slack `(num_est - 1) * (max_seg - seg_cap) >= last_samples`.
        let num_est = num_samples.div_ceil(seg_cap);
        let mut counts = vec![seg_cap; num_est];
        let last_idx = num_est - 1;
        let last_samples = seg_cap - (num_est * seg_cap - num_samples);
        counts[last_idx] = last_samples;
        let total_slack = last_idx * (max_seg - seg_cap);
        let mut active_segs = num_est;
        if total_slack >= last_samples {
            let mut rem_last = last_samples;
            while rem_last != 0 {
                for count in counts.iter_mut().take(last_idx) {
                    if rem_last == 0 {
                        break;
                    }
                    *count += 1;
                    rem_last -= 1;
                }
            }
            counts[last_idx] = 0;
            active_segs -= 1;
        }
        let mut cur = 0_usize;
        for &take in counts.iter().take(active_segs) {
            seg_bounds.push((cur, take));
            cur += take;
        }
    }
    let num_segs = seg_bounds.len();

    // 3. Per-segment rotation dropped-component selection & clip-level ranges
    let mut segments: Vec<SegmentWork> = Vec::with_capacity(num_segs);
    let mut clip_r_min = vec![[f32::INFINITY; 3]; num_anim_r];
    let mut clip_r_max = vec![[f32::NEG_INFINITY; 3]; num_anim_r];

    for &(st, len) in &seg_bounds {
        let mut rot_dropped_comp = vec![3_u8; num_anim_r];
        let mut rot_kept = vec![vec![[0.0_f32; 3]; len]; num_anim_r];

        for (ar_i, &bone) in anim_rot_bones.iter().enumerate() {
            let chosen_comp = if rot_fmt == RotationFormat8::QuatfDropLargestVariable {
                // Maximize minimum |q[c]| across segment, ensuring consistent hemisphere sign
                let mut best_c = 3_u8;
                let mut best_score = -1.0_f32;
                for c in 0..4_u8 {
                    let c_idx = c as usize;
                    let first_val =
                        safe_unit_quat(tracks.pose_at(st)[bone].rotation).to_array()[c_idx];
                    let ref_neg = first_val.is_sign_negative();
                    let mut min_abs = f32::INFINITY;
                    let mut sign_flip = false;
                    for ls in 0..len {
                        let q = safe_unit_quat(tracks.pose_at(st + ls)[bone].rotation);
                        // Align quaternion to predecessor hemisphere first
                        let arr = q.to_array();
                        if ls > 0
                            && arr[c_idx].is_sign_negative() != ref_neg
                            && arr[c_idx].abs() > 0.25
                        {
                            sign_flip = true;
                        }
                        min_abs = min_abs.min(arr[c_idx].abs());
                    }
                    let score = if sign_flip { min_abs * 0.25 } else { min_abs };
                    if score > best_score {
                        best_score = score;
                        best_c = c;
                    }
                }
                best_c
            } else {
                3_u8
            };
            rot_dropped_comp[ar_i] = chosen_comp;
            for (ls, slot) in rot_kept[ar_i].iter_mut().enumerate().take(len) {
                let q = safe_unit_quat(tracks.pose_at(st + ls)[bone].rotation);
                let kept = quat_extract_kept_lanes(q, chosen_comp);
                *slot = kept;
                for k in 0..3 {
                    clip_r_min[ar_i][k] = clip_r_min[ar_i][k].min(kept[k]);
                    clip_r_max[ar_i][k] = clip_r_max[ar_i][k].max(kept[k]);
                }
            }
        }

        let full_mask = if len == 0 {
            0
        } else if len >= 32 {
            u32::MAX
        } else {
            !((1_u32 << (32 - len)) - 1) // top `len` MSB bits set: bit 31 .. bit 32-len
        };
        segments.push(SegmentWork {
            start_sample: st,
            num_samples: len,
            rot_dropped_comp,
            rot_kept,
            rot_rates: vec![16_u8; if rot_fmt.is_variable() { num_anim_r } else { 0 }],
            trans_rates: vec![
                16_u8;
                if trans_fmt == VectorFormat8::Vector3fVariable {
                    num_anim_t
                } else {
                    0
                }
            ],
            scale_rates: vec![
                16_u8;
                if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
                    num_anim_s
                } else {
                    0
                }
            ],
            rot_seg_range: vec![[0, 0, 0, 255, 255, 255]; num_anim_r],
            trans_seg_range: vec![[0, 0, 0, 255, 255, 255]; num_anim_t],
            scale_seg_range: vec![[0, 0, 0, 255, 255, 255]; num_anim_s],
            tier0_mask: full_mask,
            med_mask: 0,
            low_mask: 0,
        });
    }

    let clip_r_ext: Vec<[f32; 3]> = (0..num_anim_r)
        .map(|i| {
            [
                (clip_r_max[i][0] - clip_r_min[i][0]).max(0.0),
                (clip_r_max[i][1] - clip_r_min[i][1]).max(0.0),
                (clip_r_max[i][2] - clip_r_min[i][2]).max(0.0),
            ]
        })
        .collect();

    let mut clip_t_min = vec![[f32::INFINITY; 3]; num_anim_t];
    let mut clip_t_ext = vec![[0.0_f32; 3]; num_anim_t];
    for (at_i, &bone) in anim_trans_bones.iter().enumerate() {
        let mut mx = [f32::NEG_INFINITY; 3];
        for s in 0..num_samples {
            let tr = Vec3::from(tracks.pose_at(s)[bone].translation).to_array();
            for k in 0..3 {
                clip_t_min[at_i][k] = clip_t_min[at_i][k].min(tr[k]);
                mx[k] = mx[k].max(tr[k]);
            }
        }
        for k in 0..3 {
            clip_t_ext[at_i][k] = (mx[k] - clip_t_min[at_i][k]).max(0.0);
        }
    }

    let mut clip_s_min = vec![[f32::INFINITY; 3]; num_anim_s];
    let mut clip_s_ext = vec![[0.0_f32; 3]; num_anim_s];
    for (as_i, &bone) in anim_scale_bones.iter().enumerate() {
        let mut mx = [f32::NEG_INFINITY; 3];
        for s in 0..num_samples {
            let sc = Vec3::from(tracks.pose_at(s)[bone].scale).to_array();
            for k in 0..3 {
                clip_s_min[as_i][k] = clip_s_min[as_i][k].min(sc[k]);
                mx[k] = mx[k].max(sc[k]);
            }
        }
        for k in 0..3 {
            clip_s_ext[as_i][k] = (mx[k] - clip_s_min[as_i][k]).max(0.0);
        }
    }

    // 4. Compute 8-bit per-segment range bounds when `num_segs > 1`, and run hierarchical
    //    `ShellTransformMetric` bit-rate optimization per segment!
    for seg in &mut segments {
        if num_segs > 1 {
            if rot_fmt.is_variable() {
                for ar_i in 0..num_anim_r {
                    seg.rot_seg_range[ar_i] = compute_seg_range_3lane(
                        &seg.rot_kept[ar_i],
                        clip_r_min[ar_i],
                        clip_r_ext[ar_i],
                    );
                }
            }
            let mut sr_vals = [[0.0_f32; 3]; 32];
            if trans_fmt == VectorFormat8::Vector3fVariable {
                for (at_i, &bone) in anim_trans_bones.iter().enumerate() {
                    for (ls, slot) in sr_vals.iter_mut().enumerate().take(seg.num_samples) {
                        *slot = Vec3::from(tracks.pose_at(seg.start_sample + ls)[bone].translation)
                            .to_array();
                    }
                    seg.trans_seg_range[at_i] = compute_seg_range_3lane(
                        &sr_vals[..seg.num_samples],
                        clip_t_min[at_i],
                        clip_t_ext[at_i],
                    );
                }
            }
            if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
                for (as_i, &bone) in anim_scale_bones.iter().enumerate() {
                    for (ls, slot) in sr_vals.iter_mut().enumerate().take(seg.num_samples) {
                        *slot = Vec3::from(tracks.pose_at(seg.start_sample + ls)[bone].scale)
                            .to_array();
                    }
                    seg.scale_seg_range[as_i] = compute_seg_range_3lane(
                        &sr_vals[..seg.num_samples],
                        clip_s_min[as_i],
                        clip_s_ext[as_i],
                    );
                }
            }
        }

        // Hierarchical bit-rate selection using `mulga` ShellTransformMetric:
        // Start at `K_HIGHEST_BIT_RATE` (24) and greedily lower each sub-track's bit-rate down to the
        // smallest rate keeping every bone's world-space shell error <= desc.precision!
        optimize_segment_bit_rates(
            tracks,
            settings,
            seg,
            has_scale,
            has_uniform_scale,
            rot_fmt,
            trans_fmt,
            scale_fmt,
            num_segs > 1,
            &anim_rot_bones,
            &anim_trans_bones,
            &anim_scale_bones,
            &clip_r_min,
            &clip_r_ext,
            &clip_t_min,
            &clip_t_ext,
            &clip_s_min,
            &clip_s_ext,
            descs,
        );

        // Optional interior keyframe stripping / 3-tier streaming database classification
        if (settings.strip_keyframes || split_database) && seg.num_samples >= 3 {
            classify_segment_keyframes(tracks, settings, seg, has_scale, split_database, descs);
        }
    }

    // 5. Serialize binary `compressed_tracks` (`0xac11ac11`, `version = 13`)
    let has_stripped_hdr = settings.strip_keyframes || split_database;
    let mut tth_payload = Vec::new();

    // 5a. Optional `segment_start_indices[num_segs]` immediately after 52-byte `transform_tracks_header`
    if num_segs > 1 {
        for seg in &segments {
            #[allow(clippy::cast_possible_truncation)]
            push_u32_le(&mut tth_payload, seg.start_sample as u32);
        }
    }

    // 5b. `packed_sub_track_types` (rotations, translations, optional scales; 2 bits MSB per 16 tracks)
    let sub_types_off = 52 + tth_payload.len();
    write_packed_sub_track_types(&mut tth_payload, &rot_types);
    write_packed_sub_track_types(&mut tth_payload, &trans_types);
    if has_scale {
        write_packed_sub_track_types(&mut tth_payload, &scale_types);
    }

    // 5c. `constant_track_data` (4-byte aligned)
    pad_to_align(&mut tth_payload, 0, 4);
    let const_off = 52 + tth_payload.len();
    write_constant_rotations(&mut tth_payload, &const_rots, rot_fmt);
    for &tr in &const_trans {
        push_f32_le(&mut tth_payload, tr.x);
        push_f32_le(&mut tth_payload, tr.y);
        push_f32_le(&mut tth_payload, tr.z);
    }
    if has_scale {
        for &sc in &const_scales {
            if has_uniform_scale {
                push_f32_le(&mut tth_payload, sc.x);
            } else {
                push_f32_le(&mut tth_payload, sc.x);
                push_f32_le(&mut tth_payload, sc.y);
                push_f32_le(&mut tth_payload, sc.z);
            }
        }
    }

    // 5d. `clip_range_data` (4-byte aligned)
    pad_to_align(&mut tth_payload, 0, 4);
    let clip_range_off = 52 + tth_payload.len();
    if rot_fmt.is_variable() {
        write_clip_rot_ranges_soa(&mut tth_payload, &clip_r_min, &clip_r_ext);
    }
    if trans_fmt == VectorFormat8::Vector3fVariable {
        for i in 0..num_anim_t {
            for &v in &clip_t_min[i] {
                push_f32_le(&mut tth_payload, v);
            }
            for &v in &clip_t_ext[i] {
                push_f32_le(&mut tth_payload, v);
            }
        }
    }
    if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
        for i in 0..num_anim_s {
            if has_uniform_scale {
                push_f32_le(&mut tth_payload, clip_s_min[i][0]);
                push_f32_le(&mut tth_payload, clip_s_ext[i][0]);
            } else {
                for &v in &clip_s_min[i] {
                    push_f32_le(&mut tth_payload, v);
                }
                for &v in &clip_s_ext[i] {
                    push_f32_le(&mut tth_payload, v);
                }
            }
        }
    }

    // 5e. Reserve `segment_headers` table (16 B or 20 B per segment)
    pad_to_align(&mut tth_payload, 0, 4);
    let seg_hdr_off = 52 + tth_payload.len();
    let seg_hdr_stride = if has_stripped_hdr { 20_usize } else { 16_usize };
    let seg_hdr_table_start = tth_payload.len();
    tth_payload.resize(seg_hdr_table_start + num_segs * seg_hdr_stride, 0);

    // Per-segment payloads + optional database tier streams
    let mut db_tier_streams: [Vec<(u32, Vec<u8>)>; 2] = [Vec::new(), Vec::new()];

    for (s_idx, seg) in segments.iter().enumerate() {
        pad_to_align(&mut tth_payload, 0, 4);
        let seg_data_off = 52 + tth_payload.len();

        // `format_per_track_data`: rotations padded to multiple of 4 bytes, then trans, then scale
        if rot_fmt.is_variable() {
            for ar_i in 0..num_anim_r {
                let fmt_bits = bit_rate_to_segment_format_bits(seg.rot_rates[ar_i]);
                let enc = if rot_fmt == RotationFormat8::QuatfDropLargestVariable {
                    encode_dropped_component(seg.rot_dropped_comp[ar_i]) << 5
                } else {
                    0
                };
                tth_payload.push(fmt_bits | enc);
            }
            let pad_r = align_to(num_anim_r, 4)
                .ok_or(GidgeeError::CorruptedHeader("rot pad overflow"))?
                - num_anim_r;
            tth_payload.extend(core::iter::repeat_n(0_u8, pad_r));
        }
        if trans_fmt == VectorFormat8::Vector3fVariable {
            for &br in &seg.trans_rates {
                tth_payload.push(bit_rate_to_segment_format_bits(br));
            }
        }
        if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
            for &br in &seg.scale_rates {
                tth_payload.push(bit_rate_to_segment_format_bits(br));
            }
        }

        // Align to 2 bytes relative to `transform_tracks_header` (`52 + len`)
        if (52 + tth_payload.len()) % 2 != 0 {
            tth_payload.push(0);
        }

        // `segment_range_data` (only when `num_segs > 1`)
        if num_segs > 1 {
            if rot_fmt.is_variable() {
                let groups = num_anim_r.div_ceil(4);
                for g in 0..groups {
                    let mut blk = [0_u8; 24];
                    for lane in 0..4 {
                        let idx = g * 4 + lane;
                        if idx < num_anim_r {
                            let sr = seg.rot_seg_range[idx];
                            for c in 0..6 {
                                blk[c * 4 + lane] = sr[c];
                            }
                        }
                    }
                    tth_payload.extend_from_slice(&blk);
                }
            }
            if trans_fmt == VectorFormat8::Vector3fVariable {
                for sr in &seg.trans_seg_range {
                    tth_payload.extend_from_slice(sr);
                }
            }
            if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
                for sr in &seg.scale_seg_range {
                    if has_uniform_scale {
                        tth_payload.push(sr[0]);
                        tth_payload.push(sr[3]);
                    } else {
                        tth_payload.extend_from_slice(sr);
                    }
                }
            }
        }

        // Align `animated_data` to 4 bytes relative to `transform_tracks_header`
        while (52 + tth_payload.len()) % 4 != 0 {
            tth_payload.push(0);
        }

        let (rot_bits, trans_bits, scale_bits) = segment_pose_bit_sizes(
            seg,
            has_scale,
            has_uniform_scale,
            rot_fmt,
            trans_fmt,
            scale_fmt,
            num_anim_r,
            num_anim_t,
            num_anim_s,
        );
        let pose_bits = rot_bits + trans_bits + scale_bits;

        let tier0_bytes = encode_segment_sample_subset(
            tracks,
            seg,
            seg.tier0_mask,
            pose_bits,
            has_scale,
            has_uniform_scale,
            rot_fmt,
            trans_fmt,
            scale_fmt,
            num_segs > 1,
            &anim_rot_bones,
            &anim_trans_bones,
            &anim_scale_bones,
            &clip_r_min,
            &clip_r_ext,
            &clip_t_min,
            &clip_t_ext,
            &clip_s_min,
            &clip_s_ext,
        );
        tth_payload.extend_from_slice(&tier0_bytes);

        if split_database {
            let med_bytes = if seg.med_mask != 0 {
                encode_segment_sample_subset(
                    tracks,
                    seg,
                    seg.med_mask,
                    pose_bits,
                    has_scale,
                    has_uniform_scale,
                    rot_fmt,
                    trans_fmt,
                    scale_fmt,
                    num_segs > 1,
                    &anim_rot_bones,
                    &anim_trans_bones,
                    &anim_scale_bones,
                    &clip_r_min,
                    &clip_r_ext,
                    &clip_t_min,
                    &clip_t_ext,
                    &clip_s_min,
                    &clip_s_ext,
                )
            } else {
                Vec::new()
            };
            let low_bytes = if seg.low_mask != 0 {
                encode_segment_sample_subset(
                    tracks,
                    seg,
                    seg.low_mask,
                    pose_bits,
                    has_scale,
                    has_uniform_scale,
                    rot_fmt,
                    trans_fmt,
                    scale_fmt,
                    num_segs > 1,
                    &anim_rot_bones,
                    &anim_trans_bones,
                    &anim_scale_bones,
                    &clip_r_min,
                    &clip_r_ext,
                    &clip_t_min,
                    &clip_t_ext,
                    &clip_s_min,
                    &clip_s_ext,
                )
            } else {
                Vec::new()
            };
            db_tier_streams[0].push((seg.med_mask, med_bytes));
            db_tier_streams[1].push((seg.low_mask, low_bytes));
        }

        // Write `segment_header` / `stripped_segment_header_t` entry
        let hdr_pos = seg_hdr_table_start + s_idx * seg_hdr_stride;
        #[allow(clippy::cast_possible_truncation)]
        {
            tth_payload[hdr_pos..hdr_pos + 4].copy_from_slice(&(pose_bits as u32).to_le_bytes());
            tth_payload[hdr_pos + 4..hdr_pos + 8].copy_from_slice(&(rot_bits as u32).to_le_bytes());
            tth_payload[hdr_pos + 8..hdr_pos + 12]
                .copy_from_slice(&(trans_bits as u32).to_le_bytes());
            tth_payload[hdr_pos + 12..hdr_pos + 16]
                .copy_from_slice(&(seg_data_off as u32).to_le_bytes());
            if has_stripped_hdr {
                tth_payload[hdr_pos + 16..hdr_pos + 20]
                    .copy_from_slice(&seg.tier0_mask.to_le_bytes());
            }
        }
    }

    // Assemble `tracks_header` (24 B) + `transform_tracks_header` (52 B) + `tth_payload`
    let mut misc_packed: u32 = u32::from(has_scale)
        | (1_u32 << 1) // default_scale = 1.0
        | (u32::from(scale_fmt as u8) << 2)
        | (u32::from(trans_fmt as u8) << 3)
        | (u32::from(rot_fmt as u8) << 4)
        | (1_u32 << 9); // has_trivial_default_values
    if split_database {
        misc_packed |= 1_u32 << 8;
    }
    if settings.strip_keyframes || split_database {
        misc_packed |= 1_u32 << 10;
    }
    if is_wrap_optimized {
        misc_packed |= 1_u32 << 30;
    }

    let mut body = Vec::with_capacity(24 + 52 + tth_payload.len());
    push_u32_le(&mut body, BufferTag32::CompressedTracks as u32);
    push_u16_le(&mut body, CompressedTracksVersion16::LATEST as u16);
    body.push(AlgorithmType8::UniformlySampled as u8);
    body.push(ttype as u8);
    #[allow(clippy::cast_possible_truncation)]
    {
        push_u32_le(&mut body, num_tracks as u32);
        push_u32_le(&mut body, num_samples as u32);
    }
    push_f32_le(&mut body, tracks.sample_rate());
    push_u32_le(&mut body, misc_packed);

    // `transform_tracks_header` (13 x u32 = 52 B)
    #[allow(clippy::cast_possible_truncation)]
    {
        push_u32_le(&mut body, num_segs as u32);
        push_u32_le(&mut body, num_anim_var as u32);
        push_u32_le(&mut body, num_anim_r as u32);
        push_u32_le(&mut body, num_anim_t as u32);
        push_u32_le(&mut body, num_anim_s as u32);
        push_u32_le(&mut body, const_rots.len() as u32);
        push_u32_le(&mut body, const_trans.len() as u32);
        push_u32_le(&mut body, const_scales.len() as u32);
        push_u32_le(&mut body, 0_u32); // database_header_offset
        push_u32_le(&mut body, seg_hdr_off as u32);
        push_u32_le(&mut body, sub_types_off as u32);
        push_u32_le(&mut body, const_off as u32);
        push_u32_le(&mut body, clip_range_off as u32);
    }
    body.extend_from_slice(&tth_payload);
    // ACL v2.2.0 (`compress.transform.impl.h:488`) appends 15 bytes of SIMD load slack.
    body.extend_from_slice(&[0_u8; 16]);

    let sealed_tracks = seal_raw_buffer(&body);
    let tracks_buf = CompressedTracksBuf::from_raw_vec(&sealed_tracks);
    let tracks_view = tracks_buf.as_view()?;

    let opt_db_buf = if split_database {
        let db_raw = serialize_database(tracks_view.payload_hash(), num_segs, &db_tier_streams);
        Some(CompressedDatabaseBuf::from_raw_vec(&db_raw))
    } else {
        None
    };

    // Measure exact world-space max shell error across all frames
    let mut ctx = DecompressionContext::new();
    if let Some(ref db_b) = opt_db_buf {
        ctx.initialize_with_database(tracks_view, db_b.as_view()?)?;
    } else {
        ctx.initialize(tracks_view);
    }
    let default_pose = ShellTransformMetric::default_pose_for_type(ttype);
    let mut pose_scratch = vec![default_pose; num_tracks];
    let mut max_error = 0.0_f32;
    for s in 0..num_samples {
        #[allow(clippy::cast_precision_loss)]
        let t_sec = (s as f32) / tracks.sample_rate();
        ctx.seek(t_sec, SampleRoundingPolicy::None)?;
        pose_scratch.fill(default_pose);
        let mut writer = SliceVqvWriter::new(&mut pose_scratch);
        ctx.decompress_tracks(&mut writer)?;
        let err = ShellTransformMetric::max_pose_shell_error(
            tracks.pose_at(s),
            &pose_scratch,
            descs,
            has_scale,
        );
        max_error = max_error.max(err);
    }

    let bytes_per_bone = match ttype {
        TrackType8::Vqf => 28,  // Quat(16) + Vec3(12)
        TrackType8::Vqsf => 32, // Quat(16) + Vec3(12) + f32(4)
        _ => 40,                // Quat(16) + Vec3(12) + Vec3(12)
    };
    let raw_size_bytes = num_tracks * num_samples * bytes_per_bone;
    let compressed_size_bytes = tracks_buf.len();
    let database_size_bytes = opt_db_buf.as_ref().map_or(0, CompressedDatabaseBuf::len);
    let total_out = compressed_size_bytes + database_size_bytes;
    #[allow(clippy::cast_precision_loss)]
    let compression_ratio = if total_out > 0 {
        (raw_size_bytes as f32) / (total_out as f32)
    } else {
        1.0
    };

    Ok((
        tracks_buf,
        opt_db_buf,
        OutputStats {
            raw_size_bytes,
            compressed_size_bytes,
            database_size_bytes,
            compression_ratio,
            max_error,
        },
    ))
}

fn compute_seg_range_3lane(vals: &[[f32; 3]], cmin: [f32; 3], cext: [f32; 3]) -> [u8; 6] {
    let mut out = [0_u8; 6];
    for k in 0..3 {
        if cext[k] <= 1.0e-12 || vals.is_empty() {
            out[k] = 0;
            out[k + 3] = 0;
            continue;
        }
        let mut lo = 1.0_f32;
        let mut hi = 0.0_f32;
        for v in vals {
            let n = ((v[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0);
            lo = lo.min(n);
            hi = hi.max(n);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_u8 = (libm::floorf(lo * 255.0) as u32).min(255) as u8;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_u8 = (libm::ceilf(hi * 255.0) as u32).min(255) as u8;
        out[k] = min_u8;
        out[k + 3] = max_u8.saturating_sub(min_u8);
    }
    out
}

#[allow(dead_code)]
fn encode_const_seg_16bit_3lane(vals: &[[f32; 3]], cmin: [f32; 3], cext: [f32; 3]) -> [u8; 6] {
    let avg = if vals.is_empty() {
        cmin
    } else {
        let mut sum = [0.0_f32; 3];
        for v in vals {
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
        #[allow(clippy::cast_precision_loss)]
        let inv = 1.0 / (vals.len() as f32);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    };
    let mut out = [0_u8; 6];
    for k in 0..3 {
        let norm = if cext[k] > 1.0e-12 {
            ((avg[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q = ((norm * 65535.0).round_symmetric() as u32).min(65535);
        out[k * 2] = ((q >> 8) & 0xFF) as u8;
        out[k * 2 + 1] = (q & 0xFF) as u8;
    }
    out
}

#[inline]
fn encode_const_seg_16bit_mean(
    vals: impl Iterator<Item = [f32; 3]>,
    count: usize,
    cmin: [f32; 3],
    cext: [f32; 3],
) -> [u8; 6] {
    let avg = if count == 0 {
        [0.0_f32; 3]
    } else {
        let mut sum = [0.0_f32; 3];
        for v in vals {
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
        #[allow(clippy::cast_precision_loss)]
        let inv = 1.0 / (count as f32);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    };
    let mut out = [0_u8; 6];
    for k in 0..3 {
        let norm = if cext[k] > 1.0e-12 {
            ((avg[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q = ((norm * 65535.0).round_symmetric() as u32).min(65535);
        out[k * 2] = ((q >> 8) & 0xFF) as u8;
        out[k * 2 + 1] = (q & 0xFF) as u8;
    }
    out
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn compose_object_bone_prenorm(norm_local: Vqv, parent_obj: Option<Vqv>, has_scale: bool) -> Vqv {
    match parent_obj {
        None => norm_local,
        Some(parent) => {
            if has_scale {
                let combined = parent * norm_local;
                Vqv::from_parts_a(
                    combined.translation,
                    mulga::QuatExt::normalize_deterministic(combined.rotation),
                    combined.scale,
                )
            } else {
                let rot =
                    mulga::QuatExt::normalize_deterministic(parent.rotation * norm_local.rotation);
                let trans = parent.translation + (parent.rotation * norm_local.translation);
                Vqv::from_parts_a(trans, rot, glam::Vec3A::ONE)
            }
        }
    }
}

#[derive(Copy, Clone)]
struct RawShellPts {
    vx: glam::Vec3A,
    vy: glam::Vec3A,
    vz: glam::Vec3A,
    d: f32,
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn shell_error_sq_vs_precomp(raw: RawShellPts, lossy_obj: Vqv, has_scale: bool) -> f32 {
    let m = glam::Mat3A::from_quat(lossy_obj.rotation);
    let t = lossy_obj.translation;
    if has_scale {
        let s = lossy_obj.scale * raw.d;
        let dx = raw.vx - ((m.x_axis * s.x) + t);
        let dy = raw.vy - ((m.y_axis * s.y) + t);
        let dz = raw.vz - ((m.z_axis * s.z) + t);
        dx.length_squared()
            .max(dy.length_squared())
            .max(dz.length_squared())
    } else {
        let dx = raw.vx - ((m.x_axis * raw.d) + t);
        let dy = raw.vy - ((m.y_axis * raw.d) + t);
        dx.length_squared().max(dy.length_squared())
    }
}

#[derive(Clone, Copy)]
struct ChannelQuantPrep {
    seg_norm: [[f32; 3]; 32],
    sm: [f32; 3],
    se: [f32; 3],
    cmin: [f32; 3],
    cext: [f32; 3],
    const_rec: [f32; 3],
    has_sr: bool,
}

impl ChannelQuantPrep {
    #[inline]
    fn empty() -> Self {
        Self {
            seg_norm: [[0.0; 3]; 32],
            sm: [0.0; 3],
            se: [0.0; 3],
            cmin: [0.0; 3],
            cext: [0.0; 3],
            const_rec: [0.0; 3],
            has_sr: false,
        }
    }

    #[inline]
    fn from_rot(
        ns: usize,
        rot_kept: &[[f32; 3]],
        cmin: [f32; 3],
        cext: [f32; 3],
        const_sr: Option<[u8; 6]>,
        var_sr: Option<[u8; 6]>,
    ) -> Self {
        let mut out = Self::empty();
        out.cmin = cmin;
        out.cext = cext;
        out.const_rec = simulate_quant_3lane([0.0; 3], 0, cmin, cext, const_sr);
        if let Some(s) = var_sr {
            out.has_sr = true;
            for k in 0..3 {
                out.sm[k] = f32::from(s[k]) / 255.0;
                out.se[k] = f32::from(s[k + 3]) / 255.0;
            }
            for (&val, dst) in rot_kept.iter().zip(out.seg_norm.iter_mut()).take(ns) {
                for k in 0..3 {
                    let norm = if cext[k] > 1.0e-12 {
                        ((val[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    dst[k] = if out.se[k] > 1.0e-12 {
                        ((norm - out.sm[k]) / out.se[k]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        } else {
            for (&val, dst) in rot_kept.iter().zip(out.seg_norm.iter_mut()).take(ns) {
                for k in 0..3 {
                    dst[k] = if cext[k] > 1.0e-12 {
                        ((val[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        }
        out
    }

    #[inline]
    fn from_vec3(
        ns: usize,
        raw_vec: &[glam::Vec3A; 32],
        has_uniform: bool,
        cmin: [f32; 3],
        cext: [f32; 3],
        const_sr: Option<[u8; 6]>,
        var_sr: Option<[u8; 6]>,
    ) -> Self {
        let mut out = Self::empty();
        out.cmin = cmin;
        out.cext = cext;
        let mut crec = simulate_quant_3lane([0.0; 3], 0, cmin, cext, const_sr);
        if has_uniform {
            crec = [crec[0], crec[0], crec[0]];
        }
        out.const_rec = crec;
        let lanes = if has_uniform { 1 } else { 3 };
        if let Some(s) = var_sr {
            out.has_sr = true;
            for k in 0..lanes {
                out.sm[k] = f32::from(s[k]) / 255.0;
                out.se[k] = f32::from(s[k + 3]) / 255.0;
            }
            for (&raw, dst) in raw_vec.iter().zip(out.seg_norm.iter_mut()).take(ns) {
                let val = Vec3::from(raw).to_array();
                for k in 0..lanes {
                    let norm = if cext[k] > 1.0e-12 {
                        ((val[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    dst[k] = if out.se[k] > 1.0e-12 {
                        ((norm - out.sm[k]) / out.se[k]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        } else {
            for (&raw, dst) in raw_vec.iter().zip(out.seg_norm.iter_mut()).take(ns) {
                let val = Vec3::from(raw).to_array();
                for k in 0..lanes {
                    dst[k] = if cext[k] > 1.0e-12 {
                        ((val[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        }
        out
    }

    #[inline]
    fn decode_rot_one(&self, ls: usize, br: u8, raw_rot: &[Quat; 32], dropped: u8) -> Quat {
        if br >= K_HIGHEST_BIT_RATE {
            return raw_rot[ls];
        }
        if br == 0 {
            let k = self.const_rec;
            return mulga::QuatExt::normalize_deterministic(quat_restore_dropped(
                k[0], k[1], k[2], dropped,
            ));
        }
        let nb = K_BIT_RATE_NUM_BITS[br as usize];
        let sn = self.seg_norm[ls];
        let q0 = pack_scalar_unsigned(sn[0], nb);
        let q1 = pack_scalar_unsigned(sn[1], nb);
        let q2 = pack_scalar_unsigned(sn[2], nb);
        let (k0, k1, k2) = if self.has_sr {
            let n0 = (unpack_scalar_unsigned(q0, nb) * self.se[0]) + self.sm[0];
            let n1 = (unpack_scalar_unsigned(q1, nb) * self.se[1]) + self.sm[1];
            let n2 = (unpack_scalar_unsigned(q2, nb) * self.se[2]) + self.sm[2];
            (
                (n0 * self.cext[0]) + self.cmin[0],
                (n1 * self.cext[1]) + self.cmin[1],
                (n2 * self.cext[2]) + self.cmin[2],
            )
        } else {
            (
                (unpack_scalar_unsigned(q0, nb) * self.cext[0]) + self.cmin[0],
                (unpack_scalar_unsigned(q1, nb) * self.cext[1]) + self.cmin[1],
                (unpack_scalar_unsigned(q2, nb) * self.cext[2]) + self.cmin[2],
            )
        };
        mulga::QuatExt::normalize_deterministic(quat_restore_dropped(k0, k1, k2, dropped))
    }

    #[inline]
    fn decode_vec3_one(
        &self,
        ls: usize,
        br: u8,
        raw_vec: &[glam::Vec3A; 32],
        has_uniform: bool,
    ) -> glam::Vec3A {
        if br >= K_HIGHEST_BIT_RATE {
            return raw_vec[ls];
        }
        if br == 0 {
            return glam::Vec3A::from_array(self.const_rec);
        }
        let nb = K_BIT_RATE_NUM_BITS[br as usize];
        let sn = self.seg_norm[ls];
        if has_uniform {
            let q0 = pack_scalar_unsigned(sn[0], nb);
            let n0 = if self.has_sr {
                (unpack_scalar_unsigned(q0, nb) * self.se[0]) + self.sm[0]
            } else {
                unpack_scalar_unsigned(q0, nb)
            };
            glam::Vec3A::splat((n0 * self.cext[0]) + self.cmin[0])
        } else if self.has_sr {
            let q0 = pack_scalar_unsigned(sn[0], nb);
            let q1 = pack_scalar_unsigned(sn[1], nb);
            let q2 = pack_scalar_unsigned(sn[2], nb);
            let n0 = (unpack_scalar_unsigned(q0, nb) * self.se[0]) + self.sm[0];
            let n1 = (unpack_scalar_unsigned(q1, nb) * self.se[1]) + self.sm[1];
            let n2 = (unpack_scalar_unsigned(q2, nb) * self.se[2]) + self.sm[2];
            glam::Vec3A::new(
                (n0 * self.cext[0]) + self.cmin[0],
                (n1 * self.cext[1]) + self.cmin[1],
                (n2 * self.cext[2]) + self.cmin[2],
            )
        } else {
            glam::Vec3A::new(
                (unpack_scalar_unsigned(pack_scalar_unsigned(sn[0], nb), nb) * self.cext[0])
                    + self.cmin[0],
                (unpack_scalar_unsigned(pack_scalar_unsigned(sn[1], nb), nb) * self.cext[1])
                    + self.cmin[1],
                (unpack_scalar_unsigned(pack_scalar_unsigned(sn[2], nb), nb) * self.cext[2])
                    + self.cmin[2],
            )
        }
    }

    #[inline]
    fn decode_rot(
        &self,
        ns: usize,
        br: u8,
        raw_rot: &[Quat; 32],
        dropped: u8,
        out: &mut [Quat; 32],
    ) {
        if br >= K_HIGHEST_BIT_RATE {
            out[..ns].copy_from_slice(&raw_rot[..ns]);
            return;
        }
        if br == 0 {
            let q = self.decode_rot_one(0, 0, raw_rot, dropped);
            out[..ns].fill(q);
            return;
        }
        for (ls, slot) in out.iter_mut().enumerate().take(ns) {
            *slot = self.decode_rot_one(ls, br, raw_rot, dropped);
        }
    }

    #[inline]
    fn decode_vec3(
        &self,
        ns: usize,
        br: u8,
        raw_vec: &[glam::Vec3A; 32],
        has_uniform: bool,
        out: &mut [glam::Vec3A; 32],
    ) {
        if br >= K_HIGHEST_BIT_RATE {
            out[..ns].copy_from_slice(&raw_vec[..ns]);
            return;
        }
        if br == 0 {
            out[..ns].fill(glam::Vec3A::from_array(self.const_rec));
            return;
        }
        for (ls, slot) in out.iter_mut().enumerate().take(ns) {
            *slot = self.decode_vec3_one(ls, br, raw_vec, has_uniform);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn check_single_frame_prenorm(
    ls: usize,
    bone: usize,
    n: usize,
    descs: &[TrackDescTransformf],
    has_scale: bool,
    cutoff_sq: f32,
    raw_pts: &[RawShellPts],
    cur_local: &[Vqv],
    cur_obj: &[Vqv],
    cand_obj: &mut [Vqv],
    desc_list: &[usize],
    q_ls: Quat,
    t_ls: glam::Vec3A,
    s_ls: glam::Vec3A,
) -> bool {
    let base = ls * n;
    let raw_p = &raw_pts[base..base + n];
    let cur_l = &cur_local[base..base + n];
    let cur_o = &cur_obj[base..base + n];
    let root_parent = descs[bone].parent_index;

    let new_l = Vqv::from_parts_a(t_ls, q_ls, s_ls);
    let parent_o = if root_parent == INVALID_TRACK_INDEX {
        None
    } else {
        Some(cur_o[root_parent as usize])
    };
    let b_obj = compose_object_bone_prenorm(new_l, parent_o, has_scale);
    cand_obj[bone] = b_obj;
    let b_err_sq = shell_error_sq_vs_precomp(raw_p[bone], b_obj, has_scale);
    if !b_err_sq.is_finite() || b_err_sq > cutoff_sq {
        return false;
    }
    for &d in &desc_list[1..] {
        let p = descs[d].parent_index as usize;
        let p_obj = cand_obj[p];
        let d_obj = compose_object_bone_prenorm(cur_l[d], Some(p_obj), has_scale);
        cand_obj[d] = d_obj;
        let err_sq = shell_error_sq_vs_precomp(raw_p[d], d_obj, has_scale);
        if !err_sq.is_finite() || err_sq > cutoff_sq {
            return false;
        }
    }
    true
}

/// Evaluates candidate `br` for rotation ONLY decoding `hot_frame` first (`1` sample instead of `20`),
/// decoding the remaining `ns - 1` samples into `tmp_r_buf` only if `hot_frame` passes!
#[allow(clippy::too_many_arguments)]
#[inline]
fn try_rot_rate_hot(
    prep: &ChannelQuantPrep,
    br: u8,
    dropped: u8,
    bone: usize,
    ns: usize,
    n: usize,
    descs: &[TrackDescTransformf],
    has_scale: bool,
    cutoff_sq: f32,
    raw_pts: &[RawShellPts],
    cur_local: &[Vqv],
    cur_obj: &[Vqv],
    cand_obj: &mut [Vqv],
    desc_list: &[usize],
    raw_r_buf: &[Quat; 32],
    tmp_r_buf: &mut [Quat; 32],
    cand_trans: &[glam::Vec3A; 32],
    cand_scale: &[glam::Vec3A; 32],
    hot_frame: &mut usize,
) -> bool {
    let hf = (*hot_frame).min(ns - 1);
    let q_hf = prep.decode_rot_one(hf, br, raw_r_buf, dropped);
    if !check_single_frame_prenorm(
        hf,
        bone,
        n,
        descs,
        has_scale,
        cutoff_sq,
        raw_pts,
        cur_local,
        cur_obj,
        cand_obj,
        desc_list,
        q_hf,
        cand_trans[hf],
        cand_scale[hf],
    ) {
        return false;
    }
    if br == 0 {
        tmp_r_buf[..ns].fill(q_hf);
    } else if br >= K_HIGHEST_BIT_RATE {
        tmp_r_buf[..ns].copy_from_slice(&raw_r_buf[..ns]);
    } else {
        tmp_r_buf[hf] = q_hf;
    }
    for ls in 0..ns {
        if ls == hf {
            continue;
        }
        let q_ls = if br == 0 || br >= K_HIGHEST_BIT_RATE {
            tmp_r_buf[ls]
        } else {
            let q = prep.decode_rot_one(ls, br, raw_r_buf, dropped);
            tmp_r_buf[ls] = q;
            q
        };
        if !check_single_frame_prenorm(
            ls,
            bone,
            n,
            descs,
            has_scale,
            cutoff_sq,
            raw_pts,
            cur_local,
            cur_obj,
            cand_obj,
            desc_list,
            q_ls,
            cand_trans[ls],
            cand_scale[ls],
        ) {
            *hot_frame = ls;
            return false;
        }
    }
    true
}

/// Evaluates candidate `br` for translation (`is_scale = false`) or scale (`is_scale = true`),
/// decoding ONLY `hot_frame` first and lazily decoding remaining frames only when `hot_frame` passes!
#[allow(clippy::too_many_arguments)]
#[inline]
fn try_vec3_rate_hot(
    prep: &ChannelQuantPrep,
    br: u8,
    is_scale: bool,
    has_uniform: bool,
    bone: usize,
    ns: usize,
    n: usize,
    descs: &[TrackDescTransformf],
    has_scale: bool,
    cutoff_sq: f32,
    raw_pts: &[RawShellPts],
    cur_local: &[Vqv],
    cur_obj: &[Vqv],
    cand_obj: &mut [Vqv],
    desc_list: &[usize],
    raw_v_buf: &[glam::Vec3A; 32],
    tmp_v_buf: &mut [glam::Vec3A; 32],
    cand_rot: &[Quat; 32],
    other_vec: &[glam::Vec3A; 32],
    hot_frame: &mut usize,
) -> bool {
    let hf = (*hot_frame).min(ns - 1);
    let v_hf = prep.decode_vec3_one(hf, br, raw_v_buf, has_uniform);
    let (t_hf, s_hf) = if is_scale {
        (other_vec[hf], v_hf)
    } else {
        (v_hf, other_vec[hf])
    };
    if !check_single_frame_prenorm(
        hf,
        bone,
        n,
        descs,
        has_scale,
        cutoff_sq,
        raw_pts,
        cur_local,
        cur_obj,
        cand_obj,
        desc_list,
        cand_rot[hf],
        t_hf,
        s_hf,
    ) {
        return false;
    }
    if br == 0 {
        tmp_v_buf[..ns].fill(v_hf);
    } else if br >= K_HIGHEST_BIT_RATE {
        tmp_v_buf[..ns].copy_from_slice(&raw_v_buf[..ns]);
    } else {
        tmp_v_buf[hf] = v_hf;
    }
    for ls in 0..ns {
        if ls == hf {
            continue;
        }
        let v_ls = if br == 0 || br >= K_HIGHEST_BIT_RATE {
            tmp_v_buf[ls]
        } else {
            let v = prep.decode_vec3_one(ls, br, raw_v_buf, has_uniform);
            tmp_v_buf[ls] = v;
            v
        };
        let (t_ls, s_ls) = if is_scale {
            (other_vec[ls], v_ls)
        } else {
            (v_ls, other_vec[ls])
        };
        if !check_single_frame_prenorm(
            ls,
            bone,
            n,
            descs,
            has_scale,
            cutoff_sq,
            raw_pts,
            cur_local,
            cur_obj,
            cand_obj,
            desc_list,
            cand_rot[ls],
            t_ls,
            s_ls,
        ) {
            *hot_frame = ls;
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_subtree_prenorm_hot(
    bone: usize,
    ns: usize,
    n: usize,
    descs: &[TrackDescTransformf],
    has_scale: bool,
    cutoff_sq: f32,
    raw_pts: &[RawShellPts],
    cur_local: &[Vqv],
    cur_obj: &[Vqv],
    cand_obj: &mut [Vqv],
    desc_list: &[usize],
    cand_rot: &[Quat; 32],
    cand_trans: &[glam::Vec3A; 32],
    cand_scale: &[glam::Vec3A; 32],
    hot_frame: &mut usize,
) -> bool {
    let hf = (*hot_frame).min(ns - 1);
    if !check_single_frame_prenorm(
        hf,
        bone,
        n,
        descs,
        has_scale,
        cutoff_sq,
        raw_pts,
        cur_local,
        cur_obj,
        cand_obj,
        desc_list,
        cand_rot[hf],
        cand_trans[hf],
        cand_scale[hf],
    ) {
        return false;
    }
    for ls in 0..ns {
        if ls == hf {
            continue;
        }
        if !check_single_frame_prenorm(
            ls,
            bone,
            n,
            descs,
            has_scale,
            cutoff_sq,
            raw_pts,
            cur_local,
            cur_obj,
            cand_obj,
            desc_list,
            cand_rot[ls],
            cand_trans[ls],
            cand_scale[ls],
        ) {
            *hot_frame = ls;
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn commit_subtree_prenorm(
    bone: usize,
    ns: usize,
    n: usize,
    descs: &[TrackDescTransformf],
    has_scale: bool,
    cur_local: &mut [Vqv],
    cur_obj: &mut [Vqv],
    desc_list: &[usize],
    cand_rot: &[Quat; 32],
    cand_trans: &[glam::Vec3A; 32],
    cand_scale: &[glam::Vec3A; 32],
) {
    let root_parent = descs[bone].parent_index;
    for ls in 0..ns {
        let base = ls * n;
        let new_l = Vqv::from_parts_a(cand_trans[ls], cand_rot[ls], cand_scale[ls]);
        cur_local[base + bone] = new_l;
        let parent_o = if root_parent == INVALID_TRACK_INDEX {
            None
        } else {
            Some(cur_obj[base + root_parent as usize])
        };
        cur_obj[base + bone] = compose_object_bone_prenorm(new_l, parent_o, has_scale);
        for &d in &desc_list[1..] {
            let p = descs[d].parent_index as usize;
            let p_obj = cur_obj[base + p];
            cur_obj[base + d] =
                compose_object_bone_prenorm(cur_local[base + d], Some(p_obj), has_scale);
        }
    }
}

#[inline]
const fn rate_bits_per_sample(br: u8, lanes: usize) -> usize {
    (K_BIT_RATE_NUM_BITS[br as usize] as usize) * lanes
}

#[allow(clippy::many_single_char_names)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn optimize_segment_bit_rates(
    tracks: &TrackArrayTransformf,
    settings: &CompressionSettings,
    seg: &mut SegmentWork,
    has_scale: bool,
    has_uniform_scale: bool,
    rot_fmt: RotationFormat8,
    trans_fmt: VectorFormat8,
    scale_fmt: VectorFormat8,
    has_seg_range: bool,
    anim_rot_bones: &[usize],
    anim_trans_bones: &[usize],
    anim_scale_bones: &[usize],
    clip_r_min: &[[f32; 3]],
    clip_r_ext: &[[f32; 3]],
    clip_t_min: &[[f32; 3]],
    clip_t_ext: &[[f32; 3]],
    clip_s_min: &[[f32; 3]],
    clip_s_ext: &[[f32; 3]],
    descs: &[TrackDescTransformf],
) {
    let ns = seg.num_samples;
    let n = descs.len();
    if ns == 0 || n == 0 {
        return;
    }
    debug_assert!(ns <= 32);
    let min_candidate_rate: u8 = if cfg!(miri) {
        16
    } else {
        match settings.level {
            CompressionLevel8::Lowest => 10,
            CompressionLevel8::Low => 6,
            _ => u8::from(!has_seg_range),
        }
    };

    seg.rot_rates.fill(K_HIGHEST_BIT_RATE);
    seg.trans_rates.fill(K_HIGHEST_BIT_RATE);
    seg.scale_rates.fill(K_HIGHEST_BIT_RATE);

    let max_allowed: f32 = descs
        .iter()
        .map(|d| d.precision)
        .fold(0.0001_f32, f32::min)
        .max(1.0e-7);
    let max_allowed_sq = max_allowed * max_allowed;

    // Precompute topological descendant lists (parent < child guaranteed).
    let mut descendants: Vec<Vec<usize>> = (0..n).map(|b| alloc::vec![b]).collect();
    for b in 0..n {
        let mut p = descs[b].parent_index;
        while p != INVALID_TRACK_INDEX {
            let pu = p as usize;
            if pu >= b {
                break;
            }
            descendants[pu].push(b);
            p = descs[pu].parent_index;
        }
    }

    let mut bone_rot_slot = vec![usize::MAX; n];
    if rot_fmt.is_variable() {
        for (i, &b) in anim_rot_bones.iter().enumerate() {
            bone_rot_slot[b] = i;
        }
    }
    let mut bone_trans_slot = vec![usize::MAX; n];
    if trans_fmt == VectorFormat8::Vector3fVariable {
        for (i, &b) in anim_trans_bones.iter().enumerate() {
            if clip_t_ext[i].iter().all(|e| e.is_finite()) {
                bone_trans_slot[b] = i;
            }
        }
    }
    let mut bone_scale_slot = vec![usize::MAX; n];
    if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
        for (i, &b) in anim_scale_bones.iter().enumerate() {
            if clip_s_ext[i].iter().all(|e| e.is_finite()) {
                bone_scale_slot[b] = i;
            }
        }
    }

    let mut anim_ancestors = vec![0_u32; n];
    for b in 0..n {
        let p = descs[b].parent_index;
        if p != INVALID_TRACK_INDEX && (p as usize) < b {
            let pu = p as usize;
            let p_has_var = bone_rot_slot[pu] != usize::MAX
                || bone_trans_slot[pu] != usize::MAX
                || bone_scale_slot[pu] != usize::MAX;
            anim_ancestors[b] = anim_ancestors[pu] + u32::from(p_has_var);
        }
    }

    let rot_const_sr: Vec<Option<[u8; 6]>> = if has_seg_range && rot_fmt.is_variable() {
        (0..anim_rot_bones.len())
            .map(|ar_i| {
                Some(encode_const_seg_16bit_mean(
                    seg.rot_kept[ar_i].iter().copied(),
                    ns,
                    clip_r_min[ar_i],
                    clip_r_ext[ar_i],
                ))
            })
            .collect()
    } else {
        vec![None; anim_rot_bones.len()]
    };
    let rot_var_sr: Vec<Option<[u8; 6]>> = if has_seg_range && rot_fmt.is_variable() {
        seg.rot_seg_range.iter().copied().map(Some).collect()
    } else {
        vec![None; anim_rot_bones.len()]
    };

    let trans_const_sr: Vec<Option<[u8; 6]>> =
        if has_seg_range && trans_fmt == VectorFormat8::Vector3fVariable {
            anim_trans_bones
                .iter()
                .enumerate()
                .map(|(at_i, &bone)| {
                    Some(encode_const_seg_16bit_mean(
                        (0..ns).map(|k| {
                            Vec3::from(tracks.pose_at(seg.start_sample + k)[bone].translation)
                                .to_array()
                        }),
                        ns,
                        clip_t_min[at_i],
                        clip_t_ext[at_i],
                    ))
                })
                .collect()
        } else {
            vec![None; anim_trans_bones.len()]
        };
    let trans_var_sr: Vec<Option<[u8; 6]>> =
        if has_seg_range && trans_fmt == VectorFormat8::Vector3fVariable {
            seg.trans_seg_range.iter().copied().map(Some).collect()
        } else {
            vec![None; anim_trans_bones.len()]
        };

    let scale_const_sr: Vec<Option<[u8; 6]>> =
        if has_seg_range && has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
            anim_scale_bones
                .iter()
                .enumerate()
                .map(|(as_i, &bone)| {
                    Some(encode_const_seg_16bit_mean(
                        (0..ns).map(|k| {
                            Vec3::from(tracks.pose_at(seg.start_sample + k)[bone].scale).to_array()
                        }),
                        ns,
                        clip_s_min[as_i],
                        clip_s_ext[as_i],
                    ))
                })
                .collect()
        } else {
            vec![None; anim_scale_bones.len()]
        };
    let scale_var_sr: Vec<Option<[u8; 6]>> =
        if has_seg_range && has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
            seg.scale_seg_range.iter().copied().map(Some).collect()
        } else {
            vec![None; anim_scale_bones.len()]
        };

    // Precompute raw local poses, raw object-space poses, and raw shell vertices once per segment.
    let mut raw_local = vec![Vqv::IDENTITY; ns * n];
    let mut raw_obj = vec![Vqv::IDENTITY; ns * n];
    let mut raw_pts = vec![
        RawShellPts {
            vx: glam::Vec3A::ZERO,
            vy: glam::Vec3A::ZERO,
            vz: glam::Vec3A::ZERO,
            d: 1.0,
        };
        ns * n
    ];
    for ls in 0..ns {
        let raw_pose = tracks.pose_at(seg.start_sample + ls);
        let base = ls * n;
        for b in 0..n {
            let lp = raw_pose[b];
            raw_local[base + b] = Vqv::from_parts_a(
                lp.translation,
                mulga::QuatExt::normalize_deterministic(lp.rotation),
                lp.scale,
            );
        }
        ShellTransformMetric::local_to_object_space(
            &raw_local[base..base + n],
            descs,
            has_scale,
            &mut raw_obj[base..base + n],
        );
        for b in 0..n {
            let ro = raw_obj[base + b];
            let d = descs[b].shell_distance.max(1.0e-6);
            let m = glam::Mat3A::from_quat(ro.rotation);
            let t = ro.translation;
            if has_scale {
                let s = ro.scale * d;
                raw_pts[base + b] = RawShellPts {
                    vx: (m.x_axis * s.x) + t,
                    vy: (m.y_axis * s.y) + t,
                    vz: (m.z_axis * s.z) + t,
                    d,
                };
            } else {
                raw_pts[base + b] = RawShellPts {
                    vx: (m.x_axis * d) + t,
                    vy: (m.y_axis * d) + t,
                    vz: glam::Vec3A::ZERO,
                    d,
                };
            }
        }
    }

    // Build compact critical single-path chain `[bone .. furthest_descendant]`
    // for ultra-fast Stage 1a warm-start estimation before exact full-subtree verification.
    let mut crit_chains: Vec<Vec<usize>> = Vec::with_capacity(n);
    for b in 0..n {
        let dl = &descendants[b];
        if dl.len() <= 2 {
            crit_chains.push(dl.clone());
            continue;
        }
        let b_pos = raw_obj[b].translation;
        let mut best_d = b;
        let mut best_r2 = -1.0_f32;
        for &d in &dl[1..] {
            let p = raw_pts[d];
            let r2 = (p.vx - b_pos)
                .length_squared()
                .max((p.vy - b_pos).length_squared());
            if r2 > best_r2 {
                best_r2 = r2;
                best_d = d;
            }
        }
        let mut chain = Vec::new();
        let mut cur = best_d;
        chain.push(cur);
        while cur != b {
            let p = descs[cur].parent_index as usize;
            chain.push(p);
            cur = p;
        }
        chain.reverse();
        crit_chains.push(chain);
    }

    // Precompute exact 0-ULP `ChannelQuantPrep` per active animated channel once per segment.
    let rot_preps: Vec<ChannelQuantPrep> = (0..anim_rot_bones.len())
        .map(|rs| {
            ChannelQuantPrep::from_rot(
                ns,
                &seg.rot_kept[rs],
                clip_r_min[rs],
                clip_r_ext[rs],
                rot_const_sr[rs],
                rot_var_sr[rs],
            )
        })
        .collect();

    let mut raw_vec_tmp = [glam::Vec3A::ZERO; 32];
    let trans_preps: Vec<ChannelQuantPrep> = if trans_fmt == VectorFormat8::Vector3fVariable {
        anim_trans_bones
            .iter()
            .enumerate()
            .map(|(ts, &bone)| {
                for ls in 0..ns {
                    raw_vec_tmp[ls] = raw_local[ls * n + bone].translation;
                }
                ChannelQuantPrep::from_vec3(
                    ns,
                    &raw_vec_tmp,
                    false,
                    clip_t_min[ts],
                    clip_t_ext[ts],
                    trans_const_sr[ts],
                    trans_var_sr[ts],
                )
            })
            .collect()
    } else {
        Vec::new()
    };

    let scale_preps: Vec<ChannelQuantPrep> =
        if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
            anim_scale_bones
                .iter()
                .enumerate()
                .map(|(ss, &bone)| {
                    for ls in 0..ns {
                        raw_vec_tmp[ls] = raw_local[ls * n + bone].scale;
                    }
                    ChannelQuantPrep::from_vec3(
                        ns,
                        &raw_vec_tmp,
                        has_uniform_scale,
                        clip_s_min[ss],
                        clip_s_ext[ss],
                        scale_const_sr[ss],
                        scale_var_sr[ss],
                    )
                })
                .collect()
        } else {
            Vec::new()
        };

    let mut cur_local = raw_local.clone();
    let mut cur_obj = raw_obj;
    let mut cand_obj = vec![Vqv::IDENTITY; n];
    let scale_lanes = if has_uniform_scale { 1_usize } else { 3_usize };
    let search_lo = min_candidate_rate.max(1);

    // Reusable stack sample buffers per bone (`ns <= 31`, zero heap allocations!)
    let mut raw_r_buf = [Quat::IDENTITY; 32];
    let mut raw_t_buf = [glam::Vec3A::ZERO; 32];
    let mut raw_s_buf = [glam::Vec3A::ONE; 32];
    let mut cur_r_buf = [Quat::IDENTITY; 32];
    let mut cur_t_buf = [glam::Vec3A::ZERO; 32];
    let mut cur_s_buf = [glam::Vec3A::ONE; 32];
    let mut tmp_r_buf = [Quat::IDENTITY; 32];
    let mut tmp_t_buf = [glam::Vec3A::ZERO; 32];
    let mut tmp_s_buf = [glam::Vec3A::ONE; 32];

    // Stage 1: Leaf-to-root joint `(rot, trans, scale)` per-bone search with ancestor headroom.
    for bone in (0..n).rev() {
        let rs = bone_rot_slot[bone];
        let ts = bone_trans_slot[bone];
        let ss = bone_scale_slot[bone];
        let active_dofs =
            u32::from(rs != usize::MAX) + u32::from(ts != usize::MAX) + u32::from(ss != usize::MAX);
        if active_dofs == 0 {
            continue;
        }
        for ls in 0..ns {
            let l = raw_local[ls * n + bone];
            raw_r_buf[ls] = l.rotation;
            raw_t_buf[ls] = l.translation;
            raw_s_buf[ls] = l.scale;
        }
        cur_r_buf[..ns].copy_from_slice(&raw_r_buf[..ns]);
        cur_t_buf[..ns].copy_from_slice(&raw_t_buf[..ns]);
        cur_s_buf[..ns].copy_from_slice(&raw_s_buf[..ns]);

        let desc_list = &descendants[bone];
        let warm_chain = &crit_chains[bone];
        let anc = anim_ancestors[bone].min(8);
        #[allow(clippy::cast_precision_loss)]
        let anc_frac = 1.0 - 0.05 * (anc as f32);
        let stage1_lim = max_allowed * anc_frac;
        let stage1_sq = stage1_lim * stage1_lim;
        let chan_frac = match active_dofs {
            1 => 1.0_f32,
            2 => 0.68_f32,
            _ => 0.56_f32,
        };
        let chan_sq = (stage1_lim * chan_frac) * (stage1_lim * chan_frac);
        let mut hot_f = 0_usize;

        // 1a. Fast warm-start along single critical chain (`<= 8` bones instead of `68`),
        //     lazily decoding ONLY `hot_f` first before quantizing all `ns` samples!
        let mut br_r = K_HIGHEST_BIT_RATE;
        if rs != usize::MAX {
            let dropped = seg.rot_dropped_comp[rs];
            let prep = &rot_preps[rs];
            if min_candidate_rate == 0
                && try_rot_rate_hot(
                    prep,
                    0,
                    dropped,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    chan_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    warm_chain,
                    &raw_r_buf,
                    &mut tmp_r_buf,
                    &raw_t_buf,
                    &raw_s_buf,
                    &mut hot_f,
                )
            {
                br_r = 0;
                cur_r_buf[..ns].copy_from_slice(&tmp_r_buf[..ns]);
            } else {
                let mut lo = search_lo;
                let mut hi = K_HIGHEST_BIT_RATE;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if try_rot_rate_hot(
                        prep,
                        mid,
                        dropped,
                        bone,
                        ns,
                        n,
                        descs,
                        has_scale,
                        chan_sq,
                        &raw_pts,
                        &cur_local,
                        &cur_obj,
                        &mut cand_obj,
                        warm_chain,
                        &raw_r_buf,
                        &mut tmp_r_buf,
                        &raw_t_buf,
                        &raw_s_buf,
                        &mut hot_f,
                    ) {
                        hi = mid;
                        cur_r_buf[..ns].copy_from_slice(&tmp_r_buf[..ns]);
                    } else {
                        lo = mid + 1;
                    }
                }
                br_r = lo;
                if br_r >= K_HIGHEST_BIT_RATE {
                    cur_r_buf[..ns].copy_from_slice(&raw_r_buf[..ns]);
                }
            }
        }

        let mut br_t = K_HIGHEST_BIT_RATE;
        if ts != usize::MAX {
            let prep = &trans_preps[ts];
            if min_candidate_rate == 0
                && try_vec3_rate_hot(
                    prep,
                    0,
                    false,
                    false,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    chan_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    warm_chain,
                    &raw_t_buf,
                    &mut tmp_t_buf,
                    &raw_r_buf,
                    &raw_s_buf,
                    &mut hot_f,
                )
            {
                br_t = 0;
                cur_t_buf[..ns].copy_from_slice(&tmp_t_buf[..ns]);
            } else {
                let mut lo = search_lo;
                let mut hi = K_HIGHEST_BIT_RATE;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if try_vec3_rate_hot(
                        prep,
                        mid,
                        false,
                        false,
                        bone,
                        ns,
                        n,
                        descs,
                        has_scale,
                        chan_sq,
                        &raw_pts,
                        &cur_local,
                        &cur_obj,
                        &mut cand_obj,
                        warm_chain,
                        &raw_t_buf,
                        &mut tmp_t_buf,
                        &raw_r_buf,
                        &raw_s_buf,
                        &mut hot_f,
                    ) {
                        hi = mid;
                        cur_t_buf[..ns].copy_from_slice(&tmp_t_buf[..ns]);
                    } else {
                        lo = mid + 1;
                    }
                }
                br_t = lo;
                if br_t >= K_HIGHEST_BIT_RATE {
                    cur_t_buf[..ns].copy_from_slice(&raw_t_buf[..ns]);
                }
            }
        }

        let mut br_s = K_HIGHEST_BIT_RATE;
        if ss != usize::MAX {
            let prep = &scale_preps[ss];
            if min_candidate_rate == 0
                && try_vec3_rate_hot(
                    prep,
                    0,
                    true,
                    has_uniform_scale,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    chan_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    warm_chain,
                    &raw_s_buf,
                    &mut tmp_s_buf,
                    &raw_r_buf,
                    &raw_t_buf,
                    &mut hot_f,
                )
            {
                br_s = 0;
                cur_s_buf[..ns].copy_from_slice(&tmp_s_buf[..ns]);
            } else {
                let mut lo = search_lo;
                let mut hi = K_HIGHEST_BIT_RATE;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if try_vec3_rate_hot(
                        prep,
                        mid,
                        true,
                        has_uniform_scale,
                        bone,
                        ns,
                        n,
                        descs,
                        has_scale,
                        chan_sq,
                        &raw_pts,
                        &cur_local,
                        &cur_obj,
                        &mut cand_obj,
                        warm_chain,
                        &raw_s_buf,
                        &mut tmp_s_buf,
                        &raw_r_buf,
                        &raw_t_buf,
                        &mut hot_f,
                    ) {
                        hi = mid;
                        cur_s_buf[..ns].copy_from_slice(&tmp_s_buf[..ns]);
                    } else {
                        lo = mid + 1;
                    }
                }
                br_s = lo;
                if br_s >= K_HIGHEST_BIT_RATE {
                    cur_s_buf[..ns].copy_from_slice(&raw_s_buf[..ns]);
                }
            }
        }

        // 1b. Exact full-subtree feasibility check against `stage1_sq`
        while !eval_subtree_prenorm_hot(
            bone,
            ns,
            n,
            descs,
            has_scale,
            stage1_sq,
            &raw_pts,
            &cur_local,
            &cur_obj,
            &mut cand_obj,
            desc_list,
            &cur_r_buf,
            &cur_t_buf,
            &cur_s_buf,
            &mut hot_f,
        ) {
            let next_r = if rs != usize::MAX && br_r < K_HIGHEST_BIT_RATE {
                Some(if br_r == 0 { search_lo } else { br_r + 1 })
            } else {
                None
            };
            let next_t = if ts != usize::MAX && br_t < K_HIGHEST_BIT_RATE {
                Some(if br_t == 0 { search_lo } else { br_t + 1 })
            } else {
                None
            };
            let next_s = if ss != usize::MAX && br_s < K_HIGHEST_BIT_RATE {
                Some(if br_s == 0 { search_lo } else { br_s + 1 })
            } else {
                None
            };
            let mut best_choice = 0_u8;
            let mut best_score = usize::MAX;
            if let Some(nr) = next_r {
                let cost = (rate_bits_per_sample(nr, 3) - rate_bits_per_sample(br_r, 3)) * 64
                    + (br_r as usize) * 2;
                if cost < best_score {
                    best_score = cost;
                    best_choice = 1;
                }
            }
            if let Some(nt) = next_t {
                let cost = (rate_bits_per_sample(nt, 3) - rate_bits_per_sample(br_t, 3)) * 64
                    + (br_t as usize) * 2
                    + 1;
                if cost < best_score {
                    best_score = cost;
                    best_choice = 2;
                }
            }
            if let Some(ns_r) = next_s {
                let cost = (rate_bits_per_sample(ns_r, scale_lanes)
                    - rate_bits_per_sample(br_s, scale_lanes))
                    * 64
                    + (br_s as usize) * 2
                    + 1;
                if cost < best_score {
                    best_choice = 3;
                }
            }
            match best_choice {
                1 => {
                    br_r = next_r.unwrap_or(K_HIGHEST_BIT_RATE);
                    rot_preps[rs].decode_rot(
                        ns,
                        br_r,
                        &raw_r_buf,
                        seg.rot_dropped_comp[rs],
                        &mut cur_r_buf,
                    );
                }
                2 => {
                    br_t = next_t.unwrap_or(K_HIGHEST_BIT_RATE);
                    trans_preps[ts].decode_vec3(ns, br_t, &raw_t_buf, false, &mut cur_t_buf);
                }
                3 => {
                    br_s = next_s.unwrap_or(K_HIGHEST_BIT_RATE);
                    scale_preps[ss].decode_vec3(
                        ns,
                        br_s,
                        &raw_s_buf,
                        has_uniform_scale,
                        &mut cur_s_buf,
                    );
                }
                _ => break,
            }
        }

        // 1c. Locked-channel cyclic step-down within `stage1_sq` (lazy hot-frame decode!)
        let mut lock_r = rs == usize::MAX || br_r <= min_candidate_rate;
        let mut lock_t = ts == usize::MAX || br_t <= min_candidate_rate;
        let mut lock_s = ss == usize::MAX || br_s <= min_candidate_rate;

        while !(lock_r && lock_t && lock_s) {
            let score_r = if lock_r {
                0
            } else {
                (rate_bits_per_sample(br_r, 3) - rate_bits_per_sample(br_r - 1, 3)) * 64
                    + (br_r as usize) * 2
            };
            let score_t = if lock_t {
                0
            } else {
                (rate_bits_per_sample(br_t, 3) - rate_bits_per_sample(br_t - 1, 3)) * 64
                    + (br_t as usize) * 2
                    + 1
            };
            let score_s = if lock_s {
                0
            } else {
                (rate_bits_per_sample(br_s, scale_lanes)
                    - rate_bits_per_sample(br_s - 1, scale_lanes))
                    * 64
                    + (br_s as usize) * 2
                    + 1
            };
            if score_t >= score_r && score_t >= score_s && !lock_t {
                let nt = br_t - 1;
                if try_vec3_rate_hot(
                    &trans_preps[ts],
                    nt,
                    false,
                    false,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    stage1_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_t_buf,
                    &mut tmp_t_buf,
                    &cur_r_buf,
                    &cur_s_buf,
                    &mut hot_f,
                ) {
                    br_t = nt;
                    cur_t_buf[..ns].copy_from_slice(&tmp_t_buf[..ns]);
                    if br_t <= min_candidate_rate {
                        lock_t = true;
                    }
                } else {
                    lock_t = true;
                }
            } else if score_s >= score_r && !lock_s {
                let ns_r = br_s - 1;
                if try_vec3_rate_hot(
                    &scale_preps[ss],
                    ns_r,
                    true,
                    has_uniform_scale,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    stage1_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_s_buf,
                    &mut tmp_s_buf,
                    &cur_r_buf,
                    &cur_t_buf,
                    &mut hot_f,
                ) {
                    br_s = ns_r;
                    cur_s_buf[..ns].copy_from_slice(&tmp_s_buf[..ns]);
                    if br_s <= min_candidate_rate {
                        lock_s = true;
                    }
                } else {
                    lock_s = true;
                }
            } else {
                let nr = br_r - 1;
                if try_rot_rate_hot(
                    &rot_preps[rs],
                    nr,
                    seg.rot_dropped_comp[rs],
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    stage1_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_r_buf,
                    &mut tmp_r_buf,
                    &cur_t_buf,
                    &cur_s_buf,
                    &mut hot_f,
                ) {
                    br_r = nr;
                    cur_r_buf[..ns].copy_from_slice(&tmp_r_buf[..ns]);
                    if br_r <= min_candidate_rate {
                        lock_r = true;
                    }
                } else {
                    lock_r = true;
                }
            }
        }

        if rs != usize::MAX {
            seg.rot_rates[rs] = br_r;
        }
        if ts != usize::MAX {
            seg.trans_rates[ts] = br_t;
        }
        if ss != usize::MAX {
            seg.scale_rates[ss] = br_s;
        }
        if br_r < K_HIGHEST_BIT_RATE || br_t < K_HIGHEST_BIT_RATE || br_s < K_HIGHEST_BIT_RATE {
            commit_subtree_prenorm(
                bone,
                ns,
                n,
                descs,
                has_scale,
                &mut cur_local,
                &mut cur_obj,
                desc_list,
                &cur_r_buf,
                &cur_t_buf,
                &cur_s_buf,
            );
        }
    }

    // Stage 2: Fast locked-channel root-to-leaf polish at full `100% max_allowed_sq`
    for bone in 0..n {
        let rs = bone_rot_slot[bone];
        let ts = bone_trans_slot[bone];
        let ss = bone_scale_slot[bone];
        if rs == usize::MAX && ts == usize::MAX && ss == usize::MAX {
            continue;
        }
        let mut br_r = if rs == usize::MAX {
            K_HIGHEST_BIT_RATE
        } else {
            seg.rot_rates[rs]
        };
        let mut br_t = if ts == usize::MAX {
            K_HIGHEST_BIT_RATE
        } else {
            seg.trans_rates[ts]
        };
        let mut br_s = if ss == usize::MAX {
            K_HIGHEST_BIT_RATE
        } else {
            seg.scale_rates[ss]
        };
        let mut lock_r = rs == usize::MAX || br_r <= min_candidate_rate;
        let mut lock_t = ts == usize::MAX || br_t <= min_candidate_rate;
        let mut lock_s = ss == usize::MAX || br_s <= min_candidate_rate;
        if lock_r && lock_t && lock_s {
            continue;
        }

        for ls in 0..ns {
            let l_raw = raw_local[ls * n + bone];
            raw_r_buf[ls] = l_raw.rotation;
            raw_t_buf[ls] = l_raw.translation;
            raw_s_buf[ls] = l_raw.scale;
            let l_cur = cur_local[ls * n + bone];
            cur_r_buf[ls] = l_cur.rotation;
            cur_t_buf[ls] = l_cur.translation;
            cur_s_buf[ls] = l_cur.scale;
        }

        let desc_list = &descendants[bone];
        let mut hot_f = 0_usize;
        let mut changed = false;

        if min_candidate_rate == 0 {
            if !lock_t
                && br_t <= 3
                && try_vec3_rate_hot(
                    &trans_preps[ts],
                    0,
                    false,
                    false,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    max_allowed_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_t_buf,
                    &mut tmp_t_buf,
                    &cur_r_buf,
                    &cur_s_buf,
                    &mut hot_f,
                )
            {
                br_t = 0;
                cur_t_buf[..ns].copy_from_slice(&tmp_t_buf[..ns]);
                lock_t = true;
                changed = true;
            }
            if !lock_s
                && br_s <= 3
                && try_vec3_rate_hot(
                    &scale_preps[ss],
                    0,
                    true,
                    has_uniform_scale,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    max_allowed_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_s_buf,
                    &mut tmp_s_buf,
                    &cur_r_buf,
                    &cur_t_buf,
                    &mut hot_f,
                )
            {
                br_s = 0;
                cur_s_buf[..ns].copy_from_slice(&tmp_s_buf[..ns]);
                lock_s = true;
                changed = true;
            }
            if !lock_r
                && br_r <= 3
                && try_rot_rate_hot(
                    &rot_preps[rs],
                    0,
                    seg.rot_dropped_comp[rs],
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    max_allowed_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_r_buf,
                    &mut tmp_r_buf,
                    &cur_t_buf,
                    &cur_s_buf,
                    &mut hot_f,
                )
            {
                br_r = 0;
                cur_r_buf[..ns].copy_from_slice(&tmp_r_buf[..ns]);
                lock_r = true;
                changed = true;
            }
        }

        while !(lock_r && lock_t && lock_s) {
            let score_r = if lock_r {
                0
            } else {
                (rate_bits_per_sample(br_r, 3) - rate_bits_per_sample(br_r - 1, 3)) * 64
                    + (br_r as usize) * 2
            };
            let score_t = if lock_t {
                0
            } else {
                (rate_bits_per_sample(br_t, 3) - rate_bits_per_sample(br_t - 1, 3)) * 64
                    + (br_t as usize) * 2
                    + 1
            };
            let score_s = if lock_s {
                0
            } else {
                (rate_bits_per_sample(br_s, scale_lanes)
                    - rate_bits_per_sample(br_s - 1, scale_lanes))
                    * 64
                    + (br_s as usize) * 2
                    + 1
            };
            if score_t >= score_r && score_t >= score_s && !lock_t {
                let nt = br_t - 1;
                if try_vec3_rate_hot(
                    &trans_preps[ts],
                    nt,
                    false,
                    false,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    max_allowed_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_t_buf,
                    &mut tmp_t_buf,
                    &cur_r_buf,
                    &cur_s_buf,
                    &mut hot_f,
                ) {
                    br_t = nt;
                    cur_t_buf[..ns].copy_from_slice(&tmp_t_buf[..ns]);
                    changed = true;
                    if br_t <= min_candidate_rate {
                        lock_t = true;
                    }
                } else {
                    lock_t = true;
                }
            } else if score_s >= score_r && !lock_s {
                let ns_r = br_s - 1;
                if try_vec3_rate_hot(
                    &scale_preps[ss],
                    ns_r,
                    true,
                    has_uniform_scale,
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    max_allowed_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_s_buf,
                    &mut tmp_s_buf,
                    &cur_r_buf,
                    &cur_t_buf,
                    &mut hot_f,
                ) {
                    br_s = ns_r;
                    cur_s_buf[..ns].copy_from_slice(&tmp_s_buf[..ns]);
                    changed = true;
                    if br_s <= min_candidate_rate {
                        lock_s = true;
                    }
                } else {
                    lock_s = true;
                }
            } else {
                let nr = br_r - 1;
                if try_rot_rate_hot(
                    &rot_preps[rs],
                    nr,
                    seg.rot_dropped_comp[rs],
                    bone,
                    ns,
                    n,
                    descs,
                    has_scale,
                    max_allowed_sq,
                    &raw_pts,
                    &cur_local,
                    &cur_obj,
                    &mut cand_obj,
                    desc_list,
                    &raw_r_buf,
                    &mut tmp_r_buf,
                    &cur_t_buf,
                    &cur_s_buf,
                    &mut hot_f,
                ) {
                    br_r = nr;
                    cur_r_buf[..ns].copy_from_slice(&tmp_r_buf[..ns]);
                    changed = true;
                    if br_r <= min_candidate_rate {
                        lock_r = true;
                    }
                } else {
                    lock_r = true;
                }
            }
        }

        if changed {
            if rs != usize::MAX {
                seg.rot_rates[rs] = br_r;
            }
            if ts != usize::MAX {
                seg.trans_rates[ts] = br_t;
            }
            if ss != usize::MAX {
                seg.scale_rates[ss] = br_s;
            }
            commit_subtree_prenorm(
                bone,
                ns,
                n,
                descs,
                has_scale,
                &mut cur_local,
                &mut cur_obj,
                desc_list,
                &cur_r_buf,
                &cur_t_buf,
                &cur_s_buf,
            );
        }
    }

    // Write back 16-bit constant segment ranges for any channel that converged to `br == 0`
    if has_seg_range {
        for (ar_i, &br) in seg.rot_rates.iter().enumerate() {
            if br == 0 {
                if let Some(sr) = rot_const_sr[ar_i] {
                    seg.rot_seg_range[ar_i] = sr;
                }
            }
        }
        for (at_i, &br) in seg.trans_rates.iter().enumerate() {
            if br == 0 {
                if let Some(sr) = trans_const_sr[at_i] {
                    seg.trans_seg_range[at_i] = sr;
                }
            }
        }
        for (as_i, &br) in seg.scale_rates.iter().enumerate() {
            if br == 0 {
                if let Some(enc16) = scale_const_sr[as_i] {
                    if has_uniform_scale {
                        seg.scale_seg_range[as_i] = [enc16[0], 0, 0, enc16[1], 0, 0];
                    } else {
                        seg.scale_seg_range[as_i] = enc16;
                    }
                }
            }
        }
    }
}

fn simulate_quant_3lane(
    val: [f32; 3],
    br: u8,
    cmin: [f32; 3],
    cext: [f32; 3],
    sr: Option<[u8; 6]>,
) -> [f32; 3] {
    if br == 0 {
        let s = sr.unwrap_or([0; 6]);
        let q0 = (u32::from(s[0]) << 8) | u32::from(s[1]);
        let q1 = (u32::from(s[2]) << 8) | u32::from(s[3]);
        let q2 = (u32::from(s[4]) << 8) | u32::from(s[5]);
        #[allow(clippy::cast_precision_loss)]
        return [
            (((q0 as f32) / 65535.0) * cext[0]) + cmin[0],
            (((q1 as f32) / 65535.0) * cext[1]) + cmin[1],
            (((q2 as f32) / 65535.0) * cext[2]) + cmin[2],
        ];
    }
    if br >= K_HIGHEST_BIT_RATE {
        return val;
    }
    let nb = K_BIT_RATE_NUM_BITS[br as usize];
    let mut out = [0.0_f32; 3];
    for k in 0..3 {
        let mut norm = if cext[k] > 1.0e-12 {
            ((val[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if let Some(s) = sr {
            let sm = f32::from(s[k]) / 255.0;
            let se = f32::from(s[k + 3]) / 255.0;
            let seg_norm = if se > 1.0e-12 {
                ((norm - sm) / se).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = pack_scalar_unsigned(seg_norm, nb);
            norm = (unpack_scalar_unsigned(q, nb) * se) + sm;
        } else {
            let q = pack_scalar_unsigned(norm, nb);
            norm = unpack_scalar_unsigned(q, nb);
        }
        out[k] = (norm * cext[k]) + cmin[k];
    }
    out
}

fn classify_segment_keyframes(
    tracks: &TrackArrayTransformf,
    settings: &CompressionSettings,
    seg: &mut SegmentWork,
    has_scale: bool,
    split_database: bool,
    descs: &[TrackDescTransformf],
) {
    let thresh = if settings.keyframe_stripping_threshold > 0.0 {
        settings.keyframe_stripping_threshold
    } else {
        descs
            .iter()
            .map(|d| d.precision * 2.0)
            .fold(0.0002_f32, f32::min)
    };

    // Score each interior frame `1..num_samples-1` by midpoint interpolation error
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(seg.num_samples.saturating_sub(2));
    let mut interp_pose = vec![Vqv::IDENTITY; descs.len()];
    for k in 1..(seg.num_samples - 1) {
        let p_prev = tracks.pose_at(seg.start_sample + k - 1);
        let p_curr = tracks.pose_at(seg.start_sample + k);
        let p_next = tracks.pose_at(seg.start_sample + k + 1);
        for b in 0..descs.len() {
            let rot =
                crate::decompress::nlerp_shortest_det(p_prev[b].rotation, p_next[b].rotation, 0.5);
            let tr = Vec3::from(p_prev[b].translation).lerp(Vec3::from(p_next[b].translation), 0.5);
            let sc = Vec3::from(p_prev[b].scale).lerp(Vec3::from(p_next[b].scale), 0.5);
            interp_pose[b] = Vqv::new(tr, rot, sc);
        }
        let err =
            ShellTransformMetric::max_pose_shell_error(p_curr, &interp_pose, descs, has_scale);
        scored.push((k, err));
    }

    if split_database {
        // Sort interior frames by descending importance error:
        // Top half stay in Tier 0; middle quarter go to Medium tier; lowest quarter go to Low tier
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut t0 = (1_u32 << 31) | (1_u32 << (31 - (seg.num_samples - 1)));
        let mut med = 0_u32;
        let mut low = 0_u32;
        let total = scored.len();
        for (rank, &(k, err)) in scored.iter().enumerate() {
            let bit = 1_u32 << (31 - k);
            if settings.strip_keyframes && err <= thresh {
                continue;
            }
            if rank * 2 < total {
                t0 |= bit;
            } else if rank * 4 < total * 3 {
                med |= bit;
            } else {
                low |= bit;
            }
        }
        seg.tier0_mask = t0;
        seg.med_mask = med;
        seg.low_mask = low;
    } else if settings.strip_keyframes {
        // Greedily strip non-adjacent odd interior keyframes whose midpoint error <= thresh
        let mut mask = seg.tier0_mask;
        for &(k, err) in &scored {
            if k % 2 == 1 && err <= thresh {
                mask &= !(1_u32 << (31 - k));
            }
        }
        seg.tier0_mask = mask;
    }
}

#[allow(clippy::too_many_arguments)]
fn segment_pose_bit_sizes(
    seg: &SegmentWork,
    has_scale: bool,
    has_uniform_scale: bool,
    rot_fmt: RotationFormat8,
    trans_fmt: VectorFormat8,
    scale_fmt: VectorFormat8,
    num_anim_r: usize,
    num_anim_t: usize,
    num_anim_s: usize,
) -> (usize, usize, usize) {
    let rot_bits = match rot_fmt {
        RotationFormat8::QuatfFull => num_anim_r * 128,
        RotationFormat8::QuatfDropWFull | RotationFormat8::QuatfDropLargestFull => num_anim_r * 96,
        RotationFormat8::QuatfDropWVariable | RotationFormat8::QuatfDropLargestVariable => seg
            .rot_rates
            .iter()
            .map(|&br| usize::from(K_BIT_RATE_NUM_BITS[br as usize]) * 3)
            .sum(),
    };
    let trans_bits = match trans_fmt {
        VectorFormat8::Vector3fFull => num_anim_t * 96,
        VectorFormat8::Vector3fVariable => seg
            .trans_rates
            .iter()
            .map(|&br| usize::from(K_BIT_RATE_NUM_BITS[br as usize]) * 3)
            .sum(),
    };
    let scale_lanes = if has_uniform_scale { 1 } else { 3 };
    let scale_bits = if has_scale {
        match scale_fmt {
            VectorFormat8::Vector3fFull => num_anim_s * 32 * scale_lanes,
            VectorFormat8::Vector3fVariable => seg
                .scale_rates
                .iter()
                .map(|&br| usize::from(K_BIT_RATE_NUM_BITS[br as usize]) * scale_lanes)
                .sum(),
        }
    } else {
        0
    };
    (rot_bits, trans_bits, scale_bits)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn encode_segment_sample_subset(
    tracks: &TrackArrayTransformf,
    seg: &SegmentWork,
    sample_mask: u32,
    pose_bits: usize,
    has_scale: bool,
    has_uniform_scale: bool,
    rot_fmt: RotationFormat8,
    trans_fmt: VectorFormat8,
    scale_fmt: VectorFormat8,
    has_seg_range: bool,
    anim_rot_bones: &[usize],
    anim_trans_bones: &[usize],
    anim_scale_bones: &[usize],
    clip_r_min: &[[f32; 3]],
    clip_r_ext: &[[f32; 3]],
    clip_t_min: &[[f32; 3]],
    clip_t_ext: &[[f32; 3]],
    clip_s_min: &[[f32; 3]],
    clip_s_ext: &[[f32; 3]],
) -> Vec<u8> {
    let active_samples = sample_mask.count_ones() as usize;
    let total_bits = active_samples * pose_bits;
    let raw_bytes = total_bits.div_ceil(8);
    let aligned_bytes = align_to(raw_bytes, 4).unwrap_or(raw_bytes);
    let mut stream = vec![0_u8; aligned_bytes];
    let mut bo = 0_usize;

    for ls in 0..seg.num_samples {
        if (sample_mask & (1_u32 << (31 - ls))) == 0 {
            continue;
        }
        let pose = tracks.pose_at(seg.start_sample + ls);

        // 1. All animated rotations
        for (ar_i, &bone) in anim_rot_bones.iter().enumerate() {
            let q = safe_unit_quat(pose[bone].rotation);
            match rot_fmt {
                RotationFormat8::QuatfFull => {
                    for lane in q.to_array() {
                        write_raw_f32_be(&mut stream, bo, lane);
                        bo += 32;
                    }
                }
                RotationFormat8::QuatfDropWFull => {
                    let qp = q.ensure_positive_w();
                    for lane in [qp.x, qp.y, qp.z] {
                        write_raw_f32_be(&mut stream, bo, lane);
                        bo += 32;
                    }
                }
                RotationFormat8::QuatfDropLargestFull => {
                    for word in pack_quat_drop_largest_words(q) {
                        write_raw_f32_be(&mut stream, bo, f32::from_bits(word));
                        bo += 32;
                    }
                }
                RotationFormat8::QuatfDropWVariable | RotationFormat8::QuatfDropLargestVariable => {
                    let br = seg.rot_rates[ar_i];
                    let sr = if has_seg_range {
                        Some(seg.rot_seg_range[ar_i])
                    } else {
                        None
                    };
                    bo = pack_variable_3lane(
                        &mut stream,
                        bo,
                        seg.rot_kept[ar_i][ls],
                        br,
                        clip_r_min[ar_i],
                        clip_r_ext[ar_i],
                        sr,
                    );
                }
            }
        }

        // 2. All animated translations
        for (at_i, &bone) in anim_trans_bones.iter().enumerate() {
            let tr = Vec3::from(pose[bone].translation).to_array();
            match trans_fmt {
                VectorFormat8::Vector3fFull => {
                    for lane in tr {
                        write_raw_f32_be(&mut stream, bo, lane);
                        bo += 32;
                    }
                }
                VectorFormat8::Vector3fVariable => {
                    let sr = if has_seg_range {
                        Some(seg.trans_seg_range[at_i])
                    } else {
                        None
                    };
                    bo = pack_variable_3lane(
                        &mut stream,
                        bo,
                        tr,
                        seg.trans_rates[at_i],
                        clip_t_min[at_i],
                        clip_t_ext[at_i],
                        sr,
                    );
                }
            }
        }

        // 3. All animated scales
        if has_scale {
            for (as_i, &bone) in anim_scale_bones.iter().enumerate() {
                let sc = Vec3::from(pose[bone].scale).to_array();
                match scale_fmt {
                    VectorFormat8::Vector3fFull => {
                        if has_uniform_scale {
                            write_raw_f32_be(&mut stream, bo, sc[0]);
                            bo += 32;
                        } else {
                            for lane in sc {
                                write_raw_f32_be(&mut stream, bo, lane);
                                bo += 32;
                            }
                        }
                    }
                    VectorFormat8::Vector3fVariable => {
                        let br = seg.scale_rates[as_i];
                        if has_uniform_scale {
                            if br == 0 {
                                // 0 bits in animated stream
                            } else if br >= K_HIGHEST_BIT_RATE {
                                write_raw_f32_be(&mut stream, bo, sc[0]);
                                bo += 32;
                            } else {
                                let nb = K_BIT_RATE_NUM_BITS[br as usize];
                                let mut norm = if clip_s_ext[as_i][0] > 1.0e-12 {
                                    ((sc[0] - clip_s_min[as_i][0]) / clip_s_ext[as_i][0])
                                        .clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                if has_seg_range {
                                    let sr = seg.scale_seg_range[as_i];
                                    let sm = f32::from(sr[0]) / 255.0;
                                    let se = f32::from(sr[3]) / 255.0;
                                    norm = if se > 1.0e-12 {
                                        ((norm - sm) / se).clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    };
                                }
                                let q = pack_scalar_unsigned(norm, nb);
                                write_bits_be_u32(&mut stream, bo, q, nb);
                                bo += usize::from(nb);
                            }
                        } else {
                            let sr = if has_seg_range {
                                Some(seg.scale_seg_range[as_i])
                            } else {
                                None
                            };
                            bo = pack_variable_3lane(
                                &mut stream,
                                bo,
                                sc,
                                br,
                                clip_s_min[as_i],
                                clip_s_ext[as_i],
                                sr,
                            );
                        }
                    }
                }
            }
        }
    }
    debug_assert_eq!(bo, total_bits);
    stream
}

fn pack_variable_3lane(
    stream: &mut [u8],
    mut bo: usize,
    val: [f32; 3],
    br: u8,
    cmin: [f32; 3],
    cext: [f32; 3],
    sr: Option<[u8; 6]>,
) -> usize {
    if br == 0 {
        return bo;
    }
    if br >= K_HIGHEST_BIT_RATE {
        for lane in val {
            write_raw_f32_be(stream, bo, lane);
            bo += 32;
        }
        return bo;
    }
    let nb = K_BIT_RATE_NUM_BITS[br as usize];
    for k in 0..3 {
        let mut norm = if cext[k] > 1.0e-12 {
            ((val[k] - cmin[k]) / cext[k]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if let Some(s) = sr {
            let sm = f32::from(s[k]) / 255.0;
            let se = f32::from(s[k + 3]) / 255.0;
            norm = if se > 1.0e-12 {
                ((norm - sm) / se).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        let q = pack_scalar_unsigned(norm, nb);
        write_bits_be_u32(stream, bo, q, nb);
        bo += usize::from(nb);
    }
    bo
}

fn write_packed_sub_track_types(out: &mut Vec<u8>, types: &[u8]) {
    for chunk in types.chunks(16) {
        let mut word = 0_u32;
        for (j, &t) in chunk.iter().enumerate() {
            word |= u32::from(t & 0x03) << ((15 - j) * 2);
        }
        push_u32_le(out, word);
    }
}

fn write_constant_rotations(out: &mut Vec<u8>, rots: &[Quat], rot_fmt: RotationFormat8) {
    if rot_fmt == RotationFormat8::QuatfFull {
        for q in rots {
            let qn = mulga::QuatExt::normalize_deterministic(*q);
            for lane in qn.to_array() {
                push_f32_le(out, lane);
            }
        }
    } else {
        for group in rots.chunks(4) {
            let words: Vec<[u32; 3]> = group
                .iter()
                .map(|&q| {
                    if rot_fmt.is_drop_largest() {
                        pack_quat_drop_largest_words(q)
                    } else {
                        pack_quat_drop_w_words(q)
                    }
                })
                .collect();
            for lane in 0..3 {
                for w in &words {
                    push_u32_le(out, w[lane]);
                }
            }
        }
    }
}

fn write_clip_rot_ranges_soa(out: &mut Vec<u8>, mins: &[[f32; 3]], exts: &[[f32; 3]]) {
    let n = mins.len();
    let mut base = 0_usize;
    while base < n {
        let g = (n - base).min(4);
        let m_slice = &mins[base..base + g];
        let e_slice = &exts[base..base + g];
        for lane in 0..3 {
            for item in m_slice {
                push_f32_le(out, item[lane]);
            }
        }
        for lane in 0..3 {
            for item in e_slice {
                push_f32_le(out, item[lane]);
            }
        }
        base += g;
    }
}

fn serialize_database(
    clip_hash: u32,
    num_segs: usize,
    tiers: &[Vec<(u32, Vec<u8>)>; 2],
) -> Vec<u8> {
    // body[0..24] -> buffer[8..32]:
    // tag(4), ver(2), flags(2), clip_hash(4), num_segs(4), med_off(4), low_off(4)
    let mut body = vec![0_u8; 24];
    body[0..4].copy_from_slice(&(BufferTag32::CompressedDatabase as u32).to_le_bytes());
    body[4..6].copy_from_slice(&(CompressedTracksVersion16::LATEST as u16).to_le_bytes());
    body[6..8].copy_from_slice(&1_u16.to_le_bytes());
    body[8..12].copy_from_slice(&clip_hash.to_le_bytes());
    #[allow(clippy::cast_possible_truncation)]
    body[12..16].copy_from_slice(&(num_segs as u32).to_le_bytes());

    let mut tier_buf_offsets = [0_u32; 2];
    for tier in 0..2 {
        let has_any = tiers[tier].iter().any(|(m, _)| *m != 0);
        if !has_any {
            continue;
        }
        pad_to_align(&mut body, 0, 4);
        let table_body_start = body.len();
        #[allow(clippy::cast_possible_truncation)]
        {
            tier_buf_offsets[tier] = (8 + table_body_start) as u32;
        }
        body.resize(table_body_start + num_segs * 8, 0);
        for (s_idx, (mask, stream)) in tiers[tier].iter().enumerate() {
            pad_to_align(&mut body, 0, 4);
            #[allow(clippy::cast_possible_truncation)]
            let stream_buf_off = (8 + body.len()) as u32;
            body.extend_from_slice(stream);
            let entry_pos = table_body_start + s_idx * 8;
            body[entry_pos..entry_pos + 4].copy_from_slice(&mask.to_le_bytes());
            body[entry_pos + 4..entry_pos + 8].copy_from_slice(&stream_buf_off.to_le_bytes());
        }
    }
    body[16..20].copy_from_slice(&tier_buf_offsets[0].to_le_bytes());
    body[20..24].copy_from_slice(&tier_buf_offsets[1].to_le_bytes());
    seal_raw_buffer(&body)
}
