//! Zero-allocation `#![no_std]` ACL v2.2.0 binary views (`CompressedTracksView`,
//! `CompressedDatabaseView`), [`TrackWriter`] trait, and [`DecompressionContext`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::fn_params_excessive_bools,
    clippy::if_not_else,
    clippy::inline_always,
    clippy::similar_names,
    clippy::type_complexity,
    clippy::needless_bitwise_bool,
    clippy::nonminimal_bool
)]

use glam::Mat4;
use glam::{Quat, Vec3, Vec4};
use mulga::{quat_from_positive_w, Vq, Vqs, Vqv};
use wide::{f32x4, i32x4, u32x4, u8x16};

use crate::bitstream::{
    align_to, decode_dropped_component, fnv1a_32, quat_restore_dropped, read_bits_be_u32,
    read_f32_le, read_raw_f32_be, read_u16_le, read_u32_le, segment_format_bits_to_num_bits,
    unpack_quat_constant_words, unpack_scalar_unsigned, K_BIT_RATE_NUM_BITS,
};
use crate::types::{
    AlgorithmType8, BufferTag32, CompressedTracksVersion16, GidgeeError, RotationFormat8,
    SampleLoopingPolicy, SampleRoundingPolicy, TrackCategory8, TrackType8, VectorFormat8,
};

const TTH_OFF: usize = 32;
const STH_OFF: usize = 32;

#[derive(Copy, Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
struct TransformHeaderCache {
    num_segs: u32,
    num_anim_var: u32,
    num_anim_r: u32,
    num_anim_t: u32,
    num_anim_s: u32,
    num_const_r: u32,
    num_const_t: u32,
    num_const_s: u32,
    seg_hdr_off: u32,
    sub_types_off: u32,
    const_off: u32,
    clip_range_off: u32,
    const_t_base: u32,
    const_s_base: u32,
    clip_t_base: u32,
    clip_s_base: u32,
    rot_fmt: RotationFormat8,
    trans_fmt: VectorFormat8,
    scale_fmt: VectorFormat8,
    sub_tracks_verified: bool,
    seg_fmts_verified: bool,
    all_anim_r: bool,
    all_anim_t: bool,
    rot_ranges_safe: bool,
    trans_ranges_safe: bool,
    scale_ranges_safe: bool,
    consts_verified: bool,
}

impl TransformHeaderCache {
    const EMPTY: Self = Self {
        num_segs: 0,
        num_anim_var: 0,
        num_anim_r: 0,
        num_anim_t: 0,
        num_anim_s: 0,
        num_const_r: 0,
        num_const_t: 0,
        num_const_s: 0,
        seg_hdr_off: 0,
        sub_types_off: 0,
        const_off: 0,
        clip_range_off: 0,
        const_t_base: 0,
        const_s_base: 0,
        clip_t_base: 0,
        clip_s_base: 0,
        rot_fmt: RotationFormat8::QuatfFull,
        trans_fmt: VectorFormat8::Vector3fFull,
        scale_fmt: VectorFormat8::Vector3fFull,
        sub_tracks_verified: false,
        seg_fmts_verified: false,
        all_anim_r: false,
        all_anim_t: false,
        rot_ranges_safe: false,
        trans_ranges_safe: false,
        scale_ranges_safe: false,
        consts_verified: false,
    };
}

#[derive(Copy, Clone, Debug)]
struct ScalarHeaderCache {
    bits_per_frame: u32,
    meta_off: u32,
    const_off: u32,
    range_off: u32,
    anim_off: u32,
    all_simple_var: bool,
}

impl ScalarHeaderCache {
    const EMPTY: Self = Self {
        bits_per_frame: 0,
        meta_off: 0,
        const_off: 0,
        range_off: 0,
        anim_off: 0,
        all_simple_var: false,
    };
}

#[cfg_attr(kani, allow(dead_code))]
#[inline]
fn floats_all_safe_bounded(bytes: &[u8]) -> bool {
    let (chunks, rem) = bytes.as_chunks::<4>();
    for &ch in chunks {
        let bits = u32::from_le_bytes(ch);
        if (bits & 0x7F80_0000) >= 0x5E80_0000 {
            return false;
        }
    }
    rem.is_empty()
}

#[cfg_attr(kani, allow(dead_code))]
#[inline]
fn verify_sub_track_group_exact(
    data: &[u8],
    base_off: usize,
    words_per_group: usize,
    num_tracks: usize,
    expected_const: u32,
    expected_anim: u32,
) -> bool {
    let Some(bytes) = data.get(base_off..base_off + words_per_group * 4) else {
        return false;
    };
    let tail_lanes = num_tracks & 15;
    let pad_mask: u32 = if tail_lanes == 0 {
        0
    } else {
        0xFFFF_FFFF_u32 >> (tail_lanes * 2)
    };
    let mut got_c = 0_u32;
    let mut got_a = 0_u32;
    for w_i in 0..words_per_group {
        let off = w_i * 4;
        let w = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        if (w & (w >> 1) & 0x5555_5555) != 0 {
            return false;
        }
        if w_i + 1 == words_per_group && (w & pad_mask) != 0 {
            return false;
        }
        got_c += (w & 0x5555_5555).count_ones();
        got_a += (w & 0xAAAA_AAAA).count_ones();
    }
    got_c == expected_const && got_a == expected_anim
}

const TV_SUB_TRACKS_VERIFIED: u16 = 1 << 0;
const TV_SEG_STARTS_VERIFIED: u16 = 1 << 1;
const TV_SEG_FMTS_VERIFIED: u16 = 1 << 2;
const TV_ALL_ANIM_R: u16 = 1 << 3;
const TV_ALL_ANIM_T: u16 = 1 << 4;
const TV_ROT_RANGES_SAFE: u16 = 1 << 5;
const TV_TRANS_RANGES_SAFE: u16 = 1 << 6;
const TV_SCALE_RANGES_SAFE: u16 = 1 << 7;
const TV_CONSTS_VERIFIED: u16 = 1 << 8;
const TV_ALL_SIMPLE_VAR: u16 = 1 << 9;

/// Borrowed, validated zero-copy view over an ACL v2.x `compressed_tracks` binary buffer (`0xac11ac11`).
#[must_use]
#[derive(Copy, Clone, Debug)]
pub struct CompressedTracksView<'a> {
    bytes: &'a [u8],
    version: CompressedTracksVersion16,
    flags: u16,
    track_type: TrackType8,
    rot_fmt: RotationFormat8,
    trans_fmt: VectorFormat8,
    scale_fmt: VectorFormat8,
}

const _: () = assert!(core::mem::size_of::<CompressedTracksView<'static>>() <= 24);

impl<'a> CompressedTracksView<'a> {
    /// Validates and wraps an ACL `compressed_tracks` byte slice (`0xac11ac11`).
    ///
    /// # Errors
    /// Returns [`GidgeeError`] if the buffer is truncated, has a bad magic tag or unsupported
    /// version, fails `fnv1a_32` verification when `check_hash` is `true`, or has out-of-bounds
    /// internal header offsets.
    #[inline]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn from_bytes(bytes: &'a [u8], check_hash: bool) -> Result<Self, GidgeeError> {
        let Some(hdr32) = bytes.get(..32).and_then(|b| <&[u8; 32]>::try_from(b).ok()) else {
            return Err(GidgeeError::BufferTooSmall {
                actual: bytes.len(),
                minimum: 32,
            });
        };
        let declared_size = u32::from_le_bytes([hdr32[0], hdr32[1], hdr32[2], hdr32[3]]) as usize;
        let Some(slice) = (declared_size >= 32)
            .then(|| bytes.get(..declared_size))
            .flatten()
        else {
            return Err(GidgeeError::BufferTooSmall {
                actual: bytes.len(),
                minimum: declared_size.max(32),
            });
        };
        let expected_hash = u32::from_le_bytes([hdr32[4], hdr32[5], hdr32[6], hdr32[7]]);
        if check_hash {
            if let Some(payload) = slice.get(8..) {
                let actual_hash = fnv1a_32(payload);
                if actual_hash != expected_hash {
                    return Err(GidgeeError::HashMismatch {
                        expected: expected_hash,
                        actual: actual_hash,
                    });
                }
            }
        }

        let raw_tag = u32::from_le_bytes([hdr32[8], hdr32[9], hdr32[10], hdr32[11]]);
        if BufferTag32::from_u32(raw_tag) != Some(BufferTag32::CompressedTracks) {
            return Err(GidgeeError::InvalidTag(raw_tag));
        }
        let raw_ver = u16::from_le_bytes([hdr32[12], hdr32[13]]);
        let version = CompressedTracksVersion16::from_u16(raw_ver)
            .ok_or(GidgeeError::UnsupportedVersion(raw_ver))?;
        let raw_alg = hdr32[14];
        let _alg = AlgorithmType8::from_u8(raw_alg)
            .ok_or(GidgeeError::CorruptedHeader("unknown algorithm_type8"))?;
        let track_type = TrackType8::from_u8(hdr32[15])
            .ok_or(GidgeeError::CorruptedHeader("unknown track_type8"))?;
        let num_tracks = u32::from_le_bytes([hdr32[16], hdr32[17], hdr32[18], hdr32[19]]);
        let num_samples = u32::from_le_bytes([hdr32[20], hdr32[21], hdr32[22], hdr32[23]]);
        let sample_rate = f32::from_le_bytes([hdr32[24], hdr32[25], hdr32[26], hdr32[27]]);
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(GidgeeError::InvalidSampleRate);
        }
        let misc_packed = u32::from_le_bytes([hdr32[28], hdr32[29], hdr32[30], hdr32[31]]);

        #[cfg_attr(kani, allow(unused_mut))]
        let mut flags = 0_u16;
        let mut rot_fmt = RotationFormat8::QuatfFull;
        let mut trans_fmt = VectorFormat8::Vector3fFull;
        let mut scale_fmt = VectorFormat8::Vector3fFull;

        match track_type.category() {
            TrackCategory8::Transformf => {
                let Some(th) = slice
                    .get(TTH_OFF..TTH_OFF + 52)
                    .and_then(|b| <&[u8; 52]>::try_from(b).ok())
                else {
                    return Err(GidgeeError::BufferTooSmall {
                        actual: slice.len(),
                        minimum: TTH_OFF + 52,
                    });
                };
                scale_fmt = VectorFormat8::from_u8(((misc_packed >> 2) & 1) as u8)
                    .ok_or(GidgeeError::CorruptedHeader("bad scale format"))?;
                trans_fmt = VectorFormat8::from_u8(((misc_packed >> 3) & 1) as u8)
                    .ok_or(GidgeeError::CorruptedHeader("bad trans format"))?;
                rot_fmt = RotationFormat8::from_u8(((misc_packed >> 4) & 0x0F) as u8)
                    .ok_or(GidgeeError::CorruptedHeader("invalid rotation_format8"))?;

                let num_segs = u32::from_le_bytes([th[0], th[1], th[2], th[3]]);
                if num_tracks > 0 && num_samples > 0 && num_segs == 0 {
                    return Err(GidgeeError::CorruptedHeader(
                        "transform clip has 0 segments",
                    ));
                }
                let num_anim_var = u32::from_le_bytes([th[4], th[5], th[6], th[7]]);
                let num_anim_r = u32::from_le_bytes([th[8], th[9], th[10], th[11]]);
                let num_anim_t = u32::from_le_bytes([th[12], th[13], th[14], th[15]]);
                let num_anim_s = u32::from_le_bytes([th[16], th[17], th[18], th[19]]);
                let num_const_r = u32::from_le_bytes([th[20], th[21], th[22], th[23]]);
                let num_const_t = u32::from_le_bytes([th[24], th[25], th[26], th[27]]);
                let num_const_s = u32::from_le_bytes([th[28], th[29], th[30], th[31]]);
                let seg_hdr_rel = u64::from(u32::from_le_bytes([th[36], th[37], th[38], th[39]]));
                let sub_types_rel = u64::from(u32::from_le_bytes([th[40], th[41], th[42], th[43]]));
                let const_rel = u64::from(u32::from_le_bytes([th[44], th[45], th[46], th[47]]));
                let clip_range_rel =
                    u64::from(u32::from_le_bytes([th[48], th[49], th[50], th[51]]));

                let has_scale_hdr = (misc_packed & 1) != 0;
                let has_uniform_scale = track_type == TrackType8::Vqsf;
                let nt64 = u64::from(num_tracks);
                if u64::from(num_anim_r) + u64::from(num_const_r) > nt64
                    || u64::from(num_anim_t) + u64::from(num_const_t) > nt64
                    || u64::from(num_anim_s) + u64::from(num_const_s)
                        > (if has_scale_hdr { nt64 } else { 0 })
                {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds num_tracks",
                    ));
                }
                let expected_anim_var =
                    (if rot_fmt.is_variable() {
                        (u64::from(num_anim_r) + 3) & !3
                    } else {
                        0
                    }) + (if trans_fmt == VectorFormat8::Vector3fVariable {
                        u64::from(num_anim_t)
                    } else {
                        0
                    }) + (if has_scale_hdr && scale_fmt == VectorFormat8::Vector3fVariable {
                        u64::from(num_anim_s)
                    } else {
                        0
                    });
                if u64::from(num_anim_var) != expected_anim_var {
                    return Err(GidgeeError::CorruptedHeader(
                        "num_animated_variable_sub_tracks mismatch",
                    ));
                }

                let has_stripped_hdr =
                    ((misc_packed & (1 << 10)) != 0) || ((misc_packed & (1 << 8)) != 0);
                let seg_hdr_stride = if has_stripped_hdr { 20_u64 } else { 16_u64 };
                let slice_len64 = slice.len() as u64;
                if num_segs > 1 && (TTH_OFF as u64 + 52 + u64::from(num_segs) * 4) > slice_len64 {
                    return Err(GidgeeError::CorruptedHeader(
                        "segment_start_indices out of bounds",
                    ));
                }
                let sub_groups: u64 = if has_scale_hdr { 3 } else { 2 };
                let words_per_group = nt64.div_ceil(16);
                let tth64 = TTH_OFF as u64;
                let seg_hdr_off64 = tth64 + seg_hdr_rel;
                let sub_types_off64 = tth64 + sub_types_rel;
                let const_off64 = tth64 + const_rel;
                let clip_range_off64 = tth64 + clip_range_rel;
                let sub_types_end64 = sub_types_off64 + words_per_group * 4 * sub_groups;
                let seg_hdr_end64 = seg_hdr_off64 + u64::from(num_segs) * seg_hdr_stride;
                let const_r_stride64 = if rot_fmt == RotationFormat8::QuatfFull {
                    16_u64
                } else {
                    12_u64
                };
                let const_t_off64 = const_off64 + u64::from(num_const_r) * const_r_stride64;
                let const_s_off64 = const_t_off64 + u64::from(num_const_t) * 12;
                let const_s_stride64 = if has_uniform_scale { 4_u64 } else { 12_u64 };
                let const_s_end64 = const_s_off64 + u64::from(num_const_s) * const_s_stride64;
                let clip_r_len64 = if rot_fmt.is_variable() {
                    u64::from(num_anim_r) * 24
                } else {
                    0
                };
                let clip_t_off64 = clip_range_off64 + clip_r_len64;
                let clip_t_len64 = if trans_fmt == VectorFormat8::Vector3fVariable {
                    u64::from(num_anim_t) * 24
                } else {
                    0
                };
                let clip_s_off64 = clip_t_off64 + clip_t_len64;
                let clip_s_stride64 = if has_uniform_scale { 8_u64 } else { 24_u64 };
                let clip_s_len64 = if has_scale_hdr && scale_fmt == VectorFormat8::Vector3fVariable
                {
                    u64::from(num_anim_s) * clip_s_stride64
                } else {
                    0
                };
                let clip_s_end64 = clip_s_off64 + clip_s_len64;
                if seg_hdr_end64 > slice_len64
                    || sub_types_end64 > slice_len64
                    || const_s_end64 > slice_len64
                    || clip_s_end64 > slice_len64
                {
                    return Err(GidgeeError::CorruptedHeader(
                        "transform table offset out of bounds",
                    ));
                }

                // Optional fast-path hint pre-scan (`TV_*` bitflags); `flags == 0` always takes
                // the fully bounds-checked path, so skip under Kani to avoid symbolic loop blowup.
                #[cfg(not(kani))]
                #[allow(clippy::cast_possible_truncation)]
                {
                    let nt_usize = num_tracks as usize;
                    let wpg_usize = words_per_group as usize;
                    let st_off_usize = sub_types_off64 as usize;
                    let sub_r_ok = verify_sub_track_group_exact(
                        slice,
                        st_off_usize,
                        wpg_usize,
                        nt_usize,
                        num_const_r,
                        num_anim_r,
                    );
                    let sub_t_ok = sub_r_ok
                        && verify_sub_track_group_exact(
                            slice,
                            st_off_usize + wpg_usize * 4,
                            wpg_usize,
                            nt_usize,
                            num_const_t,
                            num_anim_t,
                        );
                    let sub_s_ok = if has_scale_hdr {
                        sub_t_ok
                            && verify_sub_track_group_exact(
                                slice,
                                st_off_usize + wpg_usize * 8,
                                wpg_usize,
                                nt_usize,
                                num_const_s,
                                num_anim_s,
                            )
                    } else {
                        sub_t_ok
                    };
                    let seg_starts_ok = if num_segs <= 1 {
                        true
                    } else if let Some(sb) =
                        slice.get(TTH_OFF + 52..TTH_OFF + 52 + (num_segs as usize) * 4)
                    {
                        let first = u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                        let mut ok = first == 0;
                        let mut prev = 0_u32;
                        let mut s_i = 1_usize;
                        while ok && s_i < (num_segs as usize) {
                            let o = s_i * 4;
                            let cur = u32::from_le_bytes([sb[o], sb[o + 1], sb[o + 2], sb[o + 3]]);
                            if cur <= prev || cur >= num_samples {
                                ok = false;
                            }
                            prev = cur;
                            s_i += 1;
                        }
                        ok
                    } else {
                        false
                    };
                    let rot_ranges_safe = check_hash
                        && slice
                            .get(
                                clip_range_off64 as usize
                                    ..(clip_range_off64 + clip_r_len64) as usize,
                            )
                            .is_some_and(|b| {
                                let (blk96, rem) = b.as_chunks::<96>();
                                for blk in blk96 {
                                    for off in (0..48).step_by(4) {
                                        let mn = f32::from_le_bytes([
                                            blk[off],
                                            blk[off + 1],
                                            blk[off + 2],
                                            blk[off + 3],
                                        ]);
                                        let ex = f32::from_le_bytes([
                                            blk[off + 48],
                                            blk[off + 49],
                                            blk[off + 50],
                                            blk[off + 51],
                                        ]);
                                        if !(mn.is_finite()
                                            && ex.is_finite()
                                            && ex >= 0.0
                                            && mn >= -1.1
                                            && (mn + ex) <= 1.1)
                                        {
                                            return false;
                                        }
                                    }
                                }
                                rem.is_empty()
                            });
                    let trans_ranges_safe = slice
                        .get(clip_t_off64 as usize..(clip_t_off64 + clip_t_len64) as usize)
                        .is_some_and(floats_all_safe_bounded);
                    let scale_ranges_safe = slice
                        .get(clip_s_off64 as usize..(clip_s_off64 + clip_s_len64) as usize)
                        .is_some_and(floats_all_safe_bounded);
                    let const_ts_safe = slice
                        .get(const_t_off64 as usize..const_s_end64 as usize)
                        .is_some_and(floats_all_safe_bounded);
                    let mut const_r_safe = true;
                    for cr_i in 0..(num_const_r as usize) {
                        if read_const_rotation(
                            slice,
                            const_off64 as usize,
                            cr_i,
                            num_const_r as usize,
                            rot_fmt,
                        )
                        .and_then(ensure_valid_quat)
                        .is_err()
                        {
                            const_r_safe = false;
                            break;
                        }
                    }
                    let consts_verified = const_ts_safe && const_r_safe;
                    let mut seg_fmts_ok = num_segs > 0;
                    if seg_fmts_ok && num_anim_var > 0 {
                        let nav = num_anim_var as usize;
                        let sh_base = seg_hdr_off64 as usize;
                        let sh_stride = seg_hdr_stride as usize;
                        for s_i in 0..(num_segs as usize) {
                            let hp = sh_base + s_i * sh_stride;
                            let Some(hb) = slice.get(hp + 12..hp + 16) else {
                                seg_fmts_ok = false;
                                break;
                            };
                            let sdo = u32::from_le_bytes([hb[0], hb[1], hb[2], hb[3]]) as usize;
                            let Some(fs) = TTH_OFF
                                .checked_add(sdo)
                                .and_then(|fp| slice.get(fp..fp + nav))
                            else {
                                seg_fmts_ok = false;
                                break;
                            };
                            for &fb in fs {
                                let c = fb & 0x1F;
                                if c > 23 && c != 31 {
                                    seg_fmts_ok = false;
                                    break;
                                }
                            }
                            if !seg_fmts_ok {
                                break;
                            }
                        }
                    }

                    if sub_s_ok {
                        flags |= TV_SUB_TRACKS_VERIFIED;
                        if num_anim_r == num_tracks {
                            flags |= TV_ALL_ANIM_R;
                        }
                        if num_anim_t == num_tracks {
                            flags |= TV_ALL_ANIM_T;
                        }
                    }
                    if seg_starts_ok {
                        flags |= TV_SEG_STARTS_VERIFIED;
                    }
                    if seg_fmts_ok {
                        flags |= TV_SEG_FMTS_VERIFIED;
                    }
                    if rot_ranges_safe {
                        flags |= TV_ROT_RANGES_SAFE;
                    }
                    if trans_ranges_safe {
                        flags |= TV_TRANS_RANGES_SAFE;
                    }
                    if scale_ranges_safe {
                        flags |= TV_SCALE_RANGES_SAFE;
                    }
                    if consts_verified {
                        flags |= TV_CONSTS_VERIFIED;
                    }
                }
            }
            TrackCategory8::Scalarf => {
                let Some(sh) = slice
                    .get(STH_OFF..STH_OFF + 20)
                    .and_then(|b| <&[u8; 20]>::try_from(b).ok())
                else {
                    return Err(GidgeeError::BufferTooSmall {
                        actual: slice.len(),
                        minimum: STH_OFF + 20,
                    });
                };
                let bits_per_frame = u32::from_le_bytes([sh[0], sh[1], sh[2], sh[3]]);
                let _ = bits_per_frame;
                let sth64 = STH_OFF as u64;
                let slice_len64 = slice.len() as u64;
                let meta_off64 =
                    sth64 + u64::from(u32::from_le_bytes([sh[4], sh[5], sh[6], sh[7]]));
                let const_off64 =
                    sth64 + u64::from(u32::from_le_bytes([sh[8], sh[9], sh[10], sh[11]]));
                let range_off64 =
                    sth64 + u64::from(u32::from_le_bytes([sh[12], sh[13], sh[14], sh[15]]));
                let anim_off64 =
                    sth64 + u64::from(u32::from_le_bytes([sh[16], sh[17], sh[18], sh[19]]));
                let meta_end64 = meta_off64 + u64::from(num_tracks);
                if meta_end64 > slice_len64
                    || const_off64 > slice_len64
                    || range_off64 > slice_len64
                    || anim_off64 > slice_len64
                {
                    return Err(GidgeeError::CorruptedHeader(
                        "scalar table offset out of bounds",
                    ));
                }
                // Optional fast-path hint pre-scan (`TV_ALL_SIMPLE_VAR`); `flags == 0` is always valid.
                #[cfg(not(kani))]
                #[allow(clippy::cast_possible_truncation)]
                {
                    let ncomp = track_type.scalar_components();
                    let nt_usize = num_tracks as usize;
                    let range_end64 = range_off64 + u64::from(num_tracks) * (8 * ncomp as u64);
                    let mut all_simple = nt_usize > 0 && range_end64 <= slice_len64;
                    if all_simple {
                        if let Some(ms) = slice.get(meta_off64 as usize..meta_end64 as usize) {
                            let mut sum_bits = 0_u64;
                            for &mb in ms {
                                let br = mb & 0x1F;
                                let im = (mb >> 5) & 0x07;
                                if im != 0 || br == 0 || br >= 24 {
                                    all_simple = false;
                                    break;
                                }
                                sum_bits +=
                                    u64::from(K_BIT_RATE_NUM_BITS[br as usize]) * (ncomp as u64);
                            }
                            if sum_bits != u64::from(bits_per_frame) {
                                all_simple = false;
                            }
                        } else {
                            all_simple = false;
                        }
                    }
                    if all_simple {
                        all_simple = slice
                            .get(range_off64 as usize..range_end64 as usize)
                            .is_some_and(floats_all_safe_bounded);
                    }
                    if all_simple {
                        flags |= TV_ALL_SIMPLE_VAR;
                    }
                }
            }
            _ => return Err(GidgeeError::TrackTypeMismatch),
        }

        Ok(Self {
            bytes: slice,
            version,
            flags,
            track_type,
            rot_fmt,
            trans_fmt,
            scale_fmt,
        })
    }

    #[inline(always)]
    const fn u32_hdr(&self, off: usize) -> u32 {
        if off + 4 <= self.bytes.len() {
            u32::from_le_bytes([
                self.bytes[off],
                self.bytes[off + 1],
                self.bytes[off + 2],
                self.bytes[off + 3],
            ])
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) const fn misc_packed(&self) -> u32 {
        self.u32_hdr(28)
    }

    #[inline(always)]
    pub(crate) const fn seg_starts_verified(&self) -> bool {
        (self.flags & TV_SEG_STARTS_VERIFIED) != 0
    }

    #[inline(always)]
    pub(crate) const fn all_simple_var(&self) -> bool {
        (self.flags & TV_ALL_SIMPLE_VAR) != 0
    }

    #[inline(always)]
    fn tth(&self) -> TransformHeaderCache {
        let Some(b) = self
            .bytes
            .get(..84)
            .and_then(|s| <&[u8; 84]>::try_from(s).ok())
        else {
            return TransformHeaderCache::EMPTY;
        };
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let num_segs = u32_at(32);
        let num_anim_var = u32_at(36);
        let num_anim_r = u32_at(40);
        let num_anim_t = u32_at(44);
        let num_anim_s = u32_at(48);
        let num_const_r = u32_at(52);
        let num_const_t = u32_at(56);
        let num_const_s = u32_at(60);
        let tth32 = TTH_OFF as u32;
        let seg_hdr_off = tth32.wrapping_add(u32_at(68));
        let sub_types_off = tth32.wrapping_add(u32_at(72));
        let const_off = tth32.wrapping_add(u32_at(76));
        let clip_range_off = tth32.wrapping_add(u32_at(80));
        let const_r_stride = if self.rot_fmt == RotationFormat8::QuatfFull {
            16_u32
        } else {
            12_u32
        };
        let const_t_base = const_off.wrapping_add(num_const_r.wrapping_mul(const_r_stride));
        let const_s_base = const_t_base.wrapping_add(num_const_t.wrapping_mul(12));
        let clip_r_len = if self.rot_fmt.is_variable() {
            num_anim_r.wrapping_mul(24)
        } else {
            0
        };
        let clip_t_base = clip_range_off.wrapping_add(clip_r_len);
        let clip_t_len = if self.trans_fmt == VectorFormat8::Vector3fVariable {
            num_anim_t.wrapping_mul(24)
        } else {
            0
        };
        let clip_s_base = clip_t_base.wrapping_add(clip_t_len);
        let fl = self.flags;
        TransformHeaderCache {
            num_segs,
            num_anim_var,
            num_anim_r,
            num_anim_t,
            num_anim_s,
            num_const_r,
            num_const_t,
            num_const_s,
            seg_hdr_off,
            sub_types_off,
            const_off,
            clip_range_off,
            const_t_base,
            const_s_base,
            clip_t_base,
            clip_s_base,
            rot_fmt: self.rot_fmt,
            trans_fmt: self.trans_fmt,
            scale_fmt: self.scale_fmt,
            sub_tracks_verified: (fl & TV_SUB_TRACKS_VERIFIED) != 0,
            seg_fmts_verified: (fl & TV_SEG_FMTS_VERIFIED) != 0,
            all_anim_r: (fl & TV_ALL_ANIM_R) != 0,
            all_anim_t: (fl & TV_ALL_ANIM_T) != 0,
            rot_ranges_safe: (fl & TV_ROT_RANGES_SAFE) != 0,
            trans_ranges_safe: (fl & TV_TRANS_RANGES_SAFE) != 0,
            scale_ranges_safe: (fl & TV_SCALE_RANGES_SAFE) != 0,
            consts_verified: (fl & TV_CONSTS_VERIFIED) != 0,
        }
    }

    #[inline(always)]
    fn sth(&self) -> ScalarHeaderCache {
        let Some(b) = self
            .bytes
            .get(..52)
            .and_then(|s| <&[u8; 52]>::try_from(s).ok())
        else {
            return ScalarHeaderCache::EMPTY;
        };
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let sth32 = STH_OFF as u32;
        ScalarHeaderCache {
            bits_per_frame: u32_at(32),
            meta_off: sth32.wrapping_add(u32_at(36)),
            const_off: sth32.wrapping_add(u32_at(40)),
            range_off: sth32.wrapping_add(u32_at(44)),
            anim_off: sth32.wrapping_add(u32_at(48)),
            all_simple_var: (self.flags & TV_ALL_SIMPLE_VAR) != 0,
        }
    }

    /// Raw validated binary slice (`0..size`).
    #[must_use]
    #[inline]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Binary format version (`ACL v2.2.0 = 13`).
    #[inline]
    pub const fn version(&self) -> CompressedTracksVersion16 {
        self.version
    }

    /// Stored [`TrackType8`].
    #[inline]
    pub const fn track_type(&self) -> TrackType8 {
        self.track_type
    }

    /// Number of tracks in the clip.
    #[must_use]
    #[inline]
    pub const fn num_tracks(&self) -> u32 {
        self.u32_hdr(16)
    }

    /// Number of keyframes per track.
    #[must_use]
    #[inline]
    pub const fn num_samples(&self) -> u32 {
        self.u32_hdr(20)
    }

    /// Sample rate in Hz.
    #[must_use]
    #[inline]
    pub const fn sample_rate(&self) -> f32 {
        f32::from_bits(self.u32_hdr(24))
    }

    /// FNV-1a 32-bit payload hash stored in `raw_buffer_header`.
    #[must_use]
    #[inline]
    pub const fn payload_hash(&self) -> u32 {
        self.u32_hdr(4)
    }

    /// Clip duration in seconds under [`SampleLoopingPolicy::AsCompressed`],
    /// matching `acl::compressed_tracks::get_duration`.
    #[must_use]
    #[inline]
    pub fn duration(&self) -> f32 {
        let ns = self.num_samples();
        let wrap = self.version as u16 > CompressedTracksVersion16::V02_00_00 as u16
            && self.is_wrap_optimized();
        let effective_samples = if wrap && ns != 0 {
            ns.saturating_add(1)
        } else {
            ns
        };
        if effective_samples <= 1 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            {
                ((effective_samples - 1) as f32) / self.sample_rate()
            }
        }
    }

    /// Returns `true` if `has_scale` (`misc_packed` bit 0) is set.
    #[must_use]
    #[inline]
    pub const fn has_scale(&self) -> bool {
        (self.misc_packed() & 1) != 0
    }

    /// Default scale scalar (`0.0` or `1.0`) from `misc_packed` bit 1.
    #[must_use]
    #[inline]
    pub const fn default_scale_scalar(&self) -> f32 {
        if ((self.misc_packed() >> 1) & 1) == 0 {
            0.0
        } else {
            1.0
        }
    }

    /// Returns `true` if keyframe stripping or database streaming headers are active.
    #[must_use]
    #[inline]
    pub const fn has_stripped_headers(&self) -> bool {
        let m = self.misc_packed();
        ((m & (1 << 10)) != 0) || ((m & (1 << 8)) != 0)
    }

    /// Returns `true` if `has_database` (`misc_packed` bit 8) is set.
    #[must_use]
    #[inline]
    pub const fn has_database(&self) -> bool {
        (self.misc_packed() & (1 << 8)) != 0
    }

    /// Returns `true` if `is_wrap_optimized` (`misc_packed` bit 30) is set.
    #[must_use]
    #[inline]
    pub const fn is_wrap_optimized(&self) -> bool {
        (self.misc_packed() & (1 << 30)) != 0
    }

    #[inline]
    fn compute_seek_frames(
        &self,
        sample_time: f32,
        rounding_policy: SampleRoundingPolicy,
        looping_policy: SampleLoopingPolicy,
    ) -> (u32, u32, f32) {
        let ns = self.num_samples();
        if ns <= 1 {
            return (0, 0, 0.0);
        }
        let wrap = match looping_policy {
            SampleLoopingPolicy::Clamp => false,
            SampleLoopingPolicy::Wrap => true,
            SampleLoopingPolicy::AsCompressed => {
                self.version as u16 > CompressedTracksVersion16::V02_00_00 as u16
                    && self.is_wrap_optimized()
            }
        };
        let last_sample = ns - 1;
        if ns <= 16_777_216 && sample_time.is_finite() {
            let clamped_t = sample_time.max(0.0_f32);
            #[allow(clippy::cast_precision_loss)]
            let max_idx_f = if wrap { ns as f32 } else { last_sample as f32 };
            let prod = clamped_t * self.sample_rate();
            let s_idx = if prod < max_idx_f { prod } else { max_idx_f };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i0 = s_idx as u32;
            let (idx0, idx1, raw_alpha) = if wrap {
                if i0 >= ns {
                    (0, 0, 0.0_f32)
                } else {
                    let next = if i0 + 1 < ns { i0 + 1 } else { 0 };
                    #[allow(clippy::cast_precision_loss)]
                    let frac = (s_idx - (i0 as f32)).clamp(0.0, 1.0);
                    (i0, next, frac)
                }
            } else if i0 >= last_sample {
                (last_sample, last_sample, 0.0_f32)
            } else {
                #[allow(clippy::cast_precision_loss)]
                let frac = (s_idx - (i0 as f32)).clamp(0.0, 1.0);
                (i0, i0 + 1, frac)
            };
            return (idx0, idx1, rounding_policy.apply(raw_alpha));
        }
        let clamped_time = if sample_time.is_finite() && sample_time > 0.0 {
            f64::from(sample_time)
        } else {
            0.0_f64
        };
        let max_index = if wrap {
            f64::from(ns)
        } else {
            f64::from(last_sample)
        };
        let prod = clamped_time * f64::from(self.sample_rate());
        let sample_index = if prod.is_finite() {
            prod.min(max_index)
        } else {
            max_index
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mut idx0 = sample_index as u32;
        let (idx1, raw_alpha) = if wrap {
            if idx0 >= ns {
                idx0 = 0;
                (0, 0.0_f32)
            } else {
                let next = match idx0.checked_add(1) {
                    Some(n) if n < ns => n,
                    _ => 0,
                };
                #[allow(clippy::cast_possible_truncation)]
                let frac = ((sample_index - f64::from(idx0)) as f32).clamp(0.0, 1.0);
                (next, frac)
            }
        } else if idx0 >= last_sample {
            idx0 = last_sample;
            (last_sample, 0.0_f32)
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let frac = ((sample_index - f64::from(idx0)) as f32).clamp(0.0, 1.0);
            (idx0.saturating_add(1), frac)
        };
        (idx0, idx1, rounding_policy.apply(raw_alpha))
    }

    /// Zero-context direct decompression of all tracks at `sample_time` into `writer`.
    ///
    /// Eliminates `DecompressionContext` stack construction for one-shot evaluation and FFI calls.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] if the binary bitstream is malformed.
    #[inline]
    pub fn decompress_at<W: TrackWriter>(
        &self,
        sample_time: f32,
        rounding_policy: SampleRoundingPolicy,
        looping_policy: SampleLoopingPolicy,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        if self.num_tracks() == 0 || self.num_samples() == 0 {
            return Ok(());
        }
        let (frame0, frame1, alpha) =
            self.compute_seek_frames(sample_time, rounding_policy, looping_policy);
        match self.track_type.category() {
            TrackCategory8::Transformf => {
                let tth = self.tth();
                let (f0_ctx, f1_ctx, base_alpha) = resolve_transform_keyframes_raw(
                    self,
                    None,
                    frame0,
                    frame1,
                    alpha,
                    tth.num_segs as usize,
                    tth.seg_hdr_off as usize,
                    tth.num_anim_var as usize,
                    tth.num_anim_s as usize,
                    self.track_type == TrackType8::Vqsf,
                    tth.scale_fmt,
                )?;
                decompress_transform_with_ctx(
                    self,
                    &f0_ctx,
                    &f1_ctx,
                    base_alpha,
                    rounding_policy,
                    writer,
                )
            }
            TrackCategory8::Scalarf => {
                decompress_scalar_frames(self, frame0, frame1, alpha, rounding_policy, None, writer)
            }
            _ => Err(GidgeeError::TrackTypeMismatch),
        }
    }

    /// Zero-context direct decompression of a single track `track_index` at `sample_time` into `writer`.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] if `track_index >= num_tracks` or the binary bitstream is malformed.
    #[inline]
    pub fn decompress_track_at<W: TrackWriter>(
        &self,
        track_index: u32,
        sample_time: f32,
        rounding_policy: SampleRoundingPolicy,
        looping_policy: SampleLoopingPolicy,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let nt = self.num_tracks();
        if track_index >= nt {
            return Err(GidgeeError::TrackIndexOutOfBounds {
                index: track_index,
                num_tracks: nt,
            });
        }
        if self.num_samples() == 0 {
            return Ok(());
        }
        let (frame0, frame1, alpha) =
            self.compute_seek_frames(sample_time, rounding_policy, looping_policy);
        match self.track_type.category() {
            TrackCategory8::Transformf => {
                let tth = self.tth();
                let (f0_ctx, f1_ctx, base_alpha) = resolve_transform_keyframes_raw(
                    self,
                    None,
                    frame0,
                    frame1,
                    alpha,
                    tth.num_segs as usize,
                    tth.seg_hdr_off as usize,
                    tth.num_anim_var as usize,
                    tth.num_anim_s as usize,
                    self.track_type == TrackType8::Vqsf,
                    tth.scale_fmt,
                )?;
                decompress_single_transform_with_ctx(
                    self,
                    track_index as usize,
                    &f0_ctx,
                    &f1_ctx,
                    base_alpha,
                    rounding_policy,
                    writer,
                )
            }
            TrackCategory8::Scalarf => decompress_scalar_frames(
                self,
                frame0,
                frame1,
                alpha,
                rounding_policy,
                Some(track_index as usize),
                writer,
            ),
            _ => Err(GidgeeError::TrackTypeMismatch),
        }
    }
}

/// Borrowed, validated zero-copy view over a `gidgee` / ACL streaming database buffer (`0xac11db01`).
///
/// Layout:
/// - `raw_buffer_header` (`32` bytes: `size: u32`, `hash: u32`, `tag = 0xac11db01`, `version: u16`, `pad: u16`,
///   `clip_hash: u32`, `num_segments: u32`, `tier_offsets: [u32; 2]` for medium/low tiers)
/// - `tier_offsets[tier]`: `[sample_indices: u32, pose_offset: u32]` per segment followed by
///   packed bitstreams for that tier's keyframes.
#[must_use]
#[derive(Copy, Clone, Debug)]
pub struct CompressedDatabaseView<'a> {
    bytes: &'a [u8],
    hydrated_mask: u8,
}

const _: () = assert!(core::mem::size_of::<CompressedDatabaseView<'static>>() <= 24);

impl<'a> CompressedDatabaseView<'a> {
    /// Validates and wraps a `0xac11db01` database buffer with both medium and low tiers active.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] on truncation, invalid tag/version, or hash mismatch.
    pub fn from_bytes(bytes: &'a [u8], check_hash: bool) -> Result<Self, GidgeeError> {
        if bytes.len() < 32 {
            return Err(GidgeeError::BufferTooSmall {
                actual: bytes.len(),
                minimum: 32,
            });
        }
        let size = read_u32_le(bytes, 0)? as usize;
        if size < 32 || bytes.len() < size {
            return Err(GidgeeError::BufferTooSmall {
                actual: bytes.len(),
                minimum: size.max(32),
            });
        }
        let slice = &bytes[..size];
        let expected_hash = read_u32_le(slice, 4)?;
        if check_hash {
            let actual_hash = fnv1a_32(&slice[8..size]);
            if actual_hash != expected_hash {
                return Err(GidgeeError::HashMismatch {
                    expected: expected_hash,
                    actual: actual_hash,
                });
            }
        }
        let tag = read_u32_le(slice, 8)?;
        if BufferTag32::from_u32(tag) != Some(BufferTag32::CompressedDatabase) {
            return Err(GidgeeError::InvalidTag(tag));
        }
        let ver = read_u16_le(slice, 12)?;
        let _ =
            CompressedTracksVersion16::from_u16(ver).ok_or(GidgeeError::UnsupportedVersion(ver))?;
        let med_off = read_u32_le(slice, 24)?;
        let low_off = read_u32_le(slice, 28)?;
        let hydrated_mask = u8::from(med_off != 0) | (u8::from(low_off != 0) << 1);
        Ok(Self {
            bytes: slice,
            hydrated_mask,
        })
    }

    #[inline(always)]
    const fn u32_hdr(&self, off: usize) -> u32 {
        if off + 4 <= self.bytes.len() {
            u32::from_le_bytes([
                self.bytes[off],
                self.bytes[off + 1],
                self.bytes[off + 2],
                self.bytes[off + 3],
            ])
        } else {
            0
        }
    }

    /// Returns a view with selective tier hydration (`medium_loaded`, `low_loaded`) to simulate
    /// progressive streaming at runtime.
    #[inline]
    pub const fn with_active_tiers(mut self, medium_loaded: bool, low_loaded: bool) -> Self {
        let m = medium_loaded && self.u32_hdr(24) != 0;
        let l = low_loaded && self.u32_hdr(28) != 0;
        self.hydrated_mask = (if m { 1 } else { 0 }) | (if l { 2 } else { 0 });
        self
    }

    /// Target clip FNV-1a payload hash bound to this database.
    #[must_use]
    #[inline]
    pub const fn clip_hash(&self) -> u32 {
        self.u32_hdr(16)
    }

    #[inline]
    pub(crate) const fn num_segments(&self) -> u32 {
        self.u32_hdr(20)
    }

    #[inline]
    fn tier_segment_entry_with_off(
        &self,
        tier: usize,
        seg_idx: usize,
    ) -> Result<Option<(u32, usize, &'a [u8])>, GidgeeError> {
        if tier >= 2 || (self.hydrated_mask & (1_u8 << tier)) == 0 {
            return Ok(None);
        }
        let base = self.u32_hdr(24 + tier * 4) as usize;
        let entry_off = base
            .checked_add(
                seg_idx
                    .checked_mul(8)
                    .ok_or(GidgeeError::CorruptedHeader("db seg overflow"))?,
            )
            .ok_or(GidgeeError::CorruptedHeader("db offset overflow"))?;
        let mask = read_u32_le(self.bytes, entry_off)?;
        let data_off = read_u32_le(self.bytes, entry_off + 4)? as usize;
        if mask == 0 {
            return Ok(None);
        }
        let stream = self
            .bytes
            .get(data_off..)
            .ok_or(GidgeeError::CorruptedHeader(
                "db sample stream out of bounds",
            ))?;
        Ok(Some((mask, data_off, stream)))
    }

    fn tier_segment_entry(
        &self,
        tier: usize,
        seg_idx: usize,
    ) -> Result<Option<(u32, &'a [u8])>, GidgeeError> {
        Ok(self
            .tier_segment_entry_with_off(tier, seg_idx)?
            .map(|(m, _, s)| (m, s)))
    }
}

/// Zero-overhead pose and scalar output callback trait mirroring `acl::track_writer`.
pub trait TrackWriter {
    /// Returns the rounding policy for `track_index` when `SampleRoundingPolicy::PerTrack` is active.
    #[inline]
    fn rounding_policy(
        &self,
        seek_policy: SampleRoundingPolicy,
        _track_index: u32,
    ) -> SampleRoundingPolicy {
        if seek_policy == SampleRoundingPolicy::PerTrack {
            SampleRoundingPolicy::None
        } else {
            seek_policy
        }
    }

    /// Returns `true` to skip writing all rotation sub-tracks.
    #[inline]
    fn skip_all_rotations(&self) -> bool {
        false
    }
    /// Returns `true` to skip writing all translation sub-tracks.
    #[inline]
    fn skip_all_translations(&self) -> bool {
        false
    }
    /// Returns `true` to skip writing all scale sub-tracks.
    #[inline]
    fn skip_all_scales(&self) -> bool {
        false
    }

    /// Returns `true` to skip rotation for `track_index`.
    #[inline]
    fn skip_track_rotation(&self, _track_index: u32) -> bool {
        false
    }
    /// Returns `true` to skip translation for `track_index`.
    #[inline]
    fn skip_track_translation(&self, _track_index: u32) -> bool {
        false
    }
    /// Returns `true` to skip scale for `track_index`.
    #[inline]
    fn skip_track_scale(&self, _track_index: u32) -> bool {
        false
    }

    /// Writes a decompressed bone rotation quaternion.
    fn write_rotation(&mut self, _track_index: u32, _rotation: Quat) {}
    /// Writes 4 consecutive decompressed bone rotations starting at `base_track`.
    #[inline]
    fn write_rotations_4(&mut self, base_track: u32, rotations: [Quat; 4]) {
        self.write_rotation(base_track, rotations[0]);
        self.write_rotation(base_track + 1, rotations[1]);
        self.write_rotation(base_track + 2, rotations[2]);
        self.write_rotation(base_track + 3, rotations[3]);
    }
    /// Writes a decompressed bone translation vector.
    fn write_translation(&mut self, _track_index: u32, _translation: Vec3) {}
    /// Writes a SIMD-aligned `Vec3A` bone translation directly (forwards to [`Self::write_translation`] by default).
    #[inline]
    fn write_translation_vec3a(&mut self, track_index: u32, translation: glam::Vec3A) {
        self.write_translation(track_index, Vec3::from(translation));
    }
    /// Writes 4 consecutive decompressed bone translations starting at `base_track`.
    #[inline]
    fn write_translations_4(&mut self, base_track: u32, translations: [Vec3; 4]) {
        self.write_translation(base_track, translations[0]);
        self.write_translation(base_track + 1, translations[1]);
        self.write_translation(base_track + 2, translations[2]);
        self.write_translation(base_track + 3, translations[3]);
    }
    /// Writes 4 consecutive SIMD-aligned `Vec3A` bone translations starting at `base_track`.
    #[inline]
    fn write_translations_4_vec3a(&mut self, base_track: u32, translations: [glam::Vec3A; 4]) {
        self.write_translations_4(
            base_track,
            [
                Vec3::from(translations[0]),
                Vec3::from(translations[1]),
                Vec3::from(translations[2]),
                Vec3::from(translations[3]),
            ],
        );
    }
    /// Writes a decompressed bone scale vector.
    fn write_scale(&mut self, _track_index: u32, _scale: Vec3) {}
    /// Writes a SIMD-aligned `Vec3A` bone scale directly (defaults to [`Self::write_scale`]).
    #[inline]
    fn write_scale_vec3a(&mut self, track_index: u32, scale: glam::Vec3A) {
        self.write_scale(track_index, Vec3::from(scale));
    }
    /// Writes 4 consecutive SIMD-aligned `Vec3A` bone scales starting at `base_track`.
    #[inline]
    fn write_scales_4_vec3a(&mut self, base_track: u32, scales: [glam::Vec3A; 4]) {
        self.write_scale_vec3a(base_track, scales[0]);
        self.write_scale_vec3a(base_track + 1, scales[1]);
        self.write_scale_vec3a(base_track + 2, scales[2]);
        self.write_scale_vec3a(base_track + 3, scales[3]);
    }
    /// Writes a 1-lane uniform `f32` bone scale (`TrackType8::Vqsf`, defaults to `Vec3A::splat(scale)`).
    #[inline]
    fn write_scale_scalar(&mut self, track_index: u32, scale: f32) {
        self.write_scale_vec3a(track_index, glam::Vec3A::splat(scale));
    }
    /// Writes 4 consecutive 1-lane uniform `f32` bone scales starting at `base_track`.
    #[inline]
    fn write_scales_4_scalar(&mut self, base_track: u32, scales: [f32; 4]) {
        self.write_scale_scalar(base_track, scales[0]);
        self.write_scale_scalar(base_track + 1, scales[1]);
        self.write_scale_scalar(base_track + 2, scales[2]);
        self.write_scale_scalar(base_track + 3, scales[3]);
    }

    /// Writes a 1-lane `f32` scalar track value.
    fn write_float1(&mut self, _track_index: u32, _value: f32) {}
    /// Writes 4 consecutive 1-lane `f32` scalar track values starting at `base_track`.
    #[inline]
    fn write_float1_4(&mut self, base_track: u32, values: [f32; 4]) {
        self.write_float1(base_track, values[0]);
        self.write_float1(base_track + 1, values[1]);
        self.write_float1(base_track + 2, values[2]);
        self.write_float1(base_track + 3, values[3]);
    }
    /// Writes a 2-lane `[f32; 2]` scalar track value.
    fn write_float2(&mut self, _track_index: u32, _value: [f32; 2]) {}
    /// Writes a 3-lane `[f32; 3]` scalar track value.
    fn write_float3(&mut self, _track_index: u32, _value: [f32; 3]) {}
    /// Fast 4-lane SIMD write hint for 3-lane scalar tracks (defaults to [`Self::write_float3`]).
    #[inline]
    fn write_float3_simd4(&mut self, track_index: u32, value: [f32; 4]) {
        self.write_float3(track_index, [value[0], value[1], value[2]]);
    }
    /// Writes a 4-lane `[f32; 4]` scalar track value.
    fn write_float4(&mut self, _track_index: u32, _value: [f32; 4]) {}
    /// Writes a 4-lane SIMD [`Vec4`] scalar track value.
    fn write_vector4(&mut self, _track_index: u32, _value: Vec4) {}
}

/// Zero-allocation [`TrackWriter`] writing directly into a `&mut [mulga::Vqv]` pose slice.
#[derive(Debug)]
pub struct SliceVqvWriter<'a> {
    /// Destination `Vqv` pose slice (`len >= num_tracks`).
    pub poses: &'a mut [Vqv],
}

impl<'a> SliceVqvWriter<'a> {
    /// Wraps a destination `&mut [Vqv]` buffer.
    #[must_use]
    #[inline]
    pub fn new(poses: &'a mut [Vqv]) -> Self {
        Self { poses }
    }
}

impl TrackWriter for SliceVqvWriter<'_> {
    #[inline]
    fn write_rotation(&mut self, track_index: u32, rotation: Quat) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.rotation = rotation;
        }
    }
    #[inline]
    fn write_rotations_4(&mut self, base_track: u32, rotations: [Quat; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].rotation = rotations[0];
            dst[1].rotation = rotations[1];
            dst[2].rotation = rotations[2];
            dst[3].rotation = rotations[3];
        } else {
            for (k, &q) in rotations.iter().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                self.write_rotation(base_track + (k as u32), q);
            }
        }
    }
    #[inline]
    fn write_translation(&mut self, track_index: u32, translation: Vec3) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.translation = glam::Vec3A::from(translation);
        }
    }
    #[inline]
    fn write_translation_vec3a(&mut self, track_index: u32, translation: glam::Vec3A) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.translation = translation;
        }
    }
    #[inline]
    fn write_translations_4(&mut self, base_track: u32, translations: [Vec3; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].translation = glam::Vec3A::from(translations[0]);
            dst[1].translation = glam::Vec3A::from(translations[1]);
            dst[2].translation = glam::Vec3A::from(translations[2]);
            dst[3].translation = glam::Vec3A::from(translations[3]);
        } else {
            for (k, &t) in translations.iter().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                self.write_translation(base_track + (k as u32), t);
            }
        }
    }
    #[inline]
    fn write_translations_4_vec3a(&mut self, base_track: u32, translations: [glam::Vec3A; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].translation = translations[0];
            dst[1].translation = translations[1];
            dst[2].translation = translations[2];
            dst[3].translation = translations[3];
        } else {
            for (k, &t) in translations.iter().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                self.write_translation_vec3a(base_track + (k as u32), t);
            }
        }
    }
    #[inline]
    fn write_scale(&mut self, track_index: u32, scale: Vec3) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.scale = glam::Vec3A::from(scale);
        }
    }
    #[inline]
    fn write_scale_vec3a(&mut self, track_index: u32, scale: glam::Vec3A) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.scale = scale;
        }
    }
    #[inline]
    fn write_scales_4_vec3a(&mut self, base_track: u32, scales: [glam::Vec3A; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].scale = scales[0];
            dst[1].scale = scales[1];
            dst[2].scale = scales[2];
            dst[3].scale = scales[3];
        } else {
            for (k, &s) in scales.iter().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                self.write_scale_vec3a(base_track + (k as u32), s);
            }
        }
    }
}

/// Zero-allocation [`TrackWriter`] writing 6-DOF rigid transforms into `&mut [mulga::Vq]`.
#[derive(Debug)]
pub struct SliceVqWriter<'a> {
    /// Destination `Vq` pose slice.
    pub poses: &'a mut [Vq],
}

impl<'a> SliceVqWriter<'a> {
    /// Wraps a destination `&mut [Vq]` buffer.
    #[must_use]
    #[inline]
    pub fn new(poses: &'a mut [Vq]) -> Self {
        Self { poses }
    }
}

impl TrackWriter for SliceVqWriter<'_> {
    #[inline]
    fn skip_all_scales(&self) -> bool {
        true
    }
    #[inline]
    fn write_rotation(&mut self, track_index: u32, rotation: Quat) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.rotation = rotation;
        }
    }
    #[inline]
    fn write_translation(&mut self, track_index: u32, translation: Vec3) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.translation = glam::Vec3A::from(translation);
        }
    }
}

/// Zero-allocation [`TrackWriter`] writing 7-DOF uniform-scale transforms into `&mut [mulga::Vqs]`.
#[derive(Debug)]
pub struct SliceVqsWriter<'a> {
    /// Destination `Vqs` pose slice.
    pub poses: &'a mut [Vqs],
}

impl<'a> SliceVqsWriter<'a> {
    /// Wraps a destination `&mut [Vqs]` buffer.
    #[must_use]
    #[inline]
    pub fn new(poses: &'a mut [Vqs]) -> Self {
        Self { poses }
    }
}

impl TrackWriter for SliceVqsWriter<'_> {
    #[inline]
    fn write_rotation(&mut self, track_index: u32, rotation: Quat) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.rotation = rotation;
        }
    }
    #[inline]
    fn write_rotations_4(&mut self, base_track: u32, rotations: [Quat; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].rotation = rotations[0];
            dst[1].rotation = rotations[1];
            dst[2].rotation = rotations[2];
            dst[3].rotation = rotations[3];
        } else {
            for (k, &q) in rotations.iter().enumerate() {
                self.write_rotation(base_track + (k as u32), q);
            }
        }
    }
    #[inline]
    fn write_translation(&mut self, track_index: u32, translation: Vec3) {
        self.write_translation_vec3a(track_index, glam::Vec3A::from(translation));
    }
    #[inline]
    fn write_translation_vec3a(&mut self, track_index: u32, translation: glam::Vec3A) {
        use glam::Vec3Swizzles;
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.translation_scale = Vec4::select(
                [true, true, true, false].into(),
                translation.xyzx(),
                slot.translation_scale,
            );
        }
    }
    #[inline]
    fn write_translations_4_vec3a(&mut self, base_track: u32, translations: [glam::Vec3A; 4]) {
        use glam::Vec3Swizzles;
        let b = base_track as usize;
        let mask = [true, true, true, false].into();
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].translation_scale =
                Vec4::select(mask, translations[0].xyzx(), dst[0].translation_scale);
            dst[1].translation_scale =
                Vec4::select(mask, translations[1].xyzx(), dst[1].translation_scale);
            dst[2].translation_scale =
                Vec4::select(mask, translations[2].xyzx(), dst[2].translation_scale);
            dst[3].translation_scale =
                Vec4::select(mask, translations[3].xyzx(), dst[3].translation_scale);
        } else {
            for (k, &t) in translations.iter().enumerate() {
                self.write_translation_vec3a(base_track + (k as u32), t);
            }
        }
    }
    #[inline]
    fn write_scale(&mut self, track_index: u32, scale: Vec3) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.translation_scale.w = scale.x;
        }
    }
    #[inline]
    fn write_scale_vec3a(&mut self, track_index: u32, scale: glam::Vec3A) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.translation_scale.w = scale.x;
        }
    }
    #[inline]
    fn write_scales_4_vec3a(&mut self, base_track: u32, scales: [glam::Vec3A; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].translation_scale.w = scales[0].x;
            dst[1].translation_scale.w = scales[1].x;
            dst[2].translation_scale.w = scales[2].x;
            dst[3].translation_scale.w = scales[3].x;
        } else {
            for (k, &s) in scales.iter().enumerate() {
                self.write_scale_vec3a(base_track + (k as u32), s);
            }
        }
    }
    #[inline]
    fn write_scale_scalar(&mut self, track_index: u32, scale: f32) {
        if let Some(slot) = self.poses.get_mut(track_index as usize) {
            slot.translation_scale.w = scale;
        }
    }
    #[inline]
    fn write_scales_4_scalar(&mut self, base_track: u32, scales: [f32; 4]) {
        let b = base_track as usize;
        if let Some(dst) = self.poses.get_mut(b..b + 4) {
            dst[0].translation_scale.w = scales[0];
            dst[1].translation_scale.w = scales[1];
            dst[2].translation_scale.w = scales[2];
            dst[3].translation_scale.w = scales[3];
        } else {
            for (k, &s) in scales.iter().enumerate() {
                self.write_scale_scalar(base_track + (k as u32), s);
            }
        }
    }
}

/// Zero-allocation [`TrackWriter`] writing flat scalar `f32` lanes into `&mut [f32]`.
#[derive(Debug)]
pub struct SliceScalarWriter<'a> {
    /// Destination flat `f32` slice (`len >= num_tracks * components`).
    pub values: &'a mut [f32],
}

impl<'a> SliceScalarWriter<'a> {
    /// Wraps a destination `&mut [f32]` buffer.
    #[must_use]
    #[inline]
    pub fn new(values: &'a mut [f32]) -> Self {
        Self { values }
    }
}

impl TrackWriter for SliceScalarWriter<'_> {
    #[inline]
    fn write_float1(&mut self, track_index: u32, value: f32) {
        if let Some(slot) = self.values.get_mut(track_index as usize) {
            *slot = value;
        }
    }
    #[inline]
    fn write_float1_4(&mut self, base_track: u32, values: [f32; 4]) {
        let base = base_track as usize;
        if let Some(dst) = self.values.get_mut(base..base + 4) {
            dst.copy_from_slice(&values);
        } else {
            for (k, &v) in values.iter().enumerate() {
                if let Some(slot) = self.values.get_mut(base + k) {
                    *slot = v;
                }
            }
        }
    }
    #[inline]
    fn write_float2(&mut self, track_index: u32, value: [f32; 2]) {
        let base = (track_index as usize) * 2;
        if let Some(dst) = self.values.get_mut(base..base + 2) {
            dst.copy_from_slice(&value);
        }
    }
    #[inline]
    fn write_float3(&mut self, track_index: u32, value: [f32; 3]) {
        let base = (track_index as usize) * 3;
        if let Some(dst) = self.values.get_mut(base..base + 3) {
            dst.copy_from_slice(&value);
        }
    }
    #[inline]
    fn write_float3_simd4(&mut self, track_index: u32, value: [f32; 4]) {
        let base = (track_index as usize) * 3;
        if let Some(dst) = self.values.get_mut(base..base + 4) {
            dst.copy_from_slice(&value);
        } else if let Some(dst) = self.values.get_mut(base..base + 3) {
            dst[0] = value[0];
            dst[1] = value[1];
            dst[2] = value[2];
        }
    }
    #[inline]
    fn write_float4(&mut self, track_index: u32, value: [f32; 4]) {
        let base = (track_index as usize) * 4;
        if let Some(dst) = self.values.get_mut(base..base + 4) {
            dst.copy_from_slice(&value);
        }
    }
    #[inline]
    fn write_vector4(&mut self, track_index: u32, value: Vec4) {
        let base = (track_index as usize) * 4;
        if let Some(dst) = self.values.get_mut(base..base + 4) {
            dst.copy_from_slice(&value.to_array());
        }
    }
}

const CTX_HAS_SEEKED: u16 = 1 << 0;
const CTX_WRAP_EFFECTIVE: u16 = 1 << 1;
const CTX_FAST_F32_SEEK: u16 = 1 << 2;
const CTX_SCALAR_FAST_F3F: u16 = 1 << 3;
const CTX_SCALAR_FAST_F1F: u16 = 1 << 4;
const CTX_CACHED_VALID: u16 = 1 << 5;
const CTX_CACHED_UNSTRIPPED_SEG: u16 = 1 << 6;
const CTX_HAS_STRIPPED_SEG: u16 = 1 << 7;
const CTX_HAS_DB: u16 = 1 << 8;
const CTX_DB_MED: u16 = 1 << 9;
const CTX_DB_LOW: u16 = 1 << 10;
const CTX_F0_IN_DB: u16 = 1 << 11;
const CTX_F1_IN_DB: u16 = 1 << 12;
const CTX_CROSS_SEG_F1: u16 = 1 << 13;
const CTX_SINGLE_VAR_FAST: u16 = 1 << 14;

/// Zero-allocation `#![no_std]` runtime decompression context (`acl::decompression_context`, `<= 128 B`).
#[must_use]
#[derive(Copy, Clone, Debug)]
pub struct DecompressionContext<'a> {
    tracks: Option<CompressedTracksView<'a>>,
    db_bytes: &'a [u8],
    cached_num_samples: u32,
    cached_sample_rate: f32,
    frame0: u32,
    frame1: u32,
    alpha: f32,
    last_time_bits: u32,
    cached_base_alpha: f32,
    cached_seg_start: u32,
    f0_fmt_ptr: u32,
    f0_range_ptr: u32,
    f0_anim_off: u32,
    f1_anim_off: u32,
    strip_masks: [u32; 3],
    strip_db_offs: [u32; 2],
    strip_t0_off: u32,
    cached_seg_idx: u16,
    cached_seg_len: u16,
    f0_pose_bits: u16,
    f0_rot_bits: u16,
    f0_trans_bits: u16,
    ctx_flags: u16,
    f0_sample: u8,
    f1_sample: u8,
    looping_u8: u8,
    rounding_u8: u8,
}

const _: () = assert!(core::mem::size_of::<DecompressionContext<'static>>() <= 128);

impl Default for DecompressionContext<'_> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> DecompressionContext<'a> {
    /// Creates an empty, uninitialized [`DecompressionContext`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            tracks: None,
            db_bytes: &[],
            cached_num_samples: 0,
            cached_sample_rate: 0.0,
            frame0: 0,
            frame1: 0,
            alpha: 0.0,
            last_time_bits: u32::MAX,
            cached_base_alpha: 0.0,
            cached_seg_start: 0,
            f0_fmt_ptr: 0,
            f0_range_ptr: 0,
            f0_anim_off: 0,
            f1_anim_off: 0,
            strip_masks: [0; 3],
            strip_db_offs: [0; 2],
            strip_t0_off: 0,
            cached_seg_idx: 0,
            cached_seg_len: 0,
            f0_pose_bits: 0,
            f0_rot_bits: 0,
            f0_trans_bits: 0,
            ctx_flags: 0,
            f0_sample: 0,
            f1_sample: 0,
            looping_u8: SampleLoopingPolicy::AsCompressed as u8,
            rounding_u8: SampleRoundingPolicy::None as u8,
        }
    }

    #[inline(always)]
    const fn looping_policy(&self) -> SampleLoopingPolicy {
        match self.looping_u8 {
            0 => SampleLoopingPolicy::Clamp,
            1 => SampleLoopingPolicy::Wrap,
            _ => SampleLoopingPolicy::AsCompressed,
        }
    }

    #[inline(always)]
    const fn rounding_policy(&self) -> SampleRoundingPolicy {
        match self.rounding_u8 {
            1 => SampleRoundingPolicy::Floor,
            2 => SampleRoundingPolicy::Ceil,
            3 => SampleRoundingPolicy::Nearest,
            4 => SampleRoundingPolicy::PerTrack,
            _ => SampleRoundingPolicy::None,
        }
    }

    #[inline(always)]
    const fn db_view(&self) -> Option<CompressedDatabaseView<'a>> {
        if (self.ctx_flags & CTX_HAS_DB) != 0 {
            let hm = (if (self.ctx_flags & CTX_DB_MED) != 0 {
                1
            } else {
                0
            }) | (if (self.ctx_flags & CTX_DB_LOW) != 0 {
                2
            } else {
                0
            });
            Some(CompressedDatabaseView {
                bytes: self.db_bytes,
                hydrated_mask: hm,
            })
        } else {
            None
        }
    }

    #[inline(always)]
    fn reconstruct_cached_pair(
        &self,
        clip_bytes: &'a [u8],
    ) -> (SegmentSampleCtx<'a>, SegmentSampleCtx<'a>) {
        let s0_base = if (self.ctx_flags & CTX_F0_IN_DB) != 0 {
            self.db_bytes
        } else {
            clip_bytes
        };
        let s1_base = if (self.ctx_flags & CTX_F1_IN_DB) != 0 {
            self.db_bytes
        } else {
            clip_bytes
        };
        let st0 = s0_base.get(self.f0_anim_off as usize..).unwrap_or(&[]);
        let st1 = s1_base.get(self.f1_anim_off as usize..).unwrap_or(&[]);
        let seg0 = self.cached_seg_idx as usize;
        let pb0 = self.f0_pose_bits as usize;
        let rb0 = self.f0_rot_bits as usize;
        let tb0 = self.f0_trans_bits as usize;
        let fp0 = self.f0_fmt_ptr as usize;
        let rp0 = self.f0_range_ptr as usize;
        let ctx0 = SegmentSampleCtx {
            seg_idx: seg0,
            stored_sample_idx: self.f0_sample as usize,
            pose_bits: pb0,
            rot_bits: rb0,
            trans_bits: tb0,
            fmt_ptr: fp0,
            range_ptr: rp0,
            anim_stream: st0,
        };
        let ctx1 = if (self.ctx_flags & CTX_CROSS_SEG_F1) == 0 {
            SegmentSampleCtx {
                seg_idx: seg0,
                stored_sample_idx: self.f1_sample as usize,
                pose_bits: pb0,
                rot_bits: rb0,
                trans_bits: tb0,
                fmt_ptr: fp0,
                range_ptr: rp0,
                anim_stream: st1,
            }
        } else {
            SegmentSampleCtx {
                seg_idx: (self.strip_masks[2] >> 16) as usize,
                stored_sample_idx: self.f1_sample as usize,
                pose_bits: (self.strip_masks[2] & 0xFFFF) as usize,
                rot_bits: (self.strip_db_offs[0] >> 16) as usize,
                trans_bits: (self.strip_db_offs[0] & 0xFFFF) as usize,
                fmt_ptr: self.strip_masks[0] as usize,
                range_ptr: self.strip_masks[1] as usize,
                anim_stream: st1,
            }
        };
        (ctx0, ctx1)
    }

    #[inline]
    fn refresh_seek_flags(&mut self) {
        let keep = self.ctx_flags & (CTX_HAS_DB | CTX_DB_MED | CTX_DB_LOW);
        let mut fl = keep;
        if let Some(ref tr) = self.tracks {
            let ns = tr.num_samples();
            self.cached_num_samples = ns;
            self.cached_sample_rate = tr.sample_rate();
            if ns > 1 && ns <= (1_u32 << 23) {
                fl |= CTX_FAST_F32_SEEK;
            }
            if tr.track_type() == TrackType8::Float3f && tr.all_simple_var() && ns > 0 {
                fl |= CTX_SCALAR_FAST_F3F;
            }
            if tr.track_type() == TrackType8::Float1f && tr.all_simple_var() && ns > 0 {
                fl |= CTX_SCALAR_FAST_F1F;
            }
            let wrap = match self.looping_policy() {
                SampleLoopingPolicy::Clamp => false,
                SampleLoopingPolicy::Wrap => true,
                SampleLoopingPolicy::AsCompressed => {
                    tr.version() as u16 > CompressedTracksVersion16::V02_00_00 as u16
                        && tr.is_wrap_optimized()
                }
            };
            if wrap {
                fl |= CTX_WRAP_EFFECTIVE;
            }
        }
        self.ctx_flags = fl;
    }

    /// Binds a validated [`CompressedTracksView`] with zero heap allocations.
    #[inline]
    pub fn initialize(&mut self, tracks: CompressedTracksView<'a>) {
        self.ctx_flags &= !CTX_HAS_SEEKED;
        self.last_time_bits = u32::MAX;
        if (self.ctx_flags & CTX_HAS_DB) == 0 {
            if let Some(ref cur) = self.tracks {
                if cur.bytes.as_ptr() == tracks.bytes.as_ptr()
                    && cur.bytes.len() == tracks.bytes.len()
                    && cur.payload_hash() == tracks.payload_hash()
                {
                    return;
                }
            }
        }
        self.tracks = Some(tracks);
        self.db_bytes = &[];
        self.ctx_flags = 0;
        self.refresh_seek_flags();
    }

    /// Binds a [`CompressedTracksView`] paired with a streaming [`CompressedDatabaseView`].
    ///
    /// # Errors
    /// Returns [`GidgeeError::DatabaseMismatch`] if `database.clip_hash() != tracks.payload_hash()`.
    #[inline]
    pub fn initialize_with_database(
        &mut self,
        tracks: CompressedTracksView<'a>,
        database: CompressedDatabaseView<'a>,
    ) -> Result<(), GidgeeError> {
        if database.clip_hash() != tracks.payload_hash() {
            return Err(GidgeeError::DatabaseMismatch);
        }
        self.tracks = Some(tracks);
        self.db_bytes = database.bytes;
        self.frame0 = 0;
        self.frame1 = 0;
        self.alpha = 0.0;
        self.last_time_bits = u32::MAX;
        let mut db_fl = CTX_HAS_DB;
        if (database.hydrated_mask & 1) != 0 {
            db_fl |= CTX_DB_MED;
        }
        if (database.hydrated_mask & 2) != 0 {
            db_fl |= CTX_DB_LOW;
        }
        self.ctx_flags = db_fl;
        self.refresh_seek_flags();
        Ok(())
    }

    /// Sets the [`SampleLoopingPolicy`] (`AsCompressed` default).
    #[inline]
    pub fn set_looping_policy(&mut self, policy: SampleLoopingPolicy) {
        let p_u8 = policy as u8;
        if self.looping_u8 != p_u8 {
            self.looping_u8 = p_u8;
            self.last_time_bits = u32::MAX;
            self.refresh_seek_flags();
        }
    }

    /// Returns `true` after [`Self::initialize`] has succeeded.
    #[must_use]
    #[inline]
    pub const fn is_initialized(&self) -> bool {
        self.tracks.is_some()
    }

    /// Seeks to `sample_time` (in seconds) under `rounding_policy`, computing bounding keyframes
    /// `(frame0, frame1)` and interpolation `alpha` matching `acl::find_linear_interpolation_samples_with_sample_rate`.
    ///
    /// # Errors
    /// Returns [`GidgeeError::UninitializedContext`] if [`Self::initialize`] was not called.
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::too_many_lines)]
    pub fn seek(
        &mut self,
        sample_time: f32,
        rounding_policy: SampleRoundingPolicy,
    ) -> Result<(), GidgeeError> {
        let tracks = self
            .tracks
            .as_ref()
            .ok_or(GidgeeError::UninitializedContext)?;
        let time_bits = sample_time.to_bits();
        let rp_u8 = rounding_policy as u8;
        if (self.ctx_flags & CTX_HAS_SEEKED) != 0
            && self.last_time_bits == time_bits
            && self.rounding_u8 == rp_u8
        {
            return Ok(());
        }
        self.rounding_u8 = rp_u8;
        if rp_u8 == (SampleRoundingPolicy::PerTrack as u8) {
            self.ctx_flags &= !CTX_SINGLE_VAR_FAST;
        }
        self.last_time_bits = time_bits;
        let ns = self.cached_num_samples;
        if ns <= 1 {
            let prev_same = (self.ctx_flags & CTX_CACHED_VALID) != 0
                && (self.ctx_flags & CTX_HAS_DB) == 0
                && self.frame0 == 0
                && self.frame1 == 0
                && self.alpha.to_bits() == 0;
            self.frame0 = 0;
            self.frame1 = 0;
            self.alpha = 0.0;
            self.ctx_flags |= CTX_HAS_SEEKED;
            if !prev_same {
                self.ctx_flags &= !CTX_CACHED_VALID;
            }
            return Ok(());
        }

        let wrap = (self.ctx_flags & CTX_WRAP_EFFECTIVE) != 0;
        let last_sample = ns - 1;
        let sr = self.cached_sample_rate;
        let (idx0, idx1, raw_alpha) = if (self.ctx_flags & CTX_FAST_F32_SEEK) != 0
            && (time_bits & 0x7F80_0000) != 0x7F80_0000
        {
            let clamped_t = sample_time.max(0.0);
            #[allow(clippy::cast_precision_loss)]
            let max_idx_f = if wrap { ns as f32 } else { last_sample as f32 };
            let prod = clamped_t * sr;
            let s_idx = if prod < max_idx_f { prod } else { max_idx_f };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i0 = s_idx as u32;
            if wrap {
                if i0 >= ns {
                    (0, 0, 0.0_f32)
                } else {
                    let next = if i0 + 1 < ns { i0 + 1 } else { 0 };
                    #[allow(clippy::cast_precision_loss)]
                    let frac = (s_idx - (i0 as f32)).clamp(0.0, 1.0);
                    (i0, next, frac)
                }
            } else if i0 >= last_sample {
                (last_sample, last_sample, 0.0_f32)
            } else {
                #[allow(clippy::cast_precision_loss)]
                let frac = (s_idx - (i0 as f32)).clamp(0.0, 1.0);
                (i0, i0 + 1, frac)
            }
        } else {
            let clamped_time = if sample_time.is_finite() && sample_time > 0.0 {
                f64::from(sample_time)
            } else {
                0.0_f64
            };
            let max_index = if wrap {
                f64::from(ns)
            } else {
                f64::from(last_sample)
            };
            let prod = clamped_time * f64::from(sr);
            let sample_index = if prod.is_finite() {
                prod.min(max_index)
            } else {
                max_index
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i0 = sample_index as u32;
            if wrap {
                if i0 >= ns {
                    (0, 0, 0.0_f32)
                } else {
                    let next = match i0.checked_add(1) {
                        Some(n) if n < ns => n,
                        _ => 0,
                    };
                    #[allow(clippy::cast_possible_truncation)]
                    let frac = ((sample_index - f64::from(i0)) as f32).clamp(0.0, 1.0);
                    (i0, next, frac)
                }
            } else if i0 >= last_sample {
                (last_sample, last_sample, 0.0_f32)
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let frac = ((sample_index - f64::from(i0)) as f32).clamp(0.0, 1.0);
                (i0, i0.saturating_add(1), frac)
            }
        };

        let eff_seek_alpha = rounding_policy.apply(raw_alpha);
        let alpha_bits = eff_seek_alpha.to_bits();
        let prev_f0 = self.frame0;
        let prev_f1 = self.frame1;
        let prev_ab = self.alpha.to_bits();
        self.frame0 = idx0;
        self.frame1 = idx1;
        self.alpha = eff_seek_alpha;
        self.ctx_flags |= CTX_HAS_SEEKED;

        if tracks.track_type().category() != TrackCategory8::Transformf {
            return Ok(());
        }
        if (self.ctx_flags & CTX_CACHED_VALID) != 0 {
            if prev_f0 == idx0 && prev_f1 == idx1 {
                if prev_ab == alpha_bits {
                    return Ok(());
                }
                if (self.ctx_flags & CTX_CACHED_UNSTRIPPED_SEG) != 0 {
                    self.cached_base_alpha = eff_seek_alpha;
                    return Ok(());
                }
            }
            let seg_st = self.cached_seg_start;
            let seg_end = seg_st.saturating_add(u32::from(self.cached_seg_len));
            if (self.ctx_flags & CTX_CACHED_UNSTRIPPED_SEG) != 0
                && idx0 >= seg_st
                && idx0 < seg_end
                && idx1 >= seg_st
                && idx1 < seg_end
            {
                let l0 = idx0 - seg_st;
                let l1 = idx1 - seg_st;
                if l0 <= 255 && l1 <= 255 {
                    self.f0_sample = l0 as u8;
                    self.f1_sample = l1 as u8;
                    self.cached_base_alpha = eff_seek_alpha;
                    return Ok(());
                }
            }
            if (self.ctx_flags & CTX_HAS_STRIPPED_SEG) != 0
                && idx0 >= seg_st
                && idx0 < seg_end
                && idx1 >= seg_st
                && idx1 < seg_end
            {
                let union_mask = self.strip_masks[0] | self.strip_masks[1] | self.strip_masks[2];
                let seek_off0 = idx0 - seg_st;
                let cand0 = union_mask & (0xFFFF_FFFF_u32 << 31_u32.saturating_sub(seek_off0));
                let seek_off1 = idx1 - seg_st;
                let cand1 = union_mask & (0xFFFF_FFFF_u32 >> seek_off1.min(31));
                if cand0 != 0 && cand1 != 0 {
                    let local_f0 = 31 - cand0.trailing_zeros();
                    let local_f1 = cand1.leading_zeros();
                    let clip_f0 = seg_st + local_f0;
                    let clip_f1 = seg_st + local_f1;
                    #[allow(clippy::cast_precision_loss)]
                    let exact_pos = (idx0 as f32) + eff_seek_alpha;
                    let new_alpha = match clip_f0.cmp(&clip_f1) {
                        core::cmp::Ordering::Equal => 0.0,
                        core::cmp::Ordering::Less => {
                            #[allow(clippy::cast_precision_loss)]
                            let span = (clip_f1 - clip_f0) as f32;
                            #[allow(clippy::cast_precision_loss)]
                            {
                                ((exact_pos - (clip_f0 as f32)) / span).clamp(0.0, 1.0)
                            }
                        }
                        core::cmp::Ordering::Greater => {
                            #[allow(clippy::cast_precision_loss)]
                            {
                                (exact_pos - (clip_f0 as f32)).clamp(0.0, 1.0)
                            }
                        }
                    };
                    let resolve_tier = |lf: u32| -> (u8, bool, u32) {
                        let tbit = 1_u32 << (31 - lf);
                        let pmask = if lf == 0 { 0 } else { !(0xFFFF_FFFF_u32 >> lf) };
                        if (self.strip_masks[0] & tbit) != 0 {
                            (
                                (self.strip_masks[0] & pmask).count_ones() as u8,
                                true,
                                self.strip_db_offs[0],
                            )
                        } else if (self.strip_masks[1] & tbit) != 0 {
                            (
                                (self.strip_masks[1] & pmask).count_ones() as u8,
                                true,
                                self.strip_db_offs[1],
                            )
                        } else {
                            (
                                (self.strip_masks[2] & pmask).count_ones() as u8,
                                false,
                                self.strip_t0_off,
                            )
                        }
                    };
                    let (s0, db0, off0) = resolve_tier(local_f0);
                    let (s1, db1, off1) = if local_f1 == local_f0 {
                        (s0, db0, off0)
                    } else {
                        resolve_tier(local_f1)
                    };
                    self.f0_sample = s0;
                    self.f1_sample = s1;
                    self.f0_anim_off = off0;
                    self.f1_anim_off = off1;
                    self.cached_base_alpha = new_alpha;
                    self.ctx_flags &= !(CTX_F0_IN_DB | CTX_F1_IN_DB);
                    if db0 {
                        self.ctx_flags |= CTX_F0_IN_DB;
                    }
                    if db1 {
                        self.ctx_flags |= CTX_F1_IN_DB;
                    }
                    return Ok(());
                }
            }
        }
        self.seek_rebuild_transform_cache(idx0, idx1, eff_seek_alpha);
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_lines)]
    fn seek_rebuild_transform_cache(&mut self, idx0: u32, idx1: u32, eff_seek_alpha: f32) {
        self.ctx_flags &= !(CTX_CACHED_VALID
            | CTX_CACHED_UNSTRIPPED_SEG
            | CTX_HAS_STRIPPED_SEG
            | CTX_F0_IN_DB
            | CTX_F1_IN_DB
            | CTX_CROSS_SEG_F1
            | CTX_SINGLE_VAR_FAST);
        let Some(ref tracks) = self.tracks else {
            return;
        };
        let tth = tracks.tth();
        let clip_ptr = tracks.as_bytes().as_ptr() as usize;
        let clip_len = tracks.as_bytes().len();
        let unstripped = !tracks.has_stripped_headers() && (self.ctx_flags & CTX_HAS_DB) == 0;
        if unstripped {
            if let Ok((ctx0, seg_st, seg_end)) = build_segment_ctx_bounds_fast(
                tracks,
                idx0,
                tth.num_segs as usize,
                tth.seg_hdr_off as usize,
                false,
                tth.num_anim_var as usize,
                tth.num_anim_s as usize,
                tracks.track_type() == TrackType8::Vqsf,
                tth.scale_fmt,
            ) {
                let eff_end = seg_end.min(self.cached_num_samples);
                let seg_len = eff_end.saturating_sub(seg_st);
                let same_seg1 = idx1 >= seg_st && idx1 < eff_end;
                let anim_off0 = (ctx0.anim_stream.as_ptr() as usize).wrapping_sub(clip_ptr);
                if same_seg1 {
                    if u16::try_from(ctx0.seg_idx).is_ok()
                        && u16::try_from(seg_len).is_ok()
                        && u16::try_from(ctx0.pose_bits).is_ok()
                        && u16::try_from(ctx0.rot_bits).is_ok()
                        && u16::try_from(ctx0.trans_bits).is_ok()
                        && ctx0.stored_sample_idx <= 255
                        && (idx1 - seg_st) <= 255
                        && anim_off0 <= clip_len
                    {
                        self.cached_seg_idx = ctx0.seg_idx as u16;
                        self.cached_seg_start = seg_st;
                        self.cached_seg_len = seg_len as u16;
                        self.f0_pose_bits = ctx0.pose_bits as u16;
                        self.f0_rot_bits = ctx0.rot_bits as u16;
                        self.f0_trans_bits = ctx0.trans_bits as u16;
                        self.f0_fmt_ptr = ctx0.fmt_ptr as u32;
                        self.f0_range_ptr = ctx0.range_ptr as u32;
                        self.f0_anim_off = anim_off0 as u32;
                        self.f1_anim_off = anim_off0 as u32;
                        self.f0_sample = ctx0.stored_sample_idx as u8;
                        self.f1_sample = (idx1 - seg_st) as u8;
                        self.cached_base_alpha = eff_seek_alpha;
                        let mut new_fl = CTX_CACHED_VALID | CTX_CACHED_UNSTRIPPED_SEG;
                        if self.rounding_u8 != (SampleRoundingPolicy::PerTrack as u8)
                            && (tracks.flags & (TV_SUB_TRACKS_VERIFIED | TV_SEG_FMTS_VERIFIED))
                                == (TV_SUB_TRACKS_VERIFIED | TV_SEG_FMTS_VERIFIED)
                            && tracks.rot_fmt.is_variable()
                            && tracks.trans_fmt == VectorFormat8::Vector3fVariable
                            && (!tracks.has_scale()
                                || (tracks.track_type != TrackType8::Vqsf
                                    && tracks.scale_fmt == VectorFormat8::Vector3fVariable))
                        {
                            new_fl |= CTX_SINGLE_VAR_FAST;
                        }
                        self.ctx_flags |= new_fl;
                    }
                } else if let Ok((ctx1, _, _)) = build_segment_ctx_bounds_fast(
                    tracks,
                    idx1,
                    tth.num_segs as usize,
                    tth.seg_hdr_off as usize,
                    false,
                    tth.num_anim_var as usize,
                    tth.num_anim_s as usize,
                    tracks.track_type() == TrackType8::Vqsf,
                    tth.scale_fmt,
                ) {
                    let anim_off1 = (ctx1.anim_stream.as_ptr() as usize).wrapping_sub(clip_ptr);
                    if u16::try_from(ctx0.seg_idx).is_ok()
                        && u16::try_from(ctx1.seg_idx).is_ok()
                        && u16::try_from(ctx0.pose_bits).is_ok()
                        && u16::try_from(ctx0.rot_bits).is_ok()
                        && u16::try_from(ctx0.trans_bits).is_ok()
                        && u16::try_from(ctx1.pose_bits).is_ok()
                        && u16::try_from(ctx1.rot_bits).is_ok()
                        && u16::try_from(ctx1.trans_bits).is_ok()
                        && ctx0.stored_sample_idx <= 255
                        && ctx1.stored_sample_idx <= 255
                        && anim_off0 <= clip_len
                        && anim_off1 <= clip_len
                    {
                        self.cached_seg_idx = ctx0.seg_idx as u16;
                        self.f0_pose_bits = ctx0.pose_bits as u16;
                        self.f0_rot_bits = ctx0.rot_bits as u16;
                        self.f0_trans_bits = ctx0.trans_bits as u16;
                        self.f0_fmt_ptr = ctx0.fmt_ptr as u32;
                        self.f0_range_ptr = ctx0.range_ptr as u32;
                        self.f0_anim_off = anim_off0 as u32;
                        self.f1_anim_off = anim_off1 as u32;
                        self.f0_sample = ctx0.stored_sample_idx as u8;
                        self.f1_sample = ctx1.stored_sample_idx as u8;
                        self.strip_masks[0] = ctx1.fmt_ptr as u32;
                        self.strip_masks[1] = ctx1.range_ptr as u32;
                        self.strip_masks[2] =
                            ((ctx1.seg_idx as u32) << 16) | (ctx1.pose_bits as u32);
                        self.strip_db_offs[0] =
                            ((ctx1.rot_bits as u32) << 16) | (ctx1.trans_bits as u32);
                        self.cached_base_alpha = eff_seek_alpha;
                        self.ctx_flags |= CTX_CACHED_VALID | CTX_CROSS_SEG_F1;
                    }
                }
            }
        } else if let Ok((f0, f1, base_alpha)) = self.resolve_transform_keyframes(
            tracks,
            tth.num_segs as usize,
            tth.seg_hdr_off as usize,
            tth.num_anim_var as usize,
            tth.num_anim_s as usize,
            tracks.track_type() == TrackType8::Vqsf,
            tth.scale_fmt,
        ) {
            if f0.seg_idx == f1.seg_idx
                && u16::try_from(f0.seg_idx).is_ok()
                && u16::try_from(f0.pose_bits).is_ok()
                && u16::try_from(f0.rot_bits).is_ok()
                && u16::try_from(f0.trans_bits).is_ok()
                && f0.stored_sample_idx <= 255
                && f1.stored_sample_idx <= 255
            {
                let db_ptr = self.db_bytes.as_ptr() as usize;
                let db_len = self.db_bytes.len();
                let map_stream = |s: &[u8]| -> Option<(bool, u32)> {
                    let p = s.as_ptr() as usize;
                    if p >= clip_ptr && p <= clip_ptr + clip_len {
                        Some((false, (p - clip_ptr) as u32))
                    } else if (self.ctx_flags & CTX_HAS_DB) != 0
                        && p >= db_ptr
                        && p <= db_ptr + db_len
                    {
                        Some((true, (p - db_ptr) as u32))
                    } else {
                        None
                    }
                };
                if let (Some((in_db0, off0)), Some((in_db1, off1))) =
                    (map_stream(f0.anim_stream), map_stream(f1.anim_stream))
                {
                    self.cached_seg_idx = f0.seg_idx as u16;
                    self.f0_pose_bits = f0.pose_bits as u16;
                    self.f0_rot_bits = f0.rot_bits as u16;
                    self.f0_trans_bits = f0.trans_bits as u16;
                    self.f0_fmt_ptr = f0.fmt_ptr as u32;
                    self.f0_range_ptr = f0.range_ptr as u32;
                    self.f0_anim_off = off0;
                    self.f1_anim_off = off1;
                    self.f0_sample = f0.stored_sample_idx as u8;
                    self.f1_sample = f1.stored_sample_idx as u8;
                    self.cached_base_alpha = base_alpha;
                    self.ctx_flags |= CTX_CACHED_VALID;
                    if in_db0 {
                        self.ctx_flags |= CTX_F0_IN_DB;
                    }
                    if in_db1 {
                        self.ctx_flags |= CTX_F1_IN_DB;
                    }

                    if tracks.has_stripped_headers() {
                        let data = tracks.as_bytes();
                        let num_segs = tth.num_segs as usize;
                        let s_idx = f0.seg_idx;
                        let starts_off = TTH_OFF + 52;
                        let seg_st_opt = if num_segs <= 1 {
                            Some(0_u32)
                        } else {
                            read_u32_le(data, starts_off + s_idx * 4).ok()
                        };
                        let seg_end_opt = if s_idx + 1 < num_segs {
                            read_u32_le(data, starts_off + (s_idx + 1) * 4).ok()
                        } else {
                            Some(tracks.num_samples())
                        };
                        if let (Some(seg_st), Some(seg_end)) = (seg_st_opt, seg_end_opt) {
                            let slen = seg_end.saturating_sub(seg_st);
                            if seg_end > seg_st && slen <= 32 {
                                let hdr_ptr = (tth.seg_hdr_off as usize) + s_idx * 20;
                                if let (Ok(t0_mask), Ok(seg_data_off)) = (
                                    read_u32_le(data, hdr_ptr + 16),
                                    read_u32_le(data, hdr_ptr + 12),
                                ) {
                                    let nav = tth.num_anim_var as usize;
                                    let nas = tth.num_anim_s as usize;
                                    let has_unif = tracks.track_type() == TrackType8::Vqsf;
                                    let fmt_ptr = TTH_OFF + (seg_data_off as usize);
                                    let range_ptr = (fmt_ptr + nav + 1) & !1;
                                    let sr_bytes = if num_segs > 1 {
                                        let mut cb = nav * 6;
                                        if has_unif
                                            && tth.scale_fmt == VectorFormat8::Vector3fVariable
                                        {
                                            cb = cb.saturating_sub(nas * 4);
                                        }
                                        cb
                                    } else {
                                        0
                                    };
                                    let anim_ptr = (range_ptr + sr_bytes + 3) & !3;
                                    if anim_ptr <= data.len() {
                                        let mut m_med = 0_u32;
                                        let mut o_med = 0_u32;
                                        let mut m_low = 0_u32;
                                        let mut o_low = 0_u32;
                                        let mut db_ok = true;
                                        if let Some(db) = self.db_view() {
                                            if s_idx < db.num_segments() as usize {
                                                match db.tier_segment_entry_with_off(0, s_idx) {
                                                    Ok(Some((m, doff, _))) => {
                                                        m_med = m;
                                                        o_med = doff as u32;
                                                    }
                                                    Ok(None) => {}
                                                    Err(_) => db_ok = false,
                                                }
                                                match db.tier_segment_entry_with_off(1, s_idx) {
                                                    Ok(Some((m, doff, _))) => {
                                                        m_low = m;
                                                        o_low = doff as u32;
                                                    }
                                                    Ok(None) => {}
                                                    Err(_) => db_ok = false,
                                                }
                                            }
                                        }
                                        if db_ok && (t0_mask | m_med | m_low) != 0 {
                                            self.cached_seg_start = seg_st;
                                            self.cached_seg_len = slen as u16;
                                            self.strip_masks = [m_med, m_low, t0_mask];
                                            self.strip_db_offs = [o_med, o_low];
                                            self.strip_t0_off = anim_ptr as u32;
                                            self.ctx_flags |= CTX_HAS_STRIPPED_SEG;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Decompresses all tracks at the current seek time into `writer`.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] if uninitialized or if the binary bitstream is malformed.
    #[inline(always)]
    pub fn decompress_tracks<W: TrackWriter>(&self, writer: &mut W) -> Result<(), GidgeeError> {
        let tracks = self
            .tracks
            .as_ref()
            .ok_or(GidgeeError::UninitializedContext)?;
        if (self.ctx_flags & CTX_HAS_SEEKED) == 0 {
            return Err(GidgeeError::UninitializedContext);
        }
        let rp = self.rounding_policy();
        if rp != SampleRoundingPolicy::PerTrack {
            if (self.ctx_flags & CTX_SCALAR_FAST_F3F) != 0 {
                return self.decompress_scalar_f3f_fast(tracks, writer);
            }
            if (self.ctx_flags & CTX_SCALAR_FAST_F1F) != 0 {
                return self.decompress_scalar_f1f_fast(tracks, writer);
            }
        }
        if tracks.num_tracks() == 0 || tracks.num_samples() == 0 {
            return Ok(());
        }
        match tracks.track_type().category() {
            TrackCategory8::Transformf => self.decompress_transform_impl(tracks, None, writer),
            TrackCategory8::Scalarf => self.decompress_scalar_impl(tracks, None, writer),
            _ => Err(GidgeeError::TrackTypeMismatch),
        }
    }

    #[inline(always)]
    fn decompress_scalar_f3f_fast<W: TrackWriter>(
        &self,
        tracks: &CompressedTracksView<'a>,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let data = tracks.as_bytes();
        let sth = tracks.sth();
        let bpf = sth.bits_per_frame as usize;
        let f0_base = (self.frame0 as usize) * bpf;
        let f1_base = (self.frame1 as usize) * bpf;
        let meta_off = sth.meta_off as usize;
        let nt = tracks.num_tracks() as usize;
        let rp = sth.range_off as usize;
        let alpha = self.alpha;
        let (Some(anim_buf), Some(meta_slice), Some(range_all)) = (
            data.get(sth.anim_off as usize..),
            data.get(meta_off..meta_off + nt),
            data.get(rp..rp + nt * 24),
        ) else {
            return Err(GidgeeError::CorruptedHeader("scalar stream truncated"));
        };
        if nt == 1 {
            let mb0 = meta_slice.first().copied().unwrap_or(0);
            let nb = K_BR_NUM_BITS_32[(mb0 & 0x1F) as usize];
            let (mn_v, ex_v) = read_scalar_range_const::<3>(range_all)
                .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?;
            let q0_i = unpack_nlane_const_i32x4::<3>(anim_buf, f0_base, nb)?;
            let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
            let v0 = acl_dequant_clip_f32x4(q0_i.round_float(), inv_m, ex_v, mn_v);
            let out_v = if self.frame1 == self.frame0 || alpha <= 0.0 {
                v0
            } else {
                let q1_i = unpack_nlane_const_i32x4::<3>(anim_buf, f1_base, nb)?;
                let v1 = acl_dequant_clip_f32x4(q1_i.round_float(), inv_m, ex_v, mn_v);
                rtm_lerp_f32x4(v0, v1, f32x4::splat(alpha))
            };
            writer.write_float3_simd4(0, out_v.to_array());
            return Ok(());
        }
        let alpha_v = f32x4::splat(alpha);
        if self.frame1 == self.frame0 || alpha <= 0.0 {
            let mut bo0 = f0_base;
            for (i, (&mb, rchunk)) in meta_slice
                .iter()
                .zip(range_all.as_chunks::<24>().0)
                .enumerate()
            {
                let nb = K_BR_NUM_BITS_32[(mb & 0x1F) as usize];
                let (mn_v, ex_v) = read_scalar_range_const::<3>(rchunk)
                    .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?;
                let q0_i = unpack_nlane_const_i32x4::<3>(anim_buf, bo0, nb)?;
                bo0 += usize::from(nb) * 3;
                let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
                let out_v = acl_dequant_clip_f32x4(q0_i.round_float(), inv_m, ex_v, mn_v);
                #[allow(clippy::cast_possible_truncation)]
                writer.write_float3_simd4(i as u32, out_v.to_array());
            }
        } else {
            let mut bo0 = f0_base;
            let mut bo1 = f1_base;
            for (i, (&mb, rchunk)) in meta_slice
                .iter()
                .zip(range_all.as_chunks::<24>().0)
                .enumerate()
            {
                let nb = K_BR_NUM_BITS_32[(mb & 0x1F) as usize];
                let (mn_v, ex_v) = read_scalar_range_const::<3>(rchunk)
                    .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?;
                let q0_i = unpack_nlane_const_i32x4::<3>(anim_buf, bo0, nb)?;
                let q1_i = unpack_nlane_const_i32x4::<3>(anim_buf, bo1, nb)?;
                let step = usize::from(nb) * 3;
                bo0 += step;
                bo1 += step;
                let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
                let v0 = acl_dequant_clip_f32x4(q0_i.round_float(), inv_m, ex_v, mn_v);
                let v1 = acl_dequant_clip_f32x4(q1_i.round_float(), inv_m, ex_v, mn_v);
                let out_v = rtm_lerp_f32x4(v0, v1, alpha_v);
                #[allow(clippy::cast_possible_truncation)]
                writer.write_float3_simd4(i as u32, out_v.to_array());
            }
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn decompress_scalar_f1f_fast<W: TrackWriter>(
        &self,
        tracks: &CompressedTracksView<'a>,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let data = tracks.as_bytes();
        let sth = tracks.sth();
        let nt = tracks.num_tracks() as usize;
        let bpf = sth.bits_per_frame as usize;
        let f0_base = (self.frame0 as usize) * bpf;
        let f1_base = (self.frame1 as usize) * bpf;
        let meta_off = sth.meta_off as usize;
        let rp = sth.range_off as usize;
        let alpha = self.alpha;
        let max_end_bit = f0_base.max(f1_base).saturating_add(bpf);
        let (Some(anim_buf), Some(meta_slice), Some(range_slice)) = (
            data.get(sth.anim_off as usize..),
            data.get(meta_off..meta_off + nt),
            data.get(rp..rp + nt * 8),
        ) else {
            return self.decompress_scalar_impl(tracks, None, writer);
        };
        if !alpha.is_finite() || ((max_end_bit >> 3) + 8 > anim_buf.len()) {
            return self.decompress_scalar_impl(tracks, None, writer);
        }
        let same_f = self.frame1 == self.frame0 || alpha <= 0.0;
        let alpha_v = f32x4::splat(alpha);
        let mut bo0 = f0_base;
        let mut bo1 = f1_base;
        let mut i = 0_usize;
        let (m_chunks, m_rem) = meta_slice.as_chunks::<4>();
        let (r_chunks, r_rem) = range_slice.as_chunks::<32>();
        for (mc, rc) in m_chunks.iter().zip(r_chunks) {
            let nb0 = K_BR_NUM_BITS_32[(mc[0] & 0x1F) as usize];
            let nb1 = K_BR_NUM_BITS_32[(mc[1] & 0x1F) as usize];
            let nb2 = K_BR_NUM_BITS_32[(mc[2] & 0x1F) as usize];
            let nb3 = K_BR_NUM_BITS_32[(mc[3] & 0x1F) as usize];
            let r01 = read_slice16_as_f32x4(&rc[0..16]).to_array();
            let r23 = read_slice16_as_f32x4(&rc[16..32]).to_array();
            let mn4 = f32x4::from([r01[0], r01[2], r23[0], r23[2]]);
            let ex4 = f32x4::from([r01[1], r01[3], r23[1], r23[3]]);
            let inv_m4 = f32x4::from([
                K_INV_MAX_VAL[usize::from(nb0 & 0x1F)],
                K_INV_MAX_VAL[usize::from(nb1 & 0x1F)],
                K_INV_MAX_VAL[usize::from(nb2 & 0x1F)],
                K_INV_MAX_VAL[usize::from(nb3 & 0x1F)],
            ]);
            let o0 = bo0;
            let o1 = o0 + usize::from(nb0);
            let o2 = o1 + usize::from(nb1);
            let o3 = o2 + usize::from(nb2);
            bo0 = o3 + usize::from(nb3);
            let q0 = i32x4::from([
                unpack_1lane_win_u64(anim_buf, o0, nb0),
                unpack_1lane_win_u64(anim_buf, o1, nb1),
                unpack_1lane_win_u64(anim_buf, o2, nb2),
                unpack_1lane_win_u64(anim_buf, o3, nb3),
            ])
            .round_float();
            let v0 = acl_dequant_clip_f32x4(q0, inv_m4, ex4, mn4);
            let out4 = if same_f {
                v0
            } else {
                let p0 = bo1;
                let p1 = p0 + usize::from(nb0);
                let p2 = p1 + usize::from(nb1);
                let p3 = p2 + usize::from(nb2);
                bo1 = p3 + usize::from(nb3);
                let q1 = i32x4::from([
                    unpack_1lane_win_u64(anim_buf, p0, nb0),
                    unpack_1lane_win_u64(anim_buf, p1, nb1),
                    unpack_1lane_win_u64(anim_buf, p2, nb2),
                    unpack_1lane_win_u64(anim_buf, p3, nb3),
                ])
                .round_float();
                let v1 = acl_dequant_clip_f32x4(q1, inv_m4, ex4, mn4);
                rtm_lerp_f32x4(v0, v1, alpha_v)
            };
            writer.write_float1_4(i as u32, out4.to_array());
            i += 4;
        }
        for (&mb, rc8) in m_rem.iter().zip(r_rem.as_chunks::<8>().0) {
            let nb = K_BR_NUM_BITS_32[(mb & 0x1F) as usize];
            let mn = f32::from_le_bytes([rc8[0], rc8[1], rc8[2], rc8[3]]);
            let ex = f32::from_le_bytes([rc8[4], rc8[5], rc8[6], rc8[7]]);
            let inv_m = K_INV_MAX_VAL[usize::from(nb & 0x1F)];
            let q0 = unpack_1lane_win_u64(anim_buf, bo0, nb) as f32;
            bo0 += usize::from(nb);
            let v0 = ((q0 * inv_m) * ex) + mn;
            let val = if same_f {
                v0
            } else {
                let q1 = unpack_1lane_win_u64(anim_buf, bo1, nb) as f32;
                bo1 += usize::from(nb);
                let v1 = ((q1 * inv_m) * ex) + mn;
                rtm_lerp_f32(v0, v1, alpha)
            };
            writer.write_float1(i as u32, val);
            i += 1;
        }
        Ok(())
    }

    /// Decompresses a single track `track_index` at the current seek time into `writer`.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] if uninitialized, `track_index >= num_tracks`, or bitstream is corrupt.
    #[inline(always)]
    pub fn decompress_track<W: TrackWriter>(
        &self,
        track_index: u32,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let tracks = self
            .tracks
            .as_ref()
            .ok_or(GidgeeError::UninitializedContext)?;
        if (self.ctx_flags & (CTX_HAS_SEEKED | CTX_SINGLE_VAR_FAST))
            == (CTX_HAS_SEEKED | CTX_SINGLE_VAR_FAST)
        {
            let data = tracks.bytes;
            if let Some(hdr) = data.get(..84).and_then(|b| <&[u8; 84]>::try_from(b).ok()) {
                let u32_at =
                    |o: usize| u32::from_le_bytes([hdr[o], hdr[o + 1], hdr[o + 2], hdr[o + 3]]);
                let nt = u32_at(16);
                if track_index >= nt {
                    return Err(GidgeeError::TrackIndexOutOfBounds {
                        index: track_index,
                        num_tracks: nt,
                    });
                }
                let misc = u32_at(28);
                let need_r =
                    !writer.skip_all_rotations() && !writer.skip_track_rotation(track_index);
                let need_t =
                    !writer.skip_all_translations() && !writer.skip_track_translation(track_index);
                let need_s = ((misc & 1) != 0)
                    && !writer.skip_all_scales()
                    && !writer.skip_track_scale(track_index);
                return self.decompress_single_unstripped_var_fast(
                    tracks,
                    data,
                    hdr,
                    nt as usize,
                    misc,
                    track_index,
                    need_r,
                    need_t,
                    need_s,
                    writer,
                );
            }
        }
        if (self.ctx_flags & CTX_HAS_SEEKED) == 0 {
            return Err(GidgeeError::UninitializedContext);
        }
        let nt = tracks.num_tracks();
        if track_index >= nt {
            return Err(GidgeeError::TrackIndexOutOfBounds {
                index: track_index,
                num_tracks: nt,
            });
        }
        match tracks.track_type().category() {
            TrackCategory8::Transformf => {
                self.decompress_single_transform_track(tracks, track_index as usize, writer)
            }
            TrackCategory8::Scalarf => decompress_scalar_single_track(
                tracks,
                self.frame0,
                self.frame1,
                self.alpha,
                self.rounding_policy(),
                track_index as usize,
                writer,
            ),
            _ => Err(GidgeeError::TrackTypeMismatch),
        }
    }

    #[cfg(kani)]
    pub(crate) fn decompress_scalar_track<W: TrackWriter>(
        &self,
        track_index: u32,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let tracks = self
            .tracks
            .as_ref()
            .ok_or(GidgeeError::UninitializedContext)?;
        if (self.ctx_flags & CTX_HAS_SEEKED) == 0 {
            return Err(GidgeeError::UninitializedContext);
        }
        let nt = tracks.num_tracks();
        if track_index >= nt {
            return Err(GidgeeError::TrackIndexOutOfBounds {
                index: track_index,
                num_tracks: nt,
            });
        }
        if tracks.track_type().category() != TrackCategory8::Scalarf {
            return Err(GidgeeError::TrackTypeMismatch);
        }
        decompress_scalar_single_track(
            tracks,
            self.frame0,
            self.frame1,
            self.alpha,
            self.rounding_policy(),
            track_index as usize,
            writer,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn decompress_single_unstripped_var_fast<W: TrackWriter>(
        &self,
        tracks: &CompressedTracksView<'a>,
        data: &'a [u8],
        hdr: &[u8; 84],
        num_tracks: usize,
        misc: u32,
        bone_u32: u32,
        need_r: bool,
        need_t: bool,
        need_s: bool,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let u32_at = |o: usize| u32::from_le_bytes([hdr[o], hdr[o + 1], hdr[o + 2], hdr[o + 3]]);
        let target_idx = bone_u32 as usize;
        let fl = tracks.flags;
        let ((r_type, cr_idx, ar_idx), (t_type, ct_idx, at_idx), (s_type, cs_idx, as_idx)) =
            if (fl & (TV_ALL_ANIM_R | TV_ALL_ANIM_T)) == (TV_ALL_ANIM_R | TV_ALL_ANIM_T) && !need_s
            {
                ((2_u8, 0, target_idx), (2_u8, 0, target_idx), (0_u8, 0, 0))
            } else {
                let sub_types_off = TTH_OFF + (u32_at(72) as usize);
                count_sub_tracks_3_before_verified(
                    data,
                    sub_types_off,
                    num_tracks.div_ceil(16),
                    target_idx,
                    need_r,
                    need_t,
                    need_s,
                )
            };

        let def_s = if ((misc >> 1) & 1) == 0 {
            0.0_f32
        } else {
            1.0_f32
        };
        // Ultra-fast exit when requested bone has only default/constant sub-tracks (no anim stream work!)
        if (!need_r || r_type < 2) && (!need_t || t_type < 2) && (!need_s || s_type < 2) {
            let const_off = TTH_OFF + (u32_at(76) as usize);
            let consts_ok = (fl & TV_CONSTS_VERIFIED) != 0;
            if need_r {
                let q = if r_type == 0 {
                    Quat::IDENTITY
                } else {
                    let q = read_const_rotation(
                        data,
                        const_off,
                        cr_idx,
                        u32_at(52) as usize,
                        tracks.rot_fmt,
                    )?;
                    if consts_ok {
                        q
                    } else {
                        ensure_valid_quat(q)?
                    }
                };
                writer.write_rotation(bone_u32, q);
            }
            if need_t {
                if t_type == 0 {
                    writer.write_translation_vec3a(bone_u32, glam::Vec3A::ZERO);
                } else {
                    let const_t_base = const_off + (u32_at(52) as usize) * 12;
                    let off = const_t_base + ct_idx * 12;
                    if consts_ok {
                        if let Some(s16) = data.get(off..off + 16) {
                            let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                            writer.write_translation_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                        } else {
                            let tr = read_vec3_le(data, off)?;
                            writer.write_translation_vec3a(bone_u32, glam::Vec3A::from(tr));
                        }
                    } else {
                        let tr = read_vec3_le(data, off)?;
                        writer.write_translation(bone_u32, ensure_finite_vec3(tr)?);
                    }
                }
            }
            if need_s {
                if s_type == 0 {
                    writer.write_scale_vec3a(bone_u32, glam::Vec3A::splat(def_s));
                } else {
                    let const_s_base =
                        const_off + ((u32_at(52) as usize) + (u32_at(56) as usize)) * 12;
                    let off = const_s_base + cs_idx * 12;
                    if consts_ok {
                        if let Some(s16) = data.get(off..off + 16) {
                            let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                            writer.write_scale_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                        } else {
                            let sc = read_vec3_le(data, off)?;
                            writer.write_scale_vec3a(bone_u32, glam::Vec3A::from(sc));
                        }
                    } else {
                        let sc = read_vec3_le(data, off)?;
                        writer.write_scale(bone_u32, ensure_finite_vec3(sc)?);
                    }
                }
            }
            return Ok(());
        }

        let base_alpha = self.cached_base_alpha;
        let same_ctx = self.f0_sample == self.f1_sample || base_alpha <= 0.0;
        let pose_bits = self.f0_pose_bits as usize;
        let rot_bits = self.f0_rot_bits as usize;
        let fmt_ptr = self.f0_fmt_ptr as usize;
        let range_ptr = self.f0_range_ptr as usize;
        let anim_stream = &data[self.f0_anim_off as usize..];
        let f0_sb = (self.f0_sample as usize) * pose_bits;
        let f1_sb = if same_ctx {
            f0_sb
        } else {
            (self.f1_sample as usize) * pose_bits
        };
        let num_segs_gt_1 = u32_at(32) > 1;
        let num_anim_r = u32_at(40) as usize;
        let num_anim_t = u32_at(44) as usize;
        let rot_fmt_pad = (num_anim_r + 3) & !3;
        let rot_sr_bytes = if num_segs_gt_1 {
            num_anim_r.div_ceil(4) * 24
        } else {
            0
        };
        let const_off = TTH_OFF + (u32_at(76) as usize);
        let clip_range_off = TTH_OFF + (u32_at(80) as usize);
        let consts_ok = (fl & TV_CONSTS_VERIFIED) != 0;

        if need_r {
            let q = match r_type {
                0 => Quat::IDENTITY,
                1 => {
                    let q = read_const_rotation(
                        data,
                        const_off,
                        cr_idx,
                        u32_at(52) as usize,
                        tracks.rot_fmt,
                    )?;
                    if consts_ok {
                        q
                    } else {
                        ensure_valid_quat(q)?
                    }
                }
                _ => {
                    let m0 = data[fmt_ptr + ar_idx];
                    let nb0 = fmt5_to_nb_verified(m0 & 0x1F);
                    let comp0 = if tracks.rot_fmt == RotationFormat8::QuatfDropLargestVariable {
                        decode_dropped_component((m0 >> 5) & 0x03)
                    } else {
                        3
                    };
                    let r_rel0 = if nb0 == 0 {
                        0
                    } else {
                        sum_fmt_bits1_verified_in_data(data, fmt_ptr, ar_idx) * 3
                    };
                    let r_bit0 = f0_sb + r_rel0;
                    let r_bit1 = if same_ctx { r_bit0 } else { f1_sb + r_rel0 };
                    let q = decode_single_var_rot_lerp_inline(
                        data,
                        clip_range_off,
                        ar_idx,
                        num_anim_r,
                        num_segs_gt_1,
                        same_ctx,
                        true,
                        base_alpha,
                        anim_stream,
                        anim_stream,
                        range_ptr,
                        range_ptr,
                        r_bit0,
                        r_bit1,
                        nb0,
                        nb0,
                        comp0,
                        comp0,
                    )?;
                    if (fl & TV_ROT_RANGES_SAFE) != 0 && nb0 < 32 {
                        q
                    } else {
                        ensure_valid_quat(q)?
                    }
                }
            };
            writer.write_rotation(bone_u32, q);
        }

        if need_t {
            match t_type {
                0 => writer.write_translation_vec3a(bone_u32, glam::Vec3A::ZERO),
                1 => {
                    let off = const_off + (u32_at(52) as usize) * 12 + ct_idx * 12;
                    if consts_ok {
                        if let Some(s16) = data.get(off..off + 16) {
                            let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                            writer.write_translation_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                        } else {
                            let tr = read_vec3_le(data, off)?;
                            writer.write_translation_vec3a(bone_u32, glam::Vec3A::from(tr));
                        }
                    } else {
                        let tr = read_vec3_le(data, off)?;
                        writer.write_translation(bone_u32, ensure_finite_vec3(tr)?);
                    }
                }
                _ => {
                    let fbase0 = fmt_ptr + rot_fmt_pad;
                    let nb0 = fmt5_to_nb_verified(data[fbase0 + at_idx] & 0x1F);
                    let t_rel0 = if nb0 == 0 {
                        0
                    } else {
                        sum_fmt_bits1_verified_in_data(data, fbase0, at_idx) * 3
                    };
                    let t_bit0 = f0_sb + rot_bits + t_rel0;
                    let t_bit1 = if same_ctx {
                        t_bit0
                    } else {
                        f1_sb + rot_bits + t_rel0
                    };
                    let clip_t_base = clip_range_off + num_anim_r * 24;
                    let tr_v = decode_single_var_vec3_lerp_f32x4(
                        data,
                        clip_t_base,
                        range_ptr + rot_sr_bytes,
                        range_ptr + rot_sr_bytes,
                        at_idx,
                        num_segs_gt_1,
                        same_ctx,
                        true,
                        base_alpha,
                        anim_stream,
                        anim_stream,
                        t_bit0,
                        t_bit1,
                        nb0,
                        nb0,
                    )?;
                    if !((fl & TV_TRANS_RANGES_SAFE) != 0 && nb0 < 32) && !f32x4_all_finite(tr_v) {
                        return Err(GidgeeError::CorruptedHeader("non-finite vector sample"));
                    }
                    let v4: Vec4 = bytemuck::cast(tr_v);
                    writer.write_translation_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                }
            }
        }

        if need_s {
            match s_type {
                0 => writer.write_scale_vec3a(bone_u32, glam::Vec3A::splat(def_s)),
                1 => {
                    let off = const_off
                        + ((u32_at(52) as usize) + (u32_at(56) as usize)) * 12
                        + cs_idx * 12;
                    if consts_ok {
                        if let Some(s16) = data.get(off..off + 16) {
                            let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                            writer.write_scale_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                        } else {
                            let sc = read_vec3_le(data, off)?;
                            writer.write_scale_vec3a(bone_u32, glam::Vec3A::from(sc));
                        }
                    } else {
                        let sc = read_vec3_le(data, off)?;
                        writer.write_scale(bone_u32, ensure_finite_vec3(sc)?);
                    }
                }
                _ => {
                    let sbase0 = fmt_ptr + rot_fmt_pad + num_anim_t;
                    let nb0 = fmt5_to_nb_verified(data[sbase0 + as_idx] & 0x1F);
                    let s_rel0 = if nb0 == 0 {
                        0
                    } else {
                        sum_fmt_bits1_verified_in_data(data, sbase0, as_idx) * 3
                    };
                    let trans_bits = self.f0_trans_bits as usize;
                    let s_bit0 = f0_sb + rot_bits + trans_bits + s_rel0;
                    let s_bit1 = if same_ctx {
                        s_bit0
                    } else {
                        f1_sb + rot_bits + trans_bits + s_rel0
                    };
                    let clip_s_base = clip_range_off + (num_anim_r + num_anim_t) * 24;
                    let s_sr_off = rot_sr_bytes + if num_segs_gt_1 { num_anim_t * 6 } else { 0 };
                    let sc_v = decode_single_var_vec3_lerp_f32x4(
                        data,
                        clip_s_base,
                        range_ptr + s_sr_off,
                        range_ptr + s_sr_off,
                        as_idx,
                        num_segs_gt_1,
                        same_ctx,
                        true,
                        base_alpha,
                        anim_stream,
                        anim_stream,
                        s_bit0,
                        s_bit1,
                        nb0,
                        nb0,
                    )?;
                    if !((fl & TV_SCALE_RANGES_SAFE) != 0 && nb0 < 32) && !f32x4_all_finite(sc_v) {
                        return Err(GidgeeError::CorruptedHeader("non-finite vector sample"));
                    }
                    let v4: Vec4 = bytemuck::cast(sc_v);
                    writer.write_scale_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn decompress_scalar_impl<W: TrackWriter>(
        &self,
        tracks: &CompressedTracksView<'a>,
        target_track: Option<usize>,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let rp_pol = self.rounding_policy();
        if target_track.is_none()
            && tracks.all_simple_var()
            && tracks.track_type() == TrackType8::Float3f
            && rp_pol != SampleRoundingPolicy::PerTrack
        {
            return self.decompress_scalar_f3f_fast(tracks, writer);
        }
        decompress_scalar_frames(
            tracks,
            self.frame0,
            self.frame1,
            self.alpha,
            rp_pol,
            target_track,
            writer,
        )
    }

    #[inline(always)]
    fn decompress_single_transform_track<W: TrackWriter>(
        &self,
        tracks: &CompressedTracksView<'a>,
        target_idx: usize,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        let rp_pol = self.rounding_policy();
        if (self.ctx_flags & CTX_CACHED_VALID) != 0 {
            let (f0_ctx, f1_ctx) = self.reconstruct_cached_pair(tracks.as_bytes());
            return decompress_single_transform_with_ctx(
                tracks,
                target_idx,
                &f0_ctx,
                &f1_ctx,
                self.cached_base_alpha,
                rp_pol,
                writer,
            );
        }
        let tth = tracks.tth();
        let (f0_ctx, f1_ctx, base_alpha) = self.resolve_transform_keyframes(
            tracks,
            tth.num_segs as usize,
            tth.seg_hdr_off as usize,
            tth.num_anim_var as usize,
            tth.num_anim_s as usize,
            tracks.track_type() == TrackType8::Vqsf,
            tth.scale_fmt,
        )?;
        decompress_single_transform_with_ctx(
            tracks, target_idx, &f0_ctx, &f1_ctx, base_alpha, rp_pol, writer,
        )
    }

    #[inline]
    fn decompress_transform_impl<W: TrackWriter>(
        &self,
        tracks: &CompressedTracksView<'a>,
        target_track: Option<usize>,
        writer: &mut W,
    ) -> Result<(), GidgeeError> {
        if let Some(idx) = target_track {
            return self.decompress_single_transform_track(tracks, idx, writer);
        }
        let rp_pol = self.rounding_policy();
        if (self.ctx_flags & CTX_CACHED_VALID) != 0 {
            let (f0_ctx, f1_ctx) = self.reconstruct_cached_pair(tracks.as_bytes());
            return decompress_transform_with_ctx(
                tracks,
                &f0_ctx,
                &f1_ctx,
                self.cached_base_alpha,
                rp_pol,
                writer,
            );
        }
        let tth = tracks.tth();
        let (f0_ctx, f1_ctx, base_alpha) = self.resolve_transform_keyframes(
            tracks,
            tth.num_segs as usize,
            tth.seg_hdr_off as usize,
            tth.num_anim_var as usize,
            tth.num_anim_s as usize,
            tracks.track_type() == TrackType8::Vqsf,
            tth.scale_fmt,
        )?;
        decompress_transform_with_ctx(tracks, &f0_ctx, &f1_ctx, base_alpha, rp_pol, writer)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn resolve_transform_keyframes(
        &self,
        tracks: &CompressedTracksView<'a>,
        num_segs: usize,
        seg_hdr_off: usize,
        num_anim_var: usize,
        num_anim_s: usize,
        has_uniform_scale: bool,
        scale_fmt: VectorFormat8,
    ) -> Result<(SegmentSampleCtx<'a>, SegmentSampleCtx<'a>, f32), GidgeeError> {
        resolve_transform_keyframes_raw(
            tracks,
            self.db_view(),
            self.frame0,
            self.frame1,
            self.alpha,
            num_segs,
            seg_hdr_off,
            num_anim_var,
            num_anim_s,
            has_uniform_scale,
            scale_fmt,
        )
    }
}

#[inline(always)]
fn mask_xyz_f32x4(v: f32x4) -> f32x4 {
    let vi: i32x4 = bytemuck::cast(v);
    bytemuck::cast(vi & i32x4::from_array([-1, -1, -1, 0]))
}

#[inline(always)]
fn read_u128_as_f32x4(b: &[u8; 16]) -> f32x4 {
    f32x4::from_array([
        f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
    ])
}

#[inline(always)]
fn read_scalar_range_const<const NCOMP: usize>(rblk: &[u8]) -> Option<(f32x4, f32x4)> {
    match NCOMP {
        1 => {
            let b: &[u8; 8] = rblk.get(..8)?.try_into().ok()?;
            Some((
                f32x4::from_array([f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 0.0, 0.0, 0.0]),
                f32x4::from_array([f32::from_le_bytes([b[4], b[5], b[6], b[7]]), 0.0, 0.0, 0.0]),
            ))
        }
        2 => {
            let b: &[u8; 16] = rblk.get(..16)?.try_into().ok()?;
            Some((
                f32x4::from_array([
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    0.0,
                    0.0,
                ]),
                f32x4::from_array([
                    f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                    0.0,
                    0.0,
                ]),
            ))
        }
        3 => {
            if let Some(b28) = rblk.get(..28).and_then(|x| <&[u8; 28]>::try_from(x).ok()) {
                let b0: &[u8; 16] = b28[0..16].try_into().ok()?;
                let b1: &[u8; 16] = b28[12..28].try_into().ok()?;
                return Some((
                    mask_xyz_f32x4(read_u128_as_f32x4(b0)),
                    mask_xyz_f32x4(read_u128_as_f32x4(b1)),
                ));
            }
            let b: &[u8; 24] = rblk.get(..24)?.try_into().ok()?;
            Some((
                f32x4::from_array([
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    0.0,
                ]),
                f32x4::from_array([
                    f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                    f32::from_le_bytes([b[16], b[17], b[18], b[19]]),
                    f32::from_le_bytes([b[20], b[21], b[22], b[23]]),
                    0.0,
                ]),
            ))
        }
        _ => {
            let b: &[u8; 32] = rblk.get(..32)?.try_into().ok()?;
            Some((
                f32x4::from_array([
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                ]),
                f32x4::from_array([
                    f32::from_le_bytes([b[16], b[17], b[18], b[19]]),
                    f32::from_le_bytes([b[20], b[21], b[22], b[23]]),
                    f32::from_le_bytes([b[24], b[25], b[26], b[27]]),
                    f32::from_le_bytes([b[28], b[29], b[30], b[31]]),
                ]),
            ))
        }
    }
}

#[repr(C, align(32))]
#[derive(Copy, Clone)]
struct SimdUnpackLutEntry {
    shuf: [u8; 16],
    #[cfg(any(
        target_feature = "avx2",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    shl: [u32; 4],
    #[cfg(not(any(
        target_feature = "avx2",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    mul: [i32; 4],
}

const fn build_simd_unpack_lut<const LANES: usize>() -> [SimdUnpackLutEntry; 256] {
    let zero_entry = SimdUnpackLutEntry {
        shuf: [0x80; 16],
        #[cfg(any(
            target_feature = "avx2",
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        shl: [0; 4],
        #[cfg(not(any(
            target_feature = "avx2",
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        mul: [0; 4],
    };
    let mut table = [zero_entry; 256];
    let mut nb = 1_usize;
    while nb <= 23 {
        let mut sub = 0_usize;
        while sub < 8 {
            let mut shuf = [0x80_u8; 16];
            #[cfg(any(
                target_feature = "avx2",
                all(target_arch = "aarch64", target_feature = "neon")
            ))]
            let mut shl = [0_u32; 4];
            #[cfg(not(any(
                target_feature = "avx2",
                all(target_arch = "aarch64", target_feature = "neon")
            )))]
            let mut mul = [0_i32; 4];

            let mut k = 0_usize;
            while k < LANES {
                let s_k = sub + k * nb;
                let b_k = s_k >> 3;
                let sub_k = (s_k & 7) as u32;
                shuf[4 * k] = (b_k + 3) as u8;
                shuf[4 * k + 1] = (b_k + 2) as u8;
                shuf[4 * k + 2] = (b_k + 1) as u8;
                shuf[4 * k + 3] = b_k as u8;
                #[cfg(any(
                    target_feature = "avx2",
                    all(target_arch = "aarch64", target_feature = "neon")
                ))]
                {
                    shl[k] = sub_k;
                }
                #[cfg(not(any(
                    target_feature = "avx2",
                    all(target_arch = "aarch64", target_feature = "neon")
                )))]
                {
                    mul[k] = 1_i32 << sub_k;
                }
                k += 1;
            }
            table[(nb << 3) | sub] = SimdUnpackLutEntry {
                shuf,
                #[cfg(any(
                    target_feature = "avx2",
                    all(target_arch = "aarch64", target_feature = "neon")
                ))]
                shl,
                #[cfg(not(any(
                    target_feature = "avx2",
                    all(target_arch = "aarch64", target_feature = "neon")
                )))]
                mul,
            };
            sub += 1;
        }
        nb += 1;
    }
    table
}

static K_SIMD_UNPACK_3_LUT: [SimdUnpackLutEntry; 256] = build_simd_unpack_lut::<3>();
static K_SIMD_UNPACK_4_LUT: [SimdUnpackLutEntry; 256] = build_simd_unpack_lut::<4>();

#[inline(always)]
fn simd_unpack_16_with_entry(raw16: &[u8; 16], entry: &SimdUnpackLutEntry, nb: u8) -> i32x4 {
    let raw_v: u8x16 = wide::bytemuck::cast(*raw16);
    let shuf_v: u8x16 = wide::bytemuck::cast(entry.shuf);
    let be_u32: u32x4 = wide::bytemuck::cast(raw_v.shuffle(shuf_v));
    #[cfg(any(
        target_feature = "avx2",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    let aligned: u32x4 = {
        let shl_v: u32x4 = wide::bytemuck::cast(entry.shl);
        be_u32.unbounded_shl(shl_v)
    };
    #[cfg(not(any(
        target_feature = "avx2",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    let aligned: u32x4 = {
        let mul_v: i32x4 = wide::bytemuck::cast(entry.mul);
        let be_i32: i32x4 = wide::bytemuck::cast(be_u32);
        wide::bytemuck::cast(be_i32 * mul_v)
    };
    let rshift = 32_u32.wrapping_sub(u32::from(nb)) & 31;
    wide::bytemuck::cast(aligned >> rshift)
}

#[inline(always)]
fn unpack_3lane_win_i32x4(anim_win: &[u8], bit_off: usize, nb: u8) -> i32x4 {
    let byte_idx = bit_off >> 3;
    let lut_idx = ((usize::from(nb) & 31) << 3) | (bit_off & 7);
    let mut raw16 = [0_u8; 16];
    raw16.copy_from_slice(&anim_win[byte_idx..byte_idx + 16]);
    simd_unpack_16_with_entry(&raw16, &K_SIMD_UNPACK_3_LUT[lut_idx], nb)
}

#[inline(always)]
fn unpack_3lane_win_f32x4(anim_win: &[u8], bit_off: usize, nb: u8) -> f32x4 {
    unpack_3lane_win_i32x4(anim_win, bit_off, nb).round_float()
}

#[inline(always)]
fn unpack_3lane_simd_i32x4(anim_stream: &[u8], bit_off: usize, nb: u8) -> Option<i32x4> {
    let byte_idx = bit_off >> 3;
    let lut_idx = ((usize::from(nb) & 31) << 3) | (bit_off & 7);
    if let Some(raw16) = anim_stream
        .get(byte_idx..byte_idx + 16)
        .and_then(|s| <&[u8; 16]>::try_from(s).ok())
    {
        return Some(simd_unpack_16_with_entry(
            raw16,
            &K_SIMD_UNPACK_3_LUT[lut_idx],
            nb,
        ));
    }
    unpack_3lane_tail_i32x4(anim_stream, bit_off, nb)
}

#[cold]
#[inline(never)]
fn unpack_3lane_tail_i32x4(anim_stream: &[u8], bit_off: usize, nb: u8) -> Option<i32x4> {
    if nb == 0 || nb == 31 {
        return Some(i32x4::splat(0));
    }
    let st = usize::from(nb);
    let q0 = read_bits_be_u32(anim_stream, bit_off, nb).ok()?;
    let q1 = read_bits_be_u32(anim_stream, bit_off + st, nb).ok()?;
    let q2 = read_bits_be_u32(anim_stream, bit_off + st * 2, nb).ok()?;
    #[allow(clippy::cast_possible_wrap)]
    Some(i32x4::from_array([q0 as i32, q1 as i32, q2 as i32, 0]))
}

#[inline(always)]
fn unpack_3lane_simd_f32x4(anim_stream: &[u8], bit_off: usize, nb: u8) -> Option<f32x4> {
    Some(unpack_3lane_simd_i32x4(anim_stream, bit_off, nb)?.round_float())
}

#[inline(always)]
fn unpack_nlane_const_i32x4<const NCOMP: usize>(
    anim_stream: &[u8],
    bit_off: usize,
    nb: u8,
) -> Result<i32x4, GidgeeError> {
    let byte_idx = bit_off >> 3;
    let lut_idx = ((usize::from(nb) & 31) << 3) | (bit_off & 7);
    if let Some(raw16) = anim_stream
        .get(byte_idx..byte_idx + 16)
        .and_then(|s| <&[u8; 16]>::try_from(s).ok())
    {
        if NCOMP == 3 {
            return Ok(simd_unpack_16_with_entry(
                raw16,
                &K_SIMD_UNPACK_3_LUT[lut_idx],
                nb,
            ));
        }
        let v = simd_unpack_16_with_entry(raw16, &K_SIMD_UNPACK_4_LUT[lut_idx], nb);
        let masked = match NCOMP {
            1 => v & i32x4::from_array([-1, 0, 0, 0]),
            2 => v & i32x4::from_array([-1, -1, 0, 0]),
            _ => v,
        };
        return Ok(masked);
    }
    unpack_nlane_const_tail_i32x4::<NCOMP>(anim_stream, bit_off, nb)
}

#[cold]
#[inline(never)]
fn unpack_nlane_const_tail_i32x4<const NCOMP: usize>(
    anim_stream: &[u8],
    bit_off: usize,
    nb: u8,
) -> Result<i32x4, GidgeeError> {
    let stride = usize::from(nb);
    let q0 = read_bits_be_u32(anim_stream, bit_off, nb)?;
    let q1 = if NCOMP >= 2 {
        read_bits_be_u32(anim_stream, bit_off + stride, nb)?
    } else {
        0
    };
    let q2 = if NCOMP >= 3 {
        read_bits_be_u32(anim_stream, bit_off + stride * 2, nb)?
    } else {
        0
    };
    let q3 = if NCOMP >= 4 {
        read_bits_be_u32(anim_stream, bit_off + stride * 3, nb)?
    } else {
        0
    };
    #[allow(clippy::cast_possible_wrap)]
    Ok(i32x4::from_array([
        q0 as i32, q1 as i32, q2 as i32, q3 as i32,
    ]))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_scalar_const_or_raw<const NCOMP: usize>(
    data: &[u8],
    anim_buf: &[u8],
    br: u8,
    interp_mode: u8,
    cp: &mut usize,
    bit_in_frame: &mut usize,
    f0_base: usize,
    f1_base: usize,
    same_frame: bool,
    eff_alpha: f32,
) -> Result<f32x4, GidgeeError> {
    if br == 0 {
        let cblk = data
            .get(*cp..*cp + 4 * NCOMP)
            .ok_or(GidgeeError::CorruptedHeader("scalar const truncated"))?;
        *cp += 4 * NCOMP;
        let mut arr = [0.0_f32; 4];
        for (k, slot) in arr.iter_mut().enumerate().take(NCOMP) {
            *slot = read_f32_le(cblk, k * 4)?;
        }
        Ok(f32x4::from_array(arr))
    } else {
        let extra = usize::from(interp_mode == 1);
        let off = *bit_in_frame + extra;
        let bo0 = f0_base
            .checked_add(off)
            .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
        let bo1 = f1_base
            .checked_add(off)
            .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
        *bit_in_frame += extra + 32 * NCOMP;
        let mut arr = [0.0_f32; 4];
        for (k, slot) in arr.iter_mut().enumerate().take(NCOMP) {
            let a0 = read_raw_f32_be(anim_buf, bo0 + 32 * k)?;
            *slot = if same_frame || eff_alpha <= 0.0 {
                a0
            } else {
                let a1 = read_raw_f32_be(anim_buf, bo1 + 32 * k)?;
                (a1 * eff_alpha) + (a0 - (a0 * eff_alpha))
            };
        }
        Ok(f32x4::from_array(arr))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_scalar_out_v<const NCOMP: usize, const IS_VEC4: bool, W: TrackWriter>(
    writer: &mut W,
    track_u32: u32,
    out_v: f32x4,
) {
    match NCOMP {
        1 => writer.write_float1(track_u32, out_v.to_array()[0]),
        2 => {
            let arr = out_v.to_array();
            writer.write_float2(track_u32, [arr[0], arr[1]]);
        }
        3 => writer.write_float3_simd4(track_u32, out_v.to_array()),
        _ => {
            if IS_VEC4 {
                writer.write_vector4(track_u32, bytemuck::cast(out_v));
            } else {
                writer.write_float4(track_u32, out_v.to_array());
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline]
fn decompress_scalar_all_typed<const NCOMP: usize, const IS_VEC4: bool, W: TrackWriter>(
    data: &[u8],
    meta_slice: &[u8],
    anim_buf: &[u8],
    all_simple_var: bool,
    bits_per_frame: usize,
    mut cp: usize,
    mut rp: usize,
    f0_base: usize,
    f1_base: usize,
    same_frame: bool,
    alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let is_per_track_round = rounding_policy == SampleRoundingPolicy::PerTrack;
    let alpha_splat = f32x4::splat(alpha);

    if all_simple_var
        && !is_per_track_round
        && alpha.is_finite()
        && f0_base.checked_add(bits_per_frame).is_some()
        && f1_base.checked_add(bits_per_frame).is_some()
    {
        let num_tracks = meta_slice.len();
        let range_bytes = num_tracks * (8 * NCOMP);
        if let Some(range_all) = data.get(rp..rp + range_bytes) {
            let mut bo0 = f0_base;
            if same_frame || alpha <= 0.0 {
                for (i, (&meta_byte, rchunk)) in meta_slice
                    .iter()
                    .zip(range_all.chunks_exact(8 * NCOMP))
                    .enumerate()
                {
                    let nb = K_BR_NUM_BITS_32[(meta_byte & 0x1F) as usize];
                    let (mn_v, ex_v) = read_scalar_range_const::<NCOMP>(rchunk)
                        .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?;
                    let q0_i = unpack_nlane_const_i32x4::<NCOMP>(anim_buf, bo0, nb)?;
                    bo0 += usize::from(nb) * NCOMP;
                    let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
                    let out_v = acl_dequant_clip_f32x4(q0_i.round_float(), inv_m, ex_v, mn_v);
                    #[allow(clippy::cast_possible_truncation)]
                    write_scalar_out_v::<NCOMP, IS_VEC4, W>(writer, i as u32, out_v);
                }
            } else {
                let mut bo1 = f1_base;
                for (i, (&meta_byte, rchunk)) in meta_slice
                    .iter()
                    .zip(range_all.chunks_exact(8 * NCOMP))
                    .enumerate()
                {
                    let nb = K_BR_NUM_BITS_32[(meta_byte & 0x1F) as usize];
                    let (mn_v, ex_v) = read_scalar_range_const::<NCOMP>(rchunk)
                        .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?;
                    let q0_i = unpack_nlane_const_i32x4::<NCOMP>(anim_buf, bo0, nb)?;
                    let q1_i = unpack_nlane_const_i32x4::<NCOMP>(anim_buf, bo1, nb)?;
                    let step_bits = usize::from(nb) * NCOMP;
                    bo0 += step_bits;
                    bo1 += step_bits;
                    let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
                    let v0 = acl_dequant_clip_f32x4(q0_i.round_float(), inv_m, ex_v, mn_v);
                    let v1 = acl_dequant_clip_f32x4(q1_i.round_float(), inv_m, ex_v, mn_v);
                    let out_v = rtm_lerp_f32x4(v0, v1, alpha_splat);
                    #[allow(clippy::cast_possible_truncation)]
                    write_scalar_out_v::<NCOMP, IS_VEC4, W>(writer, i as u32, out_v);
                }
            }
            return Ok(());
        }
    }

    let mut bit_in_frame = 0_usize;
    for (i, &meta_byte) in meta_slice.iter().enumerate() {
        let br = meta_byte & 0x1F;
        if br > 24 {
            return Err(GidgeeError::CorruptedHeader("invalid scalar bit rate"));
        }
        let interp_mode = (meta_byte >> 5) & 0x03;
        #[allow(clippy::cast_possible_truncation)]
        let track_u32 = i as u32;
        let (eff_alpha, eff_alpha_v) = if is_per_track_round {
            let a = writer
                .rounding_policy(rounding_policy, track_u32)
                .apply(alpha);
            (a, f32x4::splat(a))
        } else if interp_mode == 2 {
            (0.0, f32x4::splat(0.0))
        } else {
            (alpha, alpha_splat)
        };

        let out_v: f32x4 = if br > 0 && br < 24 {
            let nb = K_BIT_RATE_NUM_BITS[br as usize];
            let extra = usize::from(interp_mode == 1);
            let (mn_v, ex_v) = read_scalar_range_const::<NCOMP>(
                data.get(rp..)
                    .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?,
            )
            .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?;
            rp += 8 * NCOMP;
            let off = bit_in_frame + extra;
            let bo0 = f0_base.wrapping_add(off);
            if bo0 < f0_base {
                return Err(GidgeeError::CorruptedHeader("scalar bit offset overflow"));
            }
            let q0_i = unpack_nlane_const_i32x4::<NCOMP>(anim_buf, bo0, nb)?;
            let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
            bit_in_frame += extra + usize::from(nb) * NCOMP;
            if same_frame || eff_alpha <= 0.0 {
                ((q0_i.round_float() * inv_m) * ex_v) + mn_v
            } else {
                let bo1 = f1_base.wrapping_add(off);
                if bo1 < f1_base {
                    return Err(GidgeeError::CorruptedHeader("scalar bit offset overflow"));
                }
                let q1_i = unpack_nlane_const_i32x4::<NCOMP>(anim_buf, bo1, nb)?;
                let v0v = ((q0_i.round_float() * inv_m) * ex_v) + mn_v;
                let v1v = ((q1_i.round_float() * inv_m) * ex_v) + mn_v;
                (v1v * eff_alpha_v) + (v0v - (v0v * eff_alpha_v))
            }
        } else {
            decode_scalar_const_or_raw::<NCOMP>(
                data,
                anim_buf,
                br,
                interp_mode,
                &mut cp,
                &mut bit_in_frame,
                f0_base,
                f1_base,
                same_frame,
                eff_alpha,
            )?
        };

        if !f32x4_all_finite(out_v) {
            return Err(GidgeeError::CorruptedHeader("non-finite scalar sample"));
        }
        write_scalar_out_v::<NCOMP, IS_VEC4, W>(writer, track_u32, out_v);
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn decompress_scalar_frames<W: TrackWriter>(
    tracks: &CompressedTracksView<'_>,
    frame0: u32,
    frame1: u32,
    alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    target_track: Option<usize>,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let data = tracks.as_bytes();
    let num_tracks = tracks.num_tracks() as usize;
    let ttype = tracks.track_type();
    let sth = tracks.sth();

    let bits_per_frame = sth.bits_per_frame as usize;
    let meta_off = sth.meta_off as usize;
    let cp = sth.const_off as usize;
    let rp = sth.range_off as usize;
    let anim_base = sth.anim_off as usize;

    let meta_slice = data
        .get(meta_off..meta_off + num_tracks)
        .ok_or(GidgeeError::CorruptedHeader("scalar metadata truncated"))?;
    let anim_buf = data.get(anim_base..).ok_or(GidgeeError::CorruptedHeader(
        "scalar animated stream truncated",
    ))?;

    let same_frame = frame1 == frame0;
    let f0_base = (frame0 as usize)
        .checked_mul(bits_per_frame)
        .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
    let f1_base = if same_frame {
        f0_base
    } else {
        (frame1 as usize)
            .checked_mul(bits_per_frame)
            .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?
    };

    if let Some(target_idx) = target_track {
        return decompress_scalar_single_track(
            tracks,
            frame0,
            frame1,
            alpha,
            rounding_policy,
            target_idx,
            writer,
        );
    }

    match ttype {
        TrackType8::Float1f => decompress_scalar_all_typed::<1, false, W>(
            data,
            meta_slice,
            anim_buf,
            sth.all_simple_var,
            bits_per_frame,
            cp,
            rp,
            f0_base,
            f1_base,
            same_frame,
            alpha,
            rounding_policy,
            writer,
        ),
        TrackType8::Float2f => decompress_scalar_all_typed::<2, false, W>(
            data,
            meta_slice,
            anim_buf,
            sth.all_simple_var,
            bits_per_frame,
            cp,
            rp,
            f0_base,
            f1_base,
            same_frame,
            alpha,
            rounding_policy,
            writer,
        ),
        TrackType8::Float3f => decompress_scalar_all_typed::<3, false, W>(
            data,
            meta_slice,
            anim_buf,
            sth.all_simple_var,
            bits_per_frame,
            cp,
            rp,
            f0_base,
            f1_base,
            same_frame,
            alpha,
            rounding_policy,
            writer,
        ),
        TrackType8::Float4f => decompress_scalar_all_typed::<4, false, W>(
            data,
            meta_slice,
            anim_buf,
            sth.all_simple_var,
            bits_per_frame,
            cp,
            rp,
            f0_base,
            f1_base,
            same_frame,
            alpha,
            rounding_policy,
            writer,
        ),
        TrackType8::Vector4f => decompress_scalar_all_typed::<4, true, W>(
            data,
            meta_slice,
            anim_buf,
            sth.all_simple_var,
            bits_per_frame,
            cp,
            rp,
            f0_base,
            f1_base,
            same_frame,
            alpha,
            rounding_policy,
            writer,
        ),
        _ => Err(GidgeeError::TrackTypeMismatch),
    }
}

#[allow(clippy::too_many_lines)]
fn decompress_scalar_single_track<W: TrackWriter>(
    tracks: &CompressedTracksView<'_>,
    frame0: u32,
    frame1: u32,
    alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    target_idx: usize,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let data = tracks.as_bytes();
    let num_tracks = tracks.num_tracks() as usize;
    let ttype = tracks.track_type();
    let ncomp = ttype.scalar_components();
    let sth = tracks.sth();

    let bits_per_frame = sth.bits_per_frame as usize;
    let meta_off = sth.meta_off as usize;
    let mut cp = sth.const_off as usize;
    let mut rp = sth.range_off as usize;
    let anim_base = sth.anim_off as usize;

    let meta_slice = data
        .get(meta_off..meta_off + num_tracks)
        .ok_or(GidgeeError::CorruptedHeader("scalar metadata truncated"))?;
    let anim_buf = data.get(anim_base..).ok_or(GidgeeError::CorruptedHeader(
        "scalar animated stream truncated",
    ))?;

    let same_frame = frame1 == frame0;
    let f0_base = (frame0 as usize)
        .checked_mul(bits_per_frame)
        .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
    let f1_base = if same_frame {
        f0_base
    } else {
        (frame1 as usize)
            .checked_mul(bits_per_frame)
            .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?
    };

    let is_per_track_round = rounding_policy == SampleRoundingPolicy::PerTrack;
    let const_stride = 4 * ncomp;
    let range_stride = 8 * ncomp;
    let mut bit_in_frame = 0_usize;

    let mut i = 0_usize;
    while i < num_tracks {
        let meta_byte = meta_slice[i];
        let br = meta_byte & 0x1F;
        if br > 24 {
            return Err(GidgeeError::CorruptedHeader("invalid scalar bit rate"));
        }
        let interp_mode = (meta_byte >> 5) & 0x03;
        let extra = usize::from(interp_mode == 1);
        let nb = K_BIT_RATE_NUM_BITS[br as usize];
        let track_bits = if br == 0 {
            0
        } else {
            extra + usize::from(nb) * ncomp
        };

        if target_idx != i {
            if br == 0 {
                cp = cp
                    .checked_add(const_stride)
                    .ok_or(GidgeeError::CorruptedHeader("scalar const offset overflow"))?;
            } else if br < 24 {
                rp = rp
                    .checked_add(range_stride)
                    .ok_or(GidgeeError::CorruptedHeader("scalar range offset overflow"))?;
            }
            bit_in_frame = bit_in_frame
                .checked_add(track_bits)
                .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
            i += 1;
            continue;
        }

        #[allow(clippy::cast_possible_truncation)]
        let track_u32 = i as u32;
        let eff_alpha = if is_per_track_round {
            writer
                .rounding_policy(rounding_policy, track_u32)
                .apply(alpha)
        } else if interp_mode == 2 {
            0.0
        } else {
            alpha
        };

        let out: [f32; 4] = if br == 0 {
            let cblk = data
                .get(cp..cp + const_stride)
                .ok_or(GidgeeError::CorruptedHeader("scalar const truncated"))?;
            let mut v = [0.0_f32; 4];
            let mut k = 0_usize;
            while k < ncomp && k < 4 {
                let val = read_f32_le(cblk, k * 4)?;
                if !val.is_finite() {
                    return Err(GidgeeError::CorruptedHeader("non-finite scalar const"));
                }
                v[k] = val;
                k += 1;
            }
            v
        } else if br == 24 {
            let off_in_frame = bit_in_frame
                .checked_add(extra)
                .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
            let bo0 = f0_base
                .checked_add(off_in_frame)
                .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
            let bo1 = f1_base
                .checked_add(off_in_frame)
                .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
            let mut v = [0.0_f32; 4];
            let mut k = 0_usize;
            while k < ncomp && k < 4 {
                let a0 = read_raw_f32_be(anim_buf, bo0 + 32 * k)?;
                let val = if same_frame || eff_alpha <= 0.0 {
                    a0
                } else {
                    let a1 = read_raw_f32_be(anim_buf, bo1 + 32 * k)?;
                    rtm_lerp_f32(a0, a1, eff_alpha)
                };
                if !val.is_finite() {
                    return Err(GidgeeError::CorruptedHeader("non-finite scalar raw sample"));
                }
                v[k] = val;
                k += 1;
            }
            v
        } else {
            let rblk = data
                .get(rp..rp + range_stride)
                .ok_or(GidgeeError::CorruptedHeader("scalar range truncated"))?;
            let (mn_v, ex_v) = read_scalar_range_simd(rblk, ncomp)?;
            let off_in_frame = bit_in_frame + extra;
            let bo0 = f0_base
                .checked_add(off_in_frame)
                .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
            let q0 = unpack_nlane_be_le23(anim_buf, bo0, nb, ncomp)?;
            let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
            let v0v = ((u32x4_to_f32x4(q0[0], q0[1], q0[2], q0[3]) * inv_m) * ex_v) + mn_v;
            let out_v = if same_frame || eff_alpha <= 0.0 {
                v0v
            } else {
                let bo1 = f1_base
                    .checked_add(off_in_frame)
                    .ok_or(GidgeeError::CorruptedHeader("scalar bit offset overflow"))?;
                let q1 = unpack_nlane_be_le23(anim_buf, bo1, nb, ncomp)?;
                let v1v = ((u32x4_to_f32x4(q1[0], q1[1], q1[2], q1[3]) * inv_m) * ex_v) + mn_v;
                rtm_lerp_f32x4(v0v, v1v, f32x4::splat(eff_alpha))
            };
            if !f32x4_all_finite(out_v) {
                return Err(GidgeeError::CorruptedHeader(
                    "non-finite quantized scalar sample",
                ));
            }
            out_v.to_array()
        };

        match ttype {
            TrackType8::Float1f => writer.write_float1(track_u32, out[0]),
            TrackType8::Float2f => writer.write_float2(track_u32, [out[0], out[1]]),
            TrackType8::Float3f => writer.write_float3(track_u32, [out[0], out[1], out[2]]),
            TrackType8::Float4f => writer.write_float4(track_u32, out),
            TrackType8::Vector4f => writer.write_vector4(track_u32, Vec4::from_array(out)),
            _ => return Err(GidgeeError::TrackTypeMismatch),
        }
        break;
    }
    Ok(())
}

#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn decompress_single_transform_with_ctx<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    target_idx: usize,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let tth = tracks.tth();
    #[allow(clippy::cast_possible_truncation)]
    let bone_u32 = target_idx as u32;
    let need_r = !writer.skip_all_rotations() && !writer.skip_track_rotation(bone_u32);
    let need_t = !writer.skip_all_translations() && !writer.skip_track_translation(bone_u32);
    let need_s =
        tracks.has_scale() && !writer.skip_all_scales() && !writer.skip_track_scale(bone_u32);

    let has_uniform_scale = tracks.track_type() == TrackType8::Vqsf;
    if tth.sub_tracks_verified
        && tth.seg_fmts_verified
        && (!need_s || (!has_uniform_scale && tth.scale_fmt == VectorFormat8::Vector3fVariable))
        && rounding_policy != SampleRoundingPolicy::PerTrack
        && tth.rot_fmt.is_variable()
        && tth.trans_fmt == VectorFormat8::Vector3fVariable
    {
        let data = tracks.as_bytes();
        let num_tracks = tracks.num_tracks() as usize;
        let words_per_group = num_tracks.div_ceil(16);
        let ((r_type, cr_idx, ar_idx), (t_type, ct_idx, at_idx), (s_type, cs_idx, as_idx)) =
            if tth.all_anim_r && tth.all_anim_t && !need_s {
                ((2, 0, target_idx), (2, 0, target_idx), (0, 0, 0))
            } else {
                count_sub_tracks_3_before_verified(
                    data,
                    tth.sub_types_off as usize,
                    words_per_group,
                    target_idx,
                    need_r,
                    need_t,
                    need_s,
                )
            };
        if (!need_r || r_type == 0) && (!need_t || t_type == 0) && (!need_s || s_type == 0) {
            if need_r {
                writer.write_rotation(bone_u32, Quat::IDENTITY);
            }
            if need_t {
                writer.write_translation_vec3a(bone_u32, glam::Vec3A::ZERO);
            }
            if need_s {
                writer
                    .write_scale_vec3a(bone_u32, glam::Vec3A::splat(tracks.default_scale_scalar()));
            }
            return Ok(());
        }
        let same_ctx = f0_ctx.same_as(f1_ctx);
        let same_seg = f0_ctx.seg_idx == f1_ctx.seg_idx;
        let f0_sb = f0_ctx.stored_sample_idx * f0_ctx.pose_bits;
        let f1_sb = if same_ctx {
            f0_sb
        } else {
            f1_ctx.stored_sample_idx * f1_ctx.pose_bits
        };
        let num_segs_gt_1 = tth.num_segs > 1;
        let num_anim_r = tth.num_anim_r as usize;
        let num_anim_t = tth.num_anim_t as usize;
        let rot_fmt_pad = (num_anim_r + 3) & !3;
        let rot_sr_bytes = if num_segs_gt_1 {
            num_anim_r.div_ceil(4) * 24
        } else {
            0
        };

        if need_r {
            let q = match r_type {
                0 => Quat::IDENTITY,
                1 => {
                    let q = read_const_rotation(
                        data,
                        tth.const_off as usize,
                        cr_idx,
                        tth.num_const_r as usize,
                        tth.rot_fmt,
                    )?;
                    if tth.consts_verified {
                        q
                    } else {
                        ensure_valid_quat(q)?
                    }
                }
                _ => {
                    let r_fmt0 = &data[f0_ctx.fmt_ptr..f0_ctx.fmt_ptr + num_anim_r];
                    let m0 = r_fmt0[ar_idx];
                    let nb0 = fmt5_to_nb_verified(m0 & 0x1F);
                    let is_dl = tth.rot_fmt == RotationFormat8::QuatfDropLargestVariable;
                    let comp0 = if is_dl {
                        decode_dropped_component((m0 >> 5) & 0x03)
                    } else {
                        3
                    };
                    let r_rel0 = if nb0 == 0 {
                        0
                    } else {
                        sum_fmt_bits1_verified_in_data(data, f0_ctx.fmt_ptr, ar_idx) * 3
                    };
                    let r_bit0 = f0_sb + r_rel0;
                    let (r_bit1, nb1, comp1) = if same_ctx || base_alpha <= 0.0 {
                        (r_bit0, nb0, comp0)
                    } else if same_seg {
                        (f1_sb + r_rel0, nb0, comp0)
                    } else {
                        let r_fmt1 = &data[f1_ctx.fmt_ptr..f1_ctx.fmt_ptr + num_anim_r];
                        let m1 = r_fmt1[ar_idx];
                        let n1 = fmt5_to_nb_verified(m1 & 0x1F);
                        let rel1 = if n1 == 0 {
                            0
                        } else {
                            sum_fmt_bits1_verified_in_data(data, f1_ctx.fmt_ptr, ar_idx) * 3
                        };
                        (
                            f1_sb + rel1,
                            n1,
                            if is_dl {
                                decode_dropped_component((m1 >> 5) & 0x03)
                            } else {
                                3
                            },
                        )
                    };
                    let q = decode_single_var_rot_lerp_inline(
                        data,
                        tth.clip_range_off as usize,
                        ar_idx,
                        num_anim_r,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        base_alpha,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        f0_ctx.range_ptr,
                        f1_ctx.range_ptr,
                        r_bit0,
                        r_bit1,
                        nb0,
                        nb1,
                        comp0,
                        comp1,
                    )?;
                    if tth.rot_ranges_safe && nb0 < 32 && nb1 < 32 {
                        q
                    } else {
                        ensure_valid_quat(q)?
                    }
                }
            };
            writer.write_rotation(bone_u32, q);
        }

        if need_t {
            match t_type {
                0 => writer.write_translation_vec3a(bone_u32, glam::Vec3A::ZERO),
                1 => {
                    let off = (tth.const_t_base as usize) + ct_idx * 12;
                    if tth.consts_verified {
                        if let Some(s16) = data.get(off..off + 16) {
                            let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                            writer.write_translation_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                        } else {
                            let tr = read_vec3_le(data, off)?;
                            writer.write_translation_vec3a(bone_u32, glam::Vec3A::from(tr));
                        }
                    } else {
                        let tr = read_vec3_le(data, off)?;
                        writer.write_translation(bone_u32, ensure_finite_vec3(tr)?);
                    }
                }
                _ => {
                    let fbase0 = f0_ctx.fmt_ptr + rot_fmt_pad;
                    let t_fmt0 = &data[fbase0..fbase0 + num_anim_t];
                    let nb0 = fmt5_to_nb_verified(t_fmt0[at_idx] & 0x1F);
                    let t_rel0 = if nb0 == 0 {
                        0
                    } else {
                        sum_fmt_bits1_verified_in_data(data, fbase0, at_idx) * 3
                    };
                    let t_bit0 = f0_sb + f0_ctx.rot_bits + t_rel0;
                    let (t_bit1, nb1) = if same_ctx || base_alpha <= 0.0 {
                        (t_bit0, nb0)
                    } else if same_seg {
                        (f1_sb + f1_ctx.rot_bits + t_rel0, nb0)
                    } else {
                        let fbase1 = f1_ctx.fmt_ptr + rot_fmt_pad;
                        let t_fmt1 = &data[fbase1..fbase1 + num_anim_t];
                        let n1 = fmt5_to_nb_verified(t_fmt1[at_idx] & 0x1F);
                        let rel1 = if n1 == 0 {
                            0
                        } else {
                            sum_fmt_bits1_verified_in_data(data, fbase1, at_idx) * 3
                        };
                        (f1_sb + f1_ctx.rot_bits + rel1, n1)
                    };
                    let tr_v = decode_single_var_vec3_lerp_f32x4(
                        data,
                        tth.clip_t_base as usize,
                        f0_ctx.range_ptr + rot_sr_bytes,
                        f1_ctx.range_ptr + rot_sr_bytes,
                        at_idx,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        base_alpha,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        t_bit0,
                        t_bit1,
                        nb0,
                        nb1,
                    )?;
                    if !(tth.trans_ranges_safe && nb0 < 32 && nb1 < 32) && !f32x4_all_finite(tr_v) {
                        return Err(GidgeeError::CorruptedHeader("non-finite vector sample"));
                    }
                    let v4: Vec4 = bytemuck::cast(tr_v);
                    writer.write_translation_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                }
            }
        }

        if need_s {
            match s_type {
                0 => writer
                    .write_scale_vec3a(bone_u32, glam::Vec3A::splat(tracks.default_scale_scalar())),
                1 => {
                    let off = (tth.const_s_base as usize) + cs_idx * 12;
                    if tth.consts_verified {
                        if let Some(s16) = data.get(off..off + 16) {
                            let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                            writer.write_scale_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                        } else {
                            let sc = read_vec3_le(data, off)?;
                            writer.write_scale_vec3a(bone_u32, glam::Vec3A::from(sc));
                        }
                    } else {
                        let sc = read_vec3_le(data, off)?;
                        writer.write_scale(bone_u32, ensure_finite_vec3(sc)?);
                    }
                }
                _ => {
                    let num_anim_s = tth.num_anim_s as usize;
                    let sbase0 = f0_ctx.fmt_ptr + rot_fmt_pad + num_anim_t;
                    let s_fmt0 = &data[sbase0..sbase0 + num_anim_s];
                    let nb0 = fmt5_to_nb_verified(s_fmt0[as_idx] & 0x1F);
                    let s_rel0 = if nb0 == 0 {
                        0
                    } else {
                        sum_fmt_bits1_verified_in_data(data, sbase0, as_idx) * 3
                    };
                    let s_bit0 = f0_sb + f0_ctx.rot_bits + f0_ctx.trans_bits + s_rel0;
                    let (s_bit1, nb1) = if same_ctx || base_alpha <= 0.0 {
                        (s_bit0, nb0)
                    } else if same_seg {
                        (f1_sb + f1_ctx.rot_bits + f1_ctx.trans_bits + s_rel0, nb0)
                    } else {
                        let sbase1 = f1_ctx.fmt_ptr + rot_fmt_pad + num_anim_t;
                        let s_fmt1 = &data[sbase1..sbase1 + num_anim_s];
                        let n1 = fmt5_to_nb_verified(s_fmt1[as_idx] & 0x1F);
                        let rel1 = if n1 == 0 {
                            0
                        } else {
                            sum_fmt_bits1_verified_in_data(data, sbase1, as_idx) * 3
                        };
                        (f1_sb + f1_ctx.rot_bits + f1_ctx.trans_bits + rel1, n1)
                    };
                    let s_sr_off = rot_sr_bytes + if num_segs_gt_1 { num_anim_t * 6 } else { 0 };
                    let sc_v = decode_single_var_vec3_lerp_f32x4(
                        data,
                        tth.clip_s_base as usize,
                        f0_ctx.range_ptr + s_sr_off,
                        f1_ctx.range_ptr + s_sr_off,
                        as_idx,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        base_alpha,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        s_bit0,
                        s_bit1,
                        nb0,
                        nb1,
                    )?;
                    if !(tth.scale_ranges_safe && nb0 < 32 && nb1 < 32) && !f32x4_all_finite(sc_v) {
                        return Err(GidgeeError::CorruptedHeader("non-finite vector sample"));
                    }
                    let v4: Vec4 = bytemuck::cast(sc_v);
                    writer.write_scale_vec3a(bone_u32, glam::Vec3A::from_vec4(v4));
                }
            }
        }
        return Ok(());
    }

    decompress_single_transform_slow(
        tracks,
        target_idx,
        f0_ctx,
        f1_ctx,
        base_alpha,
        rounding_policy,
        writer,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn decompress_single_transform_slow<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    target_idx: usize,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let data = tracks.as_bytes();
    let has_scale = tracks.has_scale();
    let def_scale = tracks.default_scale_scalar();
    let has_uniform_scale = tracks.track_type() == TrackType8::Vqsf;
    let tth = tracks.tth();
    let num_segs = tth.num_segs as usize;
    let num_anim_r = tth.num_anim_r as usize;
    let num_anim_t = tth.num_anim_t as usize;
    let num_anim_s = tth.num_anim_s as usize;
    let num_const_r = tth.num_const_r as usize;
    let num_const_t = tth.num_const_t as usize;
    let num_const_s = tth.num_const_s as usize;
    let sub_types_off = tth.sub_types_off as usize;
    let const_off = tth.const_off as usize;
    let const_t_base = tth.const_t_base as usize;
    let const_s_base = tth.const_s_base as usize;
    let clip_range_off = tth.clip_range_off as usize;
    let clip_t_base = tth.clip_t_base as usize;
    let clip_s_base = tth.clip_s_base as usize;
    let rot_fmt = tth.rot_fmt;
    let trans_fmt = tth.trans_fmt;
    let scale_fmt = tth.scale_fmt;

    let num_tracks = tracks.num_tracks() as usize;
    let words_per_group = num_tracks.div_ceil(16);
    let rot_types_base = sub_types_off;

    let same_ctx = f0_ctx.same_as(f1_ctx);
    let same_seg = f0_ctx.seg_idx == f1_ctx.seg_idx;
    let f0_sample_base = f0_ctx
        .stored_sample_idx
        .checked_mul(f0_ctx.pose_bits)
        .ok_or(GidgeeError::CorruptedHeader("f0 sample_bit_base overflow"))?;
    let f1_sample_base = if same_ctx {
        f0_sample_base
    } else {
        f1_ctx
            .stored_sample_idx
            .checked_mul(f1_ctx.pose_bits)
            .ok_or(GidgeeError::CorruptedHeader("f1 sample_bit_base overflow"))?
    };
    #[allow(clippy::cast_possible_truncation)]
    let bone_u32 = target_idx as u32;
    let eff_alpha = if rounding_policy == SampleRoundingPolicy::PerTrack {
        writer
            .rounding_policy(rounding_policy, bone_u32)
            .apply(base_alpha)
    } else {
        base_alpha
    };

    let rot_fmt_pad = if rot_fmt.is_variable() {
        align_to(num_anim_r, 4).ok_or(GidgeeError::CorruptedHeader("rot pad overflow"))?
    } else {
        0
    };
    let t_fmt_bytes = if trans_fmt == VectorFormat8::Vector3fVariable {
        num_anim_t
    } else {
        0
    };
    let rot_sr_bytes = if num_segs > 1 && rot_fmt.is_variable() {
        num_anim_r.div_ceil(4) * 24
    } else {
        0
    };
    let trans_sr_bytes = if num_segs > 1 && trans_fmt == VectorFormat8::Vector3fVariable {
        num_anim_t * 6
    } else {
        0
    };

    let need_r = !writer.skip_all_rotations() && !writer.skip_track_rotation(bone_u32);
    let need_t = !writer.skip_all_translations() && !writer.skip_track_translation(bone_u32);
    let need_s = has_scale && !writer.skip_all_scales() && !writer.skip_track_scale(bone_u32);
    let ((r_type, cr_idx, ar_idx), (t_type, ct_idx, at_idx), (s_type, cs_idx, as_idx)) =
        if tth.all_anim_r && tth.all_anim_t && !need_s {
            ((2, 0, target_idx), (2, 0, target_idx), (0, 0, 0))
        } else if tth.sub_tracks_verified {
            count_sub_tracks_3_before_verified(
                data,
                rot_types_base,
                words_per_group,
                target_idx,
                need_r,
                need_t,
                need_s,
            )
        } else {
            count_sub_tracks_3_before(
                data,
                rot_types_base,
                words_per_group,
                target_idx,
                need_r,
                need_t,
                need_s,
            )?
        };

    if need_r {
        let q = match r_type {
            0 => Quat::IDENTITY,
            1 => {
                if cr_idx >= num_const_r {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                read_const_rotation(data, const_off, cr_idx, num_const_r, rot_fmt)?
            }
            _ => {
                if ar_idx >= num_anim_r {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                if rot_fmt.is_variable() {
                    let r_fmt0 = data
                        .get(f0_ctx.fmt_ptr..f0_ctx.fmt_ptr + num_anim_r)
                        .ok_or(GidgeeError::CorruptedHeader(
                            "rot format_per_track out of bounds",
                        ))?;
                    let m0 = r_fmt0[ar_idx];
                    let (r_bit0, nb0) = if tth.seg_fmts_verified && ar_idx <= 4096 {
                        (
                            f0_sample_base + sum_fmt_bits1_verified(&r_fmt0[..ar_idx]) * 3,
                            fmt5_to_nb_verified(m0 & 0x1F),
                        )
                    } else {
                        let r_prefix0 = r_fmt0
                            .get(..ar_idx)
                            .ok_or(GidgeeError::CorruptedHeader("rot format truncated"))?;
                        (
                            f0_sample_base + sum_fmt_bits3(r_prefix0)?,
                            segment_format_bits_to_num_bits(m0 & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid rot format bits"))?,
                        )
                    };
                    let comp0 = if rot_fmt == RotationFormat8::QuatfDropLargestVariable {
                        decode_dropped_component((m0 >> 5) & 0x03)
                    } else {
                        3
                    };
                    let (r_bit1, nb1, comp1) = if same_ctx || eff_alpha <= 0.0 {
                        (r_bit0, nb0, comp0)
                    } else if same_seg {
                        (f1_sample_base + (r_bit0 - f0_sample_base), nb0, comp0)
                    } else {
                        let r_fmt1 = data
                            .get(f1_ctx.fmt_ptr..f1_ctx.fmt_ptr + num_anim_r)
                            .ok_or(GidgeeError::CorruptedHeader(
                                "rot format_per_track out of bounds",
                            ))?;
                        let m1 = r_fmt1[ar_idx];
                        let (rb1, n1) = if tth.seg_fmts_verified && ar_idx <= 4096 {
                            (
                                f1_sample_base + sum_fmt_bits1_verified(&r_fmt1[..ar_idx]) * 3,
                                fmt5_to_nb_verified(m1 & 0x1F),
                            )
                        } else {
                            let r_prefix1 = r_fmt1
                                .get(..ar_idx)
                                .ok_or(GidgeeError::CorruptedHeader("rot format truncated"))?;
                            (
                                f1_sample_base + sum_fmt_bits3(r_prefix1)?,
                                segment_format_bits_to_num_bits(m1 & 0x1F).ok_or(
                                    GidgeeError::CorruptedHeader("invalid rot format bits"),
                                )?,
                            )
                        };
                        let c1 = if rot_fmt == RotationFormat8::QuatfDropLargestVariable {
                            decode_dropped_component((m1 >> 5) & 0x03)
                        } else {
                            3
                        };
                        (rb1, n1, c1)
                    };
                    decode_single_var_rot_lerp_inline(
                        data,
                        clip_range_off,
                        ar_idx,
                        num_anim_r,
                        num_segs > 1,
                        same_ctx,
                        same_seg,
                        eff_alpha,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        f0_ctx.range_ptr,
                        f1_ctx.range_ptr,
                        r_bit0,
                        r_bit1,
                        nb0,
                        nb1,
                        comp0,
                        comp1,
                    )?
                } else {
                    let rot_fixed_bits: usize = if rot_fmt == RotationFormat8::QuatfFull {
                        128
                    } else {
                        96
                    };
                    let r_bit0 = f0_sample_base + ar_idx * rot_fixed_bits;
                    let q0 = ensure_valid_quat(sample_animated_rotation_fixed(
                        f0_ctx.anim_stream,
                        r_bit0,
                        rot_fmt,
                    )?)?;
                    if same_ctx || eff_alpha <= 0.0 {
                        q0
                    } else {
                        let r_bit1 = f1_sample_base + ar_idx * rot_fixed_bits;
                        let q1 = ensure_valid_quat(sample_animated_rotation_fixed(
                            f1_ctx.anim_stream,
                            r_bit1,
                            rot_fmt,
                        )?)?;
                        nlerp_shortest_det(q0, q1, eff_alpha)
                    }
                }
            }
        };
        writer.write_rotation(bone_u32, ensure_valid_quat(q)?);
    }

    if need_t {
        let tr = match t_type {
            0 => Vec3::ZERO,
            1 => {
                if ct_idx >= num_const_t {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                read_vec3_le(
                    data,
                    const_t_base
                        .checked_add(ct_idx * 12)
                        .ok_or(GidgeeError::CorruptedHeader("const trans offset overflow"))?,
                )?
            }
            _ => {
                if at_idx >= num_anim_t {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                let t_base0 = f0_sample_base
                    .checked_add(f0_ctx.rot_bits)
                    .ok_or(GidgeeError::CorruptedHeader("trans base_bits overflow"))?;
                if trans_fmt == VectorFormat8::Vector3fVariable {
                    let fbase0 = f0_ctx.fmt_ptr + rot_fmt_pad;
                    let t_fmt0 = data.get(fbase0..fbase0 + num_anim_t).ok_or(
                        GidgeeError::CorruptedHeader("trans format_per_track out of bounds"),
                    )?;
                    let (t_rel0, nb0) = if tth.seg_fmts_verified && at_idx <= 4096 {
                        (
                            sum_fmt_bits1_verified(&t_fmt0[..at_idx]) * 3,
                            fmt5_to_nb_verified(t_fmt0[at_idx] & 0x1F),
                        )
                    } else {
                        let t_prefix0 = t_fmt0
                            .get(..at_idx)
                            .ok_or(GidgeeError::CorruptedHeader("trans format truncated"))?;
                        (
                            sum_fmt_bits3(t_prefix0)?,
                            segment_format_bits_to_num_bits(t_fmt0[at_idx] & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid trans format bits"))?,
                        )
                    };
                    let t_bit0 = t_base0 + t_rel0;
                    let (t_bit1, nb1) = if same_ctx || eff_alpha <= 0.0 {
                        (t_bit0, nb0)
                    } else {
                        let t_base1 = f1_sample_base
                            .checked_add(f1_ctx.rot_bits)
                            .ok_or(GidgeeError::CorruptedHeader("trans base_bits overflow"))?;
                        if same_seg {
                            (t_base1 + t_rel0, nb0)
                        } else {
                            let fbase1 = f1_ctx.fmt_ptr + rot_fmt_pad;
                            let t_fmt1 = data.get(fbase1..fbase1 + num_anim_t).ok_or(
                                GidgeeError::CorruptedHeader(
                                    "trans format_per_track out of bounds",
                                ),
                            )?;
                            let (tb1, n1) = if tth.seg_fmts_verified && at_idx <= 4096 {
                                (
                                    t_base1 + sum_fmt_bits1_verified(&t_fmt1[..at_idx]) * 3,
                                    fmt5_to_nb_verified(t_fmt1[at_idx] & 0x1F),
                                )
                            } else {
                                let t_prefix1 = t_fmt1.get(..at_idx).ok_or(
                                    GidgeeError::CorruptedHeader("trans format truncated"),
                                )?;
                                (
                                    t_base1 + sum_fmt_bits3(t_prefix1)?,
                                    segment_format_bits_to_num_bits(t_fmt1[at_idx] & 0x1F).ok_or(
                                        GidgeeError::CorruptedHeader("invalid trans format bits"),
                                    )?,
                                )
                            };
                            (tb1, n1)
                        }
                    };
                    decode_single_var_vec3_lerp_inline(
                        data,
                        clip_t_base,
                        f0_ctx.range_ptr + rot_sr_bytes,
                        f1_ctx.range_ptr + rot_sr_bytes,
                        at_idx,
                        num_segs > 1,
                        same_ctx,
                        same_seg,
                        eff_alpha,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        t_bit0,
                        t_bit1,
                        nb0,
                        nb1,
                    )?
                } else {
                    let t_bit0 = t_base0 + at_idx * 96;
                    let v0 = Vec3::new(
                        read_raw_f32_be(f0_ctx.anim_stream, t_bit0)?,
                        read_raw_f32_be(f0_ctx.anim_stream, t_bit0 + 32)?,
                        read_raw_f32_be(f0_ctx.anim_stream, t_bit0 + 64)?,
                    );
                    if same_ctx || eff_alpha <= 0.0 {
                        v0
                    } else {
                        let t_base1 = f1_sample_base
                            .checked_add(f1_ctx.rot_bits)
                            .ok_or(GidgeeError::CorruptedHeader("trans base_bits overflow"))?;
                        let t_bit1 = t_base1 + at_idx * 96;
                        let v1 = Vec3::new(
                            read_raw_f32_be(f1_ctx.anim_stream, t_bit1)?,
                            read_raw_f32_be(f1_ctx.anim_stream, t_bit1 + 32)?,
                            read_raw_f32_be(f1_ctx.anim_stream, t_bit1 + 64)?,
                        );
                        rtm_lerp_vec3(v0, v1, eff_alpha)
                    }
                }
            }
        };
        writer.write_translation(bone_u32, ensure_finite_vec3(tr)?);
    }

    if need_s {
        let sc = match s_type {
            0 => Vec3::splat(def_scale),
            1 => {
                if cs_idx >= num_const_s {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                if has_uniform_scale {
                    Vec3::splat(read_f32_le(
                        data,
                        const_s_base
                            .checked_add(cs_idx * 4)
                            .ok_or(GidgeeError::CorruptedHeader("const scale offset overflow"))?,
                    )?)
                } else {
                    read_vec3_le(
                        data,
                        const_s_base
                            .checked_add(cs_idx * 12)
                            .ok_or(GidgeeError::CorruptedHeader("const scale offset overflow"))?,
                    )?
                }
            }
            _ => {
                if as_idx >= num_anim_s {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                let s_base0 = f0_sample_base
                    .checked_add(f0_ctx.rot_bits)
                    .and_then(|v| v.checked_add(f0_ctx.trans_bits))
                    .ok_or(GidgeeError::CorruptedHeader("scale base_bits overflow"))?;
                if scale_fmt == VectorFormat8::Vector3fVariable {
                    let fbase0 = f0_ctx.fmt_ptr + rot_fmt_pad + t_fmt_bytes;
                    let s_fmt0 = data.get(fbase0..fbase0 + num_anim_s).ok_or(
                        GidgeeError::CorruptedHeader("scale format_per_track out of bounds"),
                    )?;
                    let s_prefix0 = s_fmt0
                        .get(..as_idx)
                        .ok_or(GidgeeError::CorruptedHeader("scale format truncated"))?;
                    let s_rel0 = sum_fmt_bits_lanes(s_prefix0, has_uniform_scale)?;
                    let s_bit0 = s_base0 + s_rel0;
                    let nb0 = segment_format_bits_to_num_bits(s_fmt0[as_idx] & 0x1F)
                        .ok_or(GidgeeError::CorruptedHeader("invalid scale format bits"))?;
                    let s_sr_base0 = f0_ctx.range_ptr + rot_sr_bytes + trans_sr_bytes;
                    let s_sr_base1 = f1_ctx.range_ptr + rot_sr_bytes + trans_sr_bytes;
                    let (s_bit1, nb1) = if same_ctx || eff_alpha <= 0.0 {
                        (s_bit0, nb0)
                    } else {
                        let s_base1 = f1_sample_base
                            .checked_add(f1_ctx.rot_bits)
                            .and_then(|v| v.checked_add(f1_ctx.trans_bits))
                            .ok_or(GidgeeError::CorruptedHeader("scale base_bits overflow"))?;
                        if same_seg {
                            (s_base1 + s_rel0, nb0)
                        } else {
                            let fbase1 = f1_ctx.fmt_ptr + rot_fmt_pad + t_fmt_bytes;
                            let s_fmt1 = data.get(fbase1..fbase1 + num_anim_s).ok_or(
                                GidgeeError::CorruptedHeader(
                                    "scale format_per_track out of bounds",
                                ),
                            )?;
                            let s_prefix1 = s_fmt1
                                .get(..as_idx)
                                .ok_or(GidgeeError::CorruptedHeader("scale format truncated"))?;
                            let sb1 = s_base1 + sum_fmt_bits_lanes(s_prefix1, has_uniform_scale)?;
                            let n1 = segment_format_bits_to_num_bits(s_fmt1[as_idx] & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid scale format bits"))?;
                            (sb1, n1)
                        }
                    };
                    if has_uniform_scale {
                        let v0 = unpack_scale_at(
                            data,
                            f0_ctx.anim_stream,
                            s_bit0,
                            nb0,
                            as_idx,
                            true,
                            clip_s_base,
                            s_sr_base0,
                            num_segs > 1,
                        )?;
                        if same_ctx || eff_alpha <= 0.0 {
                            v0
                        } else {
                            let v1 = unpack_scale_at(
                                data,
                                f1_ctx.anim_stream,
                                s_bit1,
                                nb1,
                                as_idx,
                                true,
                                clip_s_base,
                                s_sr_base1,
                                num_segs > 1,
                            )?;
                            rtm_lerp_vec3(v0, v1, eff_alpha)
                        }
                    } else {
                        decode_single_var_vec3_lerp(
                            data,
                            clip_s_base,
                            s_sr_base0,
                            s_sr_base1,
                            as_idx,
                            num_segs > 1,
                            same_ctx,
                            same_seg,
                            eff_alpha,
                            f0_ctx.anim_stream,
                            f1_ctx.anim_stream,
                            s_bit0,
                            s_bit1,
                            nb0,
                            nb1,
                        )?
                    }
                } else {
                    let scale_fixed_bits: usize = if has_uniform_scale { 32 } else { 96 };
                    let s_bit0 = s_base0 + as_idx * scale_fixed_bits;
                    let v0 = if has_uniform_scale {
                        Vec3::splat(read_raw_f32_be(f0_ctx.anim_stream, s_bit0)?)
                    } else {
                        Vec3::new(
                            read_raw_f32_be(f0_ctx.anim_stream, s_bit0)?,
                            read_raw_f32_be(f0_ctx.anim_stream, s_bit0 + 32)?,
                            read_raw_f32_be(f0_ctx.anim_stream, s_bit0 + 64)?,
                        )
                    };
                    if same_ctx || eff_alpha <= 0.0 {
                        v0
                    } else {
                        let s_base1 = f1_sample_base
                            .checked_add(f1_ctx.rot_bits)
                            .and_then(|v| v.checked_add(f1_ctx.trans_bits))
                            .ok_or(GidgeeError::CorruptedHeader("scale base_bits overflow"))?;
                        let s_bit1 = s_base1 + as_idx * scale_fixed_bits;
                        let v1 = if has_uniform_scale {
                            Vec3::splat(read_raw_f32_be(f1_ctx.anim_stream, s_bit1)?)
                        } else {
                            Vec3::new(
                                read_raw_f32_be(f1_ctx.anim_stream, s_bit1)?,
                                read_raw_f32_be(f1_ctx.anim_stream, s_bit1 + 32)?,
                                read_raw_f32_be(f1_ctx.anim_stream, s_bit1 + 64)?,
                            )
                        };
                        rtm_lerp_vec3(v0, v1, eff_alpha)
                    }
                }
            }
        };
        writer.write_scale(bone_u32, ensure_finite_vec3(sc)?);
    }
    Ok(())
}

#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decompress_transform_all_anim_var<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    r_fmt0: &'a [u8],
    r_fmt1: &'a [u8],
    t_fmt0: &'a [u8],
    t_fmt1: &'a [u8],
    mut r_bit0: usize,
    mut r_bit1: usize,
    mut t_bit0: usize,
    mut t_bit1: usize,
    same_ctx: bool,
    same_seg: bool,
    rot_sr_bytes: usize,
    skip_all_r: bool,
    skip_all_t: bool,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let is_pt = rounding_policy == SampleRoundingPolicy::PerTrack;
    let data = tracks.as_bytes();
    let num_tracks = tracks.num_tracks() as usize;
    let tth = tracks.tth();
    let num_segs_gt_1 = tth.num_segs > 1;
    let num_anim_r = tth.num_anim_r as usize;
    let clip_range_off = tth.clip_range_off as usize;
    let clip_t_base = tth.clip_t_base as usize;
    let is_drop_largest_var = tth.rot_fmt == RotationFormat8::QuatfDropLargestVariable;

    if !skip_all_r {
        let mut b = 0_usize;
        while b + 4 <= num_tracks {
            #[allow(clippy::cast_possible_truncation)]
            let b0_u32 = b as u32;
            let fm0 = [r_fmt0[b], r_fmt0[b + 1], r_fmt0[b + 2], r_fmt0[b + 3]];
            let nbs0 = [fm0[0] & 0x1F, fm0[1] & 0x1F, fm0[2] & 0x1F, fm0[3] & 0x1F];
            let comps0 = if is_drop_largest_var {
                [
                    decode_dropped_component((fm0[0] >> 5) & 0x03),
                    decode_dropped_component((fm0[1] >> 5) & 0x03),
                    decode_dropped_component((fm0[2] >> 5) & 0x03),
                    decode_dropped_component((fm0[3] >> 5) & 0x03),
                ]
            } else {
                [3, 3, 3, 3]
            };
            let (nbs1, comps1) = if same_seg {
                (nbs0, comps0)
            } else {
                let fm1 = [r_fmt1[b], r_fmt1[b + 1], r_fmt1[b + 2], r_fmt1[b + 3]];
                let n1 = [fm1[0] & 0x1F, fm1[1] & 0x1F, fm1[2] & 0x1F, fm1[3] & 0x1F];
                let c1 = if is_drop_largest_var {
                    [
                        decode_dropped_component((fm1[0] >> 5) & 0x03),
                        decode_dropped_component((fm1[1] >> 5) & 0x03),
                        decode_dropped_component((fm1[2] >> 5) & 0x03),
                        decode_dropped_component((fm1[3] >> 5) & 0x03),
                    ]
                } else {
                    [3, 3, 3, 3]
                };
                (n1, c1)
            };
            let skip_any = writer.skip_track_rotation(b0_u32)
                || writer.skip_track_rotation(b0_u32 + 1)
                || writer.skip_track_rotation(b0_u32 + 2)
                || writer.skip_track_rotation(b0_u32 + 3);
            if !skip_any {
                let r_alphas = if is_pt {
                    [
                        writer
                            .rounding_policy(rounding_policy, b0_u32)
                            .apply(base_alpha),
                        writer
                            .rounding_policy(rounding_policy, b0_u32 + 1)
                            .apply(base_alpha),
                        writer
                            .rounding_policy(rounding_policy, b0_u32 + 2)
                            .apply(base_alpha),
                        writer
                            .rounding_policy(rounding_policy, b0_u32 + 3)
                            .apply(base_alpha),
                    ]
                } else {
                    [base_alpha; 4]
                };
                if let Some(qs) = decode_rot_4_soa_alphas(
                    data,
                    clip_range_off,
                    b,
                    num_segs_gt_1,
                    same_ctx,
                    same_seg,
                    tth.rot_ranges_safe,
                    r_alphas,
                    is_pt,
                    f0_ctx.anim_stream,
                    f1_ctx.anim_stream,
                    f0_ctx.range_ptr,
                    f1_ctx.range_ptr,
                    r_bit0,
                    r_bit1,
                    nbs0,
                    nbs1,
                    comps0,
                    comps1,
                ) {
                    writer.write_rotations_4(b0_u32, qs);
                    r_bit0 += (fmt5_actual_bits(nbs0[0])
                        + fmt5_actual_bits(nbs0[1])
                        + fmt5_actual_bits(nbs0[2])
                        + fmt5_actual_bits(nbs0[3]))
                        * 3;
                    r_bit1 += (fmt5_actual_bits(nbs1[0])
                        + fmt5_actual_bits(nbs1[1])
                        + fmt5_actual_bits(nbs1[2])
                        + fmt5_actual_bits(nbs1[3]))
                        * 3;
                    b += 4;
                    continue;
                }
            }
            for k in 0..4 {
                let idx = b + k;
                #[allow(clippy::cast_possible_truncation)]
                let bu = idx as u32;
                let nb0 = fmt5_to_nb_verified(nbs0[k]);
                let nb1 = fmt5_to_nb_verified(nbs1[k]);
                if !writer.skip_track_rotation(bu) {
                    let ea = if is_pt {
                        writer
                            .rounding_policy(rounding_policy, bu)
                            .apply(base_alpha)
                    } else {
                        base_alpha
                    };
                    let q = decode_single_var_rot_lerp(
                        data,
                        clip_range_off,
                        idx,
                        num_anim_r,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        ea,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        f0_ctx.range_ptr,
                        f1_ctx.range_ptr,
                        r_bit0,
                        r_bit1,
                        nb0,
                        nb1,
                        comps0[k],
                        comps1[k],
                    )?;
                    writer.write_rotation(bu, ensure_valid_quat(q)?);
                }
                r_bit0 += usize::from(nb0) * 3;
                r_bit1 += usize::from(nb1) * 3;
            }
            b += 4;
        }
        while b < num_tracks {
            #[allow(clippy::cast_possible_truncation)]
            let bu = b as u32;
            let m0 = r_fmt0[b];
            let nb0 = fmt5_to_nb_verified(m0 & 0x1F);
            let a0 = usize::from(nb0) * 3;
            let (m1, nb1, a1) = if same_seg {
                (m0, nb0, a0)
            } else {
                let m = r_fmt1[b];
                let n = fmt5_to_nb_verified(m & 0x1F);
                (m, n, usize::from(n) * 3)
            };
            if !writer.skip_track_rotation(bu) {
                let comp0 = if is_drop_largest_var {
                    decode_dropped_component((m0 >> 5) & 0x03)
                } else {
                    3
                };
                let comp1 = if same_seg {
                    comp0
                } else if is_drop_largest_var {
                    decode_dropped_component((m1 >> 5) & 0x03)
                } else {
                    3
                };
                let ea = if is_pt {
                    writer
                        .rounding_policy(rounding_policy, bu)
                        .apply(base_alpha)
                } else {
                    base_alpha
                };
                let q = decode_single_var_rot_lerp_inline(
                    data,
                    clip_range_off,
                    b,
                    num_anim_r,
                    num_segs_gt_1,
                    same_ctx,
                    same_seg,
                    ea,
                    f0_ctx.anim_stream,
                    f1_ctx.anim_stream,
                    f0_ctx.range_ptr,
                    f1_ctx.range_ptr,
                    r_bit0,
                    r_bit1,
                    nb0,
                    nb1,
                    comp0,
                    comp1,
                )?;
                writer.write_rotation(bu, ensure_valid_quat(q)?);
            }
            r_bit0 += a0;
            r_bit1 += a1;
            b += 1;
        }
    }

    if !skip_all_t {
        let mut b = 0_usize;
        while b + 4 <= num_tracks {
            #[allow(clippy::cast_possible_truncation)]
            let b0_u32 = b as u32;
            let nbs0 = [
                t_fmt0[b] & 0x1F,
                t_fmt0[b + 1] & 0x1F,
                t_fmt0[b + 2] & 0x1F,
                t_fmt0[b + 3] & 0x1F,
            ];
            let nbs1 = if same_seg {
                nbs0
            } else {
                [
                    t_fmt1[b] & 0x1F,
                    t_fmt1[b + 1] & 0x1F,
                    t_fmt1[b + 2] & 0x1F,
                    t_fmt1[b + 3] & 0x1F,
                ]
            };
            let skip_any = writer.skip_track_translation(b0_u32)
                || writer.skip_track_translation(b0_u32 + 1)
                || writer.skip_track_translation(b0_u32 + 2)
                || writer.skip_track_translation(b0_u32 + 3);
            if !skip_any {
                let t_alphas = if is_pt {
                    [
                        writer
                            .rounding_policy(rounding_policy, b0_u32)
                            .apply(base_alpha),
                        writer
                            .rounding_policy(rounding_policy, b0_u32 + 1)
                            .apply(base_alpha),
                        writer
                            .rounding_policy(rounding_policy, b0_u32 + 2)
                            .apply(base_alpha),
                        writer
                            .rounding_policy(rounding_policy, b0_u32 + 3)
                            .apply(base_alpha),
                    ]
                } else {
                    [base_alpha; 4]
                };
                if let Some(trs) = decode_trans_4_simd_alphas(
                    data,
                    clip_t_base,
                    rot_sr_bytes,
                    b,
                    num_segs_gt_1,
                    same_ctx,
                    same_seg,
                    tth.trans_ranges_safe,
                    t_alphas,
                    is_pt,
                    f0_ctx.anim_stream,
                    f1_ctx.anim_stream,
                    f0_ctx.range_ptr,
                    f1_ctx.range_ptr,
                    t_bit0,
                    t_bit1,
                    nbs0,
                    nbs1,
                ) {
                    writer.write_translations_4_vec3a(b0_u32, trs);
                    t_bit0 += (fmt5_actual_bits(nbs0[0])
                        + fmt5_actual_bits(nbs0[1])
                        + fmt5_actual_bits(nbs0[2])
                        + fmt5_actual_bits(nbs0[3]))
                        * 3;
                    t_bit1 += (fmt5_actual_bits(nbs1[0])
                        + fmt5_actual_bits(nbs1[1])
                        + fmt5_actual_bits(nbs1[2])
                        + fmt5_actual_bits(nbs1[3]))
                        * 3;
                    b += 4;
                    continue;
                }
            }
            for k in 0..4 {
                let idx = b + k;
                #[allow(clippy::cast_possible_truncation)]
                let bu = idx as u32;
                let nb0 = fmt5_to_nb_verified(nbs0[k]);
                let nb1 = fmt5_to_nb_verified(nbs1[k]);
                if !writer.skip_track_translation(bu) {
                    let tr = decode_single_var_vec3_lerp(
                        data,
                        clip_t_base,
                        f0_ctx.range_ptr + rot_sr_bytes,
                        f1_ctx.range_ptr + rot_sr_bytes,
                        idx,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        base_alpha,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        t_bit0,
                        t_bit1,
                        nb0,
                        nb1,
                    )?;
                    writer.write_translation(bu, ensure_finite_vec3(tr)?);
                }
                t_bit0 += usize::from(nb0) * 3;
                t_bit1 += usize::from(nb1) * 3;
            }
            b += 4;
        }
        while b < num_tracks {
            #[allow(clippy::cast_possible_truncation)]
            let bu = b as u32;
            let nb0 = fmt5_to_nb_verified(t_fmt0[b] & 0x1F);
            let a0 = usize::from(nb0) * 3;
            let (nb1, a1) = if same_seg {
                (nb0, a0)
            } else {
                let n = fmt5_to_nb_verified(t_fmt1[b] & 0x1F);
                (n, usize::from(n) * 3)
            };
            if !writer.skip_track_translation(bu) {
                let tr = decode_single_var_vec3_lerp_inline(
                    data,
                    clip_t_base,
                    f0_ctx.range_ptr + rot_sr_bytes,
                    f1_ctx.range_ptr + rot_sr_bytes,
                    b,
                    num_segs_gt_1,
                    same_ctx,
                    same_seg,
                    base_alpha,
                    f0_ctx.anim_stream,
                    f1_ctx.anim_stream,
                    t_bit0,
                    t_bit1,
                    nb0,
                    nb1,
                )?;
                writer.write_translation(bu, ensure_finite_vec3(tr)?);
            }
            t_bit0 += a0;
            t_bit1 += a1;
            b += 1;
        }
    }
    Ok(())
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decompress_transform_mixed_var<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    r_fmt0: &'a [u8],
    r_fmt1: &'a [u8],
    t_fmt0: &'a [u8],
    t_fmt1: &'a [u8],
    mut r_bit0: usize,
    mut r_bit1: usize,
    mut t_bit0: usize,
    mut t_bit1: usize,
    same_ctx: bool,
    same_seg: bool,
    rot_sr_bytes: usize,
    skip_all_r: bool,
    skip_all_t: bool,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let is_pt = rounding_policy == SampleRoundingPolicy::PerTrack;
    let data = tracks.as_bytes();
    let num_tracks = tracks.num_tracks() as usize;
    let tth = tracks.tth();
    let num_segs_gt_1 = tth.num_segs > 1;
    let num_anim_r = tth.num_anim_r as usize;
    let num_anim_t = tth.num_anim_t as usize;
    let num_const_r = tth.num_const_r as usize;
    let num_const_t = tth.num_const_t as usize;
    let const_off = tth.const_off as usize;
    let const_t_base = tth.const_t_base as usize;
    let clip_range_off = tth.clip_range_off as usize;
    let clip_t_base = tth.clip_t_base as usize;
    let rot_fmt = tth.rot_fmt;
    let is_drop_largest_var = rot_fmt == RotationFormat8::QuatfDropLargestVariable;
    let words_per_group = num_tracks.div_ceil(16);
    let rot_types_base = tth.sub_types_off as usize;
    let trans_types_base = rot_types_base + words_per_group * 4;

    if !skip_all_r {
        let rot_words = &data[rot_types_base..rot_types_base + words_per_group * 4];
        if num_anim_r + num_const_r < num_tracks {
            for w_i in 0..words_per_group {
                let rw = read_u32_le_fast(rot_words, w_i * 4);
                let base_b = w_i * 16;
                let rem = (num_tracks - base_b).min(16);
                if rw == 0 && rem == 16 {
                    let b0 = base_b as u32;
                    let mut any_sk = false;
                    for k in 0..16_u32 {
                        if writer.skip_track_rotation(b0 + k) {
                            any_sk = true;
                            break;
                        }
                    }
                    if !any_sk {
                        writer.write_rotations_4(b0, [Quat::IDENTITY; 4]);
                        writer.write_rotations_4(b0 + 4, [Quat::IDENTITY; 4]);
                        writer.write_rotations_4(b0 + 8, [Quat::IDENTITY; 4]);
                        writer.write_rotations_4(b0 + 12, [Quat::IDENTITY; 4]);
                        continue;
                    }
                }
                let valid_odd = if rem == 16 {
                    0x5555_5555_u32
                } else {
                    !(0xFFFF_FFFF_u32 >> (rem * 2)) & 0x5555_5555_u32
                };
                let mut def_bits = !(rw | (rw >> 1)) & valid_odd;
                while def_bits != 0 {
                    let tz = def_bits.trailing_zeros();
                    def_bits &= def_bits - 1;
                    #[allow(clippy::cast_possible_truncation)]
                    let bu = (base_b as u32) + (15 - (tz >> 1));
                    if !writer.skip_track_rotation(bu) {
                        writer.write_rotation(bu, Quat::IDENTITY);
                    }
                }
            }
        }
        if num_const_r > 0 {
            let mut cr_idx = 0_usize;
            if rot_fmt != RotationFormat8::QuatfFull {
                let is_dl = rot_fmt.is_drop_largest();
                let mut cst_bones = [0_u32; 4];
                let mut c_got = 0_usize;
                for w_i in 0..words_per_group {
                    let rw = read_u32_le_fast(rot_words, w_i * 4);
                    let mut cst_bits = rw & !(rw >> 1) & 0x5555_5555_u32;
                    let base_b = w_i * 16;
                    while cst_bits != 0 {
                        let lz = cst_bits.leading_zeros();
                        cst_bits &= !(0x8000_0000_u32 >> lz);
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            cst_bones[c_got] = (base_b as u32) + (lz >> 1);
                        }
                        c_got += 1;
                        if c_got == 4 {
                            c_got = 0;
                            let group_base = const_off + (cr_idx >> 2) * 48;
                            if cr_idx + 4 <= num_const_r {
                                if let Some(blk) = data.get(group_base..group_base + 48) {
                                    let qs = unpack_const_rot_4_soa_blk(blk, is_dl);
                                    if tth.consts_verified {
                                        if cst_bones[3] == cst_bones[0] + 3
                                            && !writer.skip_track_rotation(cst_bones[0])
                                            && !writer.skip_track_rotation(cst_bones[1])
                                            && !writer.skip_track_rotation(cst_bones[2])
                                            && !writer.skip_track_rotation(cst_bones[3])
                                        {
                                            writer.write_rotations_4(cst_bones[0], qs);
                                        } else {
                                            for k in 0..4 {
                                                let bu = cst_bones[k];
                                                if !writer.skip_track_rotation(bu) {
                                                    writer.write_rotation(bu, qs[k]);
                                                }
                                            }
                                        }
                                    } else {
                                        for k in 0..4 {
                                            let bu = cst_bones[k];
                                            if !writer.skip_track_rotation(bu) {
                                                writer
                                                    .write_rotation(bu, ensure_valid_quat(qs[k])?);
                                            }
                                        }
                                    }
                                    cr_idx += 4;
                                    continue;
                                }
                            }
                            for &bu in &cst_bones {
                                if !writer.skip_track_rotation(bu) {
                                    let q = read_const_rotation(
                                        data,
                                        const_off,
                                        cr_idx,
                                        num_const_r,
                                        rot_fmt,
                                    )?;
                                    writer.write_rotation(bu, ensure_valid_quat(q)?);
                                }
                                cr_idx += 1;
                            }
                        }
                    }
                }
                if c_got > 0 && !is_dl && tth.consts_verified {
                    let group_base = const_off + (cr_idx >> 2) * 48;
                    if let Some(blk) = data.get(group_base..group_base + c_got * 12) {
                        let mut xa = [0.0_f32; 4];
                        let mut ya = [0.0_f32; 4];
                        let mut za = [0.0_f32; 4];
                        for k in 0..c_got {
                            xa[k] = read_f32_le_fast(blk, k * 4);
                            ya[k] = read_f32_le_fast(blk, c_got * 4 + k * 4);
                            za[k] = read_f32_le_fast(blk, c_got * 8 + k * 4);
                        }
                        let kx = f32x4::from_array(xa);
                        let ky = f32x4::from_array(ya);
                        let kz = f32x4::from_array(za);
                        let kw = (((f32x4::splat(1.0) - (kx * kx)) - (ky * ky)) - (kz * kz))
                            .abs()
                            .sqrt();
                        let qs: [Quat; 4] = wide::bytemuck::cast(transpose_f32x4(kx, ky, kz, kw));
                        for k in 0..c_got {
                            let bu = cst_bones[k];
                            if !writer.skip_track_rotation(bu) {
                                writer.write_rotation(bu, qs[k]);
                            }
                        }
                        c_got = 0;
                    }
                }
                for &bu in cst_bones.iter().take(c_got) {
                    if !writer.skip_track_rotation(bu) {
                        let q = read_const_rotation(data, const_off, cr_idx, num_const_r, rot_fmt)?;
                        if tth.consts_verified {
                            writer.write_rotation(bu, q);
                        } else {
                            writer.write_rotation(bu, ensure_valid_quat(q)?);
                        }
                    }
                    cr_idx += 1;
                }
            } else {
                for w_i in 0..words_per_group {
                    let rw = read_u32_le_fast(rot_words, w_i * 4);
                    let mut cst_bits = rw & !(rw >> 1) & 0x5555_5555_u32;
                    let base_b = w_i * 16;
                    while cst_bits != 0 {
                        let lz = cst_bits.leading_zeros();
                        cst_bits &= !(0x8000_0000_u32 >> lz);
                        #[allow(clippy::cast_possible_truncation)]
                        let bu = (base_b as u32) + (lz >> 1);
                        if !writer.skip_track_rotation(bu) {
                            let q =
                                read_const_rotation(data, const_off, cr_idx, num_const_r, rot_fmt)?;
                            writer.write_rotation(bu, ensure_valid_quat(q)?);
                        }
                        cr_idx += 1;
                    }
                }
            }
        }
        if num_anim_r > 0 {
            let mut ar_idx = 0_usize;
            let mut anim_bones = [0_u32; 4];
            let mut got = 0_usize;
            for w_i in 0..words_per_group {
                let rw = read_u32_le_fast(rot_words, w_i * 4);
                let mut anm_bits = (rw >> 1) & 0x5555_5555_u32;
                let base_b = w_i * 16;
                while anm_bits != 0 {
                    if got == 0 && anm_bits.count_ones() >= 4 {
                        let lz0 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz0);
                        let lz1 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz1);
                        let lz2 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz2);
                        let lz3 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz3);
                        #[allow(clippy::cast_possible_truncation)]
                        let bb = base_b as u32;
                        anim_bones = [
                            bb + (lz0 >> 1),
                            bb + (lz1 >> 1),
                            bb + (lz2 >> 1),
                            bb + (lz3 >> 1),
                        ];
                        got = 4;
                    } else {
                        let lz = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz);
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            anim_bones[got] = (base_b as u32) + (lz >> 1);
                        }
                        got += 1;
                    }
                    if got == 4 {
                        got = 0;
                        let fm0 = [
                            r_fmt0[ar_idx],
                            r_fmt0[ar_idx + 1],
                            r_fmt0[ar_idx + 2],
                            r_fmt0[ar_idx + 3],
                        ];
                        let nbs0 = [fm0[0] & 0x1F, fm0[1] & 0x1F, fm0[2] & 0x1F, fm0[3] & 0x1F];
                        let comps0 = if is_drop_largest_var {
                            [
                                decode_dropped_component((fm0[0] >> 5) & 0x03),
                                decode_dropped_component((fm0[1] >> 5) & 0x03),
                                decode_dropped_component((fm0[2] >> 5) & 0x03),
                                decode_dropped_component((fm0[3] >> 5) & 0x03),
                            ]
                        } else {
                            [3, 3, 3, 3]
                        };
                        let (nbs1, comps1) = if same_seg {
                            (nbs0, comps0)
                        } else {
                            let fm1 = [
                                r_fmt1[ar_idx],
                                r_fmt1[ar_idx + 1],
                                r_fmt1[ar_idx + 2],
                                r_fmt1[ar_idx + 3],
                            ];
                            let n1 = [fm1[0] & 0x1F, fm1[1] & 0x1F, fm1[2] & 0x1F, fm1[3] & 0x1F];
                            let c1 = if is_drop_largest_var {
                                [
                                    decode_dropped_component((fm1[0] >> 5) & 0x03),
                                    decode_dropped_component((fm1[1] >> 5) & 0x03),
                                    decode_dropped_component((fm1[2] >> 5) & 0x03),
                                    decode_dropped_component((fm1[3] >> 5) & 0x03),
                                ]
                            } else {
                                [3, 3, 3, 3]
                            };
                            (n1, c1)
                        };
                        let skip_any = writer.skip_track_rotation(anim_bones[0])
                            || writer.skip_track_rotation(anim_bones[1])
                            || writer.skip_track_rotation(anim_bones[2])
                            || writer.skip_track_rotation(anim_bones[3]);
                        if !skip_any {
                            let r_alphas = if is_pt {
                                [
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[0])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[1])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[2])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[3])
                                        .apply(base_alpha),
                                ]
                            } else {
                                [base_alpha; 4]
                            };
                            if let Some(qs) = decode_rot_4_soa_alphas(
                                data,
                                clip_range_off,
                                ar_idx,
                                num_segs_gt_1,
                                same_ctx,
                                same_seg,
                                tth.rot_ranges_safe,
                                r_alphas,
                                is_pt,
                                f0_ctx.anim_stream,
                                f1_ctx.anim_stream,
                                f0_ctx.range_ptr,
                                f1_ctx.range_ptr,
                                r_bit0,
                                r_bit1,
                                nbs0,
                                nbs1,
                                comps0,
                                comps1,
                            ) {
                                if anim_bones[3] == anim_bones[0] + 3 {
                                    writer.write_rotations_4(anim_bones[0], qs);
                                } else {
                                    writer.write_rotation(anim_bones[0], qs[0]);
                                    writer.write_rotation(anim_bones[1], qs[1]);
                                    writer.write_rotation(anim_bones[2], qs[2]);
                                    writer.write_rotation(anim_bones[3], qs[3]);
                                }
                                r_bit0 += (fmt5_actual_bits(nbs0[0])
                                    + fmt5_actual_bits(nbs0[1])
                                    + fmt5_actual_bits(nbs0[2])
                                    + fmt5_actual_bits(nbs0[3]))
                                    * 3;
                                r_bit1 += (fmt5_actual_bits(nbs1[0])
                                    + fmt5_actual_bits(nbs1[1])
                                    + fmt5_actual_bits(nbs1[2])
                                    + fmt5_actual_bits(nbs1[3]))
                                    * 3;
                                ar_idx += 4;
                                continue;
                            }
                        }
                        for (k, &bu) in anim_bones.iter().enumerate() {
                            let nb0 = fmt5_to_nb_verified(nbs0[k]);
                            let nb1 = fmt5_to_nb_verified(nbs1[k]);
                            if !writer.skip_track_rotation(bu) {
                                let ea = if is_pt {
                                    writer
                                        .rounding_policy(rounding_policy, bu)
                                        .apply(base_alpha)
                                } else {
                                    base_alpha
                                };
                                let q = decode_single_var_rot_lerp(
                                    data,
                                    clip_range_off,
                                    ar_idx,
                                    num_anim_r,
                                    num_segs_gt_1,
                                    same_ctx,
                                    same_seg,
                                    ea,
                                    f0_ctx.anim_stream,
                                    f1_ctx.anim_stream,
                                    f0_ctx.range_ptr,
                                    f1_ctx.range_ptr,
                                    r_bit0,
                                    r_bit1,
                                    nb0,
                                    nb1,
                                    comps0[k],
                                    comps1[k],
                                )?;
                                writer.write_rotation(bu, ensure_valid_quat(q)?);
                            }
                            r_bit0 += usize::from(nb0) * 3;
                            r_bit1 += usize::from(nb1) * 3;
                            ar_idx += 1;
                        }
                    }
                }
            }
            for &bu in anim_bones.iter().take(got) {
                let m0 = r_fmt0[ar_idx];
                let nb0 = fmt5_to_nb_verified(m0 & 0x1F);
                let a0 = usize::from(nb0) * 3;
                let (m1, nb1, a1) = if same_seg {
                    (m0, nb0, a0)
                } else {
                    let m = r_fmt1[ar_idx];
                    let n = fmt5_to_nb_verified(m & 0x1F);
                    (m, n, usize::from(n) * 3)
                };
                if !writer.skip_track_rotation(bu) {
                    let comp0 = if is_drop_largest_var {
                        decode_dropped_component((m0 >> 5) & 0x03)
                    } else {
                        3
                    };
                    let comp1 = if same_seg {
                        comp0
                    } else if is_drop_largest_var {
                        decode_dropped_component((m1 >> 5) & 0x03)
                    } else {
                        3
                    };
                    let ea = if is_pt {
                        writer
                            .rounding_policy(rounding_policy, bu)
                            .apply(base_alpha)
                    } else {
                        base_alpha
                    };
                    let q = decode_single_var_rot_lerp_inline(
                        data,
                        clip_range_off,
                        ar_idx,
                        num_anim_r,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        ea,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        f0_ctx.range_ptr,
                        f1_ctx.range_ptr,
                        r_bit0,
                        r_bit1,
                        nb0,
                        nb1,
                        comp0,
                        comp1,
                    )?;
                    writer.write_rotation(bu, ensure_valid_quat(q)?);
                }
                r_bit0 += a0;
                r_bit1 += a1;
                ar_idx += 1;
            }
        }
    }

    if !skip_all_t {
        let trans_words = &data[trans_types_base..trans_types_base + words_per_group * 4];
        if num_anim_t < num_tracks {
            let has_def_t = num_anim_t + num_const_t < num_tracks;
            let mut ct_idx = 0_usize;
            for w_i in 0..words_per_group {
                let tw = read_u32_le_fast(trans_words, w_i * 4);
                let base_b = w_i * 16;
                if has_def_t {
                    let rem = (num_tracks - base_b).min(16);
                    if tw == 0 && rem == 16 {
                        let b0 = base_b as u32;
                        let mut any_sk = false;
                        for k in 0..16_u32 {
                            if writer.skip_track_translation(b0 + k) {
                                any_sk = true;
                                break;
                            }
                        }
                        if !any_sk {
                            writer.write_translations_4_vec3a(b0, [glam::Vec3A::ZERO; 4]);
                            writer.write_translations_4_vec3a(b0 + 4, [glam::Vec3A::ZERO; 4]);
                            writer.write_translations_4_vec3a(b0 + 8, [glam::Vec3A::ZERO; 4]);
                            writer.write_translations_4_vec3a(b0 + 12, [glam::Vec3A::ZERO; 4]);
                            continue;
                        }
                    }
                    let valid_odd = if rem == 16 {
                        0x5555_5555_u32
                    } else {
                        !(0xFFFF_FFFF_u32 >> (rem * 2)) & 0x5555_5555_u32
                    };
                    let mut def_bits = !(tw | (tw >> 1)) & valid_odd;
                    while def_bits != 0 {
                        let tz = def_bits.trailing_zeros();
                        def_bits &= def_bits - 1;
                        let bu = (base_b as u32) + (15 - (tz >> 1));
                        if !writer.skip_track_translation(bu) {
                            writer.write_translation_vec3a(bu, glam::Vec3A::ZERO);
                        }
                    }
                }
                if num_const_t > 0 {
                    let mut cst_bits = tw & !(tw >> 1) & 0x5555_5555_u32;
                    while cst_bits != 0 {
                        let lz = cst_bits.leading_zeros();
                        cst_bits &= !(0x8000_0000_u32 >> lz);
                        let bu = (base_b as u32) + (lz >> 1);
                        if !writer.skip_track_translation(bu) {
                            let off = const_t_base + ct_idx * 12;
                            if tth.consts_verified {
                                if let Some(s16) = data.get(off..off + 16) {
                                    let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                                    writer.write_translation_vec3a(bu, glam::Vec3A::from_vec4(v4));
                                } else {
                                    let tr = read_vec3_le(data, off)?;
                                    writer.write_translation_vec3a(bu, glam::Vec3A::from(tr));
                                }
                            } else {
                                let tr = read_vec3_le(data, off)?;
                                writer.write_translation(bu, ensure_finite_vec3(tr)?);
                            }
                        }
                        ct_idx += 1;
                    }
                }
            }
        }
        if num_anim_t > 0 {
            let mut at_idx = 0_usize;
            let mut anim_bones = [0_u32; 4];
            let mut got = 0_usize;
            for w_i in 0..words_per_group {
                let tw = read_u32_le_fast(trans_words, w_i * 4);
                let mut anm_bits = (tw >> 1) & 0x5555_5555_u32;
                let base_b = w_i * 16;
                while anm_bits != 0 {
                    if got == 0 && anm_bits.count_ones() >= 4 {
                        let lz0 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz0);
                        let lz1 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz1);
                        let lz2 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz2);
                        let lz3 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz3);
                        #[allow(clippy::cast_possible_truncation)]
                        let bb = base_b as u32;
                        anim_bones = [
                            bb + (lz0 >> 1),
                            bb + (lz1 >> 1),
                            bb + (lz2 >> 1),
                            bb + (lz3 >> 1),
                        ];
                        got = 4;
                    } else {
                        let lz = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz);
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            anim_bones[got] = (base_b as u32) + (lz >> 1);
                        }
                        got += 1;
                    }
                    if got == 4 {
                        got = 0;
                        let nbs0 = [
                            t_fmt0[at_idx] & 0x1F,
                            t_fmt0[at_idx + 1] & 0x1F,
                            t_fmt0[at_idx + 2] & 0x1F,
                            t_fmt0[at_idx + 3] & 0x1F,
                        ];
                        let nbs1 = if same_seg {
                            nbs0
                        } else {
                            [
                                t_fmt1[at_idx] & 0x1F,
                                t_fmt1[at_idx + 1] & 0x1F,
                                t_fmt1[at_idx + 2] & 0x1F,
                                t_fmt1[at_idx + 3] & 0x1F,
                            ]
                        };
                        let skip_any = writer.skip_track_translation(anim_bones[0])
                            || writer.skip_track_translation(anim_bones[1])
                            || writer.skip_track_translation(anim_bones[2])
                            || writer.skip_track_translation(anim_bones[3]);
                        if !skip_any {
                            let t_alphas = if is_pt {
                                [
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[0])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[1])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[2])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[3])
                                        .apply(base_alpha),
                                ]
                            } else {
                                [base_alpha; 4]
                            };
                            if let Some(trs) = decode_trans_4_simd_alphas(
                                data,
                                clip_t_base,
                                rot_sr_bytes,
                                at_idx,
                                num_segs_gt_1,
                                same_ctx,
                                same_seg,
                                tth.trans_ranges_safe,
                                t_alphas,
                                is_pt,
                                f0_ctx.anim_stream,
                                f1_ctx.anim_stream,
                                f0_ctx.range_ptr,
                                f1_ctx.range_ptr,
                                t_bit0,
                                t_bit1,
                                nbs0,
                                nbs1,
                            ) {
                                if anim_bones[3] == anim_bones[0] + 3 {
                                    writer.write_translations_4_vec3a(anim_bones[0], trs);
                                } else {
                                    writer.write_translation_vec3a(anim_bones[0], trs[0]);
                                    writer.write_translation_vec3a(anim_bones[1], trs[1]);
                                    writer.write_translation_vec3a(anim_bones[2], trs[2]);
                                    writer.write_translation_vec3a(anim_bones[3], trs[3]);
                                }
                                t_bit0 += (fmt5_actual_bits(nbs0[0])
                                    + fmt5_actual_bits(nbs0[1])
                                    + fmt5_actual_bits(nbs0[2])
                                    + fmt5_actual_bits(nbs0[3]))
                                    * 3;
                                t_bit1 += (fmt5_actual_bits(nbs1[0])
                                    + fmt5_actual_bits(nbs1[1])
                                    + fmt5_actual_bits(nbs1[2])
                                    + fmt5_actual_bits(nbs1[3]))
                                    * 3;
                                at_idx += 4;
                                continue;
                            }
                        }
                        for (k, &bu) in anim_bones.iter().enumerate() {
                            let nb0 = fmt5_to_nb_verified(nbs0[k]);
                            let nb1 = fmt5_to_nb_verified(nbs1[k]);
                            if !writer.skip_track_translation(bu) {
                                let ea = if is_pt {
                                    writer
                                        .rounding_policy(rounding_policy, bu)
                                        .apply(base_alpha)
                                } else {
                                    base_alpha
                                };
                                let tr_a = decode_single_var_vec3a_fallback(
                                    data,
                                    clip_t_base,
                                    f0_ctx.range_ptr + rot_sr_bytes,
                                    f1_ctx.range_ptr + rot_sr_bytes,
                                    at_idx,
                                    num_segs_gt_1,
                                    same_ctx,
                                    same_seg,
                                    tth.trans_ranges_safe,
                                    ea,
                                    f0_ctx.anim_stream,
                                    f1_ctx.anim_stream,
                                    t_bit0,
                                    t_bit1,
                                    nb0,
                                    nb1,
                                )?;
                                writer.write_translation_vec3a(bu, tr_a);
                            }
                            t_bit0 += usize::from(nb0) * 3;
                            t_bit1 += usize::from(nb1) * 3;
                            at_idx += 1;
                        }
                    }
                }
            }
            for &bu in anim_bones.iter().take(got) {
                let nb0 = fmt5_to_nb_verified(t_fmt0[at_idx] & 0x1F);
                let a0 = usize::from(nb0) * 3;
                let (nb1, a1) = if same_seg {
                    (nb0, a0)
                } else {
                    let n = fmt5_to_nb_verified(t_fmt1[at_idx] & 0x1F);
                    (n, usize::from(n) * 3)
                };
                if !writer.skip_track_translation(bu) {
                    let ea = if is_pt {
                        writer
                            .rounding_policy(rounding_policy, bu)
                            .apply(base_alpha)
                    } else {
                        base_alpha
                    };
                    let tr_a = decode_single_var_vec3a_fallback(
                        data,
                        clip_t_base,
                        f0_ctx.range_ptr + rot_sr_bytes,
                        f1_ctx.range_ptr + rot_sr_bytes,
                        at_idx,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        tth.trans_ranges_safe,
                        ea,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        t_bit0,
                        t_bit1,
                        nb0,
                        nb1,
                    )?;
                    writer.write_translation_vec3a(bu, tr_a);
                }
                t_bit0 += a0;
                t_bit1 += a1;
                at_idx += 1;
            }
        }
    }
    Ok(())
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decompress_transform_scales_var<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    tb0: usize,
    tb1: usize,
    same_ctx: bool,
    same_seg: bool,
    rot_fmt_pad: usize,
    rot_sr_bytes: usize,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let is_pt = rounding_policy == SampleRoundingPolicy::PerTrack;
    let data = tracks.as_bytes();
    let num_tracks = tracks.num_tracks() as usize;
    let tth = tracks.tth();
    let has_uniform = tracks.track_type() == TrackType8::Vqsf;
    let def_scale = tracks.default_scale_scalar();
    let def_s_vec3a = glam::Vec3A::splat(def_scale);
    let num_segs_gt_1 = tth.num_segs > 1;
    let num_anim_t = tth.num_anim_t as usize;
    let num_anim_s = tth.num_anim_s as usize;
    let num_const_s = tth.num_const_s as usize;
    let const_s_base = tth.const_s_base as usize;
    let clip_s_base = tth.clip_s_base as usize;
    let words_per_group = num_tracks.div_ceil(16);
    let scale_types_base = (tth.sub_types_off as usize) + words_per_group * 8;
    let scale_words = &data[scale_types_base..scale_types_base + words_per_group * 4];
    let s_sr_off = rot_sr_bytes + if num_segs_gt_1 { num_anim_t * 6 } else { 0 };
    let mut s_bit0 = tb0
        .checked_add(f0_ctx.trans_bits)
        .ok_or(GidgeeError::CorruptedHeader("scale base_bits overflow"))?;
    let mut s_bit1 = if same_ctx {
        s_bit0
    } else {
        tb1.checked_add(f1_ctx.trans_bits)
            .ok_or(GidgeeError::CorruptedHeader("scale base_bits overflow"))?
    };
    let sf0_base = f0_ctx.fmt_ptr + rot_fmt_pad + num_anim_t;
    let sf1_base = f1_ctx.fmt_ptr + rot_fmt_pad + num_anim_t;
    let s_fmt0 = data
        .get(sf0_base..sf0_base + num_anim_s)
        .ok_or(GidgeeError::CorruptedHeader("scale fmt out of bounds"))?;
    let s_fmt1 = if same_ctx {
        s_fmt0
    } else {
        data.get(sf1_base..sf1_base + num_anim_s)
            .ok_or(GidgeeError::CorruptedHeader("scale fmt out of bounds"))?
    };

    if num_anim_s < num_tracks {
        let has_def_s = num_anim_s + num_const_s < num_tracks;
        let mut cs_idx = 0_usize;
        for w_i in 0..words_per_group {
            let sw = read_u32_le_fast(scale_words, w_i * 4);
            let base_b = w_i * 16;
            if has_def_s {
                let rem = (num_tracks - base_b).min(16);
                if sw == 0 && rem == 16 {
                    let b0 = base_b as u32;
                    let mut any_sk = false;
                    for k in 0..16_u32 {
                        if writer.skip_track_scale(b0 + k) {
                            any_sk = true;
                            break;
                        }
                    }
                    if !any_sk {
                        if has_uniform {
                            writer.write_scales_4_scalar(b0, [def_scale; 4]);
                            writer.write_scales_4_scalar(b0 + 4, [def_scale; 4]);
                            writer.write_scales_4_scalar(b0 + 8, [def_scale; 4]);
                            writer.write_scales_4_scalar(b0 + 12, [def_scale; 4]);
                        } else {
                            writer.write_scales_4_vec3a(b0, [def_s_vec3a; 4]);
                            writer.write_scales_4_vec3a(b0 + 4, [def_s_vec3a; 4]);
                            writer.write_scales_4_vec3a(b0 + 8, [def_s_vec3a; 4]);
                            writer.write_scales_4_vec3a(b0 + 12, [def_s_vec3a; 4]);
                        }
                        continue;
                    }
                }
                let valid_odd = if rem == 16 {
                    0x5555_5555_u32
                } else {
                    !(0xFFFF_FFFF_u32 >> (rem * 2)) & 0x5555_5555_u32
                };
                let mut def_bits = !(sw | (sw >> 1)) & valid_odd;
                while def_bits != 0 {
                    let tz = def_bits.trailing_zeros();
                    def_bits &= def_bits - 1;
                    let bu = (base_b as u32) + (15 - (tz >> 1));
                    if !writer.skip_track_scale(bu) {
                        if has_uniform {
                            writer.write_scale_scalar(bu, def_scale);
                        } else {
                            writer.write_scale_vec3a(bu, def_s_vec3a);
                        }
                    }
                }
            }
            if num_const_s > 0 {
                let mut cst_bits = sw & !(sw >> 1) & 0x5555_5555_u32;
                while cst_bits != 0 {
                    let lz = cst_bits.leading_zeros();
                    cst_bits &= !(0x8000_0000_u32 >> lz);
                    let bu = (base_b as u32) + (lz >> 1);
                    if !writer.skip_track_scale(bu) {
                        if tth.consts_verified && !has_uniform {
                            let off = const_s_base + cs_idx * 12;
                            if let Some(s16) = data.get(off..off + 16) {
                                let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                                writer.write_scale_vec3a(bu, glam::Vec3A::from_vec4(v4));
                            } else {
                                let sc = read_vec3_le(data, off)?;
                                writer.write_scale_vec3a(bu, glam::Vec3A::from(sc));
                            }
                        } else if has_uniform && tth.consts_verified {
                            let s_val = read_f32_le(data, const_s_base + cs_idx * 4)?;
                            writer.write_scale_scalar(bu, s_val);
                        } else {
                            let sc = if has_uniform {
                                Vec3::splat(read_f32_le(data, const_s_base + cs_idx * 4)?)
                            } else {
                                read_vec3_le(data, const_s_base + cs_idx * 12)?
                            };
                            if tth.consts_verified {
                                writer.write_scale_vec3a(bu, glam::Vec3A::from(sc));
                            } else {
                                writer.write_scale(bu, ensure_finite_vec3(sc)?);
                            }
                        }
                    }
                    cs_idx += 1;
                }
            }
        }
    }
    if num_anim_s > 0 {
        let mut as_idx = 0_usize;
        if !has_uniform {
            let mut anim_bones = [0_u32; 4];
            let mut got = 0_usize;
            for w_i in 0..words_per_group {
                let sw = read_u32_le_fast(scale_words, w_i * 4);
                let mut anm_bits = (sw >> 1) & 0x5555_5555_u32;
                let base_b = w_i * 16;
                while anm_bits != 0 {
                    if got == 0 && anm_bits.count_ones() >= 4 {
                        let lz0 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz0);
                        let lz1 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz1);
                        let lz2 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz2);
                        let lz3 = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz3);
                        #[allow(clippy::cast_possible_truncation)]
                        let bb = base_b as u32;
                        anim_bones = [
                            bb + (lz0 >> 1),
                            bb + (lz1 >> 1),
                            bb + (lz2 >> 1),
                            bb + (lz3 >> 1),
                        ];
                        got = 4;
                    } else {
                        let lz = anm_bits.leading_zeros();
                        anm_bits &= !(0x8000_0000_u32 >> lz);
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            anim_bones[got] = (base_b as u32) + (lz >> 1);
                        }
                        got += 1;
                    }
                    if got == 4 {
                        got = 0;
                        let nbs0 = [
                            s_fmt0[as_idx] & 0x1F,
                            s_fmt0[as_idx + 1] & 0x1F,
                            s_fmt0[as_idx + 2] & 0x1F,
                            s_fmt0[as_idx + 3] & 0x1F,
                        ];
                        let nbs1 = if same_seg {
                            nbs0
                        } else {
                            [
                                s_fmt1[as_idx] & 0x1F,
                                s_fmt1[as_idx + 1] & 0x1F,
                                s_fmt1[as_idx + 2] & 0x1F,
                                s_fmt1[as_idx + 3] & 0x1F,
                            ]
                        };
                        let skip_any = writer.skip_track_scale(anim_bones[0])
                            || writer.skip_track_scale(anim_bones[1])
                            || writer.skip_track_scale(anim_bones[2])
                            || writer.skip_track_scale(anim_bones[3]);
                        if !skip_any {
                            let s_alphas = if is_pt {
                                [
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[0])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[1])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[2])
                                        .apply(base_alpha),
                                    writer
                                        .rounding_policy(rounding_policy, anim_bones[3])
                                        .apply(base_alpha),
                                ]
                            } else {
                                [base_alpha; 4]
                            };
                            if let Some(scs) = decode_trans_4_simd_alphas(
                                data,
                                clip_s_base,
                                s_sr_off,
                                as_idx,
                                num_segs_gt_1,
                                same_ctx,
                                same_seg,
                                tth.scale_ranges_safe,
                                s_alphas,
                                is_pt,
                                f0_ctx.anim_stream,
                                f1_ctx.anim_stream,
                                f0_ctx.range_ptr,
                                f1_ctx.range_ptr,
                                s_bit0,
                                s_bit1,
                                nbs0,
                                nbs1,
                            ) {
                                if anim_bones[3] == anim_bones[0] + 3 {
                                    writer.write_scales_4_vec3a(anim_bones[0], scs);
                                } else {
                                    writer.write_scale_vec3a(anim_bones[0], scs[0]);
                                    writer.write_scale_vec3a(anim_bones[1], scs[1]);
                                    writer.write_scale_vec3a(anim_bones[2], scs[2]);
                                    writer.write_scale_vec3a(anim_bones[3], scs[3]);
                                }
                                s_bit0 += (fmt5_actual_bits(nbs0[0])
                                    + fmt5_actual_bits(nbs0[1])
                                    + fmt5_actual_bits(nbs0[2])
                                    + fmt5_actual_bits(nbs0[3]))
                                    * 3;
                                s_bit1 += (fmt5_actual_bits(nbs1[0])
                                    + fmt5_actual_bits(nbs1[1])
                                    + fmt5_actual_bits(nbs1[2])
                                    + fmt5_actual_bits(nbs1[3]))
                                    * 3;
                                as_idx += 4;
                                continue;
                            }
                        }
                        for (k, &bu) in anim_bones.iter().enumerate() {
                            let nb0 = fmt5_to_nb_verified(nbs0[k]);
                            let nb1 = fmt5_to_nb_verified(nbs1[k]);
                            if !writer.skip_track_scale(bu) {
                                let ea = if is_pt {
                                    writer
                                        .rounding_policy(rounding_policy, bu)
                                        .apply(base_alpha)
                                } else {
                                    base_alpha
                                };
                                let sc_a = decode_single_var_vec3a_fallback(
                                    data,
                                    clip_s_base,
                                    f0_ctx.range_ptr + s_sr_off,
                                    f1_ctx.range_ptr + s_sr_off,
                                    as_idx,
                                    num_segs_gt_1,
                                    same_ctx,
                                    same_seg,
                                    tth.scale_ranges_safe,
                                    ea,
                                    f0_ctx.anim_stream,
                                    f1_ctx.anim_stream,
                                    s_bit0,
                                    s_bit1,
                                    nb0,
                                    nb1,
                                )?;
                                writer.write_scale_vec3a(bu, sc_a);
                            }
                            s_bit0 += usize::from(nb0) * 3;
                            s_bit1 += usize::from(nb1) * 3;
                            as_idx += 1;
                        }
                    }
                }
            }
            for &bu in anim_bones.iter().take(got) {
                let nb0 = fmt5_to_nb_verified(s_fmt0[as_idx] & 0x1F);
                let a0 = usize::from(nb0) * 3;
                let (nb1, a1) = if same_seg {
                    (nb0, a0)
                } else {
                    let n = fmt5_to_nb_verified(s_fmt1[as_idx] & 0x1F);
                    (n, usize::from(n) * 3)
                };
                if !writer.skip_track_scale(bu) {
                    let ea = if is_pt {
                        writer
                            .rounding_policy(rounding_policy, bu)
                            .apply(base_alpha)
                    } else {
                        base_alpha
                    };
                    let sc_a = decode_single_var_vec3a_fallback(
                        data,
                        clip_s_base,
                        f0_ctx.range_ptr + s_sr_off,
                        f1_ctx.range_ptr + s_sr_off,
                        as_idx,
                        num_segs_gt_1,
                        same_ctx,
                        same_seg,
                        tth.scale_ranges_safe,
                        ea,
                        f0_ctx.anim_stream,
                        f1_ctx.anim_stream,
                        s_bit0,
                        s_bit1,
                        nb0,
                        nb1,
                    )?;
                    writer.write_scale_vec3a(bu, sc_a);
                }
                s_bit0 += a0;
                s_bit1 += a1;
                as_idx += 1;
            }
        } else {
            let s_sr_base0 = f0_ctx.range_ptr + s_sr_off;
            let s_sr_base1 = f1_ctx.range_ptr + s_sr_off;
            let mut anim_bones = [0_u32; 4];
            let mut got = 0_usize;
            for w_i in 0..words_per_group {
                let sw = read_u32_le_fast(scale_words, w_i * 4);
                let mut anm_bits = (sw >> 1) & 0x5555_5555_u32;
                let base_b = w_i * 16;
                while anm_bits != 0 {
                    let lz = anm_bits.leading_zeros();
                    anm_bits &= !(0x8000_0000_u32 >> lz);
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        anim_bones[got] = (base_b as u32) + (lz >> 1);
                    }
                    got += 1;
                    if got == 4 {
                        got = 0;
                        let nbs0 = [
                            s_fmt0[as_idx] & 0x1F,
                            s_fmt0[as_idx + 1] & 0x1F,
                            s_fmt0[as_idx + 2] & 0x1F,
                            s_fmt0[as_idx + 3] & 0x1F,
                        ];
                        let skip_any = writer.skip_track_scale(anim_bones[0])
                            || writer.skip_track_scale(anim_bones[1])
                            || writer.skip_track_scale(anim_bones[2])
                            || writer.skip_track_scale(anim_bones[3]);
                        if same_seg
                            && !skip_any
                            && tth.scale_ranges_safe
                            && base_alpha.is_finite()
                            && (nbs0[0] > 0 && nbs0[0] < 24)
                            && (nbs0[1] > 0 && nbs0[1] < 24)
                            && (nbs0[2] > 0 && nbs0[2] < 24)
                            && (nbs0[3] > 0 && nbs0[3] < 24)
                        {
                            let cr_off = clip_s_base + as_idx * 8;
                            let o0_0 = s_bit0;
                            let o0_1 = o0_0 + usize::from(nbs0[0]);
                            let o0_2 = o0_1 + usize::from(nbs0[1]);
                            let o0_3 = o0_2 + usize::from(nbs0[2]);
                            let end0 = o0_3 + usize::from(nbs0[3]);
                            let end1 = s_bit1 + (end0 - s_bit0);
                            if let (Some(cr32), Some(w0), Some(w1)) = (
                                data.get(cr_off..cr_off + 32),
                                f0_ctx.anim_stream.get(..(end0 >> 3) + 8),
                                f1_ctx.anim_stream.get(..(end1 >> 3) + 8),
                            ) {
                                let sr_slice = if num_segs_gt_1 {
                                    data.get(s_sr_base0 + as_idx * 2..s_sr_base0 + as_idx * 2 + 8)
                                } else {
                                    Some(&[][..])
                                };
                                if let Some(sr8) = sr_slice {
                                    let r01 = read_slice16_as_f32x4(&cr32[0..16]).to_array();
                                    let r23 = read_slice16_as_f32x4(&cr32[16..32]).to_array();
                                    let cmin = f32x4::from([r01[0], r01[2], r23[0], r23[2]]);
                                    let cext = f32x4::from([r01[1], r01[3], r23[1], r23[3]]);
                                    let inv_m4 = f32x4::from([
                                        K_INV_MAX_VAL[usize::from(nbs0[0])],
                                        K_INV_MAX_VAL[usize::from(nbs0[1])],
                                        K_INV_MAX_VAL[usize::from(nbs0[2])],
                                        K_INV_MAX_VAL[usize::from(nbs0[3])],
                                    ]);
                                    let (sm4, se4) = if num_segs_gt_1 {
                                        let sm = i32x4::from([
                                            i32::from(sr8[0]),
                                            i32::from(sr8[2]),
                                            i32::from(sr8[4]),
                                            i32::from(sr8[6]),
                                        ])
                                        .round_float();
                                        let se = i32x4::from([
                                            i32::from(sr8[1]),
                                            i32::from(sr8[3]),
                                            i32::from(sr8[5]),
                                            i32::from(sr8[7]),
                                        ])
                                        .round_float();
                                        (sm, se)
                                    } else {
                                        (f32x4::splat(0.0), f32x4::splat(0.0))
                                    };
                                    let q0 = i32x4::from([
                                        unpack_1lane_win_u64(w0, o0_0, nbs0[0]),
                                        unpack_1lane_win_u64(w0, o0_1, nbs0[1]),
                                        unpack_1lane_win_u64(w0, o0_2, nbs0[2]),
                                        unpack_1lane_win_u64(w0, o0_3, nbs0[3]),
                                    ])
                                    .round_float();
                                    let v0 = if num_segs_gt_1 {
                                        acl_dequant_seg_clip_f32x4(q0, inv_m4, sm4, se4, cext, cmin)
                                    } else {
                                        acl_dequant_clip_f32x4(q0, inv_m4, cext, cmin)
                                    };
                                    let a4 = if is_pt {
                                        f32x4::from([
                                            writer
                                                .rounding_policy(rounding_policy, anim_bones[0])
                                                .apply(base_alpha),
                                            writer
                                                .rounding_policy(rounding_policy, anim_bones[1])
                                                .apply(base_alpha),
                                            writer
                                                .rounding_policy(rounding_policy, anim_bones[2])
                                                .apply(base_alpha),
                                            writer
                                                .rounding_policy(rounding_policy, anim_bones[3])
                                                .apply(base_alpha),
                                        ])
                                    } else {
                                        f32x4::splat(base_alpha)
                                    };
                                    let v_out = if same_ctx || (!is_pt && base_alpha <= 0.0) {
                                        v0
                                    } else {
                                        let o1_0 = s_bit1;
                                        let o1_1 = o1_0 + usize::from(nbs0[0]);
                                        let o1_2 = o1_1 + usize::from(nbs0[1]);
                                        let o1_3 = o1_2 + usize::from(nbs0[2]);
                                        let q1 = i32x4::from([
                                            unpack_1lane_win_u64(w1, o1_0, nbs0[0]),
                                            unpack_1lane_win_u64(w1, o1_1, nbs0[1]),
                                            unpack_1lane_win_u64(w1, o1_2, nbs0[2]),
                                            unpack_1lane_win_u64(w1, o1_3, nbs0[3]),
                                        ])
                                        .round_float();
                                        let v1 = if num_segs_gt_1 {
                                            acl_dequant_seg_clip_f32x4(
                                                q1, inv_m4, sm4, se4, cext, cmin,
                                            )
                                        } else {
                                            acl_dequant_clip_f32x4(q1, inv_m4, cext, cmin)
                                        };
                                        rtm_lerp_f32x4(v0, v1, a4)
                                    };
                                    let vals = v_out.to_array();
                                    if anim_bones[3] == anim_bones[0] + 3 {
                                        writer.write_scales_4_scalar(anim_bones[0], vals);
                                    } else {
                                        writer.write_scale_scalar(anim_bones[0], vals[0]);
                                        writer.write_scale_scalar(anim_bones[1], vals[1]);
                                        writer.write_scale_scalar(anim_bones[2], vals[2]);
                                        writer.write_scale_scalar(anim_bones[3], vals[3]);
                                    }
                                    s_bit0 = end0;
                                    s_bit1 = end1;
                                    as_idx += 4;
                                    continue;
                                }
                            }
                        }
                        for &bu in &anim_bones {
                            let nb0 = fmt5_to_nb_verified(s_fmt0[as_idx] & 0x1F);
                            let a0 = usize::from(nb0);
                            let (nb1, a1) = if same_seg {
                                (nb0, a0)
                            } else {
                                let n = fmt5_to_nb_verified(s_fmt1[as_idx] & 0x1F);
                                (n, usize::from(n))
                            };
                            if !writer.skip_track_scale(bu) {
                                let ea = if is_pt {
                                    writer
                                        .rounding_policy(rounding_policy, bu)
                                        .apply(base_alpha)
                                } else {
                                    base_alpha
                                };
                                let v0 = unpack_scale_at(
                                    data,
                                    f0_ctx.anim_stream,
                                    s_bit0,
                                    nb0,
                                    as_idx,
                                    true,
                                    clip_s_base,
                                    s_sr_base0,
                                    num_segs_gt_1,
                                )?
                                .x;
                                let sc = if same_ctx || ea <= 0.0 {
                                    v0
                                } else {
                                    let v1 = unpack_scale_at(
                                        data,
                                        f1_ctx.anim_stream,
                                        s_bit1,
                                        nb1,
                                        as_idx,
                                        true,
                                        clip_s_base,
                                        s_sr_base1,
                                        num_segs_gt_1,
                                    )?
                                    .x;
                                    (v0 * (1.0 - ea)) + (v1 * ea)
                                };
                                if !sc.is_finite() {
                                    return Err(GidgeeError::CorruptedHeader("non-finite scale"));
                                }
                                writer.write_scale_scalar(bu, sc);
                            }
                            s_bit0 += a0;
                            s_bit1 += a1;
                            as_idx += 1;
                        }
                    }
                }
            }
            for &bu in anim_bones.iter().take(got) {
                let nb0 = fmt5_to_nb_verified(s_fmt0[as_idx] & 0x1F);
                let a0 = usize::from(nb0);
                let (nb1, a1) = if same_seg {
                    (nb0, a0)
                } else {
                    let n = fmt5_to_nb_verified(s_fmt1[as_idx] & 0x1F);
                    (n, usize::from(n))
                };
                if !writer.skip_track_scale(bu) {
                    let ea = if is_pt {
                        writer
                            .rounding_policy(rounding_policy, bu)
                            .apply(base_alpha)
                    } else {
                        base_alpha
                    };
                    let v0 = unpack_scale_at(
                        data,
                        f0_ctx.anim_stream,
                        s_bit0,
                        nb0,
                        as_idx,
                        true,
                        clip_s_base,
                        s_sr_base0,
                        num_segs_gt_1,
                    )?
                    .x;
                    let sc = if same_ctx || ea <= 0.0 {
                        v0
                    } else {
                        let v1 = unpack_scale_at(
                            data,
                            f1_ctx.anim_stream,
                            s_bit1,
                            nb1,
                            as_idx,
                            true,
                            clip_s_base,
                            s_sr_base1,
                            num_segs_gt_1,
                        )?
                        .x;
                        (v0 * (1.0 - ea)) + (v1 * ea)
                    };
                    if !sc.is_finite() {
                        return Err(GidgeeError::CorruptedHeader("non-finite scale"));
                    }
                    writer.write_scale_scalar(bu, sc);
                }
                s_bit0 += a0;
                s_bit1 += a1;
                as_idx += 1;
            }
        }
    }
    Ok(())
}

#[inline]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn decompress_transform_with_ctx<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let tth = tracks.tth();
    let skip_all_r = writer.skip_all_rotations();
    let skip_all_t = writer.skip_all_translations();
    let skip_all_s = !tracks.has_scale() || writer.skip_all_scales();

    if tth.sub_tracks_verified
        && tth.rot_fmt == RotationFormat8::QuatfFull
        && tth.trans_fmt == VectorFormat8::Vector3fFull
        && (skip_all_s
            || (tracks.track_type() != TrackType8::Vqsf
                && tth.scale_fmt == VectorFormat8::Vector3fFull))
        && rounding_policy != SampleRoundingPolicy::PerTrack
    {
        return decompress_transform_raw_full(
            tracks, f0_ctx, f1_ctx, base_alpha, skip_all_r, skip_all_t, skip_all_s, writer,
        );
    }

    if tth.sub_tracks_verified
        && tth.seg_fmts_verified
        && (skip_all_s || tth.scale_fmt == VectorFormat8::Vector3fVariable)
        && tth.rot_fmt.is_variable()
        && tth.trans_fmt == VectorFormat8::Vector3fVariable
    {
        let data = tracks.as_bytes();
        let num_anim_r = tth.num_anim_r as usize;
        let num_anim_t = tth.num_anim_t as usize;
        let rot_fmt_pad = (num_anim_r + 3) & !3;
        let same_ctx = f0_ctx.same_as(f1_ctx);
        let same_seg = f0_ctx.seg_idx == f1_ctx.seg_idx;
        if let (Some(f0_sb), Some(f1_sb)) = (
            f0_ctx.stored_sample_idx.checked_mul(f0_ctx.pose_bits),
            if same_ctx {
                f0_ctx.stored_sample_idx.checked_mul(f0_ctx.pose_bits)
            } else {
                f1_ctx.stored_sample_idx.checked_mul(f1_ctx.pose_bits)
            },
        ) {
            if let (Some(tb0), Some(tb1), Some(rf0), Some(rf1), Some(tf0), Some(tf1)) = (
                f0_sb.checked_add(f0_ctx.rot_bits),
                if same_ctx {
                    f0_sb.checked_add(f0_ctx.rot_bits)
                } else {
                    f1_sb.checked_add(f1_ctx.rot_bits)
                },
                data.get(f0_ctx.fmt_ptr..f0_ctx.fmt_ptr + num_anim_r),
                if same_ctx {
                    data.get(f0_ctx.fmt_ptr..f0_ctx.fmt_ptr + num_anim_r)
                } else {
                    data.get(f1_ctx.fmt_ptr..f1_ctx.fmt_ptr + num_anim_r)
                },
                data.get(f0_ctx.fmt_ptr + rot_fmt_pad..f0_ctx.fmt_ptr + rot_fmt_pad + num_anim_t),
                if same_ctx {
                    data.get(
                        f0_ctx.fmt_ptr + rot_fmt_pad..f0_ctx.fmt_ptr + rot_fmt_pad + num_anim_t,
                    )
                } else {
                    data.get(
                        f1_ctx.fmt_ptr + rot_fmt_pad..f1_ctx.fmt_ptr + rot_fmt_pad + num_anim_t,
                    )
                },
            ) {
                let rot_sr_bytes = if tth.num_segs > 1 {
                    num_anim_r.div_ceil(4) * 24
                } else {
                    0
                };
                if tth.all_anim_r && tth.all_anim_t {
                    decompress_transform_all_anim_var(
                        tracks,
                        f0_ctx,
                        f1_ctx,
                        base_alpha,
                        rounding_policy,
                        rf0,
                        rf1,
                        tf0,
                        tf1,
                        f0_sb,
                        f1_sb,
                        tb0,
                        tb1,
                        same_ctx,
                        same_seg,
                        rot_sr_bytes,
                        skip_all_r,
                        skip_all_t,
                        writer,
                    )?;
                } else {
                    decompress_transform_mixed_var(
                        tracks,
                        f0_ctx,
                        f1_ctx,
                        base_alpha,
                        rounding_policy,
                        rf0,
                        rf1,
                        tf0,
                        tf1,
                        f0_sb,
                        f1_sb,
                        tb0,
                        tb1,
                        same_ctx,
                        same_seg,
                        rot_sr_bytes,
                        skip_all_r,
                        skip_all_t,
                        writer,
                    )?;
                }
                if !skip_all_s {
                    decompress_transform_scales_var(
                        tracks,
                        f0_ctx,
                        f1_ctx,
                        base_alpha,
                        rounding_policy,
                        tb0,
                        tb1,
                        same_ctx,
                        same_seg,
                        rot_fmt_pad,
                        rot_sr_bytes,
                        writer,
                    )?;
                }
                return Ok(());
            }
        }
    }

    decompress_transform_fallback(tracks, f0_ctx, f1_ctx, base_alpha, rounding_policy, writer)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn decompress_transform_fallback<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let data = tracks.as_bytes();
    let num_tracks = tracks.num_tracks() as usize;
    let has_scale = tracks.has_scale();
    let def_scale = tracks.default_scale_scalar();
    let has_uniform_scale = tracks.track_type() == TrackType8::Vqsf;
    let tth = tracks.tth();
    let num_segs = tth.num_segs as usize;
    let num_anim_r = tth.num_anim_r as usize;
    let num_anim_t = tth.num_anim_t as usize;
    let num_anim_s = tth.num_anim_s as usize;
    let num_const_r = tth.num_const_r as usize;
    let num_const_t = tth.num_const_t as usize;
    let num_const_s = tth.num_const_s as usize;
    let sub_types_off = tth.sub_types_off as usize;
    let const_off = tth.const_off as usize;
    let const_t_base = tth.const_t_base as usize;
    let const_s_base = tth.const_s_base as usize;
    let clip_range_off = tth.clip_range_off as usize;
    let clip_t_base = tth.clip_t_base as usize;
    let clip_s_base = tth.clip_s_base as usize;
    let rot_fmt = tth.rot_fmt;
    let trans_fmt = tth.trans_fmt;
    let scale_fmt = tth.scale_fmt;

    let words_per_group = num_tracks.div_ceil(16);
    let rot_types_base = sub_types_off;
    let trans_types_base = rot_types_base + words_per_group * 4;
    let scale_types_base = trans_types_base + words_per_group * 4;

    let skip_all_r = writer.skip_all_rotations();
    let skip_all_t = writer.skip_all_translations();
    let skip_all_s = !has_scale || writer.skip_all_scales();

    let same_ctx = f0_ctx.same_as(f1_ctx);
    let same_seg = f0_ctx.seg_idx == f1_ctx.seg_idx;
    let f0_sample_base = f0_ctx
        .stored_sample_idx
        .checked_mul(f0_ctx.pose_bits)
        .ok_or(GidgeeError::CorruptedHeader("f0 sample_bit_base overflow"))?;
    let f1_sample_base = if same_ctx {
        f0_sample_base
    } else {
        f1_ctx
            .stored_sample_idx
            .checked_mul(f1_ctx.pose_bits)
            .ok_or(GidgeeError::CorruptedHeader("f1 sample_bit_base overflow"))?
    };
    let mut r_bit0 = f0_sample_base;
    let mut r_bit1 = f1_sample_base;
    let mut t_bit0 = f0_sample_base
        .checked_add(f0_ctx.rot_bits)
        .ok_or(GidgeeError::CorruptedHeader("trans base_bits overflow"))?;
    let mut t_bit1 = if same_ctx {
        t_bit0
    } else {
        f1_sample_base
            .checked_add(f1_ctx.rot_bits)
            .ok_or(GidgeeError::CorruptedHeader("trans base_bits overflow"))?
    };
    let mut s_bit0 = t_bit0
        .checked_add(f0_ctx.trans_bits)
        .ok_or(GidgeeError::CorruptedHeader("scale base_bits overflow"))?;
    let mut s_bit1 = if same_ctx {
        s_bit0
    } else {
        t_bit1
            .checked_add(f1_ctx.trans_bits)
            .ok_or(GidgeeError::CorruptedHeader("scale base_bits overflow"))?
    };

    let rot_fmt_pad = if rot_fmt.is_variable() {
        align_to(num_anim_r, 4).ok_or(GidgeeError::CorruptedHeader("rot pad overflow"))?
    } else {
        0
    };
    let t_fmt_bytes = if trans_fmt == VectorFormat8::Vector3fVariable {
        num_anim_t
    } else {
        0
    };
    let r_fmt0 = if rot_fmt.is_variable() {
        data.get(f0_ctx.fmt_ptr..f0_ctx.fmt_ptr + num_anim_r)
            .ok_or(GidgeeError::CorruptedHeader(
                "rot format_per_track out of bounds",
            ))?
    } else {
        &[]
    };
    let r_fmt1 = if same_ctx {
        r_fmt0
    } else if rot_fmt.is_variable() {
        data.get(f1_ctx.fmt_ptr..f1_ctx.fmt_ptr + num_anim_r)
            .ok_or(GidgeeError::CorruptedHeader(
                "rot format_per_track out of bounds",
            ))?
    } else {
        &[]
    };
    let t_fmt0 = if trans_fmt == VectorFormat8::Vector3fVariable {
        let base = f0_ctx.fmt_ptr + rot_fmt_pad;
        data.get(base..base + num_anim_t)
            .ok_or(GidgeeError::CorruptedHeader(
                "trans format_per_track out of bounds",
            ))?
    } else {
        &[]
    };
    let t_fmt1 = if same_ctx {
        t_fmt0
    } else if trans_fmt == VectorFormat8::Vector3fVariable {
        let base = f1_ctx.fmt_ptr + rot_fmt_pad;
        data.get(base..base + num_anim_t)
            .ok_or(GidgeeError::CorruptedHeader(
                "trans format_per_track out of bounds",
            ))?
    } else {
        &[]
    };
    let s_fmt0 = if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
        let base = f0_ctx.fmt_ptr + rot_fmt_pad + t_fmt_bytes;
        data.get(base..base + num_anim_s)
            .ok_or(GidgeeError::CorruptedHeader(
                "scale format_per_track out of bounds",
            ))?
    } else {
        &[]
    };
    let s_fmt1 = if same_ctx {
        s_fmt0
    } else if has_scale && scale_fmt == VectorFormat8::Vector3fVariable {
        let base = f1_ctx.fmt_ptr + rot_fmt_pad + t_fmt_bytes;
        data.get(base..base + num_anim_s)
            .ok_or(GidgeeError::CorruptedHeader(
                "scale format_per_track out of bounds",
            ))?
    } else {
        &[]
    };

    let rot_sr_bytes = if num_segs > 1 && rot_fmt.is_variable() {
        num_anim_r.div_ceil(4) * 24
    } else {
        0
    };
    let trans_sr_bytes = if num_segs > 1 && trans_fmt == VectorFormat8::Vector3fVariable {
        num_anim_t * 6
    } else {
        0
    };
    let scale_lanes = if has_uniform_scale { 1_usize } else { 3_usize };
    let rot_fixed_bits: usize = match rot_fmt {
        RotationFormat8::QuatfFull => 128,
        RotationFormat8::QuatfDropWFull | RotationFormat8::QuatfDropLargestFull => 96,
        RotationFormat8::QuatfDropWVariable | RotationFormat8::QuatfDropLargestVariable => 0,
    };
    let trans_fixed_bits: usize = if trans_fmt == VectorFormat8::Vector3fFull {
        96
    } else {
        0
    };
    let scale_fixed_bits: usize = if scale_fmt == VectorFormat8::Vector3fFull {
        if has_uniform_scale {
            32
        } else {
            96
        }
    } else {
        0
    };
    let is_per_track_round = rounding_policy == SampleRoundingPolicy::PerTrack;
    let is_drop_largest_var = rot_fmt == RotationFormat8::QuatfDropLargestVariable;
    let rot_is_var = rot_fmt.is_variable();
    let trans_is_var = trans_fmt == VectorFormat8::Vector3fVariable;
    let scale_is_var = scale_fmt == VectorFormat8::Vector3fVariable;
    let num_segs_gt_1 = num_segs > 1;

    // =========================================================================
    // Pass 1: Rotations (4-animated-track SoA wide::f32x4 gather + contiguous 0xAA fast path)
    // =========================================================================
    let mut cr_idx = 0_usize;
    let mut ar_idx = 0_usize;
    if !skip_all_r {
        let rot_words = data
            .get(rot_types_base..rot_types_base + words_per_group * 4)
            .ok_or(GidgeeError::CorruptedHeader(
                "rot sub_track_types out of bounds",
            ))?;
        let mut b = 0_usize;
        while b < num_tracks {
            let w_i = b >> 4;
            let lane = b & 15;
            let r_word = read_u32_le(rot_words, w_i * 4)?;
            if lane == 0 && r_word == 0 {
                let end_b = (b + 16).min(num_tracks);
                while b + 4 <= end_b {
                    #[allow(clippy::cast_possible_truncation)]
                    let b0 = b as u32;
                    if !writer.skip_track_rotation(b0)
                        && !writer.skip_track_rotation(b0 + 1)
                        && !writer.skip_track_rotation(b0 + 2)
                        && !writer.skip_track_rotation(b0 + 3)
                    {
                        writer.write_rotations_4(b0, [Quat::IDENTITY; 4]);
                    } else {
                        for k in 0..4_u32 {
                            if !writer.skip_track_rotation(b0 + k) {
                                writer.write_rotation(b0 + k, Quat::IDENTITY);
                            }
                        }
                    }
                    b += 4;
                }
                while b < end_b {
                    #[allow(clippy::cast_possible_truncation)]
                    let bone_u32 = b as u32;
                    if !writer.skip_track_rotation(bone_u32) {
                        writer.write_rotation(bone_u32, Quat::IDENTITY);
                    }
                    b += 1;
                }
                continue;
            }

            if !is_per_track_round
                && rot_is_var
                && extract_sub_track_type(r_word, b) == 2
                && ar_idx.trailing_zeros() >= 2
                && ar_idx + 4 <= num_anim_r
            {
                #[allow(clippy::cast_possible_truncation)]
                let b0_u32 = b as u32;
                let next_r_word = read_u32_le(rot_words, (w_i + 1) * 4).unwrap_or(0);
                let r_pair64 = (u64::from(r_word) << 32) | u64::from(next_r_word);
                let is_contig_4 = b + 4 <= num_tracks
                    && ((r_pair64 >> ((28 - lane) * 2)) & 0xFF) == 0xAA
                    && !writer.skip_track_rotation(b0_u32)
                    && !writer.skip_track_rotation(b0_u32 + 1)
                    && !writer.skip_track_rotation(b0_u32 + 2)
                    && !writer.skip_track_rotation(b0_u32 + 3);

                let mut anim_bones = [b0_u32, b0_u32 + 1, b0_u32 + 2, b0_u32 + 3];
                let mut gathered_4 = is_contig_4;
                if is_contig_4 {
                    b += 4;
                } else {
                    let mut got = 0_usize;
                    while b < num_tracks && got < 4 {
                        let cw = read_u32_le(rot_words, (b >> 4) * 4)?;
                        let rt = extract_sub_track_type(cw, b);
                        if rt > 2 {
                            return Err(GidgeeError::CorruptedHeader(
                                "invalid reserved sub_track_type 3",
                            ));
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let bu = b as u32;
                        if rt == 2 {
                            anim_bones[got] = bu;
                            got += 1;
                        } else if rt == 1 {
                            if cr_idx >= num_const_r {
                                return Err(GidgeeError::CorruptedHeader(
                                    "sub-track count exceeds transform_tracks_header declaration",
                                ));
                            }
                            if !writer.skip_track_rotation(bu) {
                                let q = read_const_rotation(
                                    data,
                                    const_off,
                                    cr_idx,
                                    num_const_r,
                                    rot_fmt,
                                )?;
                                writer.write_rotation(bu, ensure_valid_quat(q)?);
                            }
                            cr_idx += 1;
                        } else if !writer.skip_track_rotation(bu) {
                            writer.write_rotation(bu, Quat::IDENTITY);
                        }
                        b += 1;
                    }
                    if got == 4 {
                        gathered_4 = true;
                    } else {
                        for &bu in anim_bones.iter().take(got) {
                            let m0 = r_fmt0[ar_idx];
                            let nb0 = segment_format_bits_to_num_bits(m0 & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid rot format bits"))?;
                            let a0 = usize::from(nb0) * 3;
                            let (m1, nb1, a1) = if same_seg {
                                (m0, nb0, a0)
                            } else {
                                let m = r_fmt1[ar_idx];
                                let n = segment_format_bits_to_num_bits(m & 0x1F).ok_or(
                                    GidgeeError::CorruptedHeader("invalid rot format bits"),
                                )?;
                                (m, n, usize::from(n) * 3)
                            };
                            if !writer.skip_track_rotation(bu) {
                                let comp0 = if is_drop_largest_var {
                                    decode_dropped_component((m0 >> 5) & 0x03)
                                } else {
                                    3
                                };
                                let comp1 = if same_seg {
                                    comp0
                                } else if is_drop_largest_var {
                                    decode_dropped_component((m1 >> 5) & 0x03)
                                } else {
                                    3
                                };
                                let q = decode_single_var_rot_lerp(
                                    data,
                                    clip_range_off,
                                    ar_idx,
                                    num_anim_r,
                                    num_segs_gt_1,
                                    same_ctx,
                                    same_seg,
                                    base_alpha,
                                    f0_ctx.anim_stream,
                                    f1_ctx.anim_stream,
                                    f0_ctx.range_ptr,
                                    f1_ctx.range_ptr,
                                    r_bit0,
                                    r_bit1,
                                    nb0,
                                    nb1,
                                    comp0,
                                    comp1,
                                )?;
                                writer.write_rotation(bu, ensure_valid_quat(q)?);
                            }
                            r_bit0 += a0;
                            r_bit1 += a1;
                            ar_idx += 1;
                        }
                        break;
                    }
                }

                if gathered_4 {
                    let Some(fm0) = r_fmt0
                        .get(ar_idx..ar_idx + 4)
                        .and_then(|x| <&[u8; 4]>::try_from(x).ok())
                    else {
                        return Err(GidgeeError::CorruptedHeader("rot fmt truncated"));
                    };
                    let nbs0 = [fm0[0] & 0x1F, fm0[1] & 0x1F, fm0[2] & 0x1F, fm0[3] & 0x1F];
                    let fast0 = fmt5_valid_simd(nbs0[0], num_segs_gt_1)
                        && fmt5_valid_simd(nbs0[1], num_segs_gt_1)
                        && fmt5_valid_simd(nbs0[2], num_segs_gt_1)
                        && fmt5_valid_simd(nbs0[3], num_segs_gt_1);
                    let comps0 = if is_drop_largest_var {
                        [
                            decode_dropped_component((fm0[0] >> 5) & 0x03),
                            decode_dropped_component((fm0[1] >> 5) & 0x03),
                            decode_dropped_component((fm0[2] >> 5) & 0x03),
                            decode_dropped_component((fm0[3] >> 5) & 0x03),
                        ]
                    } else {
                        [3, 3, 3, 3]
                    };
                    let (fast1, nbs1, comps1) = if same_seg {
                        (true, nbs0, comps0)
                    } else {
                        let Some(fm1) = r_fmt1
                            .get(ar_idx..ar_idx + 4)
                            .and_then(|x| <&[u8; 4]>::try_from(x).ok())
                        else {
                            return Err(GidgeeError::CorruptedHeader("rot fmt truncated"));
                        };
                        let n1 = [fm1[0] & 0x1F, fm1[1] & 0x1F, fm1[2] & 0x1F, fm1[3] & 0x1F];
                        let ok1 = same_ctx
                            || (fmt5_valid_simd(n1[0], num_segs_gt_1)
                                && fmt5_valid_simd(n1[1], num_segs_gt_1)
                                && fmt5_valid_simd(n1[2], num_segs_gt_1)
                                && fmt5_valid_simd(n1[3], num_segs_gt_1));
                        let c1 = if is_drop_largest_var {
                            [
                                decode_dropped_component((fm1[0] >> 5) & 0x03),
                                decode_dropped_component((fm1[1] >> 5) & 0x03),
                                decode_dropped_component((fm1[2] >> 5) & 0x03),
                                decode_dropped_component((fm1[3] >> 5) & 0x03),
                            ]
                        } else {
                            [3, 3, 3, 3]
                        };
                        (ok1, n1, c1)
                    };
                    let skip_any = !is_contig_4
                        && (writer.skip_track_rotation(anim_bones[0])
                            || writer.skip_track_rotation(anim_bones[1])
                            || writer.skip_track_rotation(anim_bones[2])
                            || writer.skip_track_rotation(anim_bones[3]));
                    if fast0 && fast1 && !skip_any {
                        if let Some(qs) = decode_rot_4_soa(
                            data,
                            clip_range_off,
                            ar_idx,
                            num_segs_gt_1,
                            same_ctx,
                            same_seg,
                            tth.rot_ranges_safe,
                            base_alpha,
                            f0_ctx.anim_stream,
                            f1_ctx.anim_stream,
                            f0_ctx.range_ptr,
                            f1_ctx.range_ptr,
                            r_bit0,
                            r_bit1,
                            nbs0,
                            nbs1,
                            comps0,
                            comps1,
                        ) {
                            if is_contig_4 {
                                writer.write_rotations_4(b0_u32, qs);
                            } else {
                                writer.write_rotation(anim_bones[0], qs[0]);
                                writer.write_rotation(anim_bones[1], qs[1]);
                                writer.write_rotation(anim_bones[2], qs[2]);
                                writer.write_rotation(anim_bones[3], qs[3]);
                            }
                            r_bit0 += (fmt5_actual_bits(nbs0[0])
                                + fmt5_actual_bits(nbs0[1])
                                + fmt5_actual_bits(nbs0[2])
                                + fmt5_actual_bits(nbs0[3]))
                                * 3;
                            r_bit1 += (fmt5_actual_bits(nbs1[0])
                                + fmt5_actual_bits(nbs1[1])
                                + fmt5_actual_bits(nbs1[2])
                                + fmt5_actual_bits(nbs1[3]))
                                * 3;
                            ar_idx += 4;
                            continue;
                        }
                    }
                    for &bu in &anim_bones {
                        let m0 = r_fmt0[ar_idx];
                        let nb0 = segment_format_bits_to_num_bits(m0 & 0x1F)
                            .ok_or(GidgeeError::CorruptedHeader("invalid rot format bits"))?;
                        let a0 = usize::from(nb0) * 3;
                        let (m1, nb1, a1) = if same_seg {
                            (m0, nb0, a0)
                        } else {
                            let m = r_fmt1[ar_idx];
                            let n = segment_format_bits_to_num_bits(m & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid rot format bits"))?;
                            (m, n, usize::from(n) * 3)
                        };
                        if !writer.skip_track_rotation(bu) {
                            let comp0 = if is_drop_largest_var {
                                decode_dropped_component((m0 >> 5) & 0x03)
                            } else {
                                3
                            };
                            let comp1 = if same_seg {
                                comp0
                            } else if is_drop_largest_var {
                                decode_dropped_component((m1 >> 5) & 0x03)
                            } else {
                                3
                            };
                            let q = decode_single_var_rot_lerp(
                                data,
                                clip_range_off,
                                ar_idx,
                                num_anim_r,
                                num_segs_gt_1,
                                same_ctx,
                                same_seg,
                                base_alpha,
                                f0_ctx.anim_stream,
                                f1_ctx.anim_stream,
                                f0_ctx.range_ptr,
                                f1_ctx.range_ptr,
                                r_bit0,
                                r_bit1,
                                nb0,
                                nb1,
                                comp0,
                                comp1,
                            )?;
                            writer.write_rotation(bu, ensure_valid_quat(q)?);
                        }
                        r_bit0 += a0;
                        r_bit1 += a1;
                        ar_idx += 1;
                    }
                    continue;
                }
            }

            let r_type = extract_sub_track_type(r_word, b);
            if r_type > 2 {
                return Err(GidgeeError::CorruptedHeader(
                    "invalid reserved sub_track_type 3",
                ));
            }
            #[allow(clippy::cast_possible_truncation)]
            let bone_u32 = b as u32;
            let eff_alpha = if is_per_track_round {
                writer
                    .rounding_policy(rounding_policy, bone_u32)
                    .apply(base_alpha)
            } else {
                base_alpha
            };
            if r_type == 2 {
                if ar_idx >= num_anim_r {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                let (adv0, adv1) = if rot_is_var {
                    let m0 = r_fmt0[ar_idx];
                    let nb0 = segment_format_bits_to_num_bits(m0 & 0x1F)
                        .ok_or(GidgeeError::CorruptedHeader("invalid rot format bits"))?;
                    let a0 = usize::from(nb0) * 3;
                    let (m1, nb1, a1) = if same_seg {
                        (m0, nb0, a0)
                    } else {
                        let m = r_fmt1[ar_idx];
                        let n = segment_format_bits_to_num_bits(m & 0x1F)
                            .ok_or(GidgeeError::CorruptedHeader("invalid rot format bits"))?;
                        (m, n, usize::from(n) * 3)
                    };
                    if !writer.skip_track_rotation(bone_u32) {
                        let comp0 = if is_drop_largest_var {
                            decode_dropped_component((m0 >> 5) & 0x03)
                        } else {
                            3
                        };
                        let comp1 = if same_seg {
                            comp0
                        } else if is_drop_largest_var {
                            decode_dropped_component((m1 >> 5) & 0x03)
                        } else {
                            3
                        };
                        let q = decode_single_var_rot_lerp(
                            data,
                            clip_range_off,
                            ar_idx,
                            num_anim_r,
                            num_segs_gt_1,
                            same_ctx,
                            same_seg,
                            eff_alpha,
                            f0_ctx.anim_stream,
                            f1_ctx.anim_stream,
                            f0_ctx.range_ptr,
                            f1_ctx.range_ptr,
                            r_bit0,
                            r_bit1,
                            nb0,
                            nb1,
                            comp0,
                            comp1,
                        )?;
                        writer.write_rotation(bone_u32, ensure_valid_quat(q)?);
                    }
                    (a0, a1)
                } else {
                    if !writer.skip_track_rotation(bone_u32) {
                        let q0 = ensure_valid_quat(sample_animated_rotation_fixed(
                            f0_ctx.anim_stream,
                            r_bit0,
                            rot_fmt,
                        )?)?;
                        let q = if same_ctx || eff_alpha <= 0.0 {
                            q0
                        } else {
                            let q1 = ensure_valid_quat(sample_animated_rotation_fixed(
                                f1_ctx.anim_stream,
                                r_bit1,
                                rot_fmt,
                            )?)?;
                            ensure_valid_quat(nlerp_shortest_det(q0, q1, eff_alpha))?
                        };
                        writer.write_rotation(bone_u32, q);
                    }
                    (rot_fixed_bits, rot_fixed_bits)
                };
                r_bit0 += adv0;
                r_bit1 += adv1;
                ar_idx += 1;
            } else if r_type == 1 {
                if cr_idx >= num_const_r {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                if !writer.skip_track_rotation(bone_u32) {
                    let q = read_const_rotation(data, const_off, cr_idx, num_const_r, rot_fmt)?;
                    writer.write_rotation(bone_u32, ensure_valid_quat(q)?);
                }
                cr_idx += 1;
            } else if !writer.skip_track_rotation(bone_u32) {
                writer.write_rotation(bone_u32, Quat::IDENTITY);
            }
            b += 1;
        }
    }

    // =========================================================================
    // Pass 2: Translations (4-animated-track SIMD gather + contiguous 0xAA fast path)
    // =========================================================================
    let mut ct_idx = 0_usize;
    let mut at_idx = 0_usize;
    if !skip_all_t {
        let trans_words = data
            .get(trans_types_base..trans_types_base + words_per_group * 4)
            .ok_or(GidgeeError::CorruptedHeader(
                "trans sub_track_types out of bounds",
            ))?;
        let mut b = 0_usize;
        while b < num_tracks {
            let w_i = b >> 4;
            let lane = b & 15;
            let t_word = read_u32_le(trans_words, w_i * 4)?;
            if lane == 0 && t_word == 0 {
                let end_b = (b + 16).min(num_tracks);
                while b + 4 <= end_b {
                    #[allow(clippy::cast_possible_truncation)]
                    let b0 = b as u32;
                    if !writer.skip_track_translation(b0)
                        && !writer.skip_track_translation(b0 + 1)
                        && !writer.skip_track_translation(b0 + 2)
                        && !writer.skip_track_translation(b0 + 3)
                    {
                        writer.write_translations_4(b0, [Vec3::ZERO; 4]);
                    } else {
                        for k in 0..4_u32 {
                            if !writer.skip_track_translation(b0 + k) {
                                writer.write_translation(b0 + k, Vec3::ZERO);
                            }
                        }
                    }
                    b += 4;
                }
                while b < end_b {
                    #[allow(clippy::cast_possible_truncation)]
                    let bone_u32 = b as u32;
                    if !writer.skip_track_translation(bone_u32) {
                        writer.write_translation(bone_u32, Vec3::ZERO);
                    }
                    b += 1;
                }
                continue;
            }

            if !is_per_track_round
                && trans_is_var
                && extract_sub_track_type(t_word, b) == 2
                && at_idx + 4 <= num_anim_t
            {
                #[allow(clippy::cast_possible_truncation)]
                let b0_u32 = b as u32;
                let next_t_word = read_u32_le(trans_words, (w_i + 1) * 4).unwrap_or(0);
                let t_pair64 = (u64::from(t_word) << 32) | u64::from(next_t_word);
                let is_contig_4 = b + 4 <= num_tracks
                    && ((t_pair64 >> ((28 - lane) * 2)) & 0xFF) == 0xAA
                    && !writer.skip_track_translation(b0_u32)
                    && !writer.skip_track_translation(b0_u32 + 1)
                    && !writer.skip_track_translation(b0_u32 + 2)
                    && !writer.skip_track_translation(b0_u32 + 3);

                let mut anim_bones = [b0_u32, b0_u32 + 1, b0_u32 + 2, b0_u32 + 3];
                let mut gathered_4 = is_contig_4;
                if is_contig_4 {
                    b += 4;
                } else {
                    let mut got = 0_usize;
                    while b < num_tracks && got < 4 {
                        let cw = read_u32_le(trans_words, (b >> 4) * 4)?;
                        let tt = extract_sub_track_type(cw, b);
                        if tt > 2 {
                            return Err(GidgeeError::CorruptedHeader(
                                "invalid reserved sub_track_type 3",
                            ));
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        let bu = b as u32;
                        if tt == 2 {
                            anim_bones[got] = bu;
                            got += 1;
                        } else if tt == 1 {
                            if ct_idx >= num_const_t {
                                return Err(GidgeeError::CorruptedHeader(
                                    "sub-track count exceeds transform_tracks_header declaration",
                                ));
                            }
                            if !writer.skip_track_translation(bu) {
                                let tr = read_vec3_le(
                                    data,
                                    const_t_base.checked_add(ct_idx * 12).ok_or(
                                        GidgeeError::CorruptedHeader("const trans offset overflow"),
                                    )?,
                                )?;
                                writer.write_translation(bu, ensure_finite_vec3(tr)?);
                            }
                            ct_idx += 1;
                        } else if !writer.skip_track_translation(bu) {
                            writer.write_translation(bu, Vec3::ZERO);
                        }
                        b += 1;
                    }
                    if got == 4 {
                        gathered_4 = true;
                    } else {
                        for &bu in anim_bones.iter().take(got) {
                            let tm0 = t_fmt0[at_idx];
                            let nb0 = segment_format_bits_to_num_bits(tm0 & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid trans format bits"))?;
                            let a0 = usize::from(nb0) * 3;
                            let (nb1, a1) = if same_seg {
                                (nb0, a0)
                            } else {
                                let tm1 = t_fmt1[at_idx];
                                let n = segment_format_bits_to_num_bits(tm1 & 0x1F).ok_or(
                                    GidgeeError::CorruptedHeader("invalid trans format bits"),
                                )?;
                                (n, usize::from(n) * 3)
                            };
                            if !writer.skip_track_translation(bu) {
                                let tr = decode_single_var_vec3_lerp(
                                    data,
                                    clip_t_base,
                                    f0_ctx.range_ptr + rot_sr_bytes,
                                    f1_ctx.range_ptr + rot_sr_bytes,
                                    at_idx,
                                    num_segs_gt_1,
                                    same_ctx,
                                    same_seg,
                                    base_alpha,
                                    f0_ctx.anim_stream,
                                    f1_ctx.anim_stream,
                                    t_bit0,
                                    t_bit1,
                                    nb0,
                                    nb1,
                                )?;
                                writer.write_translation(bu, ensure_finite_vec3(tr)?);
                            }
                            t_bit0 += a0;
                            t_bit1 += a1;
                            at_idx += 1;
                        }
                        break;
                    }
                }

                if gathered_4 {
                    let Some(fm0) = t_fmt0
                        .get(at_idx..at_idx + 4)
                        .and_then(|x| <&[u8; 4]>::try_from(x).ok())
                    else {
                        return Err(GidgeeError::CorruptedHeader("trans fmt truncated"));
                    };
                    let nbs0 = [fm0[0] & 0x1F, fm0[1] & 0x1F, fm0[2] & 0x1F, fm0[3] & 0x1F];
                    let fast0 = fmt5_valid_simd(nbs0[0], num_segs_gt_1)
                        && fmt5_valid_simd(nbs0[1], num_segs_gt_1)
                        && fmt5_valid_simd(nbs0[2], num_segs_gt_1)
                        && fmt5_valid_simd(nbs0[3], num_segs_gt_1);
                    let (fast1, nbs1) = if same_seg {
                        (true, nbs0)
                    } else {
                        let Some(fm1) = t_fmt1
                            .get(at_idx..at_idx + 4)
                            .and_then(|x| <&[u8; 4]>::try_from(x).ok())
                        else {
                            return Err(GidgeeError::CorruptedHeader("trans fmt truncated"));
                        };
                        let n1 = [fm1[0] & 0x1F, fm1[1] & 0x1F, fm1[2] & 0x1F, fm1[3] & 0x1F];
                        let ok1 = same_ctx
                            || (fmt5_valid_simd(n1[0], num_segs_gt_1)
                                && fmt5_valid_simd(n1[1], num_segs_gt_1)
                                && fmt5_valid_simd(n1[2], num_segs_gt_1)
                                && fmt5_valid_simd(n1[3], num_segs_gt_1));
                        (ok1, n1)
                    };
                    let skip_any = !is_contig_4
                        && (writer.skip_track_translation(anim_bones[0])
                            || writer.skip_track_translation(anim_bones[1])
                            || writer.skip_track_translation(anim_bones[2])
                            || writer.skip_track_translation(anim_bones[3]));
                    if fast0 && fast1 && !skip_any {
                        if let Some(trs) = decode_trans_4_simd(
                            data,
                            clip_t_base,
                            rot_sr_bytes,
                            at_idx,
                            num_segs_gt_1,
                            same_ctx,
                            same_seg,
                            tth.trans_ranges_safe,
                            base_alpha,
                            f0_ctx.anim_stream,
                            f1_ctx.anim_stream,
                            f0_ctx.range_ptr,
                            f1_ctx.range_ptr,
                            t_bit0,
                            t_bit1,
                            nbs0,
                            nbs1,
                        ) {
                            if is_contig_4 {
                                writer.write_translations_4_vec3a(b0_u32, trs);
                            } else {
                                writer.write_translation_vec3a(anim_bones[0], trs[0]);
                                writer.write_translation_vec3a(anim_bones[1], trs[1]);
                                writer.write_translation_vec3a(anim_bones[2], trs[2]);
                                writer.write_translation_vec3a(anim_bones[3], trs[3]);
                            }
                            t_bit0 += (fmt5_actual_bits(nbs0[0])
                                + fmt5_actual_bits(nbs0[1])
                                + fmt5_actual_bits(nbs0[2])
                                + fmt5_actual_bits(nbs0[3]))
                                * 3;
                            t_bit1 += (fmt5_actual_bits(nbs1[0])
                                + fmt5_actual_bits(nbs1[1])
                                + fmt5_actual_bits(nbs1[2])
                                + fmt5_actual_bits(nbs1[3]))
                                * 3;
                            at_idx += 4;
                            continue;
                        }
                    }
                    for &bu in &anim_bones {
                        let tm0 = t_fmt0[at_idx];
                        let nb0 = segment_format_bits_to_num_bits(tm0 & 0x1F)
                            .ok_or(GidgeeError::CorruptedHeader("invalid trans format bits"))?;
                        let a0 = usize::from(nb0) * 3;
                        let (nb1, a1) = if same_seg {
                            (nb0, a0)
                        } else {
                            let tm1 = t_fmt1[at_idx];
                            let n = segment_format_bits_to_num_bits(tm1 & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid trans format bits"))?;
                            (n, usize::from(n) * 3)
                        };
                        if !writer.skip_track_translation(bu) {
                            let tr = decode_single_var_vec3_lerp(
                                data,
                                clip_t_base,
                                f0_ctx.range_ptr + rot_sr_bytes,
                                f1_ctx.range_ptr + rot_sr_bytes,
                                at_idx,
                                num_segs_gt_1,
                                same_ctx,
                                same_seg,
                                base_alpha,
                                f0_ctx.anim_stream,
                                f1_ctx.anim_stream,
                                t_bit0,
                                t_bit1,
                                nb0,
                                nb1,
                            )?;
                            writer.write_translation(bu, ensure_finite_vec3(tr)?);
                        }
                        t_bit0 += a0;
                        t_bit1 += a1;
                        at_idx += 1;
                    }
                    continue;
                }
            }

            let t_type = extract_sub_track_type(t_word, b);
            if t_type > 2 {
                return Err(GidgeeError::CorruptedHeader(
                    "invalid reserved sub_track_type 3",
                ));
            }
            #[allow(clippy::cast_possible_truncation)]
            let bone_u32 = b as u32;
            let eff_alpha = if is_per_track_round {
                writer
                    .rounding_policy(rounding_policy, bone_u32)
                    .apply(base_alpha)
            } else {
                base_alpha
            };
            if t_type == 2 {
                if at_idx >= num_anim_t {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                let (adv0, adv1) = if trans_is_var {
                    let tm0 = t_fmt0[at_idx];
                    let nb0 = segment_format_bits_to_num_bits(tm0 & 0x1F)
                        .ok_or(GidgeeError::CorruptedHeader("invalid trans format bits"))?;
                    let a0 = usize::from(nb0) * 3;
                    let (nb1, a1) = if same_seg {
                        (nb0, a0)
                    } else {
                        let tm1 = t_fmt1[at_idx];
                        let n = segment_format_bits_to_num_bits(tm1 & 0x1F)
                            .ok_or(GidgeeError::CorruptedHeader("invalid trans format bits"))?;
                        (n, usize::from(n) * 3)
                    };
                    if !writer.skip_track_translation(bone_u32) {
                        let tr = decode_single_var_vec3_lerp(
                            data,
                            clip_t_base,
                            f0_ctx.range_ptr + rot_sr_bytes,
                            f1_ctx.range_ptr + rot_sr_bytes,
                            at_idx,
                            num_segs_gt_1,
                            same_ctx,
                            same_seg,
                            eff_alpha,
                            f0_ctx.anim_stream,
                            f1_ctx.anim_stream,
                            t_bit0,
                            t_bit1,
                            nb0,
                            nb1,
                        )?;
                        writer.write_translation(bone_u32, ensure_finite_vec3(tr)?);
                    }
                    (a0, a1)
                } else {
                    if !writer.skip_track_translation(bone_u32) {
                        let v0 = Vec3::new(
                            read_raw_f32_be(f0_ctx.anim_stream, t_bit0)?,
                            read_raw_f32_be(f0_ctx.anim_stream, t_bit0 + 32)?,
                            read_raw_f32_be(f0_ctx.anim_stream, t_bit0 + 64)?,
                        );
                        let tr = if same_ctx || eff_alpha <= 0.0 {
                            v0
                        } else {
                            let v1 = Vec3::new(
                                read_raw_f32_be(f1_ctx.anim_stream, t_bit1)?,
                                read_raw_f32_be(f1_ctx.anim_stream, t_bit1 + 32)?,
                                read_raw_f32_be(f1_ctx.anim_stream, t_bit1 + 64)?,
                            );
                            rtm_lerp_vec3(v0, v1, eff_alpha)
                        };
                        writer.write_translation(bone_u32, ensure_finite_vec3(tr)?);
                    }
                    (trans_fixed_bits, trans_fixed_bits)
                };
                t_bit0 += adv0;
                t_bit1 += adv1;
                at_idx += 1;
            } else if t_type == 1 {
                if ct_idx >= num_const_t {
                    return Err(GidgeeError::CorruptedHeader(
                        "sub-track count exceeds transform_tracks_header declaration",
                    ));
                }
                if !writer.skip_track_translation(bone_u32) {
                    let tr = read_vec3_le(
                        data,
                        const_t_base
                            .checked_add(ct_idx * 12)
                            .ok_or(GidgeeError::CorruptedHeader("const trans offset overflow"))?,
                    )?;
                    writer.write_translation(bone_u32, ensure_finite_vec3(tr)?);
                }
                ct_idx += 1;
            } else if !writer.skip_track_translation(bone_u32) {
                writer.write_translation(bone_u32, Vec3::ZERO);
            }
            b += 1;
        }
    }

    // =========================================================================
    // Pass 3: Scales (skipped completely if !has_scale || skip_all_s)
    // =========================================================================
    let mut cs_idx = 0_usize;
    let mut as_idx = 0_usize;
    if !skip_all_s {
        let def_s_vec = Vec3::splat(def_scale);
        for w_i in 0..words_per_group {
            let s_word = read_u32_le(data, scale_types_base + w_i * 4)?;
            let b_base = w_i * 16;
            let count = (num_tracks - b_base).min(16);
            if s_word == 0 {
                for lane in 0..count {
                    #[allow(clippy::cast_possible_truncation)]
                    let bone_u32 = (b_base + lane) as u32;
                    if !writer.skip_track_scale(bone_u32) {
                        writer.write_scale(bone_u32, def_s_vec);
                    }
                }
                continue;
            }
            for lane in 0..count {
                let b = b_base + lane;
                let s_type = extract_sub_track_type(s_word, b);
                if s_type > 2 {
                    return Err(GidgeeError::CorruptedHeader(
                        "invalid reserved sub_track_type 3",
                    ));
                }
                #[allow(clippy::cast_possible_truncation)]
                let bone_u32 = b as u32;
                let eff_alpha = if is_per_track_round {
                    writer
                        .rounding_policy(rounding_policy, bone_u32)
                        .apply(base_alpha)
                } else {
                    base_alpha
                };
                if s_type == 2 {
                    if as_idx >= num_anim_s {
                        return Err(GidgeeError::CorruptedHeader(
                            "sub-track count exceeds transform_tracks_header declaration",
                        ));
                    }
                    let (adv0, adv1) = if scale_is_var {
                        let sm0 = s_fmt0[as_idx];
                        let nb0 = segment_format_bits_to_num_bits(sm0 & 0x1F)
                            .ok_or(GidgeeError::CorruptedHeader("invalid scale format bits"))?;
                        let a0 = usize::from(nb0) * scale_lanes;
                        let (nb1, a1) = if same_seg {
                            (nb0, a0)
                        } else {
                            let sm1 = s_fmt1[as_idx];
                            let n = segment_format_bits_to_num_bits(sm1 & 0x1F)
                                .ok_or(GidgeeError::CorruptedHeader("invalid scale format bits"))?;
                            (n, usize::from(n) * scale_lanes)
                        };
                        if !writer.skip_track_scale(bone_u32) {
                            let s_sr_base0 = f0_ctx.range_ptr + rot_sr_bytes + trans_sr_bytes;
                            let s_sr_base1 = f1_ctx.range_ptr + rot_sr_bytes + trans_sr_bytes;
                            let sc = if has_uniform_scale {
                                let v0 = unpack_scale_at(
                                    data,
                                    f0_ctx.anim_stream,
                                    s_bit0,
                                    nb0,
                                    as_idx,
                                    true,
                                    clip_s_base,
                                    s_sr_base0,
                                    num_segs_gt_1,
                                )?;
                                if same_ctx || eff_alpha <= 0.0 {
                                    v0
                                } else {
                                    let v1 = unpack_scale_at(
                                        data,
                                        f1_ctx.anim_stream,
                                        s_bit1,
                                        nb1,
                                        as_idx,
                                        true,
                                        clip_s_base,
                                        s_sr_base1,
                                        num_segs_gt_1,
                                    )?;
                                    rtm_lerp_vec3(v0, v1, eff_alpha)
                                }
                            } else {
                                decode_single_var_vec3_lerp(
                                    data,
                                    clip_s_base,
                                    s_sr_base0,
                                    s_sr_base1,
                                    as_idx,
                                    num_segs_gt_1,
                                    same_ctx,
                                    same_seg,
                                    eff_alpha,
                                    f0_ctx.anim_stream,
                                    f1_ctx.anim_stream,
                                    s_bit0,
                                    s_bit1,
                                    nb0,
                                    nb1,
                                )?
                            };
                            writer.write_scale(bone_u32, ensure_finite_vec3(sc)?);
                        }
                        (a0, a1)
                    } else {
                        if !writer.skip_track_scale(bone_u32) {
                            let v0 = if has_uniform_scale {
                                Vec3::splat(read_raw_f32_be(f0_ctx.anim_stream, s_bit0)?)
                            } else {
                                Vec3::new(
                                    read_raw_f32_be(f0_ctx.anim_stream, s_bit0)?,
                                    read_raw_f32_be(f0_ctx.anim_stream, s_bit0 + 32)?,
                                    read_raw_f32_be(f0_ctx.anim_stream, s_bit0 + 64)?,
                                )
                            };
                            let sc = if same_ctx || eff_alpha <= 0.0 {
                                v0
                            } else {
                                let v1 = if has_uniform_scale {
                                    Vec3::splat(read_raw_f32_be(f1_ctx.anim_stream, s_bit1)?)
                                } else {
                                    Vec3::new(
                                        read_raw_f32_be(f1_ctx.anim_stream, s_bit1)?,
                                        read_raw_f32_be(f1_ctx.anim_stream, s_bit1 + 32)?,
                                        read_raw_f32_be(f1_ctx.anim_stream, s_bit1 + 64)?,
                                    )
                                };
                                rtm_lerp_vec3(v0, v1, eff_alpha)
                            };
                            writer.write_scale(bone_u32, ensure_finite_vec3(sc)?);
                        }
                        (scale_fixed_bits, scale_fixed_bits)
                    };
                    s_bit0 += adv0;
                    s_bit1 += adv1;
                    as_idx += 1;
                } else if s_type == 1 {
                    if cs_idx >= num_const_s {
                        return Err(GidgeeError::CorruptedHeader(
                            "sub-track count exceeds transform_tracks_header declaration",
                        ));
                    }
                    if !writer.skip_track_scale(bone_u32) {
                        let sc = if has_uniform_scale {
                            Vec3::splat(read_f32_le(
                                data,
                                const_s_base.checked_add(cs_idx * 4).ok_or(
                                    GidgeeError::CorruptedHeader("const scale offset overflow"),
                                )?,
                            )?)
                        } else {
                            read_vec3_le(
                                data,
                                const_s_base.checked_add(cs_idx * 12).ok_or(
                                    GidgeeError::CorruptedHeader("const scale offset overflow"),
                                )?,
                            )?
                        };
                        writer.write_scale(bone_u32, ensure_finite_vec3(sc)?);
                    }
                    cs_idx += 1;
                } else if !writer.skip_track_scale(bone_u32) {
                    writer.write_scale(bone_u32, def_s_vec);
                }
            }
        }
    }
    if num_const_s == 0 && cs_idx > 0 {
        return Err(GidgeeError::CorruptedHeader(
            "unexpected constant scale count",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline]
fn resolve_transform_keyframes_raw<'a>(
    tracks: &CompressedTracksView<'a>,
    database: Option<CompressedDatabaseView<'a>>,
    frame0: u32,
    frame1: u32,
    alpha: f32,
    num_segs: usize,
    seg_hdr_off: usize,
    num_anim_var: usize,
    num_anim_s: usize,
    has_uniform_scale: bool,
    scale_fmt: VectorFormat8,
) -> Result<(SegmentSampleCtx<'a>, SegmentSampleCtx<'a>, f32), GidgeeError> {
    let data = tracks.as_bytes();
    let has_stripped = tracks.has_stripped_headers();

    if !has_stripped {
        let (ctx0, seg_start0, next_seg_start0) = build_segment_ctx_bounds(
            data,
            frame0,
            num_segs,
            seg_hdr_off,
            false,
            num_anim_var,
            num_anim_s,
            has_uniform_scale,
            scale_fmt,
        )?;
        let ctx1 = if frame1 == frame0 {
            ctx0
        } else if frame1 >= seg_start0 && frame1 < next_seg_start0 {
            SegmentSampleCtx {
                stored_sample_idx: (frame1 - seg_start0) as usize,
                ..ctx0
            }
        } else {
            build_segment_ctx_bounds(
                data,
                frame1,
                num_segs,
                seg_hdr_off,
                false,
                num_anim_var,
                num_anim_s,
                has_uniform_scale,
                scale_fmt,
            )?
            .0
        };
        return Ok((ctx0, ctx1, alpha));
    }

    #[allow(clippy::cast_precision_loss)]
    let exact_pos = (frame0 as f32) + alpha;
    let (seg_idx0, seg_start0, seek_off0, next_st0) = find_segment_for_frame_fast(
        data,
        num_segs,
        tracks.num_samples(),
        tracks.seg_starts_verified(),
        frame0,
    )?;
    let (seg_idx1, seg_start1, seek_off1) = if frame1 == frame0 {
        (seg_idx0, seg_start0, seek_off0)
    } else if frame1 >= seg_start0 && frame1 < next_st0 {
        (seg_idx0, seg_start0, frame1 - seg_start0)
    } else {
        let (s1, st1, off1, _) = find_segment_for_frame_fast(
            data,
            num_segs,
            tracks.num_samples(),
            tracks.seg_starts_verified(),
            frame1,
        )?;
        (s1, st1, off1)
    };

    let union_mask_for = |s_idx: usize| -> Result<u32, GidgeeError> {
        let hdr_ptr = seg_hdr_off + s_idx * 20;
        let mut mask = read_u32_le(data, hdr_ptr + 16)?;
        if let Some(db) = database {
            if s_idx < db.num_segments() as usize {
                if let Some((m0, _)) = db.tier_segment_entry(0, s_idx)? {
                    mask |= m0;
                }
                if let Some((m1, _)) = db.tier_segment_entry(1, s_idx)? {
                    mask |= m1;
                }
            }
        }
        if mask == 0 {
            return Err(GidgeeError::CorruptedHeader(
                "stripped segment has empty sample_indices",
            ));
        }
        Ok(mask)
    };

    let mask0 = union_mask_for(seg_idx0)?;
    let mask1 = if seg_idx1 == seg_idx0 {
        mask0
    } else {
        union_mask_for(seg_idx1)?
    };

    let shift_left = 31_u32.saturating_sub(seek_off0);
    let cand0 = mask0 & (0xFFFF_FFFF_u32 << shift_left);
    let local_f0 = if cand0 != 0 {
        31 - cand0.trailing_zeros()
    } else {
        mask0.leading_zeros()
    };

    let cand1 = mask1 & (0xFFFF_FFFF_u32 >> seek_off1.min(31));
    let local_f1 = if cand1 != 0 {
        cand1.leading_zeros()
    } else {
        local_f0
    };

    let clip_f0 = seg_start0 + local_f0;
    let clip_f1 = seg_start1 + local_f1;
    let new_alpha = match clip_f0.cmp(&clip_f1) {
        core::cmp::Ordering::Equal => 0.0,
        core::cmp::Ordering::Less => {
            #[allow(clippy::cast_precision_loss)]
            let span = (clip_f1 - clip_f0) as f32;
            #[allow(clippy::cast_precision_loss)]
            {
                ((exact_pos - (clip_f0 as f32)) / span).clamp(0.0, 1.0)
            }
        }
        core::cmp::Ordering::Greater => {
            #[allow(clippy::cast_precision_loss)]
            {
                (exact_pos - (clip_f0 as f32)).clamp(0.0, 1.0)
            }
        }
    };

    let ctx0 = build_stripped_ctx_for_local(
        data,
        database,
        seg_idx0,
        local_f0,
        num_segs,
        seg_hdr_off,
        num_anim_var,
        num_anim_s,
        has_uniform_scale,
        scale_fmt,
    )?;
    let ctx1 = if seg_idx1 == seg_idx0 && local_f1 == local_f0 {
        ctx0
    } else {
        build_stripped_ctx_for_local(
            data,
            database,
            seg_idx1,
            local_f1,
            num_segs,
            seg_hdr_off,
            num_anim_var,
            num_anim_s,
            has_uniform_scale,
            scale_fmt,
        )?
    };
    Ok((ctx0, ctx1, new_alpha))
}

#[derive(Copy, Clone, Debug)]
struct SegmentSampleCtx<'a> {
    seg_idx: usize,
    stored_sample_idx: usize,
    pose_bits: usize,
    rot_bits: usize,
    trans_bits: usize,
    fmt_ptr: usize,
    range_ptr: usize,
    anim_stream: &'a [u8],
}

impl SegmentSampleCtx<'_> {
    #[inline]
    fn same_as(&self, other: &Self) -> bool {
        self.seg_idx == other.seg_idx
            && self.stored_sample_idx == other.stored_sample_idx
            && core::ptr::eq(self.anim_stream.as_ptr(), other.anim_stream.as_ptr())
    }
}

#[inline]
fn find_segment_for_frame_bounds(
    data: &[u8],
    num_segs: usize,
    frame: u32,
) -> Result<(usize, u32, u32, u32), GidgeeError> {
    if num_segs <= 1 {
        return Ok((0, 0, frame, u32::MAX));
    }
    let starts_off = TTH_OFF + 52;
    let first_st = read_u32_le(data, starts_off)?;
    if first_st != 0 {
        return Err(GidgeeError::CorruptedHeader(
            "segment_start_indices[0] must be 0",
        ));
    }
    let mut seg_idx = 0_usize;
    let mut seg_start = 0_u32;
    let mut prev_st = 0_u32;
    let mut next_st = u32::MAX;
    for s in 1..num_segs {
        let st = read_u32_le(data, starts_off + s * 4)?;
        if st <= prev_st {
            return Err(GidgeeError::CorruptedHeader(
                "non-monotonic segment_start_indices",
            ));
        }
        prev_st = st;
        if frame >= st {
            seg_idx = s;
            seg_start = st;
        } else {
            next_st = st;
            break;
        }
    }
    Ok((seg_idx, seg_start, frame - seg_start, next_st))
}

#[inline]
fn find_segment_for_frame_fast(
    data: &[u8],
    num_segs: usize,
    num_samples: u32,
    seg_starts_verified: bool,
    frame: u32,
) -> Result<(usize, u32, u32, u32), GidgeeError> {
    if num_segs <= 1 {
        return Ok((0, 0, frame, u32::MAX));
    }
    if !seg_starts_verified {
        return find_segment_for_frame_bounds(data, num_segs, frame);
    }
    let starts_off = TTH_OFF + 52;
    #[allow(clippy::cast_possible_truncation)]
    let approx_per_seg = (num_samples / (num_segs as u32)).max(1);
    let mut guess = ((frame / approx_per_seg) as usize).min(num_segs - 1);
    while guess > 0 && frame < read_u32_le_fast(data, starts_off + guess * 4) {
        guess -= 1;
    }
    while guess + 1 < num_segs && frame >= read_u32_le_fast(data, starts_off + (guess + 1) * 4) {
        guess += 1;
    }
    let seg_start = read_u32_le_fast(data, starts_off + guess * 4);
    let next_st = if guess + 1 < num_segs {
        read_u32_le_fast(data, starts_off + (guess + 1) * 4)
    } else {
        u32::MAX
    };
    Ok((guess, seg_start, frame - seg_start, next_st))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn build_segment_ctx_bounds_fast<'a>(
    tracks: &CompressedTracksView<'a>,
    frame: u32,
    num_segs: usize,
    seg_hdr_off: usize,
    is_stripped: bool,
    num_anim_var: usize,
    num_anim_s: usize,
    has_uniform_scale: bool,
    scale_fmt: VectorFormat8,
) -> Result<(SegmentSampleCtx<'a>, u32, u32), GidgeeError> {
    let data = tracks.as_bytes();
    let (seg_idx, seg_start, local_sample, next_seg_start) = find_segment_for_frame_fast(
        data,
        num_segs,
        tracks.num_samples(),
        tracks.seg_starts_verified(),
        frame,
    )?;
    let stride = if is_stripped { 20 } else { 16 };
    let hdr_ptr = seg_hdr_off + seg_idx * stride;
    let pose_bits = read_u32_le(data, hdr_ptr)? as usize;
    let rot_bits = read_u32_le(data, hdr_ptr + 4)? as usize;
    let trans_bits = read_u32_le(data, hdr_ptr + 8)? as usize;
    let seg_data_off = u64::from(read_u32_le(data, hdr_ptr + 12)?);

    let fmt_ptr64 = (TTH_OFF as u64) + seg_data_off;
    let range_ptr64 = (fmt_ptr64 + (num_anim_var as u64) + 1) & !1_u64;
    let seg_range_bytes64 = if num_segs > 1 {
        let mut comp_bytes = (num_anim_var as u64) * 6;
        if has_uniform_scale && scale_fmt == VectorFormat8::Vector3fVariable {
            comp_bytes = comp_bytes.saturating_sub((num_anim_s as u64) * 4);
        }
        comp_bytes
    } else {
        0
    };
    let anim_ptr64 = (range_ptr64 + seg_range_bytes64 + 3) & !3_u64;
    if anim_ptr64 > (data.len() as u64) {
        return Err(GidgeeError::CorruptedHeader(
            "transform animated stream out of bounds",
        ));
    }
    #[allow(clippy::cast_possible_truncation)]
    let fmt_ptr = fmt_ptr64 as usize;
    #[allow(clippy::cast_possible_truncation)]
    let range_ptr = range_ptr64 as usize;
    #[allow(clippy::cast_possible_truncation)]
    let anim_ptr = anim_ptr64 as usize;
    let anim_stream = &data[anim_ptr..];

    Ok((
        SegmentSampleCtx {
            seg_idx,
            stored_sample_idx: local_sample as usize,
            pose_bits,
            rot_bits,
            trans_bits,
            fmt_ptr,
            range_ptr,
            anim_stream,
        },
        seg_start,
        next_seg_start,
    ))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn build_segment_ctx_bounds(
    data: &[u8],
    frame: u32,
    num_segs: usize,
    seg_hdr_off: usize,
    is_stripped: bool,
    num_anim_var: usize,
    num_anim_s: usize,
    has_uniform_scale: bool,
    scale_fmt: VectorFormat8,
) -> Result<(SegmentSampleCtx<'_>, u32, u32), GidgeeError> {
    let (seg_idx, seg_start, local_sample, next_seg_start) =
        find_segment_for_frame_bounds(data, num_segs, frame)?;
    let stride = if is_stripped { 20 } else { 16 };
    let hdr_ptr = seg_hdr_off + seg_idx * stride;
    let pose_bits = read_u32_le(data, hdr_ptr)? as usize;
    let rot_bits = read_u32_le(data, hdr_ptr + 4)? as usize;
    let trans_bits = read_u32_le(data, hdr_ptr + 8)? as usize;
    let seg_data_off = u64::from(read_u32_le(data, hdr_ptr + 12)?);

    let fmt_ptr64 = (TTH_OFF as u64) + seg_data_off;
    let range_ptr64 = (fmt_ptr64 + (num_anim_var as u64) + 1) & !1_u64;
    let seg_range_bytes64 = if num_segs > 1 {
        let mut comp_bytes = (num_anim_var as u64) * 6;
        if has_uniform_scale && scale_fmt == VectorFormat8::Vector3fVariable {
            comp_bytes = comp_bytes.saturating_sub((num_anim_s as u64) * 4);
        }
        comp_bytes
    } else {
        0
    };
    let anim_ptr64 = (range_ptr64 + seg_range_bytes64 + 3) & !3_u64;
    if anim_ptr64 > (data.len() as u64) {
        return Err(GidgeeError::CorruptedHeader(
            "transform animated stream out of bounds",
        ));
    }
    #[allow(clippy::cast_possible_truncation)]
    let fmt_ptr = fmt_ptr64 as usize;
    #[allow(clippy::cast_possible_truncation)]
    let range_ptr = range_ptr64 as usize;
    #[allow(clippy::cast_possible_truncation)]
    let anim_ptr = anim_ptr64 as usize;
    let anim_stream = &data[anim_ptr..];

    Ok((
        SegmentSampleCtx {
            seg_idx,
            stored_sample_idx: local_sample as usize,
            pose_bits,
            rot_bits,
            trans_bits,
            fmt_ptr,
            range_ptr,
            anim_stream,
        },
        seg_start,
        next_seg_start,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_stripped_ctx_for_local<'a>(
    data: &'a [u8],
    db: Option<CompressedDatabaseView<'a>>,
    seg_idx: usize,
    local_f: u32,
    num_segs: usize,
    seg_hdr_off: usize,
    num_anim_var: usize,
    num_anim_s: usize,
    has_uniform_scale: bool,
    scale_fmt: VectorFormat8,
) -> Result<SegmentSampleCtx<'a>, GidgeeError> {
    let hdr_ptr = seg_hdr_off + seg_idx * 20;
    let pose_bits = read_u32_le(data, hdr_ptr)? as usize;
    let rot_bits = read_u32_le(data, hdr_ptr + 4)? as usize;
    let trans_bits = read_u32_le(data, hdr_ptr + 8)? as usize;
    let seg_data_off = read_u32_le(data, hdr_ptr + 12)? as usize;
    let tier0_mask = read_u32_le(data, hdr_ptr + 16)?;

    let fmt_ptr = TTH_OFF
        .checked_add(seg_data_off)
        .ok_or(GidgeeError::CorruptedHeader("fmt_ptr overflow"))?;
    let range_ptr = fmt_ptr
        .checked_add(num_anim_var)
        .and_then(|v| align_to(v, 2))
        .ok_or(GidgeeError::CorruptedHeader("range_ptr overflow"))?;
    let seg_range_bytes = if num_segs > 1 {
        let mut comp_bytes = num_anim_var
            .checked_mul(6)
            .ok_or(GidgeeError::CorruptedHeader("seg_range_bytes overflow"))?;
        if has_uniform_scale && scale_fmt == VectorFormat8::Vector3fVariable {
            comp_bytes = comp_bytes.saturating_sub(num_anim_s.saturating_mul(4));
        }
        comp_bytes
    } else {
        0
    };
    let anim_ptr = range_ptr
        .checked_add(seg_range_bytes)
        .and_then(|v| align_to(v, 4))
        .ok_or(GidgeeError::CorruptedHeader("anim_ptr overflow"))?;

    if local_f >= 32 {
        return Err(GidgeeError::CorruptedHeader(
            "stripped segment local frame >= 32",
        ));
    }
    let test_bit = 1_u32 << (31 - local_f);
    let prefix_mask = if local_f == 0 {
        0
    } else {
        !(0xFFFF_FFFF_u32 >> local_f)
    };

    if let Some(database) = db {
        if seg_idx < database.num_segments() as usize {
            for tier in 0..2 {
                if let Some((t_mask, t_stream)) = database.tier_segment_entry(tier, seg_idx)? {
                    if (t_mask & test_bit) != 0 {
                        let stored = (t_mask & prefix_mask).count_ones() as usize;
                        return Ok(SegmentSampleCtx {
                            seg_idx,
                            stored_sample_idx: stored,
                            pose_bits,
                            rot_bits,
                            trans_bits,
                            fmt_ptr,
                            range_ptr,
                            anim_stream: t_stream,
                        });
                    }
                }
            }
        }
    }

    let anim_stream = data.get(anim_ptr..).ok_or(GidgeeError::CorruptedHeader(
        "tier0 animated stream out of bounds",
    ))?;
    let stored = (tier0_mask & prefix_mask).count_ones() as usize;
    Ok(SegmentSampleCtx {
        seg_idx,
        stored_sample_idx: stored,
        pose_bits,
        rot_bits,
        trans_bits,
        fmt_ptr,
        range_ptr,
        anim_stream,
    })
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn extract_sub_track_type(word: u32, track_idx: usize) -> u8 {
    let shift = (15 - (track_idx % 16)) * 2;
    ((word >> shift) & 0x03) as u8
}

#[inline]
fn read_vec3_le(data: &[u8], offset: usize) -> Result<Vec3, GidgeeError> {
    Ok(Vec3::new(
        read_f32_le(data, offset)?,
        read_f32_le(data, offset + 4)?,
        read_f32_le(data, offset + 8)?,
    ))
}

#[inline(always)]
fn unpack_const_rot_4_soa_blk(blk: &[u8], is_drop_largest: bool) -> [Quat; 4] {
    if !is_drop_largest {
        let kx = read_f32x4_le(blk, 0);
        let ky = read_f32x4_le(blk, 16);
        let kz = read_f32x4_le(blk, 32);
        let w_sq = (((f32x4::splat(1.0) - (kx * kx)) - (ky * ky)) - (kz * kz)).abs();
        let kw = w_sq.sqrt();
        let rows = transpose_f32x4(kx, ky, kz, kw);
        return wide::bytemuck::cast(rows);
    }
    let xw = [
        read_u32_le_fast(blk, 0),
        read_u32_le_fast(blk, 4),
        read_u32_le_fast(blk, 8),
        read_u32_le_fast(blk, 12),
    ];
    let yw = [
        read_u32_le_fast(blk, 16),
        read_u32_le_fast(blk, 20),
        read_u32_le_fast(blk, 24),
        read_u32_le_fast(blk, 28),
    ];
    let zw = [
        read_u32_le_fast(blk, 32),
        read_u32_le_fast(blk, 36),
        read_u32_le_fast(blk, 40),
        read_u32_le_fast(blk, 44),
    ];
    let mask_not30 = !crate::types::DROPPED_COMPONENT_FLOAT_BIT;
    let comp_of = |x: u32, y: u32| -> u8 {
        let enc = (((x >> 30) & 1) | (((y >> 30) & 1) << 1)) as u8;
        decode_dropped_component(enc)
    };
    let comps = [
        comp_of(xw[0], yw[0]),
        comp_of(xw[1], yw[1]),
        comp_of(xw[2], yw[2]),
        comp_of(xw[3], yw[3]),
    ];
    let kx = f32x4::from_array([
        f32::from_bits(xw[0] & mask_not30),
        f32::from_bits(xw[1] & mask_not30),
        f32::from_bits(xw[2] & mask_not30),
        f32::from_bits(xw[3] & mask_not30),
    ]);
    let ky = f32x4::from_array([
        f32::from_bits(yw[0] & mask_not30),
        f32::from_bits(yw[1] & mask_not30),
        f32::from_bits(yw[2] & mask_not30),
        f32::from_bits(yw[3] & mask_not30),
    ]);
    let kz = f32x4::from_array([
        f32::from_bits(zw[0]),
        f32::from_bits(zw[1]),
        f32::from_bits(zw[2]),
        f32::from_bits(zw[3]),
    ]);
    let w_sq = (((f32x4::splat(1.0) - (kx * kx)) - (ky * ky)) - (kz * kz)).abs();
    let kw = w_sq.sqrt();
    let (rx, ry, rz, rw) = restore_dropped_4_soa(kx, ky, kz, kw, comps);
    let rows = transpose_f32x4(rx, ry, rz, rw);
    wide::bytemuck::cast(rows)
}

#[inline]
fn read_const_rotation(
    data: &[u8],
    const_off: usize,
    cr_idx: usize,
    num_const_r: usize,
    rot_fmt: RotationFormat8,
) -> Result<Quat, GidgeeError> {
    if rot_fmt == RotationFormat8::QuatfFull {
        let base = const_off + cr_idx * 16;
        Ok(Quat::from_xyzw(
            read_f32_le(data, base)?,
            read_f32_le(data, base + 4)?,
            read_f32_le(data, base + 8)?,
            read_f32_le(data, base + 12)?,
        ))
    } else {
        // Swizzled SOA groups of 4 (unpadded tail)
        let group_idx = cr_idx / 4;
        let lane = cr_idx % 4;
        let group_len = (num_const_r - group_idx * 4).min(4);
        let group_base = const_off + group_idx * 48;
        let xb = read_u32_le(data, group_base + lane * 4)?;
        let yb = read_u32_le(data, group_base + group_len * 4 + lane * 4)?;
        let zb = read_u32_le(data, group_base + group_len * 8 + lane * 4)?;
        Ok(unpack_quat_constant_words(
            xb,
            yb,
            zb,
            rot_fmt.is_drop_largest(),
        ))
    }
}

#[inline(always)]
fn read_clip_rot_range(
    data: &[u8],
    clip_range_off: usize,
    ar_idx: usize,
    num_anim_r: usize,
) -> Result<([f32; 3], [f32; 3]), GidgeeError> {
    let group_idx = ar_idx >> 2;
    let lane = ar_idx & 3;
    let base = clip_range_off + group_idx * 96;
    if group_idx * 4 + 4 <= num_anim_r {
        let off = base + lane * 4;
        let blk = data
            .get(off..off + 84)
            .ok_or(GidgeeError::CorruptedHeader("rot clip range truncated"))?;
        return Ok((
            [
                read_f32_le_fast(blk, 0),
                read_f32_le_fast(blk, 16),
                read_f32_le_fast(blk, 32),
            ],
            [
                read_f32_le_fast(blk, 48),
                read_f32_le_fast(blk, 64),
                read_f32_le_fast(blk, 80),
            ],
        ));
    }
    let rem = num_anim_r.saturating_sub(group_idx * 4);
    let stride = rem.min(4) * 4;
    let blk = data
        .get(base..base + stride * 6)
        .ok_or(GidgeeError::CorruptedHeader("rot clip range truncated"))?;
    let l4 = lane * 4;
    Ok((
        [
            read_f32_le_fast(blk, l4),
            read_f32_le_fast(blk, stride + l4),
            read_f32_le_fast(blk, stride * 2 + l4),
        ],
        [
            read_f32_le_fast(blk, stride * 3 + l4),
            read_f32_le_fast(blk, stride * 4 + l4),
            read_f32_le_fast(blk, stride * 5 + l4),
        ],
    ))
}

const K_BR_NUM_BITS_32: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 32, 0, 0,
    0, 0, 0, 0, 32,
];

const INV_255: f32 = 1.0_f32 / 255.0_f32;
const INV_65535: f32 = 1.0_f32 / 65535.0_f32;

/// Exact IEEE-754 order matching `rtm::vector_lerp(v0, v1, alpha)` (`-ffp-contract=off`):
/// `(v1 * alpha) + (v0 - (v0 * alpha))`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn rtm_lerp_f32x4(v0: f32x4, v1: f32x4, alpha: f32x4) -> f32x4 {
    (v1 * alpha) + (v0 - (v0 * alpha))
}

/// Exact IEEE-754 order matching `rtm::scalar_lerp(v0, v1, alpha)` (`-ffp-contract=off`):
/// `(v1 * alpha) + (v0 - (v0 * alpha))`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn rtm_lerp_f32(v0: f32, v1: f32, alpha: f32) -> f32 {
    (v1 * alpha) + (v0 - (v0 * alpha))
}

/// Exact IEEE-754 order matching `rtm::vector_lerp(v0, v1, alpha)` for `Vec3`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn rtm_lerp_vec3(v0: Vec3, v1: Vec3, alpha: f32) -> Vec3 {
    (v1 * alpha) + (v0 - (v0 * alpha))
}

/// Exact IEEE-754 order matching ACL `unpack` -> `remap_clip_range`:
/// `((q * inv_m) * clip_ext) + clip_min`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn acl_dequant_clip_f32x4(q: f32x4, inv_m: f32x4, clip_ext: f32x4, clip_min: f32x4) -> f32x4 {
    ((q * inv_m) * clip_ext) + clip_min
}

/// Exact IEEE-754 order matching ACL `unpack` -> `remap_segment_range` -> `remap_clip_range`:
/// `((((q * inv_m) * (se * INV_255)) + (sm * INV_255)) * clip_ext) + clip_min`.
#[inline(always)]
#[allow(clippy::inline_always)]
fn acl_dequant_seg_clip_f32x4(
    q: f32x4,
    inv_m: f32x4,
    sm: f32x4,
    se: f32x4,
    clip_ext: f32x4,
    clip_min: f32x4,
) -> f32x4 {
    let inv255 = f32x4::splat(INV_255);
    let seg = ((q * inv_m) * (se * inv255)) + (sm * inv255);
    (seg * clip_ext) + clip_min
}

const K_INV_MAX_VAL: [f32; 32] = [
    0.0,
    1.0,
    1.0 / 3.0,
    1.0 / 7.0,
    1.0 / 15.0,
    1.0 / 31.0,
    1.0 / 63.0,
    1.0 / 127.0,
    1.0 / 255.0,
    1.0 / 511.0,
    1.0 / 1023.0,
    1.0 / 2047.0,
    1.0 / 4095.0,
    1.0 / 8191.0,
    1.0 / 16383.0,
    1.0 / 32767.0,
    1.0 / 65535.0,
    1.0 / 131_071.0,
    1.0 / 262_143.0,
    1.0 / 524_287.0,
    1.0 / 1_048_575.0,
    1.0 / 2_097_151.0,
    1.0 / 4_194_303.0,
    1.0 / 8_388_607.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];

#[inline(always)]
fn u32x4_to_f32x4(a: u32, b: u32, c: u32, d: u32) -> f32x4 {
    #[allow(clippy::cast_possible_wrap)]
    i32x4::from_array([a as i32, b as i32, c as i32, d as i32]).round_float()
}

#[inline(always)]
pub(crate) fn nlerp_shortest_det(q0: Quat, q1: Quat, alpha: f32) -> Quat {
    use glam::Vec4Swizzles;
    let g0 = Vec4::from(q0);
    let g1 = Vec4::from(q1);
    let p = g0 * g1;
    let pp = p + p.yxwz();
    let dot4 = pp + pp.zwxy();
    let sv1 = Vec4::select(dot4.cmplt(Vec4::ZERO), -g1, g1);
    let b = (sv1 * alpha) + (g0 - (g0 * alpha));
    let b2 = b * b;
    let bp = b2 + b2.yxwz();
    let len4: Vec4 = bytemuck::cast(bytemuck::cast::<Vec4, f32x4>(bp + bp.zwxy()).sqrt());
    Quat::from_vec4(b / len4)
}

#[inline(always)]
fn read_u32_le_fast(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn count_sub_1_verified(
    tbl: &[u8],
    base_off: usize,
    full_words: usize,
    prefix_mask: u32,
    target_idx: usize,
) -> (u8, usize, usize) {
    let sub = &tbl[base_off..base_off + (full_words + 1) * 4];
    let w_last = read_u32_le_fast(sub, full_words * 4);
    let ty = extract_sub_track_type(w_last, target_idx);
    if ty == 0 {
        return (0, 0, 0);
    }
    let m32: u32 = if ty == 2 { 0xAAAA_AAAA } else { 0x5555_5555 };
    let cnt = match full_words {
        0 => (w_last & prefix_mask & m32).count_ones() as usize,
        1 => {
            let c0 = (read_u32_le_fast(sub, 0) & m32).count_ones();
            let c1 = if prefix_mask == 0 {
                0
            } else {
                (w_last & prefix_mask & m32).count_ones()
            };
            (c0 + c1) as usize
        }
        2 => {
            let m64 = (u64::from(m32) << 32) | u64::from(m32);
            let p0 = u64::from_le_bytes([
                sub[0], sub[1], sub[2], sub[3], sub[4], sub[5], sub[6], sub[7],
            ]);
            let c1 = if prefix_mask == 0 {
                0
            } else {
                (w_last & prefix_mask & m32).count_ones()
            };
            ((p0 & m64).count_ones() + c1) as usize
        }
        _ => {
            let mut acc = (w_last & prefix_mask & m32).count_ones();
            for &ch in sub[..full_words * 4].as_chunks::<4>().0 {
                acc += (u32::from_le_bytes(ch) & m32).count_ones();
            }
            acc as usize
        }
    };
    if ty == 2 {
        (2, 0, cnt)
    } else {
        (1, cnt, 0)
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::inline_always
)]
#[inline(always)]
fn count_sub_tracks_3_before_verified(
    data: &[u8],
    r_base: usize,
    words_per_group: usize,
    target_idx: usize,
    need_r: bool,
    need_t: bool,
    need_s: bool,
) -> ((u8, usize, usize), (u8, usize, usize), (u8, usize, usize)) {
    let group_bytes = words_per_group * 4;
    let tbl = &data[r_base..];
    let full_words = target_idx >> 4;
    let lane = target_idx & 15;
    let prefix_mask = if lane > 0 {
        !(0xFFFF_FFFF_u32 >> (lane * 2))
    } else {
        0
    };
    let r = if need_r {
        count_sub_1_verified(tbl, 0, full_words, prefix_mask, target_idx)
    } else {
        (0, 0, 0)
    };
    let t = if need_t {
        count_sub_1_verified(tbl, group_bytes, full_words, prefix_mask, target_idx)
    } else {
        (0, 0, 0)
    };
    let s = if need_s {
        count_sub_1_verified(tbl, group_bytes * 2, full_words, prefix_mask, target_idx)
    } else {
        (0, 0, 0)
    };
    (r, t, s)
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::inline_always
)]
#[inline(always)]
fn count_sub_tracks_3_before(
    data: &[u8],
    r_base: usize,
    words_per_group: usize,
    target_idx: usize,
    need_r: bool,
    need_t: bool,
    need_s: bool,
) -> Result<((u8, usize, usize), (u8, usize, usize), (u8, usize, usize)), GidgeeError> {
    let group_bytes = words_per_group * 4;
    let total_groups = if need_s { 3 } else { 2 };
    let tbl = data
        .get(r_base..r_base + group_bytes * total_groups)
        .ok_or(GidgeeError::CorruptedHeader(
            "sub_track_types out of bounds",
        ))?;
    let t_off = group_bytes;
    let s_off = group_bytes * 2;

    let full_words = target_idx >> 4;
    let lane = target_idx & 15;
    let prefix_mask = if lane > 0 {
        !(0xFFFF_FFFF_u32 >> (lane * 2))
    } else {
        0
    };

    let (mut cr, mut ar, mut ct, mut at, mut cs, mut as_) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut bad = 0_u32;

    for w_i in 0..full_words {
        let off4 = w_i * 4;
        if need_r {
            let wr = read_u32_le_fast(tbl, off4);
            bad |= wr & (wr >> 1) & 0x5555_5555;
            cr += (wr & 0x5555_5555).count_ones() as usize;
            ar += (wr & 0xAAAA_AAAA).count_ones() as usize;
        }
        if need_t {
            let wt = read_u32_le_fast(tbl, t_off + off4);
            bad |= wt & (wt >> 1) & 0x5555_5555;
            ct += (wt & 0x5555_5555).count_ones() as usize;
            at += (wt & 0xAAAA_AAAA).count_ones() as usize;
        }
        if need_s {
            let ws = read_u32_le_fast(tbl, s_off + off4);
            bad |= ws & (ws >> 1) & 0x5555_5555;
            cs += (ws & 0x5555_5555).count_ones() as usize;
            as_ += (ws & 0xAAAA_AAAA).count_ones() as usize;
        }
    }

    let last_off = full_words * 4;
    let r_type = if need_r {
        let w = read_u32_le_fast(tbl, last_off);
        let tp = extract_sub_track_type(w, target_idx);
        let wp = w & prefix_mask;
        bad |= u32::from(tp > 2) | (wp & (wp >> 1) & 0x5555_5555);
        cr += (wp & 0x5555_5555).count_ones() as usize;
        ar += (wp & 0xAAAA_AAAA).count_ones() as usize;
        tp
    } else {
        0
    };
    let t_type = if need_t {
        let w = read_u32_le_fast(tbl, t_off + last_off);
        let tp = extract_sub_track_type(w, target_idx);
        let wp = w & prefix_mask;
        bad |= u32::from(tp > 2) | (wp & (wp >> 1) & 0x5555_5555);
        ct += (wp & 0x5555_5555).count_ones() as usize;
        at += (wp & 0xAAAA_AAAA).count_ones() as usize;
        tp
    } else {
        0
    };
    let s_type = if need_s {
        let w = read_u32_le_fast(tbl, s_off + last_off);
        let tp = extract_sub_track_type(w, target_idx);
        let wp = w & prefix_mask;
        bad |= u32::from(tp > 2) | (wp & (wp >> 1) & 0x5555_5555);
        cs += (wp & 0x5555_5555).count_ones() as usize;
        as_ += (wp & 0xAAAA_AAAA).count_ones() as usize;
        tp
    } else {
        0
    };

    if bad != 0 {
        return Err(GidgeeError::CorruptedHeader(
            "invalid reserved sub_track_type 3",
        ));
    }
    Ok(((r_type, cr, ar), (t_type, ct, at), (s_type, cs, as_)))
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::many_single_char_names)]
fn transpose_f32x4(r0: f32x4, r1: f32x4, r2: f32x4, r3: f32x4) -> [f32x4; 4] {
    let mat = Mat4::from_cols(
        bytemuck::cast(r0),
        bytemuck::cast(r1),
        bytemuck::cast(r2),
        bytemuck::cast(r3),
    )
    .transpose();
    [
        bytemuck::cast(mat.x_axis),
        bytemuck::cast(mat.y_axis),
        bytemuck::cast(mat.z_axis),
        bytemuck::cast(mat.w_axis),
    ]
}

#[inline(always)]
fn sum_fmt_bits1_block(block: &[u8]) -> (usize, u64) {
    let mut bad64 = 0_u64;
    let mut acc_pairs = 0_u64;
    let (chunks, rem) = block.as_chunks::<8>();
    for &ch in chunks {
        let raw = u64::from_ne_bytes(ch);
        let w = raw & 0x1F1F_1F1F_1F1F_1F1F;
        let is_31 = (w.wrapping_add(0x0101_0101_0101_0101) >> 5) & 0x0101_0101_0101_0101;
        let ge_24 = (w >> 3) & (w >> 4) & 0x0101_0101_0101_0101;
        bad64 |= ge_24 ^ is_31;
        let v = w + is_31;
        acc_pairs += (v & 0x00FF_00FF_00FF_00FF) + ((v >> 8) & 0x00FF_00FF_00FF_00FF);
    }
    #[allow(clippy::cast_possible_truncation)]
    let mut bits = (acc_pairs.wrapping_mul(0x0001_0001_0001_0001) >> 48) as usize;
    let mut bad8 = 0_u8;
    for &b in rem {
        let c = b & 0x1F;
        bad8 |= u8::from(c > 23 && c != 31);
        bits += usize::from(c + u8::from(c == 31));
    }
    (bits, bad64 | u64::from(bad8))
}

#[cold]
#[inline(never)]
fn sum_fmt_bits1_large(fmt_slice: &[u8]) -> Result<usize, GidgeeError> {
    let mut bad = 0_u64;
    let mut bits = 0_usize;
    for block in fmt_slice.chunks(4096) {
        let (b, err) = sum_fmt_bits1_block(block);
        bits += b;
        bad |= err;
    }
    if bad != 0 {
        return Err(GidgeeError::CorruptedHeader("invalid format bits"));
    }
    Ok(bits)
}

#[inline(always)]
fn sum_fmt_bits1(fmt_slice: &[u8]) -> Result<usize, GidgeeError> {
    if fmt_slice.len() > 4096 {
        return sum_fmt_bits1_large(fmt_slice);
    }
    let (bits, bad) = sum_fmt_bits1_block(fmt_slice);
    if bad != 0 {
        return Err(GidgeeError::CorruptedHeader("invalid format bits"));
    }
    Ok(bits)
}

#[inline(always)]
fn sum_fmt_bits1_verified_in_data(data: &[u8], base: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    if len <= 16 {
        if let Some(b16) = data.get(base..base + 16) {
            let r0 = u64::from_le_bytes([
                b16[0], b16[1], b16[2], b16[3], b16[4], b16[5], b16[6], b16[7],
            ]);
            let r1 = u64::from_le_bytes([
                b16[8], b16[9], b16[10], b16[11], b16[12], b16[13], b16[14], b16[15],
            ]);
            let (w0, w1) = if len <= 8 {
                (
                    r0 & (u64::MAX >> ((8 - len) * 8)) & 0x1F1F_1F1F_1F1F_1F1F,
                    0_u64,
                )
            } else {
                (
                    r0 & 0x1F1F_1F1F_1F1F_1F1F,
                    r1 & (u64::MAX >> ((16 - len) * 8)) & 0x1F1F_1F1F_1F1F_1F1F,
                )
            };
            let v0 = w0 + ((w0.wrapping_add(0x0101_0101_0101_0101) >> 5) & 0x0101_0101_0101_0101);
            let v1 = w1 + ((w1.wrapping_add(0x0101_0101_0101_0101) >> 5) & 0x0101_0101_0101_0101);
            let p0 = (v0 & 0x00FF_00FF_00FF_00FF) + ((v0 >> 8) & 0x00FF_00FF_00FF_00FF);
            let p1 = (v1 & 0x00FF_00FF_00FF_00FF) + ((v1 >> 8) & 0x00FF_00FF_00FF_00FF);
            #[allow(clippy::cast_possible_truncation)]
            return ((p0 + p1).wrapping_mul(0x0001_0001_0001_0001) >> 48) as usize;
        }
    }
    let full_bytes = len & !7;
    let rem = len & 7;
    let mut acc_pairs = 0_u64;
    if full_bytes > 0 {
        for &ch in data[base..base + full_bytes].as_chunks::<8>().0 {
            let raw = u64::from_le_bytes(ch);
            let w = raw & 0x1F1F_1F1F_1F1F_1F1F;
            let is_31 = (w.wrapping_add(0x0101_0101_0101_0101) >> 5) & 0x0101_0101_0101_0101;
            let v = w + is_31;
            acc_pairs += (v & 0x00FF_00FF_00FF_00FF) + ((v >> 8) & 0x00FF_00FF_00FF_00FF);
        }
    }
    if rem != 0 {
        let tail_off = base + full_bytes;
        if let Some(tb) = data.get(tail_off..tail_off + 8) {
            let mask = u64::MAX >> ((8 - rem) * 8);
            let raw =
                u64::from_le_bytes([tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]]) & mask;
            let w = raw & 0x1F1F_1F1F_1F1F_1F1F;
            let is_31 = (w.wrapping_add(0x0101_0101_0101_0101) >> 5) & 0x0101_0101_0101_0101;
            let v = w + is_31;
            acc_pairs += (v & 0x00FF_00FF_00FF_00FF) + ((v >> 8) & 0x00FF_00FF_00FF_00FF);
        } else {
            return sum_fmt_bits1_verified(&data[base..base + len]);
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        (acc_pairs.wrapping_mul(0x0001_0001_0001_0001) >> 48) as usize
    }
}

#[inline(always)]
fn sum_fmt_bits1_verified(block: &[u8]) -> usize {
    let mut acc_pairs = 0_u64;
    let (chunks, rem) = block.as_chunks::<8>();
    for &ch in chunks {
        let raw = u64::from_le_bytes(ch);
        let w = raw & 0x1F1F_1F1F_1F1F_1F1F;
        let is_31 = (w.wrapping_add(0x0101_0101_0101_0101) >> 5) & 0x0101_0101_0101_0101;
        let v = w + is_31;
        acc_pairs += (v & 0x00FF_00FF_00FF_00FF) + ((v >> 8) & 0x00FF_00FF_00FF_00FF);
    }
    if !rem.is_empty() {
        let mut tail = 0_u64;
        let mut off = 0_usize;
        if rem.len() >= 4 {
            tail |= u64::from(u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]));
            off = 4;
        }
        if rem.len() - off >= 2 {
            tail |= u64::from(u16::from_le_bytes([rem[off], rem[off + 1]])) << (off * 8);
            off += 2;
        }
        if off < rem.len() {
            tail |= u64::from(rem[off]) << (off * 8);
        }
        let w = tail & 0x1F1F_1F1F_1F1F_1F1F;
        let is_31 = (w.wrapping_add(0x0101_0101_0101_0101) >> 5) & 0x0101_0101_0101_0101;
        let v = w + is_31;
        acc_pairs += (v & 0x00FF_00FF_00FF_00FF) + ((v >> 8) & 0x00FF_00FF_00FF_00FF);
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        (acc_pairs.wrapping_mul(0x0001_0001_0001_0001) >> 48) as usize
    }
}

#[inline(always)]
const fn fmt5_to_nb_verified(code5: u8) -> u8 {
    code5 + (code5 == 31) as u8
}

#[inline(always)]
fn sum_fmt_bits3(fmt_slice: &[u8]) -> Result<usize, GidgeeError> {
    Ok(sum_fmt_bits1(fmt_slice)? * 3)
}

#[inline(always)]
fn sum_fmt_bits_lanes(fmt_slice: &[u8], uniform: bool) -> Result<usize, GidgeeError> {
    if uniform {
        sum_fmt_bits1(fmt_slice)
    } else {
        sum_fmt_bits3(fmt_slice)
    }
}

#[inline(always)]
fn f32x4_all_finite(v: f32x4) -> bool {
    let exp_mask = i32x4::splat(0x7F80_0000);
    let bits: i32x4 = bytemuck::cast(v);
    !(bits & exp_mask).simd_eq(exp_mask).any()
}

#[inline(always)]
fn ensure_valid_quat(q: Quat) -> Result<Quat, GidgeeError> {
    if q.is_finite() {
        let l2 = q.length_squared();
        if (0.25..=8.0).contains(&l2) {
            return Ok(q);
        }
    }
    Err(GidgeeError::CorruptedHeader(
        "non-finite or degenerate rotation sample",
    ))
}

#[inline(always)]
fn ensure_finite_vec3(v: Vec3) -> Result<Vec3, GidgeeError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(GidgeeError::CorruptedHeader("non-finite vector sample"))
    }
}

#[inline(always)]
fn read_scalar_range_simd(rblk: &[u8], ncomp: usize) -> Result<(f32x4, f32x4), GidgeeError> {
    match ncomp {
        1 => {
            let b: &[u8; 8] = rblk
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .ok_or(GidgeeError::CorruptedHeader("scalar range1 truncated"))?;
            Ok((
                f32x4::from_array([f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 0.0, 0.0, 0.0]),
                f32x4::from_array([f32::from_le_bytes([b[4], b[5], b[6], b[7]]), 0.0, 0.0, 0.0]),
            ))
        }
        2 => {
            let b: &[u8; 16] = rblk
                .get(..16)
                .and_then(|s| s.try_into().ok())
                .ok_or(GidgeeError::CorruptedHeader("scalar range2 truncated"))?;
            Ok((
                f32x4::from_array([
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    0.0,
                    0.0,
                ]),
                f32x4::from_array([
                    f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                    0.0,
                    0.0,
                ]),
            ))
        }
        3 => {
            let b: &[u8; 24] = rblk
                .get(..24)
                .and_then(|s| s.try_into().ok())
                .ok_or(GidgeeError::CorruptedHeader("scalar range3 truncated"))?;
            Ok((
                f32x4::from_array([
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    0.0,
                ]),
                f32x4::from_array([
                    f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                    f32::from_le_bytes([b[16], b[17], b[18], b[19]]),
                    f32::from_le_bytes([b[20], b[21], b[22], b[23]]),
                    0.0,
                ]),
            ))
        }
        4 => {
            let b: &[u8; 32] = rblk
                .get(..32)
                .and_then(|s| s.try_into().ok())
                .ok_or(GidgeeError::CorruptedHeader("scalar range4 truncated"))?;
            Ok((
                f32x4::from_array([
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    f32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                    f32::from_le_bytes([b[12], b[13], b[14], b[15]]),
                ]),
                f32x4::from_array([
                    f32::from_le_bytes([b[16], b[17], b[18], b[19]]),
                    f32::from_le_bytes([b[20], b[21], b[22], b[23]]),
                    f32::from_le_bytes([b[24], b[25], b[26], b[27]]),
                    f32::from_le_bytes([b[28], b[29], b[30], b[31]]),
                ]),
            ))
        }
        _ => Err(GidgeeError::TrackTypeMismatch),
    }
}

#[inline(always)]
fn unpack_nlane_be_le23(
    anim_stream: &[u8],
    bit_off: usize,
    nb: u8,
    ncomp: usize,
) -> Result<[u32; 4], GidgeeError> {
    let byte_idx = bit_off >> 3;
    let sub = bit_offset_sub(bit_off);
    let stride = usize::from(nb);
    if sub + stride * ncomp <= 64 {
        if let Some(ch) = anim_stream.get(byte_idx..byte_idx + 8) {
            let w = u64::from_be_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
            let m = (1_u64 << stride) - 1;
            let mut out = [0_u32; 4];
            let mut s = 64 - sub;
            for slot in out.iter_mut().take(ncomp) {
                s -= stride;
                #[allow(clippy::cast_possible_truncation)]
                {
                    *slot = ((w >> s) & m) as u32;
                }
            }
            return Ok(out);
        }
    } else if let Some(ch) = anim_stream.get(byte_idx..byte_idx + 16) {
        let w = u128::from_be_bytes([
            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8], ch[9], ch[10], ch[11],
            ch[12], ch[13], ch[14], ch[15],
        ]);
        let m = (1_u128 << stride) - 1;
        let mut out = [0_u32; 4];
        let mut s = 128 - sub;
        for slot in out.iter_mut().take(ncomp) {
            s -= stride;
            #[allow(clippy::cast_possible_truncation)]
            {
                *slot = ((w >> s) & m) as u32;
            }
        }
        return Ok(out);
    }
    let mut out = [0_u32; 4];
    for (k, slot) in out.iter_mut().enumerate().take(ncomp) {
        *slot = read_bits_be_u32(anim_stream, bit_off + stride * k, nb)?;
    }
    Ok(out)
}

#[inline(always)]
fn read_f32_le_fast(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn read_f32x4_le(bytes: &[u8], off: usize) -> f32x4 {
    f32x4::from_array([
        read_f32_le_fast(bytes, off),
        read_f32_le_fast(bytes, off + 4),
        read_f32_le_fast(bytes, off + 8),
        read_f32_le_fast(bytes, off + 12),
    ])
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::similar_names)]
fn rot_seg_const16_4_soa(
    sb: &[u8; 24],
    cext_x: f32x4,
    cext_y: f32x4,
    cext_z: f32x4,
    cmin_x: f32x4,
    cmin_y: f32x4,
    cmin_z: f32x4,
) -> (f32x4, f32x4, f32x4) {
    let inv65535 = f32x4::splat(INV_65535);
    let lo16 = u8x16::from_array([
        sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7], sb[8], sb[9], sb[10], sb[11],
        sb[12], sb[13], sb[14], sb[15],
    ]);
    let hi16 = u8x16::from_array([
        sb[8], sb[9], sb[10], sb[11], sb[12], sb[13], sb[14], sb[15], sb[16], sb[17], sb[18],
        sb[19], sb[20], sb[21], sb[22], sb[23],
    ]);
    let mx = u8x16::from_array([
        4, 0, 0x80, 0x80, 5, 1, 0x80, 0x80, 6, 2, 0x80, 0x80, 7, 3, 0x80, 0x80,
    ]);
    let myz = u8x16::from_array([
        12, 8, 0x80, 0x80, 13, 9, 0x80, 0x80, 14, 10, 0x80, 0x80, 15, 11, 0x80, 0x80,
    ]);
    let qx16 = wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(mx)).round_float();
    let qy16 = wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(myz)).round_float();
    let qz16 = wide::bytemuck::cast::<u8x16, i32x4>(hi16.shuffle(myz)).round_float();
    (
        (qx16 * (cext_x * inv65535)) + cmin_x,
        (qy16 * (cext_y * inv65535)) + cmin_y,
        (qz16 * (cext_z * inv65535)) + cmin_z,
    )
}

#[inline(always)]
fn zero_nb_mask(nbs: [u8; 4]) -> f32x4 {
    bytemuck::cast(
        i32x4::from_array([
            i32::from(nbs[0]),
            i32::from(nbs[1]),
            i32::from(nbs[2]),
            i32::from(nbs[3]),
        ])
        .simd_eq(i32x4::splat(0)),
    )
}

#[inline(always)]
const fn fmt5_actual_bits(code: u8) -> usize {
    (code as usize) + ((code == 31) as usize)
}

#[inline(always)]
const fn fmt5_valid_simd(code: u8, allow_zero: bool) -> bool {
    if allow_zero {
        code <= 23 || code == 31
    } else {
        (code >= 1 && code <= 23) || code == 31
    }
}

#[inline(always)]
fn read_raw_vec3_be_f32x4_opt(anim: &[u8], bit_off: usize) -> Option<f32x4> {
    let byte_idx = bit_off >> 3;
    let bit_rem = bit_off & 7;
    if let Some(s16) = anim
        .get(byte_idx..byte_idx + 16)
        .and_then(|sl| <&[u8; 16]>::try_from(sl).ok())
    {
        if bit_rem == 0 {
            let v = u8x16::from_array(*s16);
            let bswap =
                u8x16::from_array([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 0x80, 0x80, 0x80, 0x80]);
            return Some(wide::bytemuck::cast(v.shuffle(bswap)));
        }
        let w = u128::from_be_bytes(*s16) << bit_rem;
        #[allow(clippy::cast_possible_truncation)]
        let bits = [(w >> 96) as u32, (w >> 64) as u32, (w >> 32) as u32, 0_u32];
        return Some(bytemuck::cast(bits));
    }
    let x = read_raw_f32_be(anim, bit_off).ok()?;
    let y = read_raw_f32_be(anim, bit_off + 32).ok()?;
    let z = read_raw_f32_be(anim, bit_off + 64).ok()?;
    Some(f32x4::from_array([x, y, z, 0.0]))
}

#[inline(always)]
fn read_raw_3lane_f32_opt(anim: &[u8], bit_off: usize) -> Option<[f32; 3]> {
    let arr = read_raw_vec3_be_f32x4_opt(anim, bit_off)?.to_array();
    Some([arr[0], arr[1], arr[2]])
}

#[inline(always)]
fn restore_dropped_4_soa(
    kx: f32x4,
    ky: f32x4,
    kz: f32x4,
    w: f32x4,
    comps: [u8; 4],
) -> (f32x4, f32x4, f32x4, f32x4) {
    if comps == [3, 3, 3, 3] {
        return (kx, ky, kz, w);
    }
    let c_vec = i32x4::from_array([
        i32::from(comps[0]),
        i32::from(comps[1]),
        i32::from(comps[2]),
        i32::from(comps[3]),
    ]);
    let m0: f32x4 = bytemuck::cast(c_vec.simd_eq(i32x4::splat(0)));
    let m1: f32x4 = bytemuck::cast(c_vec.simd_eq(i32x4::splat(1)));
    let m2: f32x4 = bytemuck::cast(c_vec.simd_eq(i32x4::splat(2)));

    let rx = m0.select(w, kx);
    let ry = m0.select(kx, m1.select(w, ky));
    let rz = (m0 | m1).select(ky, m2.select(w, kz));
    let rw = (m0 | m1 | m2).select(kz, w);
    (rx, ry, rz, rw)
}

#[inline(always)]
fn unpack_rot_seg_range_24_soa(sb: &[u8; 24]) -> (f32x4, f32x4, f32x4, f32x4, f32x4, f32x4) {
    let lo16 = u8x16::from_array([
        sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7], sb[8], sb[9], sb[10], sb[11],
        sb[12], sb[13], sb[14], sb[15],
    ]);
    let hi16 = u8x16::from_array([
        sb[8], sb[9], sb[10], sb[11], sb[12], sb[13], sb[14], sb[15], sb[16], sb[17], sb[18],
        sb[19], sb[20], sb[21], sb[22], sb[23],
    ]);
    let m0 = u8x16::from_array([
        0, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80, 2, 0x80, 0x80, 0x80, 3, 0x80, 0x80, 0x80,
    ]);
    let m4 = u8x16::from_array([
        4, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80,
    ]);
    let m8 = u8x16::from_array([
        8, 0x80, 0x80, 0x80, 9, 0x80, 0x80, 0x80, 10, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80,
    ]);
    let m12 = u8x16::from_array([
        12, 0x80, 0x80, 0x80, 13, 0x80, 0x80, 0x80, 14, 0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80,
    ]);
    (
        wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(m0)).round_float(),
        wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(m4)).round_float(),
        wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(m8)).round_float(),
        wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(m12)).round_float(),
        wide::bytemuck::cast::<u8x16, i32x4>(hi16.shuffle(m8)).round_float(),
        wide::bytemuck::cast::<u8x16, i32x4>(hi16.shuffle(m12)).round_float(),
    )
}

#[inline(always)]
fn unpack_trans_seg_range_24_aos_raw(sb: &[u8; 24]) -> ([f32x4; 4], [f32x4; 4]) {
    let lo16 = u8x16::from_array([
        sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7], sb[8], sb[9], sb[10], sb[11],
        sb[12], sb[13], sb[14], sb[15],
    ]);
    let hi16 = u8x16::from_array([
        sb[8], sb[9], sb[10], sb[11], sb[12], sb[13], sb[14], sb[15], sb[16], sb[17], sb[18],
        sb[19], sb[20], sb[21], sb[22], sb[23],
    ]);
    let ma0 = u8x16::from_array([
        0, 0x80, 0x80, 0x80, 1, 0x80, 0x80, 0x80, 2, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    let me0 = u8x16::from_array([
        3, 0x80, 0x80, 0x80, 4, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    let ma1 = u8x16::from_array([
        6, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80, 8, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    let me1 = u8x16::from_array([
        9, 0x80, 0x80, 0x80, 10, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    let ma2 = u8x16::from_array([
        4, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    let me2 = u8x16::from_array([
        7, 0x80, 0x80, 0x80, 8, 0x80, 0x80, 0x80, 9, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    let ma3 = u8x16::from_array([
        10, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    let me3 = u8x16::from_array([
        13, 0x80, 0x80, 0x80, 14, 0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ]);
    (
        [
            wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(ma0)).round_float(),
            wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(ma1)).round_float(),
            wide::bytemuck::cast::<u8x16, i32x4>(hi16.shuffle(ma2)).round_float(),
            wide::bytemuck::cast::<u8x16, i32x4>(hi16.shuffle(ma3)).round_float(),
        ],
        [
            wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(me0)).round_float(),
            wide::bytemuck::cast::<u8x16, i32x4>(lo16.shuffle(me1)).round_float(),
            wide::bytemuck::cast::<u8x16, i32x4>(hi16.shuffle(me2)).round_float(),
            wide::bytemuck::cast::<u8x16, i32x4>(hi16.shuffle(me3)).round_float(),
        ],
    )
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn decode_rot_4_soa(
    data: &[u8],
    clip_range_off: usize,
    ar_idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    rot_ranges_safe: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    f1_range_ptr: usize,
    r_bit0: usize,
    r_bit1: usize,
    nbs0: [u8; 4],
    nbs1: [u8; 4],
    comps0: [u8; 4],
    comps1: [u8; 4],
) -> Option<[Quat; 4]> {
    decode_rot_4_soa_alphas(
        data,
        clip_range_off,
        ar_idx,
        num_segs_gt_1,
        same_ctx,
        same_seg,
        rot_ranges_safe,
        [eff_alpha; 4],
        false,
        f0_anim,
        f1_anim,
        f0_range_ptr,
        f1_range_ptr,
        r_bit0,
        r_bit1,
        nbs0,
        nbs1,
        comps0,
        comps1,
    )
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decode_rot_4_soa_alphas(
    data: &[u8],
    clip_range_off: usize,
    ar_idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    rot_ranges_safe: bool,
    alphas: [f32; 4],
    per_track_alphas: bool,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    f1_range_ptr: usize,
    r_bit0: usize,
    r_bit1: usize,
    nbs0: [u8; 4],
    nbs1: [u8; 4],
    comps0: [u8; 4],
    comps1: [u8; 4],
) -> Option<[Quat; 4]> {
    let eff_alpha = alphas[0];
    let all_zero_alpha = if per_track_alphas {
        (alphas[0] <= 0.0) & (alphas[1] <= 0.0) & (alphas[2] <= 0.0) & (alphas[3] <= 0.0)
    } else {
        eff_alpha <= 0.0
    };
    if !per_track_alphas
        && (same_ctx || eff_alpha <= 0.0 || same_seg)
        && (nbs0[0] == 31 || nbs0[1] == 31 || nbs0[2] == 31 || nbs0[3] == 31)
        && ((nbs0[0] == 31 || nbs0[0] == 0)
            && (nbs0[1] == 31 || nbs0[1] == 0)
            && (nbs0[2] == 31 || nbs0[2] == 0)
            && (nbs0[3] == 31 || nbs0[3] == 0))
    {
        return decode_rot_4_raw_or_zero_soa(
            data,
            clip_range_off,
            ar_idx,
            num_segs_gt_1,
            same_ctx,
            eff_alpha,
            f0_anim,
            f1_anim,
            f0_range_ptr,
            r_bit0,
            r_bit1,
            nbs0,
            comps0,
        );
    }
    let group_idx = ar_idx >> 2;
    let cbase = clip_range_off + group_idx * 96;
    let clip_blk = data.get(cbase..cbase + 96)?;
    let cmin_x = read_f32x4_le(clip_blk, 0);
    let cmin_y = read_f32x4_le(clip_blk, 16);
    let cmin_z = read_f32x4_le(clip_blk, 32);
    let cext_x = read_f32x4_le(clip_blk, 48);
    let cext_y = read_f32x4_le(clip_blk, 64);
    let cext_z = read_f32x4_le(clip_blk, 80);

    let d0_1 = fmt5_actual_bits(nbs0[0]) * 3;
    let d0_2 = d0_1 + fmt5_actual_bits(nbs0[1]) * 3;
    let d0_3 = d0_2 + fmt5_actual_bits(nbs0[2]) * 3;
    let o0_0 = r_bit0;
    let o0_1 = o0_0 + d0_1;
    let o0_2 = o0_0 + d0_2;
    let o0_3 = o0_0 + d0_3;
    let (q0_0, q0_1, q0_2, q0_3) = if let Some(w0) = f0_anim.get(..(o0_3 >> 3) + 16) {
        (
            unpack_3lane_win_f32x4(w0, o0_0, nbs0[0]),
            unpack_3lane_win_f32x4(w0, o0_1, nbs0[1]),
            unpack_3lane_win_f32x4(w0, o0_2, nbs0[2]),
            unpack_3lane_win_f32x4(w0, o0_3, nbs0[3]),
        )
    } else {
        (
            unpack_3lane_simd_f32x4(f0_anim, o0_0, nbs0[0])?,
            unpack_3lane_simd_f32x4(f0_anim, o0_1, nbs0[1])?,
            unpack_3lane_simd_f32x4(f0_anim, o0_2, nbs0[2])?,
            unpack_3lane_simd_f32x4(f0_anim, o0_3, nbs0[3])?,
        )
    };
    let [q0_fx, q0_fy, q0_fz, _] = transpose_f32x4(q0_0, q0_1, q0_2, q0_3);

    let inv_max0 = f32x4::from_array([
        K_INV_MAX_VAL[usize::from(nbs0[0] & 0x1F)],
        K_INV_MAX_VAL[usize::from(nbs0[1] & 0x1F)],
        K_INV_MAX_VAL[usize::from(nbs0[2] & 0x1F)],
        K_INV_MAX_VAL[usize::from(nbs0[3] & 0x1F)],
    ]);
    let has_z0 =
        num_segs_gt_1 && ((nbs0[0] == 0) || (nbs0[1] == 0) || (nbs0[2] == 0) || (nbs0[3] == 0));
    let mut const0_xyz = (f32x4::splat(0.0), f32x4::splat(0.0), f32x4::splat(0.0));
    let mut zmask0 = f32x4::splat(0.0);

    let (seg0_sm_x, seg0_sm_y, seg0_sm_z, seg0_se_x, seg0_se_y, seg0_se_z) = if num_segs_gt_1 {
        let sbase0 = f0_range_ptr + group_idx * 24;
        let sb: &[u8; 24] = data.get(sbase0..sbase0 + 24)?.try_into().ok()?;
        if has_z0 {
            zmask0 = zero_nb_mask(nbs0);
            const0_xyz = rot_seg_const16_4_soa(sb, cext_x, cext_y, cext_z, cmin_x, cmin_y, cmin_z);
        }
        unpack_rot_seg_range_24_soa(sb)
    } else {
        (
            f32x4::splat(0.0),
            f32x4::splat(0.0),
            f32x4::splat(0.0),
            f32x4::splat(0.0),
            f32x4::splat(0.0),
            f32x4::splat(0.0),
        )
    };

    let (mut k0_x, mut k0_y, mut k0_z) = if num_segs_gt_1 {
        (
            acl_dequant_seg_clip_f32x4(q0_fx, inv_max0, seg0_sm_x, seg0_se_x, cext_x, cmin_x),
            acl_dequant_seg_clip_f32x4(q0_fy, inv_max0, seg0_sm_y, seg0_se_y, cext_y, cmin_y),
            acl_dequant_seg_clip_f32x4(q0_fz, inv_max0, seg0_sm_z, seg0_se_z, cext_z, cmin_z),
        )
    } else {
        (
            acl_dequant_clip_f32x4(q0_fx, inv_max0, cext_x, cmin_x),
            acl_dequant_clip_f32x4(q0_fy, inv_max0, cext_y, cmin_y),
            acl_dequant_clip_f32x4(q0_fz, inv_max0, cext_z, cmin_z),
        )
    };
    if has_z0 {
        k0_x = zmask0.select(const0_xyz.0, k0_x);
        k0_y = zmask0.select(const0_xyz.1, k0_y);
        k0_z = zmask0.select(const0_xyz.2, k0_z);
    }
    if (nbs0[0] == 31) || (nbs0[1] == 31) || (nbs0[2] == 31) || (nbs0[3] == 31) {
        let mut kx = k0_x.to_array();
        let mut ky = k0_y.to_array();
        let mut kz = k0_z.to_array();
        let offs = [o0_0, o0_1, o0_2, o0_3];
        for lane_i in 0..4 {
            if nbs0[lane_i] == 31 {
                let raw = read_raw_3lane_f32_opt(f0_anim, offs[lane_i])?;
                kx[lane_i] = raw[0];
                ky[lane_i] = raw[1];
                kz[lane_i] = raw[2];
            }
        }
        k0_x = f32x4::from_array(kx);
        k0_y = f32x4::from_array(ky);
        k0_z = f32x4::from_array(kz);
    }

    let one = f32x4::splat(1.0);
    let zero = f32x4::splat(0.0);
    let w0_sq = (((one - (k0_x * k0_x)) - (k0_y * k0_y)) - (k0_z * k0_z)).abs();
    let w0 = w0_sq.sqrt();
    let (rx0, ry0, rz0, rw0) = restore_dropped_4_soa(k0_x, k0_y, k0_z, w0, comps0);

    let has_raw0 = (nbs0[0] == 31) || (nbs0[1] == 31) || (nbs0[2] == 31) || (nbs0[3] == 31);
    if same_ctx || all_zero_alpha {
        if !rot_ranges_safe || has_raw0 {
            let l2 = ((rx0 * rx0) + (ry0 * ry0)) + ((rz0 * rz0) + (rw0 * rw0));
            if !(f32x4_all_finite(rx0)
                & f32x4_all_finite(ry0)
                & f32x4_all_finite(rz0)
                & f32x4_all_finite(rw0))
                || !(l2.simd_ge(f32x4::splat(0.25)) & l2.simd_le(f32x4::splat(8.0))).all()
            {
                return None;
            }
        }
        let rows = transpose_f32x4(rx0, ry0, rz0, rw0);
        return Some(bytemuck::cast(rows));
    }

    let o1_0 = r_bit1;
    let (o1_1, o1_2, o1_3) = if same_seg {
        (o1_0 + d0_1, o1_0 + d0_2, o1_0 + d0_3)
    } else {
        let e1 = fmt5_actual_bits(nbs1[0]) * 3;
        let e2 = e1 + fmt5_actual_bits(nbs1[1]) * 3;
        let e3 = e2 + fmt5_actual_bits(nbs1[2]) * 3;
        (o1_0 + e1, o1_0 + e2, o1_0 + e3)
    };
    let (q1_0, q1_1, q1_2, q1_3) = if let Some(w1) = f1_anim.get(..(o1_3 >> 3) + 16) {
        (
            unpack_3lane_win_f32x4(w1, o1_0, nbs1[0]),
            unpack_3lane_win_f32x4(w1, o1_1, nbs1[1]),
            unpack_3lane_win_f32x4(w1, o1_2, nbs1[2]),
            unpack_3lane_win_f32x4(w1, o1_3, nbs1[3]),
        )
    } else {
        (
            unpack_3lane_simd_f32x4(f1_anim, o1_0, nbs1[0])?,
            unpack_3lane_simd_f32x4(f1_anim, o1_1, nbs1[1])?,
            unpack_3lane_simd_f32x4(f1_anim, o1_2, nbs1[2])?,
            unpack_3lane_simd_f32x4(f1_anim, o1_3, nbs1[3])?,
        )
    };
    let [q1_fx, q1_fy, q1_fz, _] = transpose_f32x4(q1_0, q1_1, q1_2, q1_3);

    let (k1_x, k1_y, k1_z) = if same_seg {
        let (mut kx, mut ky, mut kz) = if num_segs_gt_1 {
            (
                acl_dequant_seg_clip_f32x4(q1_fx, inv_max0, seg0_sm_x, seg0_se_x, cext_x, cmin_x),
                acl_dequant_seg_clip_f32x4(q1_fy, inv_max0, seg0_sm_y, seg0_se_y, cext_y, cmin_y),
                acl_dequant_seg_clip_f32x4(q1_fz, inv_max0, seg0_sm_z, seg0_se_z, cext_z, cmin_z),
            )
        } else {
            (
                acl_dequant_clip_f32x4(q1_fx, inv_max0, cext_x, cmin_x),
                acl_dequant_clip_f32x4(q1_fy, inv_max0, cext_y, cmin_y),
                acl_dequant_clip_f32x4(q1_fz, inv_max0, cext_z, cmin_z),
            )
        };
        if has_z0 {
            kx = zmask0.select(const0_xyz.0, kx);
            ky = zmask0.select(const0_xyz.1, ky);
            kz = zmask0.select(const0_xyz.2, kz);
        }
        (kx, ky, kz)
    } else {
        let inv_max1 = f32x4::from_array([
            K_INV_MAX_VAL[usize::from(nbs1[0] & 0x1F)],
            K_INV_MAX_VAL[usize::from(nbs1[1] & 0x1F)],
            K_INV_MAX_VAL[usize::from(nbs1[2] & 0x1F)],
            K_INV_MAX_VAL[usize::from(nbs1[3] & 0x1F)],
        ]);
        if num_segs_gt_1 {
            let sbase1 = f1_range_ptr + group_idx * 24;
            let sb: &[u8; 24] = data.get(sbase1..sbase1 + 24)?.try_into().ok()?;
            let (sm_x, sm_y, sm_z, se_x, se_y, se_z) = unpack_rot_seg_range_24_soa(sb);
            let mut kx = acl_dequant_seg_clip_f32x4(q1_fx, inv_max1, sm_x, se_x, cext_x, cmin_x);
            let mut ky = acl_dequant_seg_clip_f32x4(q1_fy, inv_max1, sm_y, se_y, cext_y, cmin_y);
            let mut kz = acl_dequant_seg_clip_f32x4(q1_fz, inv_max1, sm_z, se_z, cext_z, cmin_z);
            let has_z1 = (nbs1[0] == 0) || (nbs1[1] == 0) || (nbs1[2] == 0) || (nbs1[3] == 0);
            if has_z1 {
                let zmask1 = zero_nb_mask(nbs1);
                let (cx1, cy1, cz1) =
                    rot_seg_const16_4_soa(sb, cext_x, cext_y, cext_z, cmin_x, cmin_y, cmin_z);
                kx = zmask1.select(cx1, kx);
                ky = zmask1.select(cy1, ky);
                kz = zmask1.select(cz1, kz);
            }
            (kx, ky, kz)
        } else {
            (
                acl_dequant_clip_f32x4(q1_fx, inv_max1, cext_x, cmin_x),
                acl_dequant_clip_f32x4(q1_fy, inv_max1, cext_y, cmin_y),
                acl_dequant_clip_f32x4(q1_fz, inv_max1, cext_z, cmin_z),
            )
        }
    };

    let (mut k1_x, mut k1_y, mut k1_z) = (k1_x, k1_y, k1_z);
    if (nbs1[0] == 31) || (nbs1[1] == 31) || (nbs1[2] == 31) || (nbs1[3] == 31) {
        let mut kx = k1_x.to_array();
        let mut ky = k1_y.to_array();
        let mut kz = k1_z.to_array();
        let offs = [o1_0, o1_1, o1_2, o1_3];
        for lane_i in 0..4 {
            if nbs1[lane_i] == 31 {
                let raw = read_raw_3lane_f32_opt(f1_anim, offs[lane_i])?;
                kx[lane_i] = raw[0];
                ky[lane_i] = raw[1];
                kz[lane_i] = raw[2];
            }
        }
        k1_x = f32x4::from_array(kx);
        k1_y = f32x4::from_array(ky);
        k1_z = f32x4::from_array(kz);
    }
    let w1_sq = (((one - (k1_x * k1_x)) - (k1_y * k1_y)) - (k1_z * k1_z)).abs();
    let w1 = w1_sq.sqrt();
    let (rx1, ry1, rz1, rw1) = restore_dropped_4_soa(k1_x, k1_y, k1_z, w1, comps1);

    let dot = ((rx0 * rx1) + (ry0 * ry1)) + ((rz0 * rz1) + (rw0 * rw1));
    let neg_mask = dot.simd_lt(zero);
    let srx1 = neg_mask.select(-rx1, rx1);
    let sry1 = neg_mask.select(-ry1, ry1);
    let srz1 = neg_mask.select(-rz1, rz1);
    let srw1 = neg_mask.select(-rw1, rw1);

    let a = if per_track_alphas {
        f32x4::from_array(alphas)
    } else {
        f32x4::splat(eff_alpha)
    };
    let bx = rtm_lerp_f32x4(rx0, srx1, a);
    let by = rtm_lerp_f32x4(ry0, sry1, a);
    let bz = rtm_lerp_f32x4(rz0, srz1, a);
    let bw = rtm_lerp_f32x4(rw0, srw1, a);

    let len_sq = ((bx * bx) + (by * by)) + ((bz * bz) + (bw * bw));
    let len = len_sq.sqrt();
    let mut ox = bx / len;
    let mut oy = by / len;
    let mut oz = bz / len;
    let mut ow = bw / len;
    if per_track_alphas {
        let z_mask = a.simd_le(zero);
        ox = z_mask.select(rx0, ox);
        oy = z_mask.select(ry0, oy);
        oz = z_mask.select(rz0, oz);
        ow = z_mask.select(rw0, ow);
    }
    let has_raw1 = (nbs1[0] == 31) || (nbs1[1] == 31) || (nbs1[2] == 31) || (nbs1[3] == 31);
    let alphas_in_unit = if per_track_alphas {
        (0.0..=1.0).contains(&alphas[0])
            && (0.0..=1.0).contains(&alphas[1])
            && (0.0..=1.0).contains(&alphas[2])
            && (0.0..=1.0).contains(&alphas[3])
    } else {
        (0.0..=1.0).contains(&eff_alpha)
    };
    if !(rot_ranges_safe && !has_raw0 && !has_raw1 && alphas_in_unit) {
        let out_l2 = ((ox * ox) + (oy * oy)) + ((oz * oz) + (ow * ow));
        if !(f32x4_all_finite(ox)
            & f32x4_all_finite(oy)
            & f32x4_all_finite(oz)
            & f32x4_all_finite(ow))
            || !(out_l2.simd_ge(f32x4::splat(0.25)) & out_l2.simd_le(f32x4::splat(8.0))).all()
        {
            return None;
        }
    }
    let rows = transpose_f32x4(ox, oy, oz, ow);
    Some(bytemuck::cast(rows))
}

#[inline(always)]
fn read_slice16_as_f32x4(s: &[u8]) -> f32x4 {
    let b: &[u8; 16] = s.try_into().unwrap_or(&[0; 16]);
    read_u128_as_f32x4(b)
}

#[inline(always)]
fn load_aos_clip_range_4(cr_blk: &[u8; 96], ranges_safe: bool) -> ([f32x4; 4], [f32x4; 4]) {
    let r0 = read_slice16_as_f32x4(&cr_blk[0..16]);
    let r1 = read_slice16_as_f32x4(&cr_blk[24..40]);
    let r2 = read_slice16_as_f32x4(&cr_blk[48..64]);
    let r3 = read_slice16_as_f32x4(&cr_blk[72..88]);
    let x0 = read_slice16_as_f32x4(&cr_blk[12..28]);
    let x1 = read_slice16_as_f32x4(&cr_blk[36..52]);
    let x2 = read_slice16_as_f32x4(&cr_blk[60..76]);
    let v5: u8x16 = wide::bytemuck::cast(read_slice16_as_f32x4(&cr_blk[80..96]));
    let x3: f32x4 = wide::bytemuck::cast(v5.shuffle(u8x16::from_array([
        4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0x80, 0x80, 0x80, 0x80,
    ])));
    if ranges_safe {
        ([r0, r1, r2, r3], [x0, x1, x2, x3])
    } else {
        (
            [
                mask_xyz_f32x4(r0),
                mask_xyz_f32x4(r1),
                mask_xyz_f32x4(r2),
                mask_xyz_f32x4(r3),
            ],
            [
                mask_xyz_f32x4(x0),
                mask_xyz_f32x4(x1),
                mask_xyz_f32x4(x2),
                x3,
            ],
        )
    }
}

#[inline(always)]
fn aos_const16_norm(sr6: &[u8; 6]) -> f32x4 {
    i32x4::from([
        i32::from(u16::from_be_bytes([sr6[0], sr6[1]])),
        i32::from(u16::from_be_bytes([sr6[2], sr6[3]])),
        i32::from(u16::from_be_bytes([sr6[4], sr6[5]])),
        0,
    ])
    .round_float()
        * f32x4::splat(INV_65535)
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decode_trans_4_simd(
    data: &[u8],
    clip_t_base: usize,
    rot_sr_bytes: usize,
    at_idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    ranges_safe: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    f1_range_ptr: usize,
    t_bit0: usize,
    t_bit1: usize,
    nbs0: [u8; 4],
    nbs1: [u8; 4],
) -> Option<[glam::Vec3A; 4]> {
    decode_trans_4_simd_alphas(
        data,
        clip_t_base,
        rot_sr_bytes,
        at_idx,
        num_segs_gt_1,
        same_ctx,
        same_seg,
        ranges_safe,
        [eff_alpha; 4],
        false,
        f0_anim,
        f1_anim,
        f0_range_ptr,
        f1_range_ptr,
        t_bit0,
        t_bit1,
        nbs0,
        nbs1,
    )
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decode_trans_4_simd_alphas(
    data: &[u8],
    clip_t_base: usize,
    rot_sr_bytes: usize,
    at_idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    ranges_safe: bool,
    alphas: [f32; 4],
    per_track_alphas: bool,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    f1_range_ptr: usize,
    t_bit0: usize,
    t_bit1: usize,
    nbs0: [u8; 4],
    nbs1: [u8; 4],
) -> Option<[glam::Vec3A; 4]> {
    let eff_alpha = alphas[0];
    let all_zero_alpha = if per_track_alphas {
        (alphas[0] <= 0.0) & (alphas[1] <= 0.0) & (alphas[2] <= 0.0) & (alphas[3] <= 0.0)
    } else {
        eff_alpha <= 0.0
    };
    let any_pos_alpha = !all_zero_alpha;
    if (nbs0[0] == 31)
        || (nbs0[1] == 31)
        || (nbs0[2] == 31)
        || (nbs0[3] == 31)
        || (!same_ctx
            && any_pos_alpha
            && ((nbs1[0] == 31) || (nbs1[1] == 31) || (nbs1[2] == 31) || (nbs1[3] == 31)))
    {
        if per_track_alphas {
            return None;
        }
        return decode_trans_4_with_raw(
            data,
            clip_t_base,
            rot_sr_bytes,
            at_idx,
            num_segs_gt_1,
            same_ctx,
            same_seg,
            ranges_safe,
            eff_alpha,
            f0_anim,
            f1_anim,
            f0_range_ptr,
            f1_range_ptr,
            t_bit0,
            t_bit1,
            nbs0,
            nbs1,
        );
    }
    let cr_base = clip_t_base + at_idx * 24;
    let cr_blk: &[u8; 96] = data.get(cr_base..cr_base + 96)?.try_into().ok()?;
    let (cm, ce) = load_aos_clip_range_4(cr_blk, ranges_safe);

    let d0_1 = usize::from(nbs0[0]) * 3;
    let d0_2 = d0_1 + usize::from(nbs0[1]) * 3;
    let d0_3 = d0_2 + usize::from(nbs0[2]) * 3;
    let o0_0 = t_bit0;
    let o0_1 = o0_0 + d0_1;
    let o0_2 = o0_0 + d0_2;
    let o0_3 = o0_0 + d0_3;
    let i0 = if let Some(w0) = f0_anim.get(..(o0_3 >> 3) + 16) {
        [
            unpack_3lane_win_i32x4(w0, o0_0, nbs0[0]),
            unpack_3lane_win_i32x4(w0, o0_1, nbs0[1]),
            unpack_3lane_win_i32x4(w0, o0_2, nbs0[2]),
            unpack_3lane_win_i32x4(w0, o0_3, nbs0[3]),
        ]
    } else {
        [
            unpack_3lane_simd_i32x4(f0_anim, o0_0, nbs0[0])?,
            unpack_3lane_simd_i32x4(f0_anim, o0_1, nbs0[1])?,
            unpack_3lane_simd_i32x4(f0_anim, o0_2, nbs0[2])?,
            unpack_3lane_simd_i32x4(f0_anim, o0_3, nbs0[3])?,
        ]
    };
    let mut out = [f32x4::splat(0.0); 4];

    if same_ctx || all_zero_alpha || same_seg {
        let do_interp = !(same_ctx || all_zero_alpha);
        let i1 = if do_interp {
            let o1_0 = t_bit1;
            let o1_1 = o1_0 + d0_1;
            let o1_2 = o1_0 + d0_2;
            let o1_3 = o1_0 + d0_3;
            if let Some(w1) = f1_anim.get(..(o1_3 >> 3) + 16) {
                [
                    unpack_3lane_win_i32x4(w1, o1_0, nbs0[0]),
                    unpack_3lane_win_i32x4(w1, o1_1, nbs0[1]),
                    unpack_3lane_win_i32x4(w1, o1_2, nbs0[2]),
                    unpack_3lane_win_i32x4(w1, o1_3, nbs0[3]),
                ]
            } else {
                [
                    unpack_3lane_simd_i32x4(f1_anim, o1_0, nbs0[0])?,
                    unpack_3lane_simd_i32x4(f1_anim, o1_1, nbs0[1])?,
                    unpack_3lane_simd_i32x4(f1_anim, o1_2, nbs0[2])?,
                    unpack_3lane_simd_i32x4(f1_anim, o1_3, nbs0[3])?,
                ]
            }
        } else {
            i0
        };
        let a_splat = f32x4::splat(eff_alpha);

        if num_segs_gt_1 {
            let sbase0 = f0_range_ptr + rot_sr_bytes + at_idx * 6;
            let sb: &[u8; 24] = data.get(sbase0..sbase0 + 24)?.try_into().ok()?;
            let (sm, se) = unpack_trans_seg_range_24_aos_raw(sb);
            for k in 0..4 {
                if nbs0[k] == 0 {
                    let sr6 = &wide::bytemuck::cast_ref::<[u8; 24], [[u8; 6]; 4]>(sb)[k];
                    out[k] = (aos_const16_norm(sr6) * ce[k]) + cm[k];
                } else {
                    let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nbs0[k] & 0x1F)]);
                    let v0 = acl_dequant_seg_clip_f32x4(
                        i0[k].round_float(),
                        inv_m,
                        sm[k],
                        se[k],
                        ce[k],
                        cm[k],
                    );
                    out[k] = if !do_interp || (per_track_alphas && alphas[k] <= 0.0) {
                        v0
                    } else {
                        let v1 = acl_dequant_seg_clip_f32x4(
                            i1[k].round_float(),
                            inv_m,
                            sm[k],
                            se[k],
                            ce[k],
                            cm[k],
                        );
                        let ak = if per_track_alphas {
                            f32x4::splat(alphas[k])
                        } else {
                            a_splat
                        };
                        rtm_lerp_f32x4(v0, v1, ak)
                    };
                }
            }
        } else {
            for k in 0..4 {
                let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nbs0[k] & 0x1F)]);
                let v0 = acl_dequant_clip_f32x4(i0[k].round_float(), inv_m, ce[k], cm[k]);
                out[k] = if !do_interp || (per_track_alphas && alphas[k] <= 0.0) {
                    v0
                } else {
                    let v1 = acl_dequant_clip_f32x4(i1[k].round_float(), inv_m, ce[k], cm[k]);
                    let ak = if per_track_alphas {
                        f32x4::splat(alphas[k])
                    } else {
                        a_splat
                    };
                    rtm_lerp_f32x4(v0, v1, ak)
                };
            }
        }
    } else {
        let o1_0 = t_bit1;
        let o1_1 = o1_0 + usize::from(nbs1[0]) * 3;
        let o1_2 = o1_1 + usize::from(nbs1[1]) * 3;
        let o1_3 = o1_2 + usize::from(nbs1[2]) * 3;
        let i1 = [
            unpack_3lane_simd_i32x4(f1_anim, o1_0, nbs1[0])?,
            unpack_3lane_simd_i32x4(f1_anim, o1_1, nbs1[1])?,
            unpack_3lane_simd_i32x4(f1_anim, o1_2, nbs1[2])?,
            unpack_3lane_simd_i32x4(f1_anim, o1_3, nbs1[3])?,
        ];
        let a = f32x4::splat(eff_alpha);
        if num_segs_gt_1 {
            let sbase0 = f0_range_ptr + rot_sr_bytes + at_idx * 6;
            let sbase1 = f1_range_ptr + rot_sr_bytes + at_idx * 6;
            let sb0: &[u8; 24] = data.get(sbase0..sbase0 + 24)?.try_into().ok()?;
            let sb1: &[u8; 24] = data.get(sbase1..sbase1 + 24)?.try_into().ok()?;
            let (sm0, se0) = unpack_trans_seg_range_24_aos_raw(sb0);
            let (sm1, se1) = unpack_trans_seg_range_24_aos_raw(sb1);
            for k in 0..4 {
                let v0 = if nbs0[k] == 0 {
                    (aos_const16_norm(&wide::bytemuck::cast_ref::<[u8; 24], [[u8; 6]; 4]>(sb0)[k])
                        * ce[k])
                        + cm[k]
                } else {
                    let inv_m0 = f32x4::splat(K_INV_MAX_VAL[usize::from(nbs0[k] & 0x1F)]);
                    acl_dequant_seg_clip_f32x4(
                        i0[k].round_float(),
                        inv_m0,
                        sm0[k],
                        se0[k],
                        ce[k],
                        cm[k],
                    )
                };
                let v1 = if nbs1[k] == 0 {
                    (aos_const16_norm(&wide::bytemuck::cast_ref::<[u8; 24], [[u8; 6]; 4]>(sb1)[k])
                        * ce[k])
                        + cm[k]
                } else {
                    let inv_m1 = f32x4::splat(K_INV_MAX_VAL[usize::from(nbs1[k] & 0x1F)]);
                    acl_dequant_seg_clip_f32x4(
                        i1[k].round_float(),
                        inv_m1,
                        sm1[k],
                        se1[k],
                        ce[k],
                        cm[k],
                    )
                };
                let ak = if per_track_alphas {
                    f32x4::splat(alphas[k])
                } else {
                    a
                };
                out[k] = if per_track_alphas && alphas[k] <= 0.0 {
                    v0
                } else {
                    rtm_lerp_f32x4(v0, v1, ak)
                };
            }
        } else {
            for k in 0..4 {
                let inv_m0 = f32x4::splat(K_INV_MAX_VAL[usize::from(nbs0[k] & 0x1F)]);
                let inv_m1 = f32x4::splat(K_INV_MAX_VAL[usize::from(nbs1[k] & 0x1F)]);
                let v0 = acl_dequant_clip_f32x4(i0[k].round_float(), inv_m0, ce[k], cm[k]);
                let v1 = acl_dequant_clip_f32x4(i1[k].round_float(), inv_m1, ce[k], cm[k]);
                let ak = if per_track_alphas {
                    f32x4::splat(alphas[k])
                } else {
                    a
                };
                out[k] = if per_track_alphas && alphas[k] <= 0.0 {
                    v0
                } else {
                    rtm_lerp_f32x4(v0, v1, ak)
                };
            }
        }
    }

    let alphas_fin = if per_track_alphas {
        alphas[0].is_finite()
            && alphas[1].is_finite()
            && alphas[2].is_finite()
            && alphas[3].is_finite()
    } else {
        eff_alpha.is_finite()
    };
    if !(ranges_safe && alphas_fin)
        && !(f32x4_all_finite(out[0])
            & f32x4_all_finite(out[1])
            & f32x4_all_finite(out[2])
            & f32x4_all_finite(out[3]))
    {
        return None;
    }

    let v0: Vec4 = bytemuck::cast(out[0]);
    let v1: Vec4 = bytemuck::cast(out[1]);
    let v2: Vec4 = bytemuck::cast(out[2]);
    let v3: Vec4 = bytemuck::cast(out[3]);
    Some([
        glam::Vec3A::from_vec4(v0),
        glam::Vec3A::from_vec4(v1),
        glam::Vec3A::from_vec4(v2),
        glam::Vec3A::from_vec4(v3),
    ])
}

#[inline(always)]
#[allow(clippy::inline_always, clippy::too_many_arguments)]
fn unpack_variable_3lane_vec(
    anim_stream: &[u8],
    bit_off: usize,
    nb: u8,
    cm: f32x4,
    ce: f32x4,
    seg_range: Option<[u8; 6]>,
) -> Result<f32x4, GidgeeError> {
    if nb == 0 {
        if let Some(sr) = seg_range {
            let norm = aos_const16_norm(&sr);
            return Ok((norm * ce) + cm);
        }
        return Ok(cm);
    }
    if nb == 32 {
        return Ok(f32x4::from_array([
            read_raw_f32_be(anim_stream, bit_off)?,
            read_raw_f32_be(anim_stream, bit_off + 32)?,
            read_raw_f32_be(anim_stream, bit_off + 64)?,
            0.0,
        ]));
    }
    let qv = unpack_3lane_simd_f32x4(anim_stream, bit_off, nb)
        .ok_or(GidgeeError::CorruptedHeader("animated 3-lane truncated"))?;
    let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb & 0x1F)]);
    if let Some(sr) = seg_range {
        let sm = u32x4_to_f32x4(u32::from(sr[0]), u32::from(sr[1]), u32::from(sr[2]), 0);
        let se = u32x4_to_f32x4(u32::from(sr[3]), u32::from(sr[4]), u32::from(sr[5]), 0);
        Ok(acl_dequant_seg_clip_f32x4(qv, inv_m, sm, se, ce, cm))
    } else {
        Ok(acl_dequant_clip_f32x4(qv, inv_m, ce, cm))
    }
}

#[inline(always)]
fn unpack_variable_3lane(
    anim_stream: &[u8],
    bit_off: usize,
    nb: u8,
    cm: [f32; 3],
    ce: [f32; 3],
    seg_range: Option<[u8; 6]>,
) -> Result<[f32; 3], GidgeeError> {
    let arr = unpack_variable_3lane_vec(
        anim_stream,
        bit_off,
        nb,
        f32x4::from_array([cm[0], cm[1], cm[2], 0.0]),
        f32x4::from_array([ce[0], ce[1], ce[2], 0.0]),
        seg_range,
    )?
    .to_array();
    Ok([arr[0], arr[1], arr[2]])
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decode_single_var_rot_lerp_inline(
    data: &[u8],
    clip_range_off: usize,
    ar_idx: usize,
    num_anim_r: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    f1_range_ptr: usize,
    r_bit0: usize,
    r_bit1: usize,
    nb0: u8,
    nb1: u8,
    comp0: u8,
    comp1: u8,
) -> Result<Quat, GidgeeError> {
    if nb0 == 32 && (same_ctx || eff_alpha <= 0.0 || nb1 == 32) {
        let kv0 = read_raw_vec3_be_f32x4_opt(f0_anim, r_bit0)
            .ok_or(GidgeeError::CorruptedHeader("raw rot truncated"))?;
        let k0 = kv0.to_array();
        if same_ctx || eff_alpha <= 0.0 {
            return Ok(quat_restore_dropped(k0[0], k0[1], k0[2], comp0));
        }
        let kv1 = read_raw_vec3_be_f32x4_opt(f1_anim, r_bit1)
            .ok_or(GidgeeError::CorruptedHeader("raw rot truncated"))?;
        let k1 = kv1.to_array();
        let k0_2 = (kv0 * kv0).to_array();
        let k1_2 = (kv1 * kv1).to_array();
        let w0_sq = (((1.0_f32 - k0_2[0]) - k0_2[1]) - k0_2[2]).abs();
        let w1_sq = (((1.0_f32 - k1_2[0]) - k1_2[1]) - k1_2[2]).abs();
        let ws = f32x4::from_array([w0_sq, w1_sq, 0.0, 0.0])
            .sqrt()
            .to_array();
        let rq0 = match comp0 & 3 {
            0 => Quat::from_xyzw(ws[0], k0[0], k0[1], k0[2]),
            1 => Quat::from_xyzw(k0[0], ws[0], k0[1], k0[2]),
            2 => Quat::from_xyzw(k0[0], k0[1], ws[0], k0[2]),
            _ => Quat::from_xyzw(k0[0], k0[1], k0[2], ws[0]),
        };
        let rq1 = match comp1 & 3 {
            0 => Quat::from_xyzw(ws[1], k1[0], k1[1], k1[2]),
            1 => Quat::from_xyzw(k1[0], ws[1], k1[1], k1[2]),
            2 => Quat::from_xyzw(k1[0], k1[1], ws[1], k1[2]),
            _ => Quat::from_xyzw(k1[0], k1[1], k1[2], ws[1]),
        };
        return Ok(nlerp_shortest_det(rq0, rq1, eff_alpha));
    }
    let (cmin, cext) = read_clip_rot_range(data, clip_range_off, ar_idx, num_anim_r)?;
    let cm = f32x4::from_array([cmin[0], cmin[1], cmin[2], 0.0]);
    let ce = f32x4::from_array([cext[0], cext[1], cext[2], 0.0]);

    if nb0 == 0 && (same_ctx || eff_alpha <= 0.0 || (same_seg && comp1 == comp0)) {
        let kv = if num_segs_gt_1 {
            let blk_off = f0_range_ptr + (ar_idx >> 2) * 24;
            let rlane = ar_idx & 3;
            let blk = data
                .get(blk_off..blk_off + 24)
                .ok_or(GidgeeError::CorruptedHeader("rot segment range truncated"))?;
            let sr6 = [
                blk[rlane],
                blk[rlane + 4],
                blk[rlane + 8],
                blk[rlane + 12],
                blk[rlane + 16],
                blk[rlane + 20],
            ];
            (aos_const16_norm(&sr6) * ce) + cm
        } else {
            cm
        };
        let k = kv.to_array();
        return Ok(quat_restore_dropped(k[0], k[1], k[2], comp0));
    }
    if !same_ctx && eff_alpha > 0.0 && same_seg && nb0.wrapping_sub(1) < 23 {
        if let (Some(q0), Some(q1)) = (
            unpack_3lane_simd_f32x4(f0_anim, r_bit0, nb0),
            unpack_3lane_simd_f32x4(f1_anim, r_bit1, nb0),
        ) {
            let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb0 & 0x1F)]);
            let (kv0, kv1) = if num_segs_gt_1 {
                let blk_off = f0_range_ptr + (ar_idx >> 2) * 24;
                let rlane = ar_idx & 3;
                let blk = data
                    .get(blk_off..blk_off + 24)
                    .ok_or(GidgeeError::CorruptedHeader("rot segment range truncated"))?;
                let sm = u32x4_to_f32x4(
                    u32::from(blk[rlane]),
                    u32::from(blk[rlane + 4]),
                    u32::from(blk[rlane + 8]),
                    0,
                );
                let se = u32x4_to_f32x4(
                    u32::from(blk[rlane + 12]),
                    u32::from(blk[rlane + 16]),
                    u32::from(blk[rlane + 20]),
                    0,
                );
                (
                    acl_dequant_seg_clip_f32x4(q0, inv_m, sm, se, ce, cm),
                    acl_dequant_seg_clip_f32x4(q1, inv_m, sm, se, ce, cm),
                )
            } else {
                (
                    acl_dequant_clip_f32x4(q0, inv_m, ce, cm),
                    acl_dequant_clip_f32x4(q1, inv_m, ce, cm),
                )
            };
            let k0 = kv0.to_array();
            let k1 = kv1.to_array();
            let k0_2 = (kv0 * kv0).to_array();
            let k1_2 = (kv1 * kv1).to_array();
            let w0_sq = (((1.0_f32 - k0_2[0]) - k0_2[1]) - k0_2[2]).abs();
            let w1_sq = (((1.0_f32 - k1_2[0]) - k1_2[1]) - k1_2[2]).abs();
            let ws = f32x4::from_array([w0_sq, w1_sq, 0.0, 0.0])
                .sqrt()
                .to_array();
            let rq0 = match comp0 & 3 {
                0 => Quat::from_xyzw(ws[0], k0[0], k0[1], k0[2]),
                1 => Quat::from_xyzw(k0[0], ws[0], k0[1], k0[2]),
                2 => Quat::from_xyzw(k0[0], k0[1], ws[0], k0[2]),
                _ => Quat::from_xyzw(k0[0], k0[1], k0[2], ws[0]),
            };
            let rq1 = match comp0 & 3 {
                0 => Quat::from_xyzw(ws[1], k1[0], k1[1], k1[2]),
                1 => Quat::from_xyzw(k1[0], ws[1], k1[1], k1[2]),
                2 => Quat::from_xyzw(k1[0], k1[1], ws[1], k1[2]),
                _ => Quat::from_xyzw(k1[0], k1[1], k1[2], ws[1]),
            };
            return Ok(nlerp_shortest_det(rq0, rq1, eff_alpha));
        }
    }

    let sr_for = |range_ptr: usize| -> Result<Option<[u8; 6]>, GidgeeError> {
        if !num_segs_gt_1 {
            return Ok(None);
        }
        let blk_off = range_ptr + (ar_idx >> 2) * 24;
        let rlane = ar_idx & 3;
        let blk = data
            .get(blk_off..blk_off + 24)
            .ok_or(GidgeeError::CorruptedHeader("rot segment range truncated"))?;
        Ok(Some([
            blk[rlane],
            blk[rlane + 4],
            blk[rlane + 8],
            blk[rlane + 12],
            blk[rlane + 16],
            blk[rlane + 20],
        ]))
    };

    let kept0 =
        unpack_variable_3lane_vec(f0_anim, r_bit0, nb0, cm, ce, sr_for(f0_range_ptr)?)?.to_array();
    let rq0 = quat_restore_dropped(kept0[0], kept0[1], kept0[2], comp0);
    if same_ctx || eff_alpha <= 0.0 || (same_seg && nb0 == 0 && comp1 == comp0) {
        return Ok(rq0);
    }
    let kept1 =
        unpack_variable_3lane_vec(f1_anim, r_bit1, nb1, cm, ce, sr_for(f1_range_ptr)?)?.to_array();
    let rq1 = quat_restore_dropped(kept1[0], kept1[1], kept1[2], comp1);
    Ok(nlerp_shortest_det(rq0, rq1, eff_alpha))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn decode_single_var_rot_lerp(
    data: &[u8],
    clip_range_off: usize,
    ar_idx: usize,
    num_anim_r: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    f1_range_ptr: usize,
    r_bit0: usize,
    r_bit1: usize,
    nb0: u8,
    nb1: u8,
    comp0: u8,
    comp1: u8,
) -> Result<Quat, GidgeeError> {
    decode_single_var_rot_lerp_inline(
        data,
        clip_range_off,
        ar_idx,
        num_anim_r,
        num_segs_gt_1,
        same_ctx,
        same_seg,
        eff_alpha,
        f0_anim,
        f1_anim,
        f0_range_ptr,
        f1_range_ptr,
        r_bit0,
        r_bit1,
        nb0,
        nb1,
        comp0,
        comp1,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn decode_single_var_vec3a_fallback(
    data: &[u8],
    clip_base: usize,
    sr_base0: usize,
    sr_base1: usize,
    idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    ranges_safe: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    bit0: usize,
    bit1: usize,
    nb0: u8,
    nb1: u8,
) -> Result<glam::Vec3A, GidgeeError> {
    let v = decode_single_var_vec3_lerp_f32x4(
        data,
        clip_base,
        sr_base0,
        sr_base1,
        idx,
        num_segs_gt_1,
        same_ctx,
        same_seg,
        eff_alpha,
        f0_anim,
        f1_anim,
        bit0,
        bit1,
        nb0,
        nb1,
    )?;
    if !(ranges_safe && nb0 < 32 && nb1 < 32) && !f32x4_all_finite(v) {
        return Err(GidgeeError::CorruptedHeader("non-finite vector sample"));
    }
    let v4: Vec4 = bytemuck::cast(v);
    Ok(glam::Vec3A::from_vec4(v4))
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::similar_names
)]
fn decode_single_var_vec3_lerp_f32x4(
    data: &[u8],
    clip_base: usize,
    sr_base0: usize,
    sr_base1: usize,
    idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    bit0: usize,
    bit1: usize,
    nb0: u8,
    nb1: u8,
) -> Result<f32x4, GidgeeError> {
    if nb0 == 32 && (same_ctx || eff_alpha <= 0.0 || nb1 == 32) {
        let v0 = read_raw_vec3_be_f32x4_opt(f0_anim, bit0)
            .ok_or(GidgeeError::CorruptedHeader("raw vec3 truncated"))?;
        if same_ctx || eff_alpha <= 0.0 {
            return Ok(v0);
        }
        let v1 = read_raw_vec3_be_f32x4_opt(f1_anim, bit1)
            .ok_or(GidgeeError::CorruptedHeader("raw vec3 truncated"))?;
        return Ok(rtm_lerp_f32x4(v0, v1, f32x4::splat(eff_alpha)));
    }
    let cr_off = clip_base + idx * 24;
    let (cm, ce) = read_scalar_range_const::<3>(
        data.get(cr_off..)
            .ok_or(GidgeeError::CorruptedHeader("vec3 clip range truncated"))?,
    )
    .ok_or(GidgeeError::CorruptedHeader("vec3 clip range truncated"))?;
    let sr0 = if num_segs_gt_1 {
        let s = data
            .get(sr_base0 + idx * 6..sr_base0 + idx * 6 + 6)
            .ok_or(GidgeeError::CorruptedHeader("vec3 segment range truncated"))?;
        Some([s[0], s[1], s[2], s[3], s[4], s[5]])
    } else {
        None
    };

    if nb0 == 0 && (same_ctx || eff_alpha <= 0.0 || same_seg) {
        if let Some(sr) = sr0 {
            return Ok((aos_const16_norm(&sr) * ce) + cm);
        }
        return Ok(cm);
    }
    if !same_ctx && eff_alpha > 0.0 && same_seg && nb0.wrapping_sub(1) < 23 {
        if let (Some(i0), Some(i1)) = (
            unpack_3lane_simd_i32x4(f0_anim, bit0, nb0),
            unpack_3lane_simd_i32x4(f1_anim, bit1, nb0),
        ) {
            let inv_m = f32x4::splat(K_INV_MAX_VAL[usize::from(nb0 & 0x1F)]);
            let (v0, v1) = if let Some(sr) = sr0 {
                let sm = i32x4::from([i32::from(sr[0]), i32::from(sr[1]), i32::from(sr[2]), 0])
                    .round_float();
                let se = i32x4::from([i32::from(sr[3]), i32::from(sr[4]), i32::from(sr[5]), 0])
                    .round_float();
                (
                    acl_dequant_seg_clip_f32x4(i0.round_float(), inv_m, sm, se, ce, cm),
                    acl_dequant_seg_clip_f32x4(i1.round_float(), inv_m, sm, se, ce, cm),
                )
            } else {
                (
                    acl_dequant_clip_f32x4(i0.round_float(), inv_m, ce, cm),
                    acl_dequant_clip_f32x4(i1.round_float(), inv_m, ce, cm),
                )
            };
            return Ok(rtm_lerp_f32x4(v0, v1, f32x4::splat(eff_alpha)));
        }
    }

    let v0 = unpack_variable_3lane_vec(f0_anim, bit0, nb0, cm, ce, sr0)?;
    let vf = if same_ctx || eff_alpha <= 0.0 || (same_seg && nb0 == 0) {
        v0
    } else {
        let sr1 = if same_seg {
            sr0
        } else if num_segs_gt_1 {
            let s = data
                .get(sr_base1 + idx * 6..sr_base1 + idx * 6 + 6)
                .ok_or(GidgeeError::CorruptedHeader("vec3 segment range truncated"))?;
            Some([s[0], s[1], s[2], s[3], s[4], s[5]])
        } else {
            None
        };
        let v1 = unpack_variable_3lane_vec(f1_anim, bit1, nb1, cm, ce, sr1)?;
        rtm_lerp_f32x4(v0, v1, f32x4::splat(eff_alpha))
    };
    Ok(vf)
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::similar_names
)]
fn decode_single_var_vec3_lerp_inline(
    data: &[u8],
    clip_base: usize,
    sr_base0: usize,
    sr_base1: usize,
    idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    bit0: usize,
    bit1: usize,
    nb0: u8,
    nb1: u8,
) -> Result<Vec3, GidgeeError> {
    let vf = decode_single_var_vec3_lerp_f32x4(
        data,
        clip_base,
        sr_base0,
        sr_base1,
        idx,
        num_segs_gt_1,
        same_ctx,
        same_seg,
        eff_alpha,
        f0_anim,
        f1_anim,
        bit0,
        bit1,
        nb0,
        nb1,
    )?;
    let v: Vec4 = bytemuck::cast(vf);
    Ok(v.truncate())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn decode_single_var_vec3_lerp(
    data: &[u8],
    clip_base: usize,
    sr_base0: usize,
    sr_base1: usize,
    idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    bit0: usize,
    bit1: usize,
    nb0: u8,
    nb1: u8,
) -> Result<Vec3, GidgeeError> {
    decode_single_var_vec3_lerp_inline(
        data,
        clip_base,
        sr_base0,
        sr_base1,
        idx,
        num_segs_gt_1,
        same_ctx,
        same_seg,
        eff_alpha,
        f0_anim,
        f1_anim,
        bit0,
        bit1,
        nb0,
        nb1,
    )
}

#[inline]
const fn bit_offset_sub(bit_off: usize) -> usize {
    bit_off & 7
}

#[inline]
fn sample_animated_rotation_fixed(
    anim_stream: &[u8],
    bit_off: usize,
    rot_fmt: RotationFormat8,
) -> Result<Quat, GidgeeError> {
    match rot_fmt {
        RotationFormat8::QuatfFull => Ok(Quat::from_xyzw(
            read_raw_f32_be(anim_stream, bit_off)?,
            read_raw_f32_be(anim_stream, bit_off + 32)?,
            read_raw_f32_be(anim_stream, bit_off + 64)?,
            read_raw_f32_be(anim_stream, bit_off + 96)?,
        )),
        RotationFormat8::QuatfDropWFull => Ok(quat_from_positive_w(Vec3::new(
            read_raw_f32_be(anim_stream, bit_off)?,
            read_raw_f32_be(anim_stream, bit_off + 32)?,
            read_raw_f32_be(anim_stream, bit_off + 64)?,
        ))),
        _ => {
            let xb = read_raw_f32_be(anim_stream, bit_off)?.to_bits();
            let yb = read_raw_f32_be(anim_stream, bit_off + 32)?.to_bits();
            let zb = read_raw_f32_be(anim_stream, bit_off + 64)?.to_bits();
            Ok(unpack_quat_constant_words(xb, yb, zb, true))
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn unpack_scale_at(
    data: &[u8],
    anim_stream: &[u8],
    bit_off: usize,
    nb: u8,
    as_idx: usize,
    has_uniform_scale: bool,
    clip_s_base: usize,
    s_sr_base: usize,
    has_seg_range: bool,
) -> Result<Vec3, GidgeeError> {
    if has_uniform_scale {
        let cr_off = clip_s_base + as_idx * 8;
        let cmin = read_f32_le(data, cr_off)?;
        let cext = read_f32_le(data, cr_off + 4)?;
        let val = if nb == 0 {
            let sr = data
                .get(s_sr_base + as_idx * 2..s_sr_base + as_idx * 2 + 2)
                .ok_or(GidgeeError::CorruptedHeader(
                    "uniform scale seg range truncated",
                ))?;
            let q = (u32::from(sr[0]) << 8) | u32::from(sr[1]);
            #[allow(clippy::cast_precision_loss)]
            let norm = (q as f32) * INV_65535;
            (norm * cext) + cmin
        } else if nb == 32 {
            read_raw_f32_be(anim_stream, bit_off)?
        } else {
            let q = read_bits_be_u32(anim_stream, bit_off, nb)?;
            let mut norm = unpack_scalar_unsigned(q, nb);
            if has_seg_range {
                let sr = data
                    .get(s_sr_base + as_idx * 2..s_sr_base + as_idx * 2 + 2)
                    .ok_or(GidgeeError::CorruptedHeader(
                        "uniform scale seg range truncated",
                    ))?;
                let sm = f32::from(sr[0]) * INV_255;
                let se = f32::from(sr[1]) * INV_255;
                norm = (norm * se) + sm;
            }
            (norm * cext) + cmin
        };
        Ok(Vec3::splat(val))
    } else {
        let cr_off = clip_s_base + as_idx * 24;
        let cmin = read_vec3_le(data, cr_off)?.to_array();
        let cext = read_vec3_le(data, cr_off + 12)?.to_array();
        let sr = if has_seg_range {
            let sr_off = s_sr_base + as_idx * 6;
            let s = data
                .get(sr_off..sr_off + 6)
                .ok_or(GidgeeError::CorruptedHeader("scale seg range truncated"))?;
            Some([s[0], s[1], s[2], s[3], s[4], s[5]])
        } else {
            None
        };
        let xyz = unpack_variable_3lane(anim_stream, bit_off, nb, cmin, cext, sr)?;
        Ok(Vec3::from_array(xyz))
    }
}

#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decode_rot_4_raw_or_zero_soa(
    data: &[u8],
    clip_range_off: usize,
    ar_idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    r_bit0: usize,
    r_bit1: usize,
    nbs0: [u8; 4],
    comps0: [u8; 4],
) -> Option<[Quat; 4]> {
    if nbs0 != [31, 31, 31, 31] {
        let group_idx = ar_idx >> 2;
        let cbase = clip_range_off + group_idx * 96;
        let clip_blk = data.get(cbase..cbase + 96)?;
        let cmin_x = read_f32x4_le(clip_blk, 0);
        let cmin_y = read_f32x4_le(clip_blk, 16);
        let cmin_z = read_f32x4_le(clip_blk, 32);
        let cext_x = read_f32x4_le(clip_blk, 48);
        let cext_y = read_f32x4_le(clip_blk, 64);
        let cext_z = read_f32x4_le(clip_blk, 80);
        let (mut k0_x, mut k0_y, mut k0_z) = if num_segs_gt_1 {
            let sbase0 = f0_range_ptr + group_idx * 24;
            let sb: &[u8; 24] = data.get(sbase0..sbase0 + 24)?.try_into().ok()?;
            rot_seg_const16_4_soa(sb, cext_x, cext_y, cext_z, cmin_x, cmin_y, cmin_z)
        } else {
            (cmin_x, cmin_y, cmin_z)
        };
        let mut k1_x = k0_x;
        let mut k1_y = k0_y;
        let mut k1_z = k0_z;
        let same_f = same_ctx || eff_alpha <= 0.0;
        let mut b0 = r_bit0;
        let mut b1 = r_bit1;
        let mut rows0 = [f32x4::splat(0.0); 4];
        let mut rows1 = [f32x4::splat(0.0); 4];
        for k in 0..4 {
            if nbs0[k] == 31 {
                rows0[k] = read_raw_vec3_be_f32x4_opt(f0_anim, b0)?;
                b0 += 96;
                if !same_f {
                    rows1[k] = read_raw_vec3_be_f32x4_opt(f1_anim, b1)?;
                    b1 += 96;
                }
            }
        }
        let zmask = zero_nb_mask(nbs0);
        let [r0x, r0y, r0z, _] = transpose_f32x4(rows0[0], rows0[1], rows0[2], rows0[3]);
        k0_x = zmask.select(k0_x, r0x);
        k0_y = zmask.select(k0_y, r0y);
        k0_z = zmask.select(k0_z, r0z);
        let one = f32x4::splat(1.0);
        let zero = f32x4::splat(0.0);
        let w0 = (((one - (k0_x * k0_x)) - (k0_y * k0_y)) - (k0_z * k0_z))
            .abs()
            .sqrt();
        let (rx0, ry0, rz0, rw0) = restore_dropped_4_soa(k0_x, k0_y, k0_z, w0, comps0);
        if same_f {
            let l2 = ((rx0 * rx0) + (ry0 * ry0)) + ((rz0 * rz0) + (rw0 * rw0));
            if !(f32x4_all_finite(rx0)
                & f32x4_all_finite(ry0)
                & f32x4_all_finite(rz0)
                & f32x4_all_finite(rw0))
                || !(l2.simd_ge(f32x4::splat(0.25)) & l2.simd_le(f32x4::splat(8.0))).all()
            {
                return None;
            }
            return Some(bytemuck::cast(transpose_f32x4(rx0, ry0, rz0, rw0)));
        }
        let [r1x, r1y, r1z, _] = transpose_f32x4(rows1[0], rows1[1], rows1[2], rows1[3]);
        k1_x = zmask.select(k1_x, r1x);
        k1_y = zmask.select(k1_y, r1y);
        k1_z = zmask.select(k1_z, r1z);
        let w1 = (((one - (k1_x * k1_x)) - (k1_y * k1_y)) - (k1_z * k1_z))
            .abs()
            .sqrt();
        let (rx1, ry1, rz1, rw1) = restore_dropped_4_soa(k1_x, k1_y, k1_z, w1, comps0);
        let dot = ((rx0 * rx1) + (ry0 * ry1)) + ((rz0 * rz1) + (rw0 * rw1));
        let neg = dot.simd_lt(zero);
        let a = f32x4::splat(eff_alpha);
        let oma = one - a;
        let bx = (rx0 * oma) + (neg.select(-rx1, rx1) * a);
        let by = (ry0 * oma) + (neg.select(-ry1, ry1) * a);
        let bz = (rz0 * oma) + (neg.select(-rz1, rz1) * a);
        let bw = (rw0 * oma) + (neg.select(-rw1, rw1) * a);
        let inv_len = one / (((bx * bx) + (by * by)) + ((bz * bz) + (bw * bw))).sqrt();
        let (ox, oy, oz, ow) = (bx * inv_len, by * inv_len, bz * inv_len, bw * inv_len);
        let out_l2 = ((ox * ox) + (oy * oy)) + ((oz * oz) + (ow * ow));
        if !(eff_alpha.is_finite()
            && f32x4_all_finite(ox)
            && f32x4_all_finite(oy)
            && f32x4_all_finite(oz)
            && f32x4_all_finite(ow))
            || !(out_l2.simd_ge(f32x4::splat(0.25)) & out_l2.simd_le(f32x4::splat(8.0))).all()
        {
            return None;
        }
        return Some(bytemuck::cast(transpose_f32x4(ox, oy, oz, ow)));
    }
    let comps1 = comps0;
    let q0_0 = read_raw_vec3_be_f32x4_opt(f0_anim, r_bit0)?;
    let q0_1 = read_raw_vec3_be_f32x4_opt(f0_anim, r_bit0 + 96)?;
    let q0_2 = read_raw_vec3_be_f32x4_opt(f0_anim, r_bit0 + 192)?;
    let q0_3 = read_raw_vec3_be_f32x4_opt(f0_anim, r_bit0 + 288)?;
    let [k0_x, k0_y, k0_z, _] = transpose_f32x4(q0_0, q0_1, q0_2, q0_3);
    let one = f32x4::splat(1.0);
    let zero = f32x4::splat(0.0);
    let w0 = (((one - (k0_x * k0_x)) - (k0_y * k0_y)) - (k0_z * k0_z))
        .abs()
        .sqrt();
    let (rx0, ry0, rz0, rw0) = restore_dropped_4_soa(k0_x, k0_y, k0_z, w0, comps0);
    if same_ctx || eff_alpha <= 0.0 {
        let l2 = ((rx0 * rx0) + (ry0 * ry0)) + ((rz0 * rz0) + (rw0 * rw0));
        if !(f32x4_all_finite(rx0)
            & f32x4_all_finite(ry0)
            & f32x4_all_finite(rz0)
            & f32x4_all_finite(rw0))
            || !(l2.simd_ge(f32x4::splat(0.25)) & l2.simd_le(f32x4::splat(8.0))).all()
        {
            return None;
        }
        return Some(bytemuck::cast(transpose_f32x4(rx0, ry0, rz0, rw0)));
    }
    let q1_0 = read_raw_vec3_be_f32x4_opt(f1_anim, r_bit1)?;
    let q1_1 = read_raw_vec3_be_f32x4_opt(f1_anim, r_bit1 + 96)?;
    let q1_2 = read_raw_vec3_be_f32x4_opt(f1_anim, r_bit1 + 192)?;
    let q1_3 = read_raw_vec3_be_f32x4_opt(f1_anim, r_bit1 + 288)?;
    let [k1_x, k1_y, k1_z, _] = transpose_f32x4(q1_0, q1_1, q1_2, q1_3);
    let w1 = (((one - (k1_x * k1_x)) - (k1_y * k1_y)) - (k1_z * k1_z))
        .abs()
        .sqrt();
    let (rx1, ry1, rz1, rw1) = restore_dropped_4_soa(k1_x, k1_y, k1_z, w1, comps1);
    let dot = ((rx0 * rx1) + (ry0 * ry1)) + ((rz0 * rz1) + (rw0 * rw1));
    let neg = dot.simd_lt(zero);
    let a = f32x4::splat(eff_alpha);
    let oma = one - a;
    let bx = (rx0 * oma) + (neg.select(-rx1, rx1) * a);
    let by = (ry0 * oma) + (neg.select(-ry1, ry1) * a);
    let bz = (rz0 * oma) + (neg.select(-rz1, rz1) * a);
    let bw = (rw0 * oma) + (neg.select(-rw1, rw1) * a);
    let inv_len = one / (((bx * bx) + (by * by)) + ((bz * bz) + (bw * bw))).sqrt();
    let (ox, oy, oz, ow) = (bx * inv_len, by * inv_len, bz * inv_len, bw * inv_len);
    let out_l2 = ((ox * ox) + (oy * oy)) + ((oz * oz) + (ow * ow));
    if !(f32x4_all_finite(ox) & f32x4_all_finite(oy) & f32x4_all_finite(oz) & f32x4_all_finite(ow))
        || !(out_l2.simd_ge(f32x4::splat(0.25)) & out_l2.simd_le(f32x4::splat(8.0))).all()
    {
        return None;
    }
    Some(bytemuck::cast(transpose_f32x4(ox, oy, oz, ow)))
}

#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decode_trans_4_with_raw(
    data: &[u8],
    clip_t_base: usize,
    rot_sr_bytes: usize,
    at_idx: usize,
    num_segs_gt_1: bool,
    same_ctx: bool,
    same_seg: bool,
    ranges_safe: bool,
    eff_alpha: f32,
    f0_anim: &[u8],
    f1_anim: &[u8],
    f0_range_ptr: usize,
    f1_range_ptr: usize,
    t_bit0: usize,
    t_bit1: usize,
    nbs0: [u8; 4],
    nbs1: [u8; 4],
) -> Option<[glam::Vec3A; 4]> {
    if nbs0 == [31, 31, 31, 31]
        && (same_ctx || eff_alpha <= 0.0 || same_seg || nbs1 == [31, 31, 31, 31])
    {
        let v0_0 = read_raw_vec3_be_f32x4_opt(f0_anim, t_bit0)?;
        let v0_1 = read_raw_vec3_be_f32x4_opt(f0_anim, t_bit0 + 96)?;
        let v0_2 = read_raw_vec3_be_f32x4_opt(f0_anim, t_bit0 + 192)?;
        let v0_3 = read_raw_vec3_be_f32x4_opt(f0_anim, t_bit0 + 288)?;
        let out = if same_ctx || eff_alpha <= 0.0 {
            [v0_0, v0_1, v0_2, v0_3]
        } else {
            let a = f32x4::splat(eff_alpha);
            let v1_0 = read_raw_vec3_be_f32x4_opt(f1_anim, t_bit1)?;
            let v1_1 = read_raw_vec3_be_f32x4_opt(f1_anim, t_bit1 + 96)?;
            let v1_2 = read_raw_vec3_be_f32x4_opt(f1_anim, t_bit1 + 192)?;
            let v1_3 = read_raw_vec3_be_f32x4_opt(f1_anim, t_bit1 + 288)?;
            [
                rtm_lerp_f32x4(v0_0, v1_0, a),
                rtm_lerp_f32x4(v0_1, v1_1, a),
                rtm_lerp_f32x4(v0_2, v1_2, a),
                rtm_lerp_f32x4(v0_3, v1_3, a),
            ]
        };
        if !(eff_alpha.is_finite()
            && f32x4_all_finite(out[0])
            && f32x4_all_finite(out[1])
            && f32x4_all_finite(out[2])
            && f32x4_all_finite(out[3]))
        {
            return None;
        }
        return Some([
            glam::Vec3A::from_vec4(bytemuck::cast(out[0])),
            glam::Vec3A::from_vec4(bytemuck::cast(out[1])),
            glam::Vec3A::from_vec4(bytemuck::cast(out[2])),
            glam::Vec3A::from_vec4(bytemuck::cast(out[3])),
        ]);
    }
    let sr_base0 = f0_range_ptr + rot_sr_bytes;
    if (same_ctx || eff_alpha <= 0.0 || same_seg)
        && ((nbs0[0] == 31 || nbs0[0] == 0)
            && (nbs0[1] == 31 || nbs0[1] == 0)
            && (nbs0[2] == 31 || nbs0[2] == 0)
            && (nbs0[3] == 31 || nbs0[3] == 0))
        && eff_alpha.is_finite()
    {
        let same_f = same_ctx || eff_alpha <= 0.0;
        let a = f32x4::splat(eff_alpha);
        let mut b0 = t_bit0;
        let mut b1 = t_bit1;
        let mut out = [glam::Vec3A::ZERO; 4];
        for k in 0..4 {
            let vf = if nbs0[k] == 31 {
                let v0 = read_raw_vec3_be_f32x4_opt(f0_anim, b0)?;
                b0 += 96;
                if same_f {
                    v0
                } else {
                    let v1 = read_raw_vec3_be_f32x4_opt(f1_anim, b1)?;
                    b1 += 96;
                    rtm_lerp_f32x4(v0, v1, a)
                }
            } else {
                let (cm, ce) =
                    read_scalar_range_const::<3>(data.get(clip_t_base + (at_idx + k) * 24..)?)?;
                if num_segs_gt_1 {
                    let s6: &[u8; 6] = data
                        .get(sr_base0 + (at_idx + k) * 6..sr_base0 + (at_idx + k) * 6 + 6)?
                        .try_into()
                        .ok()?;
                    (aos_const16_norm(s6) * ce) + cm
                } else {
                    cm
                }
            };
            if (!ranges_safe || nbs0[k] == 31) && !f32x4_all_finite(vf) {
                return None;
            }
            out[k] = glam::Vec3A::from_vec4(bytemuck::cast(vf));
        }
        return Some(out);
    }
    let sr_base1 = f1_range_ptr + rot_sr_bytes;
    let mut b0 = t_bit0;
    let mut b1 = t_bit1;
    let mut out = [glam::Vec3A::ZERO; 4];
    for k in 0..4 {
        let nb0 = fmt5_to_nb_verified(nbs0[k]);
        let nb1 = fmt5_to_nb_verified(nbs1[k]);
        let v = decode_single_var_vec3_lerp_f32x4(
            data,
            clip_t_base,
            sr_base0,
            sr_base1,
            at_idx + k,
            num_segs_gt_1,
            same_ctx,
            same_seg,
            eff_alpha,
            f0_anim,
            f1_anim,
            b0,
            b1,
            nb0,
            nb1,
        )
        .ok()?;
        if !(ranges_safe && nb0 < 32 && nb1 < 32 && eff_alpha.is_finite()) && !f32x4_all_finite(v) {
            return None;
        }
        out[k] = glam::Vec3A::from_vec4(bytemuck::cast(v));
        b0 += usize::from(nb0) * 3;
        b1 += usize::from(nb1) * 3;
    }
    Some(out)
}

#[inline(always)]
fn unpack_1lane_win_u64(anim: &[u8], bit_off: usize, nb: u8) -> i32 {
    if nb == 0 {
        return 0;
    }
    let byte_idx = bit_off >> 3;
    let b = &anim[byte_idx..byte_idx + 8];
    let w = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    (((w << (bit_off & 7)) >> (64 - u32::from(nb))) & 0x00FF_FFFF) as i32
}

#[inline(always)]
fn read_raw_quat_be_aligned(anim: &[u8], byte_off: usize) -> Option<Quat> {
    let s16: &[u8; 16] = anim.get(byte_off..byte_off + 16)?.try_into().ok()?;
    let v = u8x16::from_array(*s16);
    let bswap = u8x16::from_array([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]);
    let q: Quat = bytemuck::cast(v.shuffle(bswap));
    Some(q)
}

#[inline(always)]
fn read_raw_vec3_be_aligned_f32x4(anim: &[u8], byte_off: usize) -> Option<f32x4> {
    if let Some(s16) = anim
        .get(byte_off..byte_off + 16)
        .and_then(|s| <&[u8; 16]>::try_from(s).ok())
    {
        let v = u8x16::from_array(*s16);
        let bswap =
            u8x16::from_array([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 0x80, 0x80, 0x80, 0x80]);
        return Some(wide::bytemuck::cast(v.shuffle(bswap)));
    }
    let s12: &[u8; 12] = anim.get(byte_off..byte_off + 12)?.try_into().ok()?;
    Some(f32x4::from([
        f32::from_be_bytes([s12[0], s12[1], s12[2], s12[3]]),
        f32::from_be_bytes([s12[4], s12[5], s12[6], s12[7]]),
        f32::from_be_bytes([s12[8], s12[9], s12[10], s12[11]]),
        0.0,
    ]))
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn decompress_transform_raw_full<'a, W: TrackWriter>(
    tracks: &CompressedTracksView<'a>,
    f0_ctx: &SegmentSampleCtx<'a>,
    f1_ctx: &SegmentSampleCtx<'a>,
    base_alpha: f32,
    skip_all_r: bool,
    skip_all_t: bool,
    skip_all_s: bool,
    writer: &mut W,
) -> Result<(), GidgeeError> {
    let data = tracks.as_bytes();
    let num_tracks = tracks.num_tracks() as usize;
    let tth = tracks.tth();
    let words_per_group = num_tracks.div_ceil(16);
    let sub_types_off = tth.sub_types_off as usize;
    let same_ctx = f0_ctx.same_as(f1_ctx) || base_alpha <= 0.0;
    if !base_alpha.is_finite() {
        return Err(GidgeeError::CorruptedHeader(
            "non-finite interpolation alpha",
        ));
    }
    let f0_sb = f0_ctx
        .stored_sample_idx
        .checked_mul(f0_ctx.pose_bits)
        .ok_or(GidgeeError::CorruptedHeader("f0 sample_bit_base overflow"))?;
    let f1_sb = if same_ctx {
        f0_sb
    } else {
        f1_ctx
            .stored_sample_idx
            .checked_mul(f1_ctx.pose_bits)
            .ok_or(GidgeeError::CorruptedHeader("f1 sample_bit_base overflow"))?
    };
    let anim0 = f0_ctx.anim_stream;
    let anim1 = f1_ctx.anim_stream;
    let alpha_v = f32x4::splat(base_alpha);

    if !skip_all_r {
        let rot_words = data
            .get(sub_types_off..sub_types_off + words_per_group * 4)
            .ok_or(GidgeeError::CorruptedHeader("rot_words truncated"))?;
        let const_r_base = tth.const_off as usize;
        let num_anim_r = tth.num_anim_r as usize;
        let num_const_r = tth.num_const_r as usize;
        let mut r_byte0 = f0_sb >> 3;
        let mut r_byte1 = f1_sb >> 3;
        let has_def_r = num_anim_r + num_const_r < num_tracks;
        let mut cr_idx = 0_usize;
        for (w_i, &rw_b) in rot_words.as_chunks::<4>().0.iter().enumerate() {
            let rw = u32::from_le_bytes(rw_b);
            let base_b = w_i * 16;
            if has_def_r {
                let rem = (num_tracks - base_b).min(16);
                let valid_odd = if rem == 16 {
                    0x5555_5555_u32
                } else {
                    !(0xFFFF_FFFF_u32 >> (rem * 2)) & 0x5555_5555_u32
                };
                let mut def_bits = !(rw | (rw >> 1)) & valid_odd;
                while def_bits != 0 {
                    let tz = def_bits.trailing_zeros();
                    def_bits &= def_bits - 1;
                    let bu = (base_b as u32) + (15 - (tz >> 1));
                    if !writer.skip_track_rotation(bu) {
                        writer.write_rotation(bu, Quat::IDENTITY);
                    }
                }
            }
            if num_const_r > 0 {
                let mut cst_bits = rw & !(rw >> 1) & 0x5555_5555_u32;
                while cst_bits != 0 {
                    let lz = cst_bits.leading_zeros();
                    cst_bits &= !(0x8000_0000_u32 >> lz);
                    let bu = (base_b as u32) + (lz >> 1);
                    if !writer.skip_track_rotation(bu) {
                        let off = const_r_base + cr_idx * 16;
                        let s16: &[u8; 16] = data
                            .get(off..off + 16)
                            .and_then(|s| s.try_into().ok())
                            .ok_or(GidgeeError::CorruptedHeader("const quat truncated"))?;
                        let q: Quat = bytemuck::cast(read_slice16_as_f32x4(s16));
                        writer.write_rotation(
                            bu,
                            if tth.consts_verified {
                                q
                            } else {
                                ensure_valid_quat(q)?
                            },
                        );
                    }
                    cr_idx += 1;
                }
            }
            let mut anm_bits = (rw >> 1) & 0x5555_5555_u32;
            while anm_bits != 0 {
                let lz = anm_bits.leading_zeros();
                anm_bits &= !(0x8000_0000_u32 >> lz);
                let bu = (base_b as u32) + (lz >> 1);
                if !writer.skip_track_rotation(bu) {
                    let q0 = ensure_valid_quat(
                        read_raw_quat_be_aligned(anim0, r_byte0)
                            .ok_or(GidgeeError::CorruptedHeader("raw quat truncated"))?,
                    )?;
                    let q = if same_ctx {
                        q0
                    } else {
                        let q1 = ensure_valid_quat(
                            read_raw_quat_be_aligned(anim1, r_byte1)
                                .ok_or(GidgeeError::CorruptedHeader("raw quat truncated"))?,
                        )?;
                        nlerp_shortest_det(q0, q1, base_alpha)
                    };
                    writer.write_rotation(bu, q);
                }
                r_byte0 += 16;
                r_byte1 += 16;
            }
        }
    }

    if !skip_all_t {
        let trans_words = data
            .get(sub_types_off + words_per_group * 4..sub_types_off + words_per_group * 8)
            .ok_or(GidgeeError::CorruptedHeader("trans_words truncated"))?;
        let const_t_base = tth.const_t_base as usize;
        let num_anim_t = tth.num_anim_t as usize;
        let num_const_t = tth.num_const_t as usize;
        let mut t_byte0 = (f0_sb + f0_ctx.rot_bits) >> 3;
        let mut t_byte1 = (f1_sb + f1_ctx.rot_bits) >> 3;
        let has_def_t = num_anim_t + num_const_t < num_tracks;
        let mut ct_idx = 0_usize;
        for (w_i, &tw_b) in trans_words.as_chunks::<4>().0.iter().enumerate() {
            let tw = u32::from_le_bytes(tw_b);
            let base_b = w_i * 16;
            if has_def_t {
                let rem = (num_tracks - base_b).min(16);
                let valid_odd = if rem == 16 {
                    0x5555_5555_u32
                } else {
                    !(0xFFFF_FFFF_u32 >> (rem * 2)) & 0x5555_5555_u32
                };
                let mut def_bits = !(tw | (tw >> 1)) & valid_odd;
                while def_bits != 0 {
                    let tz = def_bits.trailing_zeros();
                    def_bits &= def_bits - 1;
                    let bu = (base_b as u32) + (15 - (tz >> 1));
                    if !writer.skip_track_translation(bu) {
                        writer.write_translation_vec3a(bu, glam::Vec3A::ZERO);
                    }
                }
            }
            if num_const_t > 0 {
                let mut cst_bits = tw & !(tw >> 1) & 0x5555_5555_u32;
                while cst_bits != 0 {
                    let lz = cst_bits.leading_zeros();
                    cst_bits &= !(0x8000_0000_u32 >> lz);
                    let bu = (base_b as u32) + (lz >> 1);
                    if !writer.skip_track_translation(bu) {
                        let off = const_t_base + ct_idx * 12;
                        if tth.consts_verified {
                            if let Some(s16) = data.get(off..off + 16) {
                                let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                                writer.write_translation_vec3a(bu, glam::Vec3A::from_vec4(v4));
                            } else {
                                let tr = read_vec3_le(data, off)?;
                                writer.write_translation_vec3a(bu, glam::Vec3A::from(tr));
                            }
                        } else {
                            let tr = read_vec3_le(data, off)?;
                            writer.write_translation(bu, ensure_finite_vec3(tr)?);
                        }
                    }
                    ct_idx += 1;
                }
            }
            let mut anm_bits = (tw >> 1) & 0x5555_5555_u32;
            while anm_bits != 0 {
                let lz = anm_bits.leading_zeros();
                anm_bits &= !(0x8000_0000_u32 >> lz);
                let bu = (base_b as u32) + (lz >> 1);
                if !writer.skip_track_translation(bu) {
                    let v0 = read_raw_vec3_be_aligned_f32x4(anim0, t_byte0)
                        .ok_or(GidgeeError::CorruptedHeader("raw trans truncated"))?;
                    let vf = if same_ctx {
                        v0
                    } else {
                        let v1 = read_raw_vec3_be_aligned_f32x4(anim1, t_byte1)
                            .ok_or(GidgeeError::CorruptedHeader("raw trans truncated"))?;
                        rtm_lerp_f32x4(v0, v1, alpha_v)
                    };
                    if !f32x4_all_finite(vf) {
                        return Err(GidgeeError::CorruptedHeader("non-finite raw trans"));
                    }
                    writer.write_translation_vec3a(bu, glam::Vec3A::from_vec4(bytemuck::cast(vf)));
                }
                t_byte0 += 12;
                t_byte1 += 12;
            }
        }
    }

    if !skip_all_s {
        let scale_words = data
            .get(sub_types_off + words_per_group * 8..sub_types_off + words_per_group * 12)
            .ok_or(GidgeeError::CorruptedHeader("scale_words truncated"))?;
        let const_s_base = tth.const_s_base as usize;
        let num_anim_s = tth.num_anim_s as usize;
        let num_const_s = tth.num_const_s as usize;
        let def_s = glam::Vec3A::splat(tracks.default_scale_scalar());
        let mut s_byte0 = (f0_sb + f0_ctx.rot_bits + f0_ctx.trans_bits) >> 3;
        let mut s_byte1 = (f1_sb + f1_ctx.rot_bits + f1_ctx.trans_bits) >> 3;
        let has_def_s = num_anim_s + num_const_s < num_tracks;
        let mut cs_idx = 0_usize;
        for (w_i, &sw_b) in scale_words.as_chunks::<4>().0.iter().enumerate() {
            let sw = u32::from_le_bytes(sw_b);
            let base_b = w_i * 16;
            if has_def_s {
                let rem = (num_tracks - base_b).min(16);
                let valid_odd = if rem == 16 {
                    0x5555_5555_u32
                } else {
                    !(0xFFFF_FFFF_u32 >> (rem * 2)) & 0x5555_5555_u32
                };
                let mut def_bits = !(sw | (sw >> 1)) & valid_odd;
                while def_bits != 0 {
                    let tz = def_bits.trailing_zeros();
                    def_bits &= def_bits - 1;
                    let bu = (base_b as u32) + (15 - (tz >> 1));
                    if !writer.skip_track_scale(bu) {
                        writer.write_scale_vec3a(bu, def_s);
                    }
                }
            }
            if num_const_s > 0 {
                let mut cst_bits = sw & !(sw >> 1) & 0x5555_5555_u32;
                while cst_bits != 0 {
                    let lz = cst_bits.leading_zeros();
                    cst_bits &= !(0x8000_0000_u32 >> lz);
                    let bu = (base_b as u32) + (lz >> 1);
                    if !writer.skip_track_scale(bu) {
                        let off = const_s_base + cs_idx * 12;
                        if tth.consts_verified {
                            if let Some(s16) = data.get(off..off + 16) {
                                let v4: Vec4 = bytemuck::cast(read_slice16_as_f32x4(s16));
                                writer.write_scale_vec3a(bu, glam::Vec3A::from_vec4(v4));
                            } else {
                                let sc = read_vec3_le(data, off)?;
                                writer.write_scale_vec3a(bu, glam::Vec3A::from(sc));
                            }
                        } else {
                            let sc = read_vec3_le(data, off)?;
                            writer.write_scale(bu, ensure_finite_vec3(sc)?);
                        }
                    }
                    cs_idx += 1;
                }
            }
            let mut anm_bits = (sw >> 1) & 0x5555_5555_u32;
            while anm_bits != 0 {
                let lz = anm_bits.leading_zeros();
                anm_bits &= !(0x8000_0000_u32 >> lz);
                let bu = (base_b as u32) + (lz >> 1);
                if !writer.skip_track_scale(bu) {
                    let v0 = read_raw_vec3_be_aligned_f32x4(anim0, s_byte0)
                        .ok_or(GidgeeError::CorruptedHeader("raw scale truncated"))?;
                    let vf = if same_ctx {
                        v0
                    } else {
                        let v1 = read_raw_vec3_be_aligned_f32x4(anim1, s_byte1)
                            .ok_or(GidgeeError::CorruptedHeader("raw scale truncated"))?;
                        rtm_lerp_f32x4(v0, v1, alpha_v)
                    };
                    if !f32x4_all_finite(vf) {
                        return Err(GidgeeError::CorruptedHeader("non-finite raw scale"));
                    }
                    writer.write_scale_vec3a(bu, glam::Vec3A::from_vec4(bytemuck::cast(vf)));
                }
                s_byte0 += 12;
                s_byte1 += 12;
            }
        }
    }
    Ok(())
}
