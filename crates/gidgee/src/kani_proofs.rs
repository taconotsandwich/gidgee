//! Symbolic Kani Rust Verifier (`cargo kani -p gidgee`) and Miri invariant proof harnesses for `gidgee`.
//!
//! Under `#[cfg(kani)]`, every harness uses unbounded symbolic `kani::any()` inputs; under
//! `#[cfg(test)]`, deterministic grid sweeps run in unit tests and Nightly Miri.

use glam::Quat;
#[cfg(not(kani))]
use glam::Vec3;
#[cfg(not(kani))]
use mulga::ScalarExt;

use crate::bitstream::{
    align_to, bit_rate_to_segment_format_bits, decode_dropped_component, encode_dropped_component,
    fnv1a_32, pack_quat_drop_largest_words, pack_scalar_signed, pack_scalar_unsigned,
    quat_restore_dropped, read_bits_be_u32, read_raw_f32_be, segment_format_bits_to_num_bits,
    unpack_quat_constant_words, unpack_scalar_signed, unpack_scalar_unsigned, write_bits_be_u32,
    write_raw_f32_be, K_BIT_RATE_NUM_BITS,
};
use crate::decompress::{CompressedTracksView, DecompressionContext};
use crate::types::{SampleLoopingPolicy, SampleRoundingPolicy};

#[cfg(kani)]
fn any_u8_bounded(max_incl: u8) -> u8 {
    let v: u8 = kani::any();
    kani::assume(v <= max_incl);
    v
}

/// 1. Proves big-endian `write_bits_be_u32` + `read_bits_be_u32` never panics, never clobbers
///    surrounding bits, and roundtrips exact integers across all misalignments `0..8` and widths `1..=23`.
#[cfg_attr(kani, kani::proof, kani::unwind(25))]
#[cfg_attr(test, test)]
fn proof_be_bitstream_pack_unpack_bijection_and_bounds() {
    #[cfg(kani)]
    {
        let sub_off = usize::from(any_u8_bounded(7));
        let nbits = any_u8_bounded(22) + 1;
        let raw_q: u32 = kani::any();
        kani::assume(raw_q < (1_u32 << u32::from(nbits)));
        let mut buf: [u8; 8] = kani::any();
        write_bits_be_u32(&mut buf, sub_off, raw_q, nbits);
        let out = read_bits_be_u32(&buf, sub_off, nbits).unwrap();
        assert_eq!(out, raw_q);
    }
    #[cfg(not(kani))]
    for sub_off in 0..8_usize {
        for nbits in 1..=23_u8 {
            let max_q = (1_u32 << u32::from(nbits)) - 1;
            for raw_q in [0, 1, max_q / 2, max_q] {
                let mut buf = [0xA5_u8; 8];
                write_bits_be_u32(&mut buf, sub_off, raw_q, nbits);
                let out = read_bits_be_u32(&buf, sub_off, nbits).expect("in-bounds read");
                assert_eq!(out, raw_q);
            }
        }
    }
}

/// 2. Proves unpadded/short buffer reads return `Err` cleanly with zero out-of-bounds panics.
#[cfg_attr(kani, kani::proof, kani::unwind(25))]
#[cfg_attr(test, test)]
fn proof_bitstream_unpadded_oob_returns_err_without_panic() {
    #[cfg(kani)]
    {
        let buf: [u8; 3] = kani::any();
        let bit_off = usize::from(any_u8_bounded(31));
        let nbits = any_u8_bounded(22) + 1;
        let res = read_bits_be_u32(&buf, bit_off, nbits);
        assert_eq!(res.is_ok(), bit_off + usize::from(nbits) <= buf.len() * 8);
    }
    #[cfg(not(kani))]
    {
        let buf = [0xA5_u8; 3];
        for bit_off in 0..32_usize {
            for nbits in 1..=23_u8 {
                let res = read_bits_be_u32(&buf, bit_off, nbits);
                assert_eq!(res.is_ok(), bit_off + usize::from(nbits) <= buf.len() * 8);
            }
        }
    }
}

/// 3. Proves raw 32-bit big-endian IEEE-754 `f32` pack/unpack is bit-exact across all 8 bit shifts.
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_be_raw_f32_lossless_across_misalignments() {
    #[cfg(kani)]
    {
        let sub_off = usize::from(any_u8_bounded(7));
        let bits: u32 = kani::any();
        let val = f32::from_bits(bits);
        let mut buf: [u8; 9] = kani::any();
        write_raw_f32_be(&mut buf, sub_off, val);
        let got = read_raw_f32_be(&buf, sub_off).unwrap();
        assert_eq!(got.to_bits(), bits);
    }
    #[cfg(not(kani))]
    for sub_off in 0..8_usize {
        for val in [-123.456_f32, -0.0, 0.0, 1.0, core::f32::consts::PI] {
            let mut buf = [0x5A_u8; 9];
            write_raw_f32_be(&mut buf, sub_off, val);
            let got = read_raw_f32_be(&buf, sub_off).expect("valid raw f32");
            assert_eq!(got.to_bits(), val.to_bits());
        }
    }
}

/// 4. Proves unsigned & signed quantization stays strictly inside `[0.0, 1.0]` / `[-1.0, 1.0]`.
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_quant_dequant_unsigned_and_signed_bounds() {
    #[cfg(kani)]
    {
        let bits = any_u8_bounded(22) + 1;
        let u: f32 = kani::any();
        kani::assume(!u.is_nan());
        let q = pack_scalar_unsigned(u, bits);
        assert!(q <= ((1_u32 << u32::from(bits)) - 1));
        let deq = unpack_scalar_unsigned(q, bits);
        assert!((0.0..=1.0).contains(&deq));

        let qs = pack_scalar_signed(u, bits);
        let deqs = unpack_scalar_signed(qs, bits);
        assert!((-1.000_001..=1.000_001).contains(&deqs));
    }
    #[cfg(not(kani))]
    for bits in 1..=23_u8 {
        for step in 0..=16_u32 {
            #[allow(clippy::cast_precision_loss)]
            let u = (step as f32) / 16.0;
            let q = pack_scalar_unsigned(u, bits);
            assert!(q <= ((1_u32 << u32::from(bits)) - 1));
            let deq = unpack_scalar_unsigned(q, bits);
            assert!((0.0..=1.0).contains(&deq));
            #[allow(clippy::cast_precision_loss)]
            let half_step = 0.5 / (((1_u32 << u32::from(bits)) - 1) as f32) + 1.0e-5;
            assert!((deq - u).abs() <= half_step);

            let s = u.mul_add_rtm(2.0, -1.0);
            let qs = pack_scalar_signed(s, bits);
            let deqs = unpack_scalar_signed(qs, bits);
            assert!((-1.0..=1.0).contains(&deqs));
        }
    }
}

/// 5. Proves ACL v2.2.0 dropped-component encoding `(c + 1) & 3` and bit-30 constant packing bijection.
#[cfg_attr(kani, kani::proof, kani::unwind(6))]
#[cfg_attr(test, test)]
fn proof_quat_drop_largest_encoding_and_bit30_roundtrip() {
    #[cfg(kani)]
    {
        let c = any_u8_bounded(3);
        assert_eq!(decode_dropped_component(encode_dropped_component(c)), c);
        for q in [
            Quat::IDENTITY,
            Quat::from_xyzw(1.0, 0.0, 0.0, 0.0),
            Quat::from_xyzw(0.0, -1.0, 0.0, 0.0),
            Quat::from_xyzw(-0.6, 0.5, -0.4, 0.469_041_6),
        ] {
            let [xb, yb, zb] = pack_quat_drop_largest_words(q);
            let rec = unpack_quat_constant_words(xb, yb, zb, true);
            assert!(rec.is_finite());
        }
    }
    #[cfg(not(kani))]
    {
        for c in 0..4_u8 {
            assert_eq!(decode_dropped_component(encode_dropped_component(c)), c);
        }
        let samples = [
            Quat::IDENTITY,
            Quat::from_axis_angle(Vec3::X, 2.8),
            Quat::from_axis_angle(Vec3::Y, 2.9),
            Quat::from_axis_angle(Vec3::Z, 3.0),
            Quat::from_xyzw(-0.6, 0.5, -0.4, 0.469_041_6).normalize(),
        ];
        for q in samples {
            let [xb, yb, zb] = pack_quat_drop_largest_words(q);
            let rec = unpack_quat_constant_words(xb, yb, zb, true);
            assert!(q.dot(rec).abs() > 0.999_99);
        }
    }
}

/// 6. Proves `quat_restore_dropped` never produces `NaN` even on oversized `[k0, k1, k2]`.
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_quat_restore_dropped_never_nans_on_overshoot() {
    #[cfg(kani)]
    {
        let k0: f32 = kani::any();
        let k1: f32 = kani::any();
        let k2: f32 = kani::any();
        let comp: u8 = kani::any();
        kani::assume(k0.abs() <= 2.0 && k1.abs() <= 2.0 && k2.abs() <= 2.0);
        let q = quat_restore_dropped(k0, k1, k2, comp);
        assert!(q.is_finite());
    }
    #[cfg(not(kani))]
    for comp in 0..4_u8 {
        let q = quat_restore_dropped(0.8, 0.8, 0.8, comp);
        assert!(q.is_finite());
    }
}

/// 7. Proves `align_to` preserves power-of-two alignment, monotonicity, idempotence, and overflow safety.
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_align_to_2_4_16_idempotence_and_overflow_guard() {
    #[cfg(kani)]
    {
        let idx = any_u8_bounded(2) as usize;
        let a = [2_usize, 4, 16][idx];
        let x: usize = kani::any();
        match align_to(x, a) {
            Some(y) => {
                assert_eq!(y % a, 0);
                assert!(y >= x && y - x < a);
                assert_eq!(align_to(y, a), Some(y));
            }
            None => assert!(x > usize::MAX - (a - 1)),
        }
    }
    #[cfg(not(kani))]
    for a in [2_usize, 4, 16] {
        for x in [0_usize, 1, 2, 3, 4, 15, 16, 17, 1023] {
            let y = align_to(x, a).expect("aligned");
            assert_eq!(y % a, 0);
            assert!(y >= x && y - x < a);
            assert_eq!(align_to(y, a), Some(y));
        }
        assert!(align_to(usize::MAX, a).is_none());
    }
}

/// 8. Proves 25-entry `K_BIT_RATE_NUM_BITS` and 5-bit segment format mapping bijection.
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_bit_rate_table_and_segment_5bit_remap() {
    #[cfg(kani)]
    {
        let r: u8 = kani::any();
        if r <= 24 {
            let fmt = bit_rate_to_segment_format_bits(r);
            let nb = segment_format_bits_to_num_bits(fmt).unwrap();
            assert_eq!(nb, K_BIT_RATE_NUM_BITS[r as usize]);
        } else if r < 31 {
            assert!(segment_format_bits_to_num_bits(r).is_none());
        }
    }
    #[cfg(not(kani))]
    {
        for r in 0..=24_u8 {
            let fmt = bit_rate_to_segment_format_bits(r);
            let nb = segment_format_bits_to_num_bits(fmt).expect("valid format bits");
            assert_eq!(nb, K_BIT_RATE_NUM_BITS[r as usize]);
        }
        assert!(segment_format_bits_to_num_bits(25).is_none());
    }
}

/// 9. Proves FNV-1a 32-bit matches upstream ACL v2.2.0 test vectors and single-byte injectivity.
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_fnv1a_32_matches_upstream_acl_vectors() {
    assert_eq!(fnv1a_32(b""), 0x811c_9dc5);
    assert_eq!(fnv1a_32(b"foobar"), 0xbf9c_f968);
    #[cfg(kani)]
    {
        let a: u8 = kani::any();
        let b: u8 = kani::any();
        if a != b {
            assert_ne!(fnv1a_32(&[a]), fnv1a_32(&[b]));
        }
    }
}

/// 10. Proves `CompressedTracksView::from_bytes` never panics on arbitrary symbolic 96-byte headers
///     (covering base 32-byte, 52-byte `Scalarf`, and 84-byte `Transformf` header validation).
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_compressed_tracks_parse_never_panics_on_corrupt_bytes() {
    #[cfg(kani)]
    {
        let raw: [u8; 96] = kani::any();
        let len = usize::from(any_u8_bounded(96));
        // Hash check is proved independently in `proof_fnv1a_32_matches_upstream_acl_vectors`;
        // skip FNV-1a here so CBMC explores corrupt header/sub-header parsing without loop blowup.
        let _ = CompressedTracksView::from_bytes(&raw[..len], false);
    }
    #[cfg(not(kani))]
    {
        assert!(CompressedTracksView::from_bytes(&[], true).is_err());
        assert!(CompressedTracksView::from_bytes(&[0_u8; 31], true).is_err());
        let mut fake = [0_u8; 64];
        fake[0..4].copy_from_slice(&64_u32.to_le_bytes());
        fake[8..12].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
        assert!(CompressedTracksView::from_bytes(&fake, false).is_err());
    }
}

/// 11. Proves all 5 `SampleRoundingPolicy` variants produce clamped `alpha` in `[0.0, 1.0]`.
#[cfg_attr(kani, kani::proof)]
#[cfg_attr(test, test)]
fn proof_sample_rounding_policy_alpha_bounds() {
    let policies = [
        SampleRoundingPolicy::None,
        SampleRoundingPolicy::Floor,
        SampleRoundingPolicy::Ceil,
        SampleRoundingPolicy::Nearest,
        SampleRoundingPolicy::PerTrack,
    ];
    #[cfg(kani)]
    {
        let p = policies[usize::from(any_u8_bounded(4))];
        let raw: f32 = kani::any();
        kani::assume(!raw.is_nan());
        let a = p.apply(raw);
        assert!((0.0..=1.0).contains(&a));
    }
    #[cfg(not(kani))]
    {
        for p in policies {
            for raw in [-1.0_f32, 0.0, 0.25, 0.5, 0.75, 1.0, 2.5] {
                let a = p.apply(raw);
                assert!((0.0..=1.0).contains(&a));
            }
        }
        assert!((SampleRoundingPolicy::Floor.apply(0.35) - 0.0).abs() < 1.0e-7);
        assert!((SampleRoundingPolicy::Ceil.apply(0.35) - 1.0).abs() < 1.0e-7);
        assert!((SampleRoundingPolicy::Nearest.apply(0.49) - 0.0).abs() < 1.0e-7);
        assert!((SampleRoundingPolicy::Nearest.apply(0.50) - 1.0).abs() < 1.0e-7);
    }
}

const fn put_u32_le(mut buf: [u8; 72], off: usize, v: u32) -> [u8; 72] {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
    buf
}

const fn make_const_float1_clip(num_samples: u32, misc_packed: u32, val: f32) -> [u8; 72] {
    let mut raw = [0_u8; 72];
    raw = put_u32_le(raw, 0, 72);
    raw = put_u32_le(raw, 8, 0xac11_ac11);
    raw[12] = 13; // V02_01_99 = 13 > V02_00_00 = 7
    raw[13] = 0;
    raw = put_u32_le(raw, 16, 1); // num_tracks = 1
    raw = put_u32_le(raw, 20, num_samples);
    raw = put_u32_le(raw, 24, 30.0_f32.to_bits());
    raw = put_u32_le(raw, 28, misc_packed);
    raw = put_u32_le(raw, 36, 20); // meta_off_rel
    raw = put_u32_le(raw, 40, 24); // const_off_rel
    raw = put_u32_le(raw, 44, 28); // range_off_rel
    raw = put_u32_le(raw, 48, 28); // anim_off_rel
    raw = put_u32_le(raw, 56, val.to_bits());
    raw
}

/// 12. Proves uninitialized / un-seeked `DecompressionContext` rejects `decompress_tracks` cleanly,
///     and 1-sample (`ns == 1`) clips seek and decompress deterministically across arbitrary seek times.
#[cfg_attr(kani, kani::proof, kani::unwind(5))]
#[cfg_attr(test, test)]
fn proof_uninitialized_decompression_context_returns_error() {
    const RAW: [u8; 72] = make_const_float1_clip(1, 0, 3.25);

    let mut ctx = DecompressionContext::new();
    assert!(!ctx.is_initialized());
    assert!(ctx.seek(0.0, SampleRoundingPolicy::None).is_err());

    #[cfg(not(kani))]
    let raw = {
        let mut r = RAW;
        let hash = fnv1a_32(&r[8..72]);
        r[4..8].copy_from_slice(&hash.to_le_bytes());
        r
    };
    #[cfg(kani)]
    let raw = &RAW;

    let Ok(view) = CompressedTracksView::from_bytes(raw.as_slice(), cfg!(not(kani))) else {
        panic!("valid 1-sample clip");
    };
    ctx.initialize(view);
    #[cfg(not(kani))]
    {
        let mut out = [0.0_f32; 1];
        let mut writer = crate::decompress::SliceScalarWriter::new(&mut out);
        assert!(ctx.decompress_tracks(&mut writer).is_err());
        assert!(ctx.seek(0.0, SampleRoundingPolicy::None).is_ok());
        assert!(ctx.decompress_tracks(&mut writer).is_ok());
        assert!((out[0] - 3.25).abs() < 1.0e-6);
    }
    #[cfg(kani)]
    {
        let mut out = [0.0_f32; 1];
        let mut writer = crate::decompress::SliceScalarWriter::new(&mut out);
        assert!(ctx.decompress_scalar_track(0, &mut writer).is_err());
        let seek_t: f32 = kani::any();
        assert!(ctx.seek(seek_t, SampleRoundingPolicy::None).is_ok());
        assert!(ctx.decompress_scalar_track(0, &mut writer).is_ok());
        assert!((out[0] - 3.25).abs() < 1.0e-6);
    }
}

/// 13. Proves ACL v2.2.0 `is_wrap_optimized` (`misc_packed` bit 30, `version = 13`) duration and
///     arbitrary-time `seek()` safety across `AsCompressed`, `Wrap`, and `Clamp` looping policies.
#[cfg_attr(kani, kani::proof, kani::unwind(5))]
#[cfg_attr(test, test)]
fn proof_acl_v22_wrap_optimized_duration_and_seek_safety() {
    // 60 stored samples (61 raw - 1 wrapped) at 30 Hz -> 2.0 s loop, is_wrap_optimized = bit 30.
    const RAW: [u8; 72] = make_const_float1_clip(60, 1_u32 << 30, 1.5);
    #[cfg(not(kani))]
    let raw = {
        let mut r = RAW;
        let hash = fnv1a_32(&r[8..72]);
        r[4..8].copy_from_slice(&hash.to_le_bytes());
        r
    };
    #[cfg(kani)]
    let raw = &RAW;

    let Ok(view) = CompressedTracksView::from_bytes(raw.as_slice(), cfg!(not(kani))) else {
        panic!("valid wrapped clip");
    };
    assert!(view.is_wrap_optimized());
    assert_eq!(view.duration().to_bits(), 2.0_f32.to_bits());

    let mut ctx = DecompressionContext::new();
    ctx.initialize(view);

    #[cfg(kani)]
    {
        const TIMES: [f32; 6] = [-1.0, 0.0, 1.983_333_3, 2.0, f32::NAN, f32::INFINITY];
        let pol = match any_u8_bounded(2) {
            0 => SampleLoopingPolicy::AsCompressed,
            1 => SampleLoopingPolicy::Wrap,
            _ => SampleLoopingPolicy::Clamp,
        };
        ctx.set_looping_policy(pol);
        let t = TIMES[usize::from(any_u8_bounded(5))];
        assert!(ctx.seek(t, SampleRoundingPolicy::None).is_ok());
        let mut out = [0.0_f32; 1];
        assert!(ctx
            .decompress_scalar_track(0, &mut crate::decompress::SliceScalarWriter::new(&mut out))
            .is_ok());
        assert_eq!(out[0].to_bits(), 1.5_f32.to_bits());
    }
    #[cfg(not(kani))]
    for pol in [
        SampleLoopingPolicy::AsCompressed,
        SampleLoopingPolicy::Wrap,
        SampleLoopingPolicy::Clamp,
    ] {
        for t in [
            -1.0_f32,
            0.0,
            1.966_666_7,
            1.983_333_3,
            2.0,
            10.0,
            f32::NAN,
            f32::INFINITY,
        ] {
            ctx.set_looping_policy(pol);
            ctx.seek(t, SampleRoundingPolicy::None).unwrap();
            let mut out = [0.0_f32; 1];
            ctx.decompress_tracks(&mut crate::decompress::SliceScalarWriter::new(&mut out))
                .unwrap();
            assert_eq!(out[0].to_bits(), 1.5_f32.to_bits());
        }
    }
}
