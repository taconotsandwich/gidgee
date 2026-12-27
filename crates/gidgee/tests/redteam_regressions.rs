//! Adversarial Red-Team Regression Suite for `gidgee` (ACL v2.2.0 codec & bitstream parser).

use gidgee::bitstream::{fnv1a_32, pack_quat_drop_largest_words, pack_quat_drop_w_words};
use gidgee::{
    compress_scalar_tracks, compress_transform_tracks, CompressedTracksView, CompressionSettings,
    DecompressionContext, RotationFormat8, SampleLoopingPolicy, SampleRoundingPolicy,
    SliceScalarWriter, SliceVqvWriter, TrackArrayScalarf, TrackArrayTransformf, TrackDescScalarf,
    TrackDescTransformf, TrackType8, VectorFormat8,
};
use mulga::{Quat, Vec3, Vqv};

fn reseal_forged(mut raw: Vec<u8>) -> Vec<u8> {
    let sz = u32::try_from(raw.len()).expect("len");
    raw[0..4].copy_from_slice(&sz.to_le_bytes());
    let h = fnv1a_32(&raw[8..]);
    raw[4..8].copy_from_slice(&h.to_le_bytes());
    raw
}

#[test]
fn redteam_01_zero_subnormal_and_nan_quaternions_and_poses_never_emit_nan() {
    for bad_q in [
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
        Quat::from_xyzw(1.0e-38, -1.0e-38, 0.0, 0.0),
        Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
        Quat::from_xyzw(0.0, f32::INFINITY, 0.0, 1.0),
    ] {
        let w1 = pack_quat_drop_largest_words(bad_q);
        let w2 = pack_quat_drop_w_words(bad_q);
        assert!(w1
            .iter()
            .all(|&b| !f32::from_bits(b & !0x4000_0000).is_nan()));
        assert!(w2.iter().all(|&b| !f32::from_bits(b).is_nan()));
    }

    let descs = vec![
        TrackDescTransformf {
            precision: f32::NAN,
            shell_distance: f32::NEG_INFINITY,
            constant_threshold: f32::NAN,
            ..TrackDescTransformf::default()
        },
        TrackDescTransformf {
            output_index: 1,
            parent_index: 0,
            ..TrackDescTransformf::default()
        },
    ];
    let poses = vec![
        Vqv::new(
            Vec3::new(f32::NAN, 2.0e38, -2.0e38),
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
            Vec3::new(f32::INFINITY, 1.0, 1.0),
        ),
        Vqv::new(
            Vec3::new(-2.0e38, 0.0, 2.0e38),
            Quat::from_xyzw(f32::NAN, 0.0, 0.0, 0.0),
            Vec3::splat(1.0),
        ),
        Vqv::new(
            Vec3::new(2.0e38, -2.0e38, 0.0),
            Quat::from_rotation_z(1.2),
            Vec3::splat(2.0),
        ),
        Vqv::new(
            Vec3::new(0.0, 2.0e38, -2.0e38),
            Quat::from_rotation_x(-0.7),
            Vec3::splat(0.5),
        ),
    ];
    let arr = TrackArrayTransformf::from_vqvf(2, 2, 30.0, descs, poses).expect("sanitized");
    for rot_fmt in [
        RotationFormat8::QuatfFull,
        RotationFormat8::QuatfDropWFull,
        RotationFormat8::QuatfDropLargestFull,
        RotationFormat8::QuatfDropWVariable,
        RotationFormat8::QuatfDropLargestVariable,
    ] {
        let settings = CompressionSettings {
            rotation_format: rot_fmt,
            translation_format: VectorFormat8::Vector3fVariable,
            scale_format: VectorFormat8::Vector3fVariable,
            ..CompressionSettings::default()
        };
        let (buf, stats) = compress_transform_tracks(&arr, &settings).expect("compress");
        assert!(stats.max_error.is_finite());
        let view = buf.as_view().expect("view");
        let mut ctx = DecompressionContext::new();
        ctx.initialize(view);
        for t in [-10.0_f32, 0.0, 0.015, 100.0, f32::NAN, f32::INFINITY] {
            ctx.seek(t, SampleRoundingPolicy::None).expect("seek");
            let mut out = [Vqv::IDENTITY; 2];
            let mut w = SliceVqvWriter::new(&mut out);
            ctx.decompress_tracks(&mut w).expect("decompress");
            for p in &out {
                assert!(p.rotation.is_finite());
                assert!(Vec3::from(p.translation).is_finite());
                assert!(Vec3::from(p.scale).is_finite());
            }
        }
    }
}

#[test]
fn redteam_02_extreme_scalar_extents_and_nan_inputs_preserve_finiteness() {
    let descs = vec![TrackDescScalarf {
        precision: f32::NAN,
        constant_threshold: -5.0,
        ..TrackDescScalarf::default()
    }];
    let data = vec![-2.0e38_f32, f32::NAN, 2.0e38, f32::INFINITY];
    let arr =
        TrackArrayScalarf::new(TrackType8::Float1f, 1, 4, 30.0, descs, data).expect("sanitized");
    let (buf, stats) =
        compress_scalar_tracks(&arr, &CompressionSettings::default()).expect("compress");
    assert!(stats.max_error.is_finite());
    let view = buf.as_view().expect("view");
    let mut ctx = DecompressionContext::new();
    ctx.initialize(view);
    ctx.seek(0.05, SampleRoundingPolicy::None).expect("seek");
    let mut out = [0.0_f32; 1];
    let mut w = SliceScalarWriter::new(&mut out);
    ctx.decompress_tracks(&mut w).expect("decompress");
    assert!(out[0].is_finite());
}

#[test]
fn redteam_03_forged_headers_sub_track_type3_and_u32_max_counts_return_clean_errors() {
    let descs = vec![
        TrackDescTransformf::default(),
        TrackDescTransformf {
            output_index: 1,
            parent_index: 0,
            ..TrackDescTransformf::default()
        },
    ];
    let mut poses = Vec::with_capacity(80);
    for s in 0..40 {
        #[allow(clippy::cast_precision_loss)]
        let a = (s as f32) * 0.1;
        poses.push(Vqv::new(
            Vec3::new(a, 0.0, 0.0),
            Quat::from_rotation_y(a),
            Vec3::splat(1.0 + a * 0.05),
        ));
        poses.push(Vqv::new(
            Vec3::new(0.0, a, 0.0),
            Quat::from_rotation_x(-a),
            Vec3::splat(1.0),
        ));
    }
    let arr = TrackArrayTransformf::from_vqvf(2, 40, 30.0, descs, poses).expect("arr");
    let (valid_buf, _) =
        compress_transform_tracks(&arr, &CompressionSettings::default()).expect("comp");
    let base = valid_buf.as_bytes().to_vec();

    // Attack A: Forge `num_tracks = u32::MAX` (offset 16)
    let mut atk_tracks = base.clone();
    atk_tracks[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    let atk_tracks = reseal_forged(atk_tracks);
    assert!(CompressedTracksView::from_bytes(&atk_tracks, true).is_err());

    // Attack B: Forge `num_samples = u32::MAX` (offset 20)
    let mut atk_samples = base.clone();
    atk_samples[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    let atk_samples = reseal_forged(atk_samples);
    if let Ok(v) = CompressedTracksView::from_bytes(&atk_samples, true) {
        let mut ctx = DecompressionContext::new();
        ctx.initialize(v);
        ctx.set_looping_policy(SampleLoopingPolicy::Wrap);
        ctx.seek(1.0e20, SampleRoundingPolicy::None)
            .expect("u32::MAX seek must never overflow");
        ctx.set_looping_policy(SampleLoopingPolicy::Clamp);
        ctx.seek(1.0e20, SampleRoundingPolicy::None)
            .expect("u32::MAX clamp seek must never overflow");
    }

    // Attack C: Forge reserved `sub_track_type = 3`
    let sub_off = 32 + u32::from_le_bytes(base[32 + 40..32 + 44].try_into().expect("4")) as usize;
    let mut atk_sub3 = base.clone();
    atk_sub3[sub_off..sub_off + 4].copy_from_slice(&0xFFFF_FFFF_u32.to_le_bytes());
    let atk_sub3 = reseal_forged(atk_sub3);
    let v_sub3 = CompressedTracksView::from_bytes(&atk_sub3, true).expect("header view");
    let mut ctx = DecompressionContext::new();
    ctx.initialize(v_sub3);
    ctx.seek(0.1, SampleRoundingPolicy::None).expect("seek");
    let mut out = [Vqv::IDENTITY; 2];
    let mut w = SliceVqvWriter::new(&mut out);
    assert!(
        ctx.decompress_tracks(&mut w).is_err(),
        "reserved sub_track_type=3 must return Err"
    );

    // Attack D: Forge `segment_start_indices[0] = 999`
    let mut atk_seg0 = base.clone();
    atk_seg0[32 + 52..32 + 56].copy_from_slice(&999_u32.to_le_bytes());
    let atk_seg0 = reseal_forged(atk_seg0);
    let v_seg0 = CompressedTracksView::from_bytes(&atk_seg0, true).expect("header view");
    let mut ctx2 = DecompressionContext::new();
    ctx2.initialize(v_seg0);
    ctx2.seek(0.0, SampleRoundingPolicy::None).expect("seek");
    let mut w2 = SliceVqvWriter::new(&mut out);
    assert!(
        ctx2.decompress_tracks(&mut w2).is_err(),
        "forged segment_start_indices[0]=999 must not underflow"
    );
}
