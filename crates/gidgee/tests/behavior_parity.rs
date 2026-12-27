//! Comprehensive behavioral, multi-format, multi-segment, keyframe-stripping, streaming-database,
//! `mulga` skeletal-skinning, and property-based verification tests for `gidgee`.

#![warn(clippy::pedantic)]

use gidgee::prelude::*;
use gidgee::{CompressedTracksVersion16, QualityTier, RangeReductionFlags8, TrackWriter};
use mulga::glam::{Mat4, Quat, Vec3};
use mulga::{Vq, Vqs, Vqv};
use proptest::prelude::*;

fn build_synthetic_rig(
    num_bones: usize,
    num_samples: usize,
    sample_rate: f32,
) -> TrackArrayTransformf {
    let mut descs = Vec::with_capacity(num_bones);
    for b in 0..num_bones {
        #[allow(clippy::cast_possible_truncation)]
        descs.push(TrackDescTransformf {
            output_index: b as u32,
            parent_index: if b == 0 {
                INVALID_TRACK_INDEX
            } else {
                (b - 1) as u32
            },
            precision: 0.0002,
            shell_distance: 1.0,
            ..TrackDescTransformf::default()
        });
    }

    let mut samples = Vec::with_capacity(num_bones * num_samples);
    for s in 0..num_samples {
        #[allow(clippy::cast_precision_loss)]
        let t = (s as f32) / sample_rate;
        for b in 0..num_bones {
            let pose = match b % 3 {
                // Bone 0, 3, ...: identity/default scale, animated rotation + translation
                0 => {
                    let q = Quat::from_euler(
                        mulga::glam::EulerRot::XYZ,
                        libm::sinf(t * 2.1) * 0.6,
                        libm::cosf(t * 1.3) * 1.1,
                        libm::sinf(t * 0.7) * 0.4,
                    )
                    .normalize();
                    #[allow(clippy::cast_precision_loss)]
                    let tr = Vec3::new(
                        (b as f32) * 0.5 + libm::sinf(t * 3.0) * 0.25,
                        1.0 + libm::cosf(t * 2.0) * 0.15,
                        -0.25 * t,
                    );
                    Vqv::new(tr, q, Vec3::ONE)
                }
                // Bone 1, 4, ...: constant non-identity rotation (180-deg X-dominant!), default translation, animated scale
                1 => {
                    let q = Quat::from_xyzw(0.92, 0.22, -0.18, 0.270_555).normalize();
                    let sc = Vec3::new(
                        1.0 + 0.2 * libm::sinf(t * 2.5),
                        1.0 - 0.1 * libm::cosf(t * 1.5),
                        1.05,
                    );
                    Vqv::new(Vec3::ZERO, q, sc)
                }
                // Bone 2, 5, ...: pure default identity bone
                _ => Vqv::IDENTITY,
            };
            samples.push(pose);
        }
    }
    TrackArrayTransformf::from_vqvf(num_bones, num_samples, sample_rate, descs, samples)
        .expect("valid rig")
}

#[test]
fn test_all_5_rotation_formats_single_and_multi_segment_and_single_track_parity() {
    let formats = [
        RotationFormat8::QuatfFull,
        RotationFormat8::QuatfDropWFull,
        RotationFormat8::QuatfDropWVariable,
        RotationFormat8::QuatfDropLargestFull,
        RotationFormat8::QuatfDropLargestVariable,
    ];

    // 54 samples @ 30 Hz -> 4 segments (`16, 16, 11, 11`) exercising multi-segment 8-bit ranges
    let (nb, ns) = if cfg!(miri) {
        (3_usize, 8_usize)
    } else {
        (7_usize, 54_usize)
    };
    let rig = build_synthetic_rig(nb, ns, 30.0);

    for fmt in formats {
        let mut full_vec_len = 0_usize;
        for vec_fmt in [VectorFormat8::Vector3fFull, VectorFormat8::Vector3fVariable] {
            let settings = CompressionSettings {
                rotation_format: fmt,
                translation_format: vec_fmt,
                scale_format: vec_fmt,
                range_reduction: RangeReductionFlags8::ALL_TRACKS,
                ideal_num_samples_per_segment: if cfg!(miri) { 4 } else { 16 },
                max_num_samples_per_segment: if cfg!(miri) { 5 } else { 31 },
                ..CompressionSettings::default()
            };
            let (buf, stats) = compress_transform_tracks(&rig, &settings).expect("compress ok");
            assert!(
                stats.max_error < 0.002,
                "fmt={fmt:?} max_error={}",
                stats.max_error
            );
            if vec_fmt == VectorFormat8::Vector3fFull {
                full_vec_len = buf.len();
            } else if !cfg!(miri) && fmt == RotationFormat8::QuatfDropLargestVariable {
                assert!(
                    buf.len() + 300 < full_vec_len,
                    "variable segment range failed to shrink below raw f32 ({} vs {})",
                    buf.len(),
                    full_vec_len
                );
            }

            let view = buf.as_view().expect("valid view");
            assert_eq!(view.version(), CompressedTracksVersion16::V02_02_00);
            #[allow(clippy::cast_possible_truncation)]
            {
                assert_eq!(view.num_tracks(), nb as u32);
                assert_eq!(view.num_samples(), ns as u32);
            }

            let mut ctx = DecompressionContext::new();
            ctx.initialize(view);

            // Verify batch `decompress_tracks` == single-bone `decompress_track` at fractional times
            let steps: &[u32] = if cfg!(miri) {
                &[0, 5]
            } else {
                &[0, 7, 19, 35, 53]
            };
            for &step in steps {
                #[allow(clippy::cast_precision_loss)]
                let sample_time = (step as f32) * 0.031_25;
                ctx.seek(sample_time, SampleRoundingPolicy::None)
                    .expect("seek ok");
                let mut batch = vec![Vqv::IDENTITY; nb];
                let mut w_batch = SliceVqvWriter::new(&mut batch);
                ctx.decompress_tracks(&mut w_batch)
                    .expect("batch decompress");

                for bone in 0..view.num_tracks() {
                    let mut single_buf = vec![Vqv::IDENTITY; nb];
                    let mut w_single = SliceVqvWriter::new(&mut single_buf);
                    ctx.decompress_track(bone, &mut w_single)
                        .expect("single decompress");
                    let a = batch[bone as usize];
                    let b = single_buf[bone as usize];
                    assert!(a.acl_shell_error(b, 1.0) < 1.0e-6);
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_vqf_and_vqsf_track_types_and_mulga_hierarchy_skinning() {
    // 1. Vqf (6-DOF rigid)
    let descs = vec![
        TrackDescTransformf {
            output_index: 0,
            parent_index: INVALID_TRACK_INDEX,
            ..TrackDescTransformf::default()
        },
        TrackDescTransformf {
            output_index: 1,
            parent_index: 0,
            ..TrackDescTransformf::default()
        },
    ];
    let mut rigid_samples = Vec::new();
    let mut uniform_samples = Vec::new();
    let vq_ns: u16 = if cfg!(miri) { 4 } else { 24 };
    for s in 0..u32::from(vq_ns) {
        #[allow(clippy::cast_precision_loss)]
        let a = (s as f32) * 0.1;
        for b in 0..2_u32 {
            #[allow(clippy::cast_precision_loss)]
            let bf = b as f32;
            let q = Quat::from_rotation_z(a * (bf + 1.0)).normalize();
            let tr = Vec3::new(bf + a * 0.2, -a * 0.1, 0.5);
            rigid_samples.push(Vq::from_parts(tr.into(), q));
            uniform_samples.push(Vqs::from_parts(
                tr,
                q,
                1.0 + (0.15 + 0.1 * bf) * libm::sinf(a + bf),
            ));
        }
    }

    let arr_vq =
        TrackArrayTransformf::from_vqf(2, vq_ns as usize, 30.0, descs.clone(), &rigid_samples)
            .expect("vqf");
    let (buf_vq, _) =
        compress_transform_tracks(&arr_vq, &CompressionSettings::default()).expect("compress vqf");
    let view_vq = buf_vq.as_view().unwrap();
    assert_eq!(view_vq.track_type(), TrackType8::Vqf);
    assert!(!view_vq.has_scale());

    let mut ctx_vq = DecompressionContext::new();
    ctx_vq.initialize(view_vq);
    ctx_vq
        .seek(
            f32::from(vq_ns * 3 / 8) / 30.0,
            SampleRoundingPolicy::Nearest,
        )
        .unwrap();
    let mut out_vq = [Vq::IDENTITY; 2];
    let mut w_vq = SliceVqWriter::new(&mut out_vq);
    ctx_vq.decompress_tracks(&mut w_vq).unwrap();
    assert!(
        out_vq[0].acl_shell_error(
            rigid_samples[((vq_ns as usize * 3 / 8).min(vq_ns as usize - 1)) * 2],
            1.0
        ) < 1.0e-3
    );

    // 2. Vqsf (7-DOF uniform scale) + `mulga::Vqv::try_eval_hierarchy_to_mat4`
    let arr_vqs = TrackArrayTransformf::from_vqsf(2, vq_ns as usize, 30.0, descs, &uniform_samples)
        .expect("vqsf");
    let (buf_vqs, _) = compress_transform_tracks(&arr_vqs, &CompressionSettings::default())
        .expect("compress vqsf");
    let view_vqs = buf_vqs.as_view().unwrap();
    assert_eq!(view_vqs.track_type(), TrackType8::Vqsf);
    assert!(view_vqs.has_scale());

    let mut ctx_vqs = DecompressionContext::new();
    ctx_vqs.initialize(view_vqs);
    ctx_vqs
        .seek(f32::from(vq_ns / 2) / 30.0, SampleRoundingPolicy::Floor)
        .unwrap();
    let mut out_vqs = [Vqs::IDENTITY; 2];
    let mut w_vqs = SliceVqsWriter::new(&mut out_vqs);
    ctx_vqs.decompress_tracks(&mut w_vqs).unwrap();
    assert!(
        out_vqs[1].acl_shell_error(
            uniform_samples[((vq_ns as usize / 2).min(vq_ns as usize - 1)) * 2 + 1],
            1.0
        ) < 1.0e-3
    );

    // Evaluate skinning directly with `mulga`
    let mut local_poses = [Vqv::IDENTITY; 2];
    let mut pose_writer = SliceVqvWriter::new(&mut local_poses);
    ctx_vqs.decompress_tracks(&mut pose_writer).unwrap();
    let mut world_poses = [Vqv::IDENTITY; 2];
    let mut skin = [Mat4::IDENTITY; 2];
    Vqv::try_eval_hierarchy_to_mat4(&[0, 0], &local_poses, &mut world_poses, &mut skin, false)
        .expect("hierarchy skinning ok");
    assert!(skin[1].is_finite());

    // 3. Direct hierarchical ShellTransformMetric parent propagation check
    let h_descs = [
        TrackDescTransformf {
            output_index: 0,
            parent_index: INVALID_TRACK_INDEX,
            ..TrackDescTransformf::default()
        },
        TrackDescTransformf {
            output_index: 1,
            parent_index: 0,
            ..TrackDescTransformf::default()
        },
    ];
    let locals = [
        Vqv::new(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, Vec3::splat(2.0)),
        Vqv::new(Vec3::new(1.5, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
    ];
    let mut objs = [Vqv::IDENTITY; 2];
    gidgee::ShellTransformMetric::local_to_object_space(&locals, &h_descs, true, &mut objs);
    assert!((objs[1].translation.x - 13.0).abs() < 1.0e-5);
}

#[test]
fn test_keyframe_stripping_and_progressive_database_tier_hydration() {
    let _ = QualityTier::HighestImportance;
    // Linear ramp clip where interior keyframes are smoothly interpolable
    let descs = vec![TrackDescTransformf {
        output_index: 0,
        parent_index: INVALID_TRACK_INDEX,
        precision: 0.0005,
        shell_distance: 1.0,
        ..TrackDescTransformf::default()
    }];
    let mut samples = Vec::new();
    let strip_ns: u32 = if cfg!(miri) { 6 } else { 40 };
    for s in 0..strip_ns {
        #[allow(clippy::cast_precision_loss)]
        let u = (s as f32) / ((strip_ns - 1) as f32);
        let q = Quat::from_rotation_y(u * 0.8).normalize();
        let tr = Vec3::new(u * 4.0, u * -2.0, 1.0);
        samples.push(Vqv::new(tr, q, Vec3::ONE));
    }
    let arr = TrackArrayTransformf::from_vqvf(1, strip_ns as usize, 30.0, descs, samples.clone())
        .unwrap();

    // 1. Keyframe stripping shrinks payload while preserving interpolation accuracy
    let full_cfg = CompressionSettings::default();
    let strip_cfg = CompressionSettings {
        strip_keyframes: true,
        keyframe_stripping_threshold: 0.01,
        ..CompressionSettings::default()
    };
    let (buf_full, _) = compress_transform_tracks(&arr, &full_cfg).unwrap();
    let (buf_strip, stats_strip) = compress_transform_tracks(&arr, &strip_cfg).unwrap();
    assert!(buf_strip.len() < buf_full.len());
    assert!(stats_strip.max_error < 0.02);

    // 2. Database tier splitting (`0xac11db01`) + selective hydration (`tier0` only vs `tier0 + med + low`)
    let (buf_db_tracks, buf_db, _db_stats) =
        compress_transform_tracks_with_database(&arr, &full_cfg).unwrap();
    let tv = buf_db_tracks.as_view().unwrap();
    let dv_all = buf_db.as_view().unwrap();
    let dv_none = dv_all.with_active_tiers(false, false);

    for dv in [dv_none, dv_all] {
        let mut ctx = DecompressionContext::new();
        ctx.initialize_with_database(tv, dv).unwrap();
        let probe_frame = if cfg!(miri) { 2.0_f32 } else { 15.0_f32 };
        ctx.seek(probe_frame / 30.0, SampleRoundingPolicy::None)
            .unwrap();
        let mut out = [Vqv::IDENTITY; 1];
        let mut w = SliceVqvWriter::new(&mut out);
        ctx.decompress_tracks(&mut w).unwrap();
        assert!(out[0].rotation.is_finite());
        #[allow(clippy::cast_precision_loss)]
        let expected_x = probe_frame / ((strip_ns - 1) as f32) * 4.0;
        assert!((out[0].translation.x - expected_x).abs() < 0.15);
    }
}

#[test]
fn test_all_5_scalar_track_types_rounding_looping_and_corrupt_rejection() {
    for ttype in [
        TrackType8::Float1f,
        TrackType8::Float2f,
        TrackType8::Float3f,
        TrackType8::Float4f,
        TrackType8::Vector4f,
    ] {
        let comps = ttype.scalar_components();
        let nt = 3_usize;
        let ns = 15_usize;
        let descs: Vec<TrackDescScalarf> = (0..nt)
            .map(|i| {
                #[allow(clippy::cast_possible_truncation)]
                TrackDescScalarf {
                    output_index: i as u32,
                    precision: 1.0e-4,
                    ..TrackDescScalarf::default()
                }
            })
            .collect();
        let mut data = Vec::with_capacity(nt * ns * comps);
        for s in 0..ns {
            for t in 0..nt {
                for c in 0..comps {
                    #[allow(clippy::cast_precision_loss)]
                    let v = if t == 0 {
                        42.5 // constant track
                    } else {
                        libm::sinf((s as f32) * 0.25 + (t as f32) + (c as f32) * 0.5) * 5.0
                    };
                    data.push(v);
                }
            }
        }
        let arr = TrackArrayScalarf::new(ttype, nt, ns, 30.0, descs, data).unwrap();
        let settings = CompressionSettings {
            optimize_loops: true,
            ..CompressionSettings::default()
        };
        let (buf, stats) = compress_scalar_tracks(&arr, &settings).unwrap();
        assert!(stats.max_error <= 2.0e-4);

        // Corrupting 1 payload byte triggers HashMismatch
        let mut corrupted = buf.as_bytes().to_vec();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        assert!(matches!(
            CompressedTracksView::from_bytes(&corrupted, true),
            Err(GidgeeError::HashMismatch { .. })
        ));

        // PerTrack rounding + Wrap looping

        let view = buf.as_view().unwrap();
        let mut ctx = DecompressionContext::new();
        ctx.initialize(view);
        ctx.set_looping_policy(SampleLoopingPolicy::Wrap);
        ctx.seek(14.5 / 30.0, SampleRoundingPolicy::PerTrack)
            .unwrap();
        let mut out = vec![0.0_f32; nt * comps];
        let mut w = OddFloorWriter(&mut out);
        ctx.decompress_tracks(&mut w).unwrap();
        assert!((out[0] - 42.5).abs() < 1.0e-5);
    }
}

struct OddFloorWriter<'a>(&'a mut [f32]);

impl TrackWriter for OddFloorWriter<'_> {
    fn rounding_policy(&self, _seek: SampleRoundingPolicy, idx: u32) -> SampleRoundingPolicy {
        if idx % 2 == 1 {
            SampleRoundingPolicy::Floor
        } else {
            SampleRoundingPolicy::Ceil
        }
    }
    fn write_float1(&mut self, i: u32, v: f32) {
        self.0[i as usize] = v;
    }
    fn write_float2(&mut self, i: u32, v: [f32; 2]) {
        self.0[(i as usize) * 2..(i as usize) * 2 + 2].copy_from_slice(&v);
    }
    fn write_float3(&mut self, i: u32, v: [f32; 3]) {
        self.0[(i as usize) * 3..(i as usize) * 3 + 3].copy_from_slice(&v);
    }
    fn write_float4(&mut self, i: u32, v: [f32; 4]) {
        self.0[(i as usize) * 4..(i as usize) * 4 + 4].copy_from_slice(&v);
    }
    fn write_vector4(&mut self, i: u32, v: mulga::glam::Vec4) {
        self.0[(i as usize) * 4..(i as usize) * 4 + 4].copy_from_slice(&v.to_array());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 1 } else { 32 }))]
    #[test]
    fn prop_transform_compress_decompress_bounded_shell_error(
        num_bones in 1_usize..=5,
        num_samples in 2_usize..=25,
        phase in -3.0_f32..3.0_f32,
    ) {
        let mut descs = Vec::with_capacity(num_bones);
        for b in 0..num_bones {
            #[allow(clippy::cast_possible_truncation)]
            descs.push(TrackDescTransformf {
                output_index: b as u32,
                parent_index: if b == 0 { INVALID_TRACK_INDEX } else { (b - 1) as u32 },
                precision: 0.001,
                shell_distance: 1.0,
                ..TrackDescTransformf::default()
            });
        }
        let mut samples = Vec::with_capacity(num_bones * num_samples);
        for s in 0..num_samples {
            #[allow(clippy::cast_precision_loss)]
            let t = (s as f32) * 0.05 + phase;
            for b in 0..num_bones {
                #[allow(clippy::cast_precision_loss)]
                let bf = (b + 1) as f32;
                let q = Quat::from_axis_angle(Vec3::new(1.0, bf, -0.5).normalize(), t * 0.4).normalize();
                let tr = Vec3::new(t * 0.5, -bf * 0.2, 0.1 * t);
                let sc = Vec3::splat(1.0 + 0.05 * libm::sinf(t));
                samples.push(Vqv::new(tr, q, sc));
            }
        }
        let arr = TrackArrayTransformf::from_vqvf(num_bones, num_samples, 30.0, descs, samples).unwrap();
        let (buf, stats) = compress_transform_tracks(&arr, &CompressionSettings::default()).unwrap();
        prop_assert!(stats.max_error <= 0.0025, "max_error={}", stats.max_error);
        prop_assert!(buf.as_view().is_ok());
    }
}

#[test]
fn wrap_optimized_loop_duration_and_boundary_parity() {
    let num_bones = 4_usize;
    let num_samples = 61_usize;
    let sample_rate = 30.0_f32;
    let mut descs = Vec::with_capacity(num_bones);
    for b in 0..num_bones {
        #[allow(clippy::cast_possible_truncation)]
        descs.push(TrackDescTransformf {
            output_index: b as u32,
            parent_index: if b == 0 {
                INVALID_TRACK_INDEX
            } else {
                (b - 1) as u32
            },
            precision: 1.0e-4,
            shell_distance: 0.5,
            ..TrackDescTransformf::default()
        });
    }

    // Closed 2.0 s loop (sample 60 == sample 0): optimize_loops strips duplicate tail -> 60 samples, 2.0 s duration
    let mut closed = Vec::with_capacity(num_bones * num_samples);
    for s in 0..num_samples {
        #[allow(clippy::cast_precision_loss)]
        let phase = ((s % 60) as f32 / 60.0) * core::f32::consts::TAU;
        for b in 0..num_bones {
            #[allow(clippy::cast_precision_loss)]
            let bf = (b + 1) as f32;
            let q = Quat::from_rotation_y(0.35 * libm::sinf(phase + bf * 0.25));
            let tr = Vec3::new(0.1 * libm::cosf(phase), bf * 0.2, 0.05 * libm::sinf(phase));
            closed.push(Vqv::new(tr, q, Vec3::ONE));
        }
    }
    let closed_arr = TrackArrayTransformf::from_vqvf(
        num_bones,
        num_samples,
        sample_rate,
        descs.clone(),
        closed.clone(),
    )
    .unwrap();
    let settings = CompressionSettings {
        optimize_loops: true,
        ..CompressionSettings::default()
    };
    let (closed_buf, _) = compress_transform_tracks(&closed_arr, &settings).unwrap();
    let closed_view = closed_buf.as_view().unwrap();
    assert!(closed_view.is_wrap_optimized());
    assert_eq!(closed_view.num_samples(), 60);
    assert!((closed_view.duration() - 2.0).abs() < 1.0e-6);

    let mut ctx = DecompressionContext::new();
    ctx.initialize(closed_view);
    let mut out_end = vec![Vqv::IDENTITY; num_bones];
    ctx.seek(2.0, SampleRoundingPolicy::None).unwrap();
    ctx.decompress_tracks(&mut SliceVqvWriter::new(&mut out_end))
        .unwrap();
    for b in 0..num_bones {
        let diff =
            (Vec3::from(out_end[b].translation) - Vec3::from(closed[b].translation)).length();
        assert!(diff < 5.0e-4, "end-of-loop mismatch at bone {b}: {diff}");
    }

    // Non-closed 2.0 s clip with optimize_loops = true: must NOT set wrap flag or strip sample 60
    let mut open = closed;
    for b in 0..num_bones {
        open[(num_samples - 1) * num_bones + b].translation += glam::Vec3A::splat(0.25);
    }
    let open_arr =
        TrackArrayTransformf::from_vqvf(num_bones, num_samples, sample_rate, descs, open).unwrap();
    let (open_buf, _) = compress_transform_tracks(&open_arr, &settings).unwrap();
    let open_view = open_buf.as_view().unwrap();
    assert!(!open_view.is_wrap_optimized());
    assert_eq!(open_view.num_samples(), 61);
    assert!((open_view.duration() - 2.0).abs() < 1.0e-6);
}

#[test]
fn test_scalar_compression_precision_tiers_and_constant_detection() {
    let precisions = [0.0_f32, 1.0e-8_f32, 1.0e-5_f32, 1.0e-3_f32];
    let track_types = [
        TrackType8::Float1f,
        TrackType8::Float2f,
        TrackType8::Float3f,
        TrackType8::Float4f,
        TrackType8::Vector4f,
    ];
    let nt = 6_usize;
    let ns = if cfg!(miri) { 6_usize } else { 25_usize };

    for ttype in track_types {
        let comps = ttype.scalar_components();
        for precision in precisions {
            let descs: Vec<TrackDescScalarf> = (0..nt)
                .map(|i| {
                    #[allow(clippy::cast_possible_truncation)]
                    TrackDescScalarf {
                        output_index: i as u32,
                        precision,
                        ..TrackDescScalarf::default()
                    }
                })
                .collect();

            let mut data = Vec::with_capacity(nt * ns * comps);
            for s in 0..ns {
                #[allow(clippy::cast_precision_loss)]
                let sf = s as f32;
                let u = sf / 24.0_f32;
                for t in 0..nt {
                    for c in 0..comps {
                        #[allow(clippy::cast_precision_loss)]
                        let cf = c as f32;
                        let v = match t {
                            0 => 3.5_f32 + cf * 0.25_f32,
                            1 => 1.0_f32 + cf * 0.1_f32 + u * 5.0e-7_f32,
                            2 => -2.0_f32 + cf * 0.5_f32 + (u - 0.5_f32) * 2.0e-4_f32,
                            3 => libm::sinf(sf * 0.27_f32 + cf * 0.8_f32) * (1.5_f32 + cf),
                            4 => 1000.0_f32 * libm::cosf(sf * 0.19_f32 + cf) + 250.0_f32 * u,
                            _ => {
                                if c == 0 {
                                    7.25_f32
                                } else {
                                    libm::sinf(sf * 0.4_f32 + cf) * 3.0_f32
                                }
                            }
                        };
                        data.push(v);
                    }
                }
            }

            let arr = TrackArrayScalarf::new(ttype, nt, ns, 30.0, descs, data.clone())
                .expect("precision >= 0.0 must be accepted");
            let (buf, stats) =
                compress_scalar_tracks(&arr, &CompressionSettings::default()).unwrap();
            assert!(
                stats.max_error <= precision,
                "{ttype:?} prec={precision}: stats.max_error {} > {precision}",
                stats.max_error
            );

            let view = buf.as_view().unwrap();
            let mut ctx = DecompressionContext::new();
            ctx.initialize(view);
            let mut out = vec![0.0_f32; nt * comps];

            for s in 0..ns {
                #[allow(clippy::cast_precision_loss)]
                let sample_time = (s as f32) / 30.0_f32;
                ctx.seek(sample_time, SampleRoundingPolicy::None).unwrap();
                let mut w = SliceScalarWriter::new(&mut out);
                ctx.decompress_tracks(&mut w).unwrap();

                for t in 0..nt {
                    for c in 0..comps {
                        let orig = data[(s * nt + t) * comps + c];
                        let dec = out[t * comps + c];
                        let err = (dec - orig).abs();
                        assert!(
                            err <= precision,
                            "{ttype:?} prec={precision} s={s} t={t} c={c}: err={err} > {precision}"
                        );
                    }
                }
            }

            // Verify sample[0] is stored for constant tracks (`t == 2` at `precision = 1e-3`, where
            // `sample[0] = -2.0 - 1e-4` while `min` is the same, and `t == 1` with `u` increasing
            // from 0..1 -> sample[0] == 1.0 + cf*0.1).
            if precision >= 1.0e-3_f32 {
                ctx.seek(0.0, SampleRoundingPolicy::None).unwrap();
                let mut w = SliceScalarWriter::new(&mut out);
                ctx.decompress_tracks(&mut w).unwrap();
                assert_eq!(out[comps].to_bits(), data[comps].to_bits());
                assert_eq!(out[2 * comps].to_bits(), data[2 * comps].to_bits());
            }
        }
    }
}
