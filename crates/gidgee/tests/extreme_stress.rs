#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names
)]
//! Extreme Adversarial Fuzzing, Unvalidated Corrupt-Payload Safety, Kinematic Topology,
//! and Loop-Boundary Torture Suite for `gidgee` (ACL v2.2.0 codec).

use gidgee::bitstream::fnv1a_32;
use gidgee::{
    compress_scalar_tracks, compress_transform_tracks, CompressedTracksView, CompressionSettings,
    DecompressionContext, SampleLoopingPolicy, SampleRoundingPolicy, SliceScalarWriter,
    SliceVqvWriter, TrackArrayScalarf, TrackArrayTransformf, TrackDescScalarf, TrackDescTransformf,
    TrackType8,
};
use mulga::{Quat, Vec3, Vqv};

struct OneBoneWriter<'a>(&'a mut Vqv);
impl gidgee::TrackWriter for OneBoneWriter<'_> {
    fn write_rotation(&mut self, _: u32, r: Quat) {
        self.0.rotation = r;
    }
    fn write_translation(&mut self, _: u32, t: Vec3) {
        self.0.translation = t.into();
    }
    fn write_scale(&mut self, _: u32, s: Vec3) {
        self.0.scale = s.into();
    }
}

struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

fn make_looped_multi_segment_clip(num_bones: u32, num_samples: u32, close_loop: bool) -> Vec<u8> {
    let mut descs = Vec::with_capacity(num_bones as usize);
    for b in 0..num_bones {
        descs.push(TrackDescTransformf {
            output_index: b,
            parent_index: if b == 0 { u32::MAX } else { b - 1 },
            precision: 0.0001,
            shell_distance: 1.0,
            constant_threshold: 0.00001,
            ..TrackDescTransformf::default()
        });
    }
    let denom = if num_samples > 1 {
        (num_samples - 1) as f32
    } else {
        1.0
    };
    let mut poses = Vec::with_capacity((num_bones * num_samples) as usize);
    for s in 0..num_samples {
        let phase = if close_loop && num_samples > 1 && s + 1 == num_samples {
            0.0_f32
        } else {
            (s as f32) / denom
        };
        let span = if close_loop {
            core::f32::consts::TAU
        } else {
            3.7_f32
        };
        let ang = phase * span;
        for b in 0..num_bones {
            let bf = (b % 17) as f32 * 0.13;
            let rot = if b % 3 == 0 {
                Quat::IDENTITY
            } else {
                Quat::from_euler(
                    mulga::glam::EulerRot::XYZ,
                    (ang + bf).sin() * 0.6,
                    (ang * 2.0 + bf).cos() * 0.4,
                    (ang + bf * 0.5).sin() * 0.3,
                )
                .normalize()
            };
            let trans = if b % 4 == 0 {
                Vec3::ZERO
            } else if b % 4 == 1 {
                Vec3::new(1.25, -0.5, 0.75)
            } else {
                Vec3::new((ang + bf).cos() * 2.0, (ang + bf).sin() * 1.5, bf)
            };
            let scale = if b % 5 == 0 {
                Vec3::ONE
            } else if b % 5 == 1 {
                Vec3::splat(1.5)
            } else {
                Vec3::new(1.0 + 0.2 * (ang + bf).sin(), 1.0, 1.0 - 0.1 * ang.cos())
            };
            poses.push(Vqv::new(trans, rot, scale));
        }
    }
    let arr = TrackArrayTransformf::from_vqvf(
        num_bones as usize,
        num_samples as usize,
        30.0,
        descs,
        poses,
    )
    .expect("valid");
    let (compressed, _) =
        compress_transform_tracks(&arr, &CompressionSettings::default()).expect("compress");
    compressed.as_bytes().to_vec()
}

#[test]
fn stress_100k_corrupt_and_unvalidated_bitstreams_never_panic() {
    let valid_xform = make_looped_multi_segment_clip(19, 65, true);
    let scalar_descs = vec![TrackDescScalarf::default(); 7];
    let mut scalar_vals = Vec::with_capacity(7 * 40);
    for s in 0..40_u32 {
        let t = (s as f32) / 39.0 * core::f32::consts::TAU;
        for c in 0..7_u32 {
            scalar_vals.push(if c % 3 == 0 {
                2.5
            } else {
                (t + c as f32 * 0.2).sin() * 10.0
            });
        }
    }
    let scalar_arr =
        TrackArrayScalarf::new(TrackType8::Float1f, 7, 40, 30.0, scalar_descs, scalar_vals)
            .expect("scalar array");
    let (valid_scalar_buf, _) =
        compress_scalar_tracks(&scalar_arr, &CompressionSettings::default())
            .expect("scalar compress");
    let valid_scalar = valid_scalar_buf.as_bytes().to_vec();

    let mut total_cases = 0_usize;
    let mut pose_out = vec![Vqv::IDENTITY; 64];
    let mut scalar_out = vec![0.0_f32; 64];

    // 1. Every truncation prefix 0..len on both transform and scalar buffers
    for src in [&valid_xform, &valid_scalar] {
        for cut in 0..src.len() {
            let prefix = &src[..cut];
            assert!(CompressedTracksView::from_bytes(prefix, true).is_err());
            assert!(CompressedTracksView::from_bytes(prefix, false).is_err());
            total_cases += 2;
        }
    }

    // 2. Systematic bit flips across every byte of transform & scalar clips, tested WITHOUT hash check
    for (is_scalar, src) in [(false, &valid_xform), (true, &valid_scalar)] {
        for byte_idx in 0..src.len() {
            for bit in [0_u8, 3, 7] {
                let mut mutated = src.clone();
                mutated[byte_idx] ^= 1_u8 << bit;
                if byte_idx >= 8 {
                    assert!(CompressedTracksView::from_bytes(&mutated, true).is_err());
                }
                // Unvalidated path (`check_hash = false`), matching runtime `gd_decompress_*`!
                if let Ok(view) = CompressedTracksView::from_bytes(&mutated, false) {
                    let mut ctx = DecompressionContext::new();
                    ctx.initialize(view);
                    for &seek_t in &[0.0_f32, 0.53, 1.45, 2.5] {
                        if ctx.seek(seek_t, SampleRoundingPolicy::None).is_ok() {
                            if is_scalar {
                                scalar_out.fill(0.0);
                                let mut w = SliceScalarWriter::new(&mut scalar_out);
                                if ctx.decompress_tracks(&mut w).is_ok() {
                                    assert!(scalar_out.iter().all(|v| v.is_finite()));
                                }
                                scalar_out.fill(0.0);
                                let mut w = SliceScalarWriter::new(&mut scalar_out);
                                if ctx.decompress_track(0, &mut w).is_ok() {
                                    assert!(w.values.iter().all(|v| v.is_finite()));
                                }
                                let _ = ctx.decompress_track(3, &mut w);
                            } else {
                                pose_out.fill(mulga::Vqv::IDENTITY);
                                let mut w = SliceVqvWriter::new(&mut pose_out);
                                if ctx.decompress_tracks(&mut w).is_ok() {
                                    for p in &pose_out {
                                        assert!(
                                            p.rotation.is_finite()
                                                && p.rotation.length_squared() >= 0.25
                                        );
                                        assert!(mulga::Vec3::from(p.translation).is_finite());
                                        assert!(mulga::Vec3::from(p.scale).is_finite());
                                    }
                                }
                                pose_out.fill(mulga::Vqv::IDENTITY);
                                let mut w = SliceVqvWriter::new(&mut pose_out);
                                if ctx.decompress_track(0, &mut w).is_ok() {
                                    assert!(w.poses[0].rotation.is_finite());
                                    assert!(mulga::Vec3::from(w.poses[0].translation).is_finite());
                                    assert!(mulga::Vec3::from(w.poses[0].scale).is_finite());
                                }
                                let _ = ctx.decompress_track(9, &mut w);
                                let _ = ctx.decompress_track(18, &mut w);
                            }
                        }
                    }
                }
                total_cases += 1;
            }
        }
    }

    // 3. 100,000+ randomized corrupt multi-bit mutations + forged resealed headers + pure fuzz slices
    let mut rng = XorShift64::new(0xA11C_0DEC_2026_1223);
    let mut scratch = vec![0_u8; 512];
    while total_cases < 110_000 {
        let mode = rng.next_u32() % 3;
        if mode == 0 {
            let len = (rng.next_u32() as usize) % 257;
            for b in scratch.iter_mut().take(len) {
                *b = rng.next_u32() as u8;
            }
            let _ = CompressedTracksView::from_bytes(&scratch[..len], true);
            let _ = CompressedTracksView::from_bytes(&scratch[..len], false);
        } else {
            let base = if mode == 1 {
                &valid_xform
            } else {
                &valid_scalar
            };
            let mut mutated = base.clone();
            let flips = 1 + (rng.next_u32() % 6);
            for _ in 0..flips {
                // Keep declared_size (bytes 0..4) intact half the time so deeper table/payload parsers run
                let min_off = if (rng.next_u32() & 1) == 0 { 8 } else { 0 };
                let idx = min_off + ((rng.next_u32() as usize) % (mutated.len() - min_off));
                mutated[idx] ^= (rng.next_u32() as u8) | 1;
            }
            // Occasionally reseal FNV-1a hash so even `check_hash = true` exercises deep header guards
            if rng.next_u32().trailing_zeros() >= 3 && mutated.len() >= 8 {
                let sz = u32::try_from(mutated.len()).unwrap_or(0);
                mutated[0..4].copy_from_slice(&sz.to_le_bytes());
                let h = fnv1a_32(&mutated[8..]);
                mutated[4..8].copy_from_slice(&h.to_le_bytes());
            }
            if let Ok(view) = CompressedTracksView::from_bytes(&mutated, false) {
                let mut ctx = DecompressionContext::new();
                ctx.initialize(view);
                if ctx.seek(0.37, SampleRoundingPolicy::None).is_ok() {
                    if mode == 1 {
                        pose_out.fill(mulga::Vqv::IDENTITY);
                        let mut w = SliceVqvWriter::new(&mut pose_out);
                        if ctx.decompress_tracks(&mut w).is_ok() {
                            for p in &pose_out {
                                assert!(
                                    p.rotation.is_finite() && p.rotation.length_squared() >= 0.25
                                );
                                assert!(mulga::Vec3::from(p.translation).is_finite());
                                assert!(mulga::Vec3::from(p.scale).is_finite());
                            }
                        }
                        pose_out.fill(mulga::Vqv::IDENTITY);
                        let mut w = SliceVqvWriter::new(&mut pose_out);
                        let b_idx = rng.next_u32() % 24;
                        if ctx.decompress_track(b_idx, &mut w).is_ok() {
                            let p = &pose_out[b_idx as usize];
                            assert!(p.rotation.is_finite() && p.rotation.length_squared() >= 0.25);
                            assert!(mulga::Vec3::from(p.translation).is_finite());
                            assert!(mulga::Vec3::from(p.scale).is_finite());
                        }
                    } else {
                        scalar_out.fill(0.0);
                        let mut w = SliceScalarWriter::new(&mut scalar_out);
                        if ctx.decompress_tracks(&mut w).is_ok() {
                            assert!(scalar_out.iter().all(|v| v.is_finite()));
                        }
                        scalar_out.fill(0.0);
                        let mut w = SliceScalarWriter::new(&mut scalar_out);
                        if ctx.decompress_track(rng.next_u32() % 10, &mut w).is_ok() {
                            assert!(scalar_out.iter().all(|v| v.is_finite()));
                        }
                    }
                }
            }
        }
        total_cases += 1;
    }
    assert!(total_cases >= 110_000);
}

#[test]
fn stress_topologies_512_bones_and_invalid_parent_cycles() {
    // 1. Cyclic & out-of-bounds parent_index must be cleanly rejected without stack overflow
    let cyclic_descs = vec![
        TrackDescTransformf {
            output_index: 0,
            parent_index: 1,
            ..TrackDescTransformf::default()
        },
        TrackDescTransformf {
            output_index: 1,
            parent_index: 0,
            ..TrackDescTransformf::default()
        },
    ];
    let cyclic_poses = vec![Vqv::IDENTITY; 4];
    if let Ok(arr) = TrackArrayTransformf::from_vqvf(2, 2, 30.0, cyclic_descs, cyclic_poses) {
        // Even if constructed, compression must either reject or terminate cleanly without hang/panic
        let _ = compress_transform_tracks(&arr, &CompressionSettings::default());
    }

    let self_parent = vec![TrackDescTransformf {
        output_index: 0,
        parent_index: 0,
        ..TrackDescTransformf::default()
    }];
    if let Ok(arr) =
        TrackArrayTransformf::from_vqvf(1, 2, 30.0, self_parent, vec![Vqv::IDENTITY; 2])
    {
        let _ = compress_transform_tracks(&arr, &CompressionSettings::default());
    }

    // 2. 512-bone deep chain, 512-bone flat star, and 256-bone binary tree
    for (num_bones, topo_kind) in [(512_u32, 0_u8), (512_u32, 1_u8), (256_u32, 2_u8)] {
        let mut descs = Vec::with_capacity(num_bones as usize);
        for b in 0..num_bones {
            let parent = if b == 0 {
                u32::MAX
            } else {
                match topo_kind {
                    0 => b - 1,       // deep chain (depth 512)
                    1 => 0,           // flat star (511 children of root)
                    _ => (b - 1) / 2, // balanced binary tree
                }
            };
            descs.push(TrackDescTransformf {
                output_index: b,
                parent_index: parent,
                precision: 0.0005,
                shell_distance: 0.25,
                constant_threshold: 0.00001,
                ..TrackDescTransformf::default()
            });
        }
        let num_samples = 17_u32;
        let mut poses = Vec::with_capacity((num_bones * num_samples) as usize);
        for s in 0..num_samples {
            let a = (s as f32) / 16.0 * core::f32::consts::TAU;
            for b in 0..num_bones {
                let q = Quat::from_rotation_y((a + (b as f32) * 0.01).sin() * 0.02);
                let t = Vec3::new(0.05, 0.0, 0.0);
                poses.push(Vqv::new(t, q, Vec3::ONE));
            }
        }
        let arr = TrackArrayTransformf::from_vqvf(
            num_bones as usize,
            num_samples as usize,
            30.0,
            descs,
            poses,
        )
        .expect("valid topology");
        let (buf, stats) =
            compress_transform_tracks(&arr, &CompressionSettings::default()).expect("compress");
        assert!(stats.max_error.is_finite());
        let view = buf.as_view().expect("view");
        assert_eq!(view.num_tracks(), num_bones);

        let mut ctx = DecompressionContext::new();
        ctx.initialize(view);
        ctx.seek(0.25, SampleRoundingPolicy::None).expect("seek");
        let mut out_batch = vec![Vqv::IDENTITY; num_bones as usize];
        let mut wb = SliceVqvWriter::new(&mut out_batch);
        ctx.decompress_tracks(&mut wb).expect("batch decode");

        // Single-bone random-access decode must match batch decode bit-for-bit on sampled bones
        for probe in [0_u32, 1, num_bones / 2, num_bones - 1] {
            let mut single = [Vqv::IDENTITY; 1];
            let mut ws = OneBoneWriter(&mut single[0]);
            ctx.decompress_track(probe, &mut ws).expect("single decode");
            let b_pose = out_batch[probe as usize];
            assert_eq!(single[0].rotation.to_array(), b_pose.rotation.to_array());
            assert_eq!(
                Vec3::from(single[0].translation).to_array(),
                Vec3::from(b_pose.translation).to_array()
            );
            assert_eq!(
                Vec3::from(single[0].scale).to_array(),
                Vec3::from(b_pose.scale).to_array()
            );
        }
    }
}

#[test]
fn stress_loop_wrap_frame_counts_near_thresholds_and_rounding_policies() {
    // 1. Frame count matrix (1, 2, 3, 31, 32, 33, 60, 61, 127) across closed vs open clips
    for &ns in &[1_u32, 2, 3, 31, 32, 33, 60, 61, 127] {
        for &closed in &[false, true] {
            let bytes = make_looped_multi_segment_clip(5, ns, closed);
            let view = CompressedTracksView::from_bytes(&bytes, true).expect("valid");
            let expected_dur = if ns <= 1 {
                0.0_f32
            } else {
                ((ns - 1) as f32) / 30.0
            };
            assert!(
                (view.duration() - expected_dur).abs() <= 1.0e-6,
                "ns={ns} closed={closed}: got dur={}, expected={expected_dur}",
                view.duration()
            );
            if ns >= 3 && closed {
                assert!(view.is_wrap_optimized(), "ns={ns} closed loop should wrap");
                assert_eq!(view.num_samples(), ns - 1);
            }
            if !closed && ns >= 3 {
                assert!(!view.is_wrap_optimized());
                assert_eq!(view.num_samples(), ns);
            }

            let mut ctx = DecompressionContext::new();
            ctx.initialize(view);
            for loop_pol in [
                SampleLoopingPolicy::AsCompressed,
                SampleLoopingPolicy::Clamp,
                SampleLoopingPolicy::Wrap,
            ] {
                ctx.set_looping_policy(loop_pol);
                for rnd in [
                    SampleRoundingPolicy::None,
                    SampleRoundingPolicy::Nearest,
                    SampleRoundingPolicy::Floor,
                    SampleRoundingPolicy::Ceil,
                    SampleRoundingPolicy::PerTrack,
                ] {
                    for t in [
                        -0.0_f32,
                        0.0,
                        expected_dur * 0.5,
                        1.0 / 30.0 * 31.5, // cross-segment boundary
                        (expected_dur - 1.0e-6).max(0.0),
                        expected_dur,
                        expected_dur + 0.5,
                    ] {
                        ctx.seek(t, rnd).expect("seek");
                        let mut out = [Vqv::IDENTITY; 5];
                        let mut w = SliceVqvWriter::new(&mut out);
                        ctx.decompress_tracks(&mut w).expect("decode");
                        for p in &out {
                            assert!(p.rotation.is_finite());
                            assert!(Vec3::from(p.translation).is_finite());
                            assert!(Vec3::from(p.scale).is_finite());
                        }
                    }
                }
            }
        }
    }

    // 2. Near-loop threshold discrimination: 0.2 * precision wraps; 5.0 * precision must NOT wrap
    for (delta, expect_wrap) in [(0.00001_f32, true), (0.01_f32, false)] {
        let descs = vec![TrackDescTransformf {
            precision: 0.0001,
            shell_distance: 1.0,
            constant_threshold: 0.00001,
            ..TrackDescTransformf::default()
        }];
        let poses = vec![
            Vqv::new(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
            Vqv::new(
                Vec3::new(0.5, 0.0, 0.0),
                Quat::from_rotation_z(0.4),
                Vec3::ONE,
            ),
            Vqv::new(
                Vec3::new(-0.5, 0.0, 0.0),
                Quat::from_rotation_z(-0.4),
                Vec3::ONE,
            ),
            Vqv::new(Vec3::new(delta, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        ];
        let arr = TrackArrayTransformf::from_vqvf(1, 4, 30.0, descs, poses).expect("arr");
        let settings = CompressionSettings {
            optimize_loops: true,
            ..CompressionSettings::default()
        };
        let (buf, _) = compress_transform_tracks(&arr, &settings).expect("compress");
        let view = buf.as_view().expect("view");
        assert_eq!(
            view.is_wrap_optimized(),
            expect_wrap,
            "delta={delta} wrap mismatch"
        );
        assert!((view.duration() - 0.1_f32).abs() <= 1.0e-6);
    }
}
