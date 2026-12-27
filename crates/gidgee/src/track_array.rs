//! Authoring track descriptions, transform and scalar track arrays, compression settings,
//! and hierarchical world-space shell-point error metrics built directly on `mulga`.

use alloc::vec;
use alloc::vec::Vec;
use glam::{Quat, Vec3};
use mulga::{Vq, Vqs, Vqv};

use crate::types::{
    CompressionLevel8, GidgeeError, RangeReductionFlags8, RotationFormat8, ScalarFormat8,
    TrackType8, VectorFormat8, INVALID_TRACK_INDEX,
};

/// Per-bone transform track metadata and error tolerances (`acl::track_desc_transformf`).
#[must_use]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrackDescTransformf {
    /// Remapped output pose slot (`0..num_tracks`).
    pub output_index: u32,
    /// Topological parent bone index (`INVALID_TRACK_INDEX` for root bones; must be `< bone_index`).
    pub parent_index: u32,
    /// Target world-space shell error tolerance in scene units (`0.0001` default, e.g. `0.01 cm`).
    pub precision: f32,
    /// Virtual rigid shell radius around the bone origin in scene units (`1.0` default, e.g. `1.0 m` / `100 cm`).
    pub shell_distance: f32,
    /// Threshold below which a sub-track is treated as constant across the clip (`1e-5` default).
    pub constant_threshold: f32,
    /// Default bind/identity transform used for default sub-track stripping (`Vqv::IDENTITY` default).
    pub default_value: Vqv,
}

impl Default for TrackDescTransformf {
    #[inline]
    fn default() -> Self {
        Self {
            output_index: 0,
            parent_index: INVALID_TRACK_INDEX,
            precision: 0.0001,
            shell_distance: 1.0,
            constant_threshold: 1.0e-5,
            default_value: Vqv::IDENTITY,
        }
    }
}

/// Per-track scalar metadata (`acl::track_desc_scalarf`).
#[must_use]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrackDescScalarf {
    /// Remapped output track slot (`0..num_tracks`).
    pub output_index: u32,
    /// Maximum allowed absolute lane error (`0.00001` default).
    pub precision: f32,
    /// Constant-detection span threshold (`1e-6` default).
    pub constant_threshold: f32,
}

impl Default for TrackDescScalarf {
    #[inline]
    fn default() -> Self {
        Self {
            output_index: 0,
            precision: 1.0e-5,
            constant_threshold: 1.0e-6,
        }
    }
}

/// Uniformly sampled 3D transform track list (`acl::track_array_vqvf` / `vqf` / `vqsf`)
/// backed by `mulga::Vqv`.
#[must_use]
#[derive(Clone, Debug)]
pub struct TrackArrayTransformf {
    track_type: TrackType8,
    num_tracks: usize,
    num_samples: usize,
    sample_rate: f32,
    descs: Vec<TrackDescTransformf>,
    /// Sample-major storage: `samples[sample_idx * num_tracks + track_idx]`.
    samples: Vec<Vqv>,
}

impl TrackArrayTransformf {
    /// Constructs a validated `Vqvf` (`Qvvf`) transform track array from sample-major `Vqv` poses.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] if `sample_rate` is invalid, `samples.len() != num_tracks * num_samples`,
    /// `descs.len() != num_tracks`, or any `parent_index` is non-topological (`parent >= track`).
    pub fn from_vqvf(
        num_tracks: usize,
        num_samples: usize,
        sample_rate: f32,
        descs: Vec<TrackDescTransformf>,
        samples: Vec<Vqv>,
    ) -> Result<Self, GidgeeError> {
        Self::build(
            TrackType8::Vqvf,
            num_tracks,
            num_samples,
            sample_rate,
            descs,
            samples,
        )
    }

    /// Constructs a validated 6-DOF rigid `Vqf` track array from sample-major `mulga::Vq` poses.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] on dimension, sample-rate, or parent-topology violations.
    pub fn from_vqf(
        num_tracks: usize,
        num_samples: usize,
        sample_rate: f32,
        descs: Vec<TrackDescTransformf>,
        samples: &[Vq],
    ) -> Result<Self, GidgeeError> {
        let converted = samples
            .iter()
            .map(|vq| Vqv::from_parts_a(vq.translation, vq.rotation, glam::Vec3A::ZERO))
            .collect();
        Self::build(
            TrackType8::Vqf,
            num_tracks,
            num_samples,
            sample_rate,
            descs,
            converted,
        )
    }

    /// Constructs a validated 7-DOF similarity `Vqsf` track array from sample-major `mulga::Vqs` poses.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] on dimension, sample-rate, or parent-topology violations.
    pub fn from_vqsf(
        num_tracks: usize,
        num_samples: usize,
        sample_rate: f32,
        descs: Vec<TrackDescTransformf>,
        samples: &[Vqs],
    ) -> Result<Self, GidgeeError> {
        let converted = samples
            .iter()
            .map(|vqs| Vqv::new(vqs.translation(), vqs.rotation, Vec3::splat(vqs.scale())))
            .collect();
        Self::build(
            TrackType8::Vqsf,
            num_tracks,
            num_samples,
            sample_rate,
            descs,
            converted,
        )
    }

    fn build(
        track_type: TrackType8,
        num_tracks: usize,
        num_samples: usize,
        sample_rate: f32,
        mut descs: Vec<TrackDescTransformf>,
        mut samples: Vec<Vqv>,
    ) -> Result<Self, GidgeeError> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(GidgeeError::InvalidSampleRate);
        }
        if num_tracks > 0 && num_samples == 0 {
            return Err(GidgeeError::InvalidSampleCount);
        }
        if descs.len() != num_tracks {
            return Err(GidgeeError::InvalidTrackCount);
        }
        let expected = num_tracks
            .checked_mul(num_samples)
            .ok_or(GidgeeError::InvalidTrackCount)?;
        if samples.len() != expected {
            return Err(GidgeeError::InvalidTrackCount);
        }
        for (i, desc) in descs.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            if desc.parent_index != INVALID_TRACK_INDEX && (desc.parent_index as usize) >= i {
                return Err(GidgeeError::NonTopologicalParent {
                    track: i,
                    parent: desc.parent_index,
                });
            }
            desc.precision = if desc.precision.is_finite() && desc.precision > 0.0 {
                desc.precision.max(1.0e-7)
            } else {
                0.0001
            };
            desc.shell_distance = if desc.shell_distance.is_finite() && desc.shell_distance > 0.0 {
                desc.shell_distance.max(1.0e-4)
            } else {
                1.0
            };
            desc.constant_threshold =
                if desc.constant_threshold.is_finite() && desc.constant_threshold >= 0.0 {
                    desc.constant_threshold
                } else {
                    1.0e-5
                };
        }
        let def_scale = if track_type == TrackType8::Vqf {
            0.0_f32
        } else {
            1.0_f32
        };
        for p in &mut samples {
            p.rotation = crate::bitstream::safe_unit_quat(p.rotation);
            let tr = Vec3::from(p.translation);
            p.translation = glam::Vec3A::new(
                if tr.x.is_finite() { tr.x } else { 0.0 },
                if tr.y.is_finite() { tr.y } else { 0.0 },
                if tr.z.is_finite() { tr.z } else { 0.0 },
            );
            let sc = Vec3::from(p.scale);
            p.scale = glam::Vec3A::new(
                if sc.x.is_finite() { sc.x } else { def_scale },
                if sc.y.is_finite() { sc.y } else { def_scale },
                if sc.z.is_finite() { sc.z } else { def_scale },
            );
        }
        Ok(Self {
            track_type,
            num_tracks,
            num_samples,
            sample_rate,
            descs,
            samples,
        })
    }

    /// Returns the ACL transform [`TrackType8`] (`Vqvf`, `Vqf`, or `Vqsf`).
    #[inline]
    pub const fn track_type(&self) -> TrackType8 {
        self.track_type
    }

    /// Number of transform tracks (bones).
    #[must_use]
    #[inline]
    pub const fn num_tracks(&self) -> usize {
        self.num_tracks
    }

    /// Number of uniformly spaced samples per track.
    #[must_use]
    #[inline]
    pub const fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Sampling frequency in Hz.
    #[must_use]
    #[inline]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Clip duration in seconds (`(num_samples - 1) / sample_rate`).
    #[must_use]
    #[inline]
    pub fn duration(&self) -> f32 {
        if self.num_samples <= 1 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            {
                ((self.num_samples - 1) as f32) / self.sample_rate
            }
        }
    }

    /// Per-bone descriptions.
    #[must_use = "returns the per-bone track descriptions"]
    #[inline]
    pub fn descriptions(&self) -> &[TrackDescTransformf] {
        &self.descs
    }

    /// Returns the sample pose slice (`len == num_tracks`) at `sample_index`.
    #[must_use = "returns the pose slice for the requested sample"]
    #[inline]
    pub fn pose_at(&self, sample_index: usize) -> &[Vqv] {
        let start = sample_index * self.num_tracks;
        &self.samples[start..start + self.num_tracks]
    }
}

/// Uniformly sampled scalar track array (`Float1f`, `Float2f`, `Float3f`, `Float4f`, `Vector4f`).
#[must_use]
#[derive(Clone, Debug)]
pub struct TrackArrayScalarf {
    track_type: TrackType8,
    num_tracks: usize,
    num_samples: usize,
    sample_rate: f32,
    descs: Vec<TrackDescScalarf>,
    /// Sample-major flat storage: `data[(sample * num_tracks + track) * components + lane]`.
    data: Vec<f32>,
}

impl TrackArrayScalarf {
    /// Constructs a validated scalar track array.
    ///
    /// # Errors
    /// Returns [`GidgeeError`] if `track_type` is not scalar, `sample_rate` is invalid,
    /// or `data.len() != num_tracks * num_samples * track_type.scalar_components()`.
    pub fn new(
        track_type: TrackType8,
        num_tracks: usize,
        num_samples: usize,
        sample_rate: f32,
        mut descs: Vec<TrackDescScalarf>,
        mut data: Vec<f32>,
    ) -> Result<Self, GidgeeError> {
        let comps = track_type.scalar_components();
        if comps == 0 {
            return Err(GidgeeError::TrackTypeMismatch);
        }
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(GidgeeError::InvalidSampleRate);
        }
        if num_tracks > 0 && num_samples == 0 {
            return Err(GidgeeError::InvalidSampleCount);
        }
        if descs.len() != num_tracks {
            return Err(GidgeeError::InvalidTrackCount);
        }
        let expected = num_tracks
            .checked_mul(num_samples)
            .and_then(|v| v.checked_mul(comps))
            .ok_or(GidgeeError::InvalidTrackCount)?;
        if data.len() != expected {
            return Err(GidgeeError::InvalidTrackCount);
        }
        for d in &mut descs {
            d.precision = if d.precision.is_finite() && d.precision > 0.0 {
                d.precision.max(1.0e-7)
            } else {
                1.0e-5
            };
            d.constant_threshold =
                if d.constant_threshold.is_finite() && d.constant_threshold >= 0.0 {
                    d.constant_threshold
                } else {
                    1.0e-6
                };
        }
        for v in &mut data {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        Ok(Self {
            track_type,
            num_tracks,
            num_samples,
            sample_rate,
            descs,
            data,
        })
    }

    /// Scalar [`TrackType8`].
    #[inline]
    pub const fn track_type(&self) -> TrackType8 {
        self.track_type
    }

    /// Number of scalar tracks.
    #[must_use]
    #[inline]
    pub const fn num_tracks(&self) -> usize {
        self.num_tracks
    }

    /// Number of samples per track.
    #[must_use]
    #[inline]
    pub const fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Sampling frequency in Hz.
    #[must_use]
    #[inline]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Per-track descriptions.
    #[must_use = "returns the per-track scalar descriptions"]
    #[inline]
    pub fn descriptions(&self) -> &[TrackDescScalarf] {
        &self.descs
    }

    /// Returns the lane slice for `(sample_idx, track_idx)`.
    #[must_use]
    #[inline]
    pub fn sample_lanes(&self, sample_idx: usize, track_idx: usize) -> &[f32] {
        let comps = self.track_type.scalar_components();
        let base = (sample_idx * self.num_tracks + track_idx) * comps;
        &self.data[base..base + comps]
    }
}

/// Compression settings matching `acl::get_default_compression_settings()` in ACL v2.2.0.
#[must_use]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CompressionSettings {
    /// Effort level (`Automatic` default).
    pub level: CompressionLevel8,
    /// Rotation quantization format (`QuatfDropLargestVariable` default in ACL v2.2.0).
    pub rotation_format: RotationFormat8,
    /// Translation quantization format (`Vector3fVariable` default).
    pub translation_format: VectorFormat8,
    /// Scale quantization format (`Vector3fVariable` default).
    pub scale_format: VectorFormat8,
    /// Scalar quantization format (`ScalarfVariable` default).
    pub scalar_format: ScalarFormat8,
    /// Range reduction channels (`ALL_TRACKS` default).
    pub range_reduction: RangeReductionFlags8,
    /// Ideal number of keyframes per segment (`16` default).
    pub ideal_num_samples_per_segment: u32,
    /// Maximum number of keyframes per segment (`31` max so stripped `sample_indices` fits `u32`).
    pub max_num_samples_per_segment: u32,
    /// Optimize looping clips when first and last pose match (`true` default, matching `acl::get_default_compression_settings`).
    pub optimize_loops: bool,
    /// Strip interior keyframes whose linear interpolation stays below `keyframe_stripping_threshold`.
    pub strip_keyframes: bool,
    /// Maximum world-space shell error allowed when stripping an interior keyframe (`0.0` uses track precision).
    pub keyframe_stripping_threshold: f32,
}

impl Default for CompressionSettings {
    #[inline]
    fn default() -> Self {
        Self {
            level: CompressionLevel8::Automatic,
            rotation_format: RotationFormat8::QuatfDropLargestVariable,
            translation_format: VectorFormat8::Vector3fVariable,
            scale_format: VectorFormat8::Vector3fVariable,
            scalar_format: ScalarFormat8::ScalarfVariable,
            range_reduction: RangeReductionFlags8::ALL_TRACKS,
            ideal_num_samples_per_segment: 16,
            max_num_samples_per_segment: 31,
            optimize_loops: true,
            strip_keyframes: false,
            keyframe_stripping_threshold: 0.0,
        }
    }
}

/// Hierarchical 3-axis virtual-vertex shell error metric (`acl::vqvf_transform_error_metric`)
/// powered by `mulga::Vqv`.
#[must_use]
#[derive(Copy, Clone, Debug, Default)]
pub struct ShellTransformMetric;

impl ShellTransformMetric {
    /// Accumulates local-space bone poses into object-space poses using `mulga::Vqv`.
    #[inline]
    pub fn local_to_object_space(
        local_poses: &[Vqv],
        descs: &[TrackDescTransformf],
        has_scale: bool,
        out_object: &mut [Vqv],
    ) {
        for (i, (&local, desc)) in local_poses.iter().zip(descs.iter()).enumerate() {
            let norm_local = Vqv::from_parts_a(
                local.translation,
                mulga::QuatExt::normalize_deterministic(local.rotation),
                local.scale,
            );
            if desc.parent_index == INVALID_TRACK_INDEX {
                out_object[i] = norm_local;
            } else {
                let parent = out_object[desc.parent_index as usize];
                out_object[i] = if has_scale {
                    let combined = parent * norm_local;
                    Vqv::from_parts_a(
                        combined.translation,
                        mulga::QuatExt::normalize_deterministic(combined.rotation),
                        combined.scale,
                    )
                } else {
                    let rot = mulga::QuatExt::normalize_deterministic(
                        parent.rotation * norm_local.rotation,
                    );
                    let trans = Vec3::from(parent.translation)
                        + (parent.rotation * Vec3::from(norm_local.translation));
                    Vqv::new(trans, rot, Vec3::ONE)
                };
            }
        }
    }

    /// Computes the squared 3-axis virtual sphere-shell vertex error between `raw_obj` and `lossy_obj`.
    #[must_use]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub fn calculate_shell_error_sq(
        raw_obj: Vqv,
        lossy_obj: Vqv,
        shell_distance: f32,
        has_scale: bool,
    ) -> f32 {
        let d = shell_distance.max(1.0e-6);
        let m_raw = glam::Mat3A::from_quat(raw_obj.rotation);
        let m_los = glam::Mat3A::from_quat(lossy_obj.rotation);
        let dt = raw_obj.translation - lossy_obj.translation;
        if has_scale {
            let sr = raw_obj.scale * d;
            let sl = lossy_obj.scale * d;
            let dx = (m_raw.x_axis * sr.x - m_los.x_axis * sl.x) + dt;
            let dy = (m_raw.y_axis * sr.y - m_los.y_axis * sl.y) + dt;
            let dz = (m_raw.z_axis * sr.z - m_los.z_axis * sl.z) + dt;
            dx.length_squared()
                .max(dy.length_squared())
                .max(dz.length_squared())
        } else {
            let dx = (m_raw.x_axis - m_los.x_axis) * d + dt;
            let dy = (m_raw.y_axis - m_los.y_axis) * d + dt;
            dx.length_squared().max(dy.length_squared())
        }
    }

    /// Computes ACL's 3-axis virtual sphere-shell vertex error between `raw_obj` and `lossy_obj`.
    ///
    /// Transforms `(d, 0, 0)`, `(0, d, 0)`, and (when `has_scale` is `true`) `(0, 0, d)` by both
    /// transforms and returns the maximum Euclidean distance across the virtual vertices.
    #[must_use]
    #[inline]
    pub fn calculate_shell_error(
        raw_obj: Vqv,
        lossy_obj: Vqv,
        shell_distance: f32,
        has_scale: bool,
    ) -> f32 {
        let max_sq = Self::calculate_shell_error_sq(raw_obj, lossy_obj, shell_distance, has_scale);
        wide::f32x4::splat(max_sq).sqrt().to_array()[0]
    }

    /// Evaluates the maximum bone-chain shell error across all tracks for one pose pair.
    #[must_use]
    pub fn max_pose_shell_error(
        raw_local: &[Vqv],
        lossy_local: &[Vqv],
        descs: &[TrackDescTransformf],
        has_scale: bool,
    ) -> f32 {
        let n = descs.len();
        let mut raw_obj = vec![Vqv::IDENTITY; n];
        let mut lossy_obj = vec![Vqv::IDENTITY; n];
        Self::local_to_object_space(raw_local, descs, has_scale, &mut raw_obj);
        Self::local_to_object_space(lossy_local, descs, has_scale, &mut lossy_obj);
        let mut worst = 0.0_f32;
        for i in 0..n {
            let err = Self::calculate_shell_error(
                raw_obj[i],
                lossy_obj[i],
                descs[i].shell_distance,
                has_scale,
            );
            if err > worst {
                worst = err;
            }
        }
        worst
    }

    /// Returns an identity [`Vqv`] matching the clip's default scale convention (`1.0` for `Vqvf`/`Vqsf`, `0.0` for `Vqf`).
    #[inline]
    pub const fn default_pose_for_type(track_type: TrackType8) -> Vqv {
        match track_type {
            TrackType8::Vqf => {
                Vqv::from_parts_a(glam::Vec3A::ZERO, Quat::IDENTITY, glam::Vec3A::ZERO)
            }
            _ => Vqv::IDENTITY,
        }
    }
}
