//! `gidgee` — Safe, `#![no_std]` real-time animation compression crate built on [`mulga`],
//! providing 1:1 binary (`0xac11ac11` / `version = 13`) and behavioral parity with
//! upstream C++ [`nfrechette/acl`](https://github.com/nfrechette/acl) v2.2.0.
//!
//! ## Quick Start
//!
//! ```
//! # #[cfg(feature = "alloc")]
//! # {
//! use gidgee::mulga::{Quat, Vec3, Vqv};
//! use gidgee::prelude::*;
//!
//! let descs = vec![TrackDescTransformf::default()];
//! let samples = vec![
//!     Vqv::new(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
//!     Vqv::new(Vec3::new(0.0, 1.0, 0.0), Quat::from_rotation_y(0.5), Vec3::ONE),
//! ];
//! let tracks = TrackArrayTransformf::from_vqvf(1, 2, 30.0, descs, samples).unwrap();
//! let (compressed, _stats) =
//!     compress_transform_tracks(&tracks, &CompressionSettings::default()).unwrap();
//!
//! let mut ctx = DecompressionContext::new();
//! ctx.initialize(compressed.as_view().unwrap());
//! ctx.seek(0.0, SampleRoundingPolicy::None).unwrap();
//!
//! let mut pose = [Vqv::IDENTITY];
//! ctx.decompress_tracks(&mut SliceVqvWriter::new(&mut pose)).unwrap();
//! assert!(pose[0].acl_shell_error(Vqv::IDENTITY, 1.0) < 1e-3);
//! # }
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, clippy::pedantic)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

pub(crate) mod private {
    pub trait Sealed {}
    impl Sealed for mulga::Vqv {}
    impl Sealed for mulga::Vqs {}
    impl Sealed for mulga::Vq {}
}

pub use mulga;

pub mod bitstream;
pub use bitstream::safe_unit_quat;
#[cfg(feature = "alloc")]
pub mod compress;
pub mod decompress;
pub mod types;

#[cfg(feature = "alloc")]
pub mod track_array;

#[cfg(any(kani, test))]
mod kani_proofs;

#[cfg(feature = "alloc")]
pub use compress::{
    compress_scalar_tracks, compress_transform_tracks, compress_transform_tracks_with_database,
    CompressedDatabaseBuf, CompressedTracksBuf,
};
pub use decompress::{
    CompressedDatabaseView, CompressedTracksView, DecompressionContext, SliceScalarWriter,
    SliceVqWriter, SliceVqsWriter, SliceVqvWriter, TrackWriter,
};
#[cfg(feature = "alloc")]
pub use track_array::{
    CompressionSettings, ShellTransformMetric, TrackArrayScalarf, TrackArrayTransformf,
    TrackDescScalarf, TrackDescTransformf,
};
pub use types::{
    AlgorithmType8, AnimationTrackType8, BufferTag32, CompressedTracksVersion16, CompressionLevel8,
    GidgeeError, OutputStats, QualityTier, RangeReductionFlags8, RotationFormat8,
    SampleLoopingPolicy, SampleRoundingPolicy, ScalarFormat8, TrackCategory8, TrackType8,
    VectorFormat8, DROPPED_COMPONENT_FLOAT_BIT, INVALID_TRACK_INDEX,
};

/// Sealed extension trait providing direct ACL 3-axis virtual-shell error evaluation on
/// `mulga` transform types (`Vqv`, `Vqs`, and `Vq`).
pub trait TransformPoseExt: Copy + private::Sealed {
    /// Computes the maximum Euclidean distance across virtual shell vertices at `shell_distance`.
    #[must_use]
    fn acl_shell_error(self, other: Self, shell_distance: f32) -> f32;
}

impl TransformPoseExt for mulga::Vqv {
    #[inline]
    fn acl_shell_error(self, other: Self, shell_distance: f32) -> f32 {
        let d = shell_distance.max(1.0e-6);
        let px = glam::Vec3::new(d, 0.0, 0.0);
        let py = glam::Vec3::new(0.0, d, 0.0);
        let pz = glam::Vec3::new(0.0, 0.0, d);
        let ex = self
            .transform_point3(px)
            .distance_squared(other.transform_point3(px));
        let ey = self
            .transform_point3(py)
            .distance_squared(other.transform_point3(py));
        let ez = self
            .transform_point3(pz)
            .distance_squared(other.transform_point3(pz));
        libm::sqrtf(ex.max(ey).max(ez))
    }
}

impl TransformPoseExt for mulga::Vqs {
    #[inline]
    fn acl_shell_error(self, other: Self, shell_distance: f32) -> f32 {
        let d = shell_distance.max(1.0e-6);
        let px = glam::Vec3::new(d, 0.0, 0.0);
        let py = glam::Vec3::new(0.0, d, 0.0);
        let pz = glam::Vec3::new(0.0, 0.0, d);
        let ex = self
            .transform_point3(px)
            .distance_squared(other.transform_point3(px));
        let ey = self
            .transform_point3(py)
            .distance_squared(other.transform_point3(py));
        let ez = self
            .transform_point3(pz)
            .distance_squared(other.transform_point3(pz));
        libm::sqrtf(ex.max(ey).max(ez))
    }
}

impl TransformPoseExt for mulga::Vq {
    #[inline]
    fn acl_shell_error(self, other: Self, shell_distance: f32) -> f32 {
        let d = shell_distance.max(1.0e-6);
        let px = glam::Vec3A::new(d, 0.0, 0.0);
        let py = glam::Vec3A::new(0.0, d, 0.0);
        let ex = (self * px).distance_squared(other * px);
        let ey = (self * py).distance_squared(other * py);
        libm::sqrtf(ex.max(ey))
    }
}

/// Ergonomic prelude re-exporting core `gidgee` types and traits.
pub mod prelude {
    #[cfg(feature = "alloc")]
    pub use crate::compress::{
        compress_scalar_tracks, compress_transform_tracks, compress_transform_tracks_with_database,
        CompressedDatabaseBuf, CompressedTracksBuf,
    };
    pub use crate::decompress::{
        CompressedDatabaseView, CompressedTracksView, DecompressionContext, SliceScalarWriter,
        SliceVqWriter, SliceVqsWriter, SliceVqvWriter, TrackWriter,
    };
    #[cfg(feature = "alloc")]
    pub use crate::track_array::{
        CompressionSettings, ShellTransformMetric, TrackArrayScalarf, TrackArrayTransformf,
        TrackDescScalarf, TrackDescTransformf,
    };
    pub use crate::types::{
        CompressionLevel8, GidgeeError, OutputStats, RotationFormat8, SampleLoopingPolicy,
        SampleRoundingPolicy, ScalarFormat8, TrackType8, VectorFormat8, INVALID_TRACK_INDEX,
    };
    pub use crate::TransformPoseExt;
}
