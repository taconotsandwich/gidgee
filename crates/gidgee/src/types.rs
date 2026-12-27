//! Core enumerations, header tags, version numbers, and error types matching
//! upstream `nfrechette/acl` v2.2.0 (`compressed_tracks_version16::v02_02_00 = 13`).

use core::fmt;

/// Sentinel index indicating a root bone with no parent (`acl::k_invalid_track_index`).
pub const INVALID_TRACK_INDEX: u32 = 0xFFFF_FFFF;

/// Bit 30 mask used by `quatf_drop_largest_*` to pack the 2-bit dropped component
/// index into the `x` (bit 0) and `y` (bit 1) float32 lanes (`acl::k_dropped_component_float_bit`).
pub const DROPPED_COMPONENT_FLOAT_BIT: u32 = 1 << 30;

/// 32-bit magic buffer tags (`acl::buffer_tag32`).
#[must_use]
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BufferTag32 {
    /// Legacy pre-2.0 clip tag (`0xac10ac10`).
    CompressedClip = 0xac10_ac10,
    /// Active `compressed_tracks` tag (`0xac11ac11`).
    CompressedTracks = 0xac11_ac11,
    /// Active `compressed_database` tag (`0xac11db01`).
    CompressedDatabase = 0xac11_db01,
}

impl BufferTag32 {
    /// Converts a raw `u32` into a validated [`BufferTag32`].
    #[must_use]
    #[inline]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0xac10_ac10 => Some(Self::CompressedClip),
            0xac11_ac11 => Some(Self::CompressedTracks),
            0xac11_db01 => Some(Self::CompressedDatabase),
            _ => None,
        }
    }
}

/// 16-bit binary format version (`acl::compressed_tracks_version16`).
#[must_use]
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompressedTracksVersion16 {
    /// Decompression wildcard (`0`, never stored in a valid buffer).
    Any = 0,
    /// ACL v2.0.0 (`7`).
    V02_00_00 = 7,
    /// ACL v2.1.0 (`10`).
    V02_01_00 = 10,
    /// Extended scalar samples (`11`).
    V02_02_99_0 = 11,
    /// `vqf` and `vqsf` transform track types (`12`).
    V02_02_99_1 = 12,
    /// Drop-largest rotation formats — ACL v2.2.0 (`13`).
    V02_02_00 = 13,
    /// Decompression sentinel (`0xFFFF`).
    None = 0xFFFF,
}

impl CompressedTracksVersion16 {
    /// Latest binary version emitted by `gidgee` (`ACL v2.2.0 = 13`).
    pub const LATEST: Self = Self::V02_02_00;

    /// Parses a raw `u16` version discriminant stored in a binary header.
    #[must_use]
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            7 => Some(Self::V02_00_00),
            10 => Some(Self::V02_01_00),
            11 => Some(Self::V02_02_99_0),
            12 => Some(Self::V02_02_99_1),
            13 => Some(Self::V02_02_00),
            _ => Option::None,
        }
    }
}

/// Compression algorithm identifier (`acl::algorithm_type8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlgorithmType8 {
    /// Uniformly sampled keyframe tracks (`0`).
    #[default]
    UniformlySampled = 0,
}

impl AlgorithmType8 {
    /// Parses a raw `u8` algorithm identifier.
    #[must_use]
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::UniformlySampled),
            _ => None,
        }
    }
}

/// Track element type (`acl::track_type8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TrackType8 {
    /// 1-lane `f32` scalar track (`0`).
    Float1f = 0,
    /// 2-lane `[f32; 2]` scalar track (`1`).
    Float2f = 1,
    /// 3-lane `[f32; 3]` scalar track (`2`).
    Float3f = 2,
    /// 4-lane `[f32; 4]` scalar track (`3`).
    Float4f = 3,
    /// 4-lane SIMD `Vec4` scalar track (`4`).
    Vector4f = 4,
    /// 10-DOF rotation + translation + non-uniform scale (`mulga::Vqv`, `12`).
    Vqvf = 12,
    /// 6-DOF rigid rotation + translation (`mulga::Vq`, `14`).
    Vqf = 14,
    /// 7-DOF similarity rotation + translation + uniform scale (`mulga::Vqs`, `15`).
    Vqsf = 15,
}

impl TrackType8 {
    /// Upstream alias `acl::track_type8::qvvf == vqvf` (`12`).
    pub const QVVF: Self = Self::Vqvf;

    /// Parses a raw `u8` track type discriminant.
    #[must_use]
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Float1f),
            1 => Some(Self::Float2f),
            2 => Some(Self::Float3f),
            3 => Some(Self::Float4f),
            4 => Some(Self::Vector4f),
            12 => Some(Self::Vqvf),
            14 => Some(Self::Vqf),
            15 => Some(Self::Vqsf),
            _ => None,
        }
    }

    /// Returns the [`TrackCategory8`] for this track type.
    #[inline]
    pub const fn category(self) -> TrackCategory8 {
        match self {
            Self::Float1f | Self::Float2f | Self::Float3f | Self::Float4f | Self::Vector4f => {
                TrackCategory8::Scalarf
            }
            Self::Vqvf | Self::Vqf | Self::Vqsf => TrackCategory8::Transformf,
        }
    }

    /// Returns the number of scalar `f32` lanes (`1..=4`) for scalar track types, or `0` for transforms.
    #[must_use]
    #[inline]
    pub const fn scalar_components(self) -> usize {
        match self {
            Self::Float1f => 1,
            Self::Float2f => 2,
            Self::Float3f => 3,
            Self::Float4f | Self::Vector4f => 4,
            Self::Vqvf | Self::Vqf | Self::Vqsf => 0,
        }
    }
}

/// High-level track category (`acl::track_category8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TrackCategory8 {
    /// Single-precision scalar tracks (`0`).
    Scalarf = 0,
    /// Double-precision scalar tracks (`1`).
    Scalard = 1,
    /// Single-precision 3D transform tracks (`4`).
    Transformf = 4,
    /// Double-precision 3D transform tracks (`5`).
    Transformd = 5,
}

/// Transform sub-track channel (`acl::animation_track_type8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnimationTrackType8 {
    /// Quaternion rotation sub-track (`0`).
    Rotation = 0,
    /// 3D translation sub-track (`1`).
    Translation = 1,
    /// 3D or uniform scale sub-track (`2`).
    Scale = 2,
}

/// Quaternion quantization format (`acl::rotation_format8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RotationFormat8 {
    /// Uncompressed 4x32-bit `[x, y, z, w]` float32 quaternion (`0`).
    QuatfFull = 0,
    /// Positive-W hemisphere 3x32-bit `[x, y, z]` float32 quaternion (`2`).
    QuatfDropWFull = 2,
    /// Positive-W hemisphere variable bit-rate `[x, y, z]` quaternion (`3`).
    QuatfDropWVariable = 3,
    /// Drop-largest-component 3x32-bit float32 quaternion with bit-30 index (`4`).
    QuatfDropLargestFull = 4,
    /// Drop-largest-component variable bit-rate quaternion — ACL v2.2.0 default (`5`).
    #[default]
    QuatfDropLargestVariable = 5,
}

impl RotationFormat8 {
    /// Parses a raw 4-bit/8-bit rotation format discriminant.
    #[must_use]
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::QuatfFull),
            2 => Some(Self::QuatfDropWFull),
            3 => Some(Self::QuatfDropWVariable),
            4 => Some(Self::QuatfDropLargestFull),
            5 => Some(Self::QuatfDropLargestVariable),
            _ => None,
        }
    }

    /// Returns `true` when animated rotations use variable bit-rate quantization (`3` or `5`).
    #[must_use]
    #[inline]
    pub const fn is_variable(self) -> bool {
        matches!(
            self,
            Self::QuatfDropWVariable | Self::QuatfDropLargestVariable
        )
    }

    /// Returns `true` when the largest-magnitude component is dropped (`4` or `5`).
    #[must_use]
    #[inline]
    pub const fn is_drop_largest(self) -> bool {
        matches!(
            self,
            Self::QuatfDropLargestFull | Self::QuatfDropLargestVariable
        )
    }
}

/// Translation / scale vector quantization format (`acl::vector_format8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VectorFormat8 {
    /// Raw 32-bit float components (`0`).
    Vector3fFull = 0,
    /// Variable bit-rate quantized components (`1`).
    #[default]
    Vector3fVariable = 1,
}

impl VectorFormat8 {
    /// Parses a raw 1-bit/8-bit vector format discriminant.
    #[must_use]
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Vector3fFull),
            1 => Some(Self::Vector3fVariable),
            _ => None,
        }
    }
}

/// Scalar track quantization format (`acl::scalar_format8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScalarFormat8 {
    /// Raw 32-bit float lanes (`0`).
    ScalarfFull = 0,
    /// Variable bit-rate quantized lanes (`1`).
    #[default]
    ScalarfVariable = 1,
}

/// Bitmask flags controlling range reduction (`acl::range_reduction_flags8`).
#[must_use]
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RangeReductionFlags8(pub u8);

impl RangeReductionFlags8 {
    /// No range reduction (`0x00`).
    pub const NONE: Self = Self(0x00);
    /// Enable rotation range reduction (`0x01`).
    pub const ROTATIONS: Self = Self(0x01);
    /// Enable translation range reduction (`0x02`).
    pub const TRANSLATIONS: Self = Self(0x02);
    /// Enable scale range reduction (`0x04`).
    pub const SCALES: Self = Self(0x04);
    /// Enable range reduction across all sub-track channels (`0x07`).
    pub const ALL_TRACKS: Self = Self(0x07);
}

/// Compression effort preset (`acl::compression_level8`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompressionLevel8 {
    /// Fastest compression, minimal bit-rate search (`0`).
    Lowest = 0,
    /// Fast compression (`1`).
    Low = 1,
    /// Balanced speed and footprint (`2`).
    Medium = 2,
    /// Thorough bit-rate search (`3`).
    High = 3,
    /// Exhaustive bit-rate and segment optimization (`4`).
    Highest = 4,
    /// Automatically selects best effort — ACL v2.2.0 default (`100`).
    #[default]
    Automatic = 100,
}

impl CompressionLevel8 {
    /// Parses a raw `u8` compression level discriminant.
    #[must_use]
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Lowest),
            1 => Some(Self::Low),
            2 => Some(Self::Medium),
            3 => Some(Self::High),
            4 => Some(Self::Highest),
            100 => Some(Self::Automatic),
            _ => None,
        }
    }
}

/// Sample boundary looping behavior (`acl::sample_looping_policy`).
#[must_use]
#[repr(i32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SampleLoopingPolicy {
    /// Clamp sample time to the final stored sample (`0`).
    #[default]
    Clamp = 0,
    /// Wrap final sample around to sample `0` (`1`).
    Wrap = 1,
    /// Follow the `is_wrap_optimized` flag stored in the compressed header (`2`).
    AsCompressed = 2,
}

/// Keyframe interpolation rounding behavior (`acl::sample_rounding_policy`).
#[must_use]
#[repr(i32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SampleRoundingPolicy {
    /// Smooth linear/nlerp interpolation with fractional `alpha` (`0`).
    #[default]
    None = 0,
    /// Snap `alpha` to `0.0` (`1`).
    Floor = 1,
    /// Snap `alpha` to `1.0` (`2`).
    Ceil = 2,
    /// Snap `alpha` to `floor(alpha + 0.5)` (`3`).
    Nearest = 3,
    /// Query [`crate::decompress::TrackWriter::rounding_policy`] per track (`4`).
    PerTrack = 4,
}

impl SampleRoundingPolicy {
    /// Converts a raw `i32` C ABI discriminant into a [`SampleRoundingPolicy`].
    #[must_use]
    #[inline]
    pub const fn from_i32(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Floor),
            2 => Some(Self::Ceil),
            3 => Some(Self::Nearest),
            4 => Some(Self::PerTrack),
            _ => Option::None,
        }
    }

    /// Applies the rounding policy to an interpolation `alpha` in `[0.0, 1.0]`.
    #[must_use]
    #[inline]
    pub fn apply(self, alpha: f32) -> f32 {
        let clamped = alpha.clamp(0.0, 1.0);
        match self {
            Self::None | Self::PerTrack => clamped,
            Self::Floor => 0.0,
            Self::Ceil => 1.0,
            Self::Nearest => libm::floorf(clamped + 0.5),
        }
    }
}

/// Streaming database importance tier (`acl::quality_tier`).
#[must_use]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QualityTier {
    /// Always-resident keyframes inside `CompressedTracks` (`0`).
    HighestImportance = 0,
    /// First streamable database tier (`1`).
    MediumImportance = 1,
    /// Lowest-priority streamable database tier (`2`).
    LowestImportance = 2,
}

/// Compression statistics summary (`acl::output_stats`).
#[must_use]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct OutputStats {
    /// Uncompressed raw pose payload size in bytes.
    pub raw_size_bytes: usize,
    /// Compressed `CompressedTracks` size in bytes.
    pub compressed_size_bytes: usize,
    /// Optional `CompressedDatabase` size in bytes (`0` when database splitting is disabled).
    pub database_size_bytes: usize,
    /// Compression ratio (`raw_size_bytes / compressed_size_bytes`).
    pub compression_ratio: f32,
    /// Maximum measured shell/scalar reconstruction error across all frames and tracks.
    pub max_error: f32,
}

/// Total, `#![no_std]` error enumeration for all `gidgee` validation, compression,
/// and decompression operations.
#[must_use]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GidgeeError {
    /// Buffer byte length is smaller than the minimum header or declared `size`.
    BufferTooSmall {
        /// Actual buffer byte length.
        actual: usize,
        /// Minimum required byte length.
        minimum: usize,
    },
    /// Buffer magic tag does not match `0xac11ac11` or `0xac11db01`.
    InvalidTag(u32),
    /// Binary format version is outside the supported ACL v2.x range (`7..=13`).
    UnsupportedVersion(u16),
    /// FNV-1a 32-bit payload checksum mismatch.
    HashMismatch {
        /// Expected hash stored in `raw_buffer_header`.
        expected: u32,
        /// Computed FNV-1a hash over `bytes[8..size]`.
        actual: u32,
    },
    /// Header offset, bitset, or segment layout exceeds buffer bounds or overflows arithmetic.
    CorruptedHeader(&'static str),
    /// Track list has inconsistent sample counts across tracks or exceeds limits.
    InvalidTrackCount,
    /// Sample count is zero where at least one sample is required.
    InvalidSampleCount,
    /// Sample rate is non-positive or non-finite.
    InvalidSampleRate,
    /// Parent bone index `parent >= bone_index` violates topological parent-before-child ordering.
    NonTopologicalParent {
        /// Child track index.
        track: usize,
        /// Invalid parent track index.
        parent: u32,
    },
    /// Operation requested a track category/type different from the buffer's `TrackType8`.
    TrackTypeMismatch,
    /// Attached `CompressedDatabase` clip hash or version does not match the `CompressedTracks`.
    DatabaseMismatch,
    /// `DecompressionContext` was queried before `initialize` or `seek`.
    UninitializedContext,
    /// `decompress_track` index exceeds `num_tracks`.
    TrackIndexOutOfBounds {
        /// Requested track index.
        index: u32,
        /// Total track count in clip.
        num_tracks: u32,
    },
    /// Destination slice cannot hold all output tracks/components.
    OutputBufferTooSmall {
        /// Provided slice length.
        provided: usize,
        /// Required slice length.
        required: usize,
    },
}

impl fmt::Display for GidgeeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall { actual, minimum } => {
                write!(
                    f,
                    "buffer too small ({actual} bytes, need at least {minimum})"
                )
            }
            Self::InvalidTag(tag) => write!(f, "invalid ACL buffer tag 0x{tag:08x}"),
            Self::UnsupportedVersion(ver) => write!(f, "unsupported ACL version {ver}"),
            Self::HashMismatch { expected, actual } => {
                write!(
                    f,
                    "FNV-1a hash mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
            Self::CorruptedHeader(msg) => write!(f, "corrupted ACL header: {msg}"),
            Self::InvalidTrackCount => write!(f, "invalid track count or mismatched track lengths"),
            Self::InvalidSampleCount => write!(f, "invalid sample count"),
            Self::InvalidSampleRate => write!(f, "sample rate must be finite and positive"),
            Self::NonTopologicalParent { track, parent } => {
                write!(f, "track {track} has non-topological parent {parent}")
            }
            Self::TrackTypeMismatch => write!(f, "track type mismatch for requested operation"),
            Self::DatabaseMismatch => write!(f, "compressed database hash or layout mismatch"),
            Self::UninitializedContext => write!(f, "decompression context is not initialized"),
            Self::TrackIndexOutOfBounds { index, num_tracks } => {
                write!(
                    f,
                    "track index {index} out of bounds for {num_tracks} tracks"
                )
            }
            Self::OutputBufferTooSmall { provided, required } => {
                write!(
                    f,
                    "output buffer too small ({provided} elements, need {required})"
                )
            }
        }
    }
}

impl core::error::Error for GidgeeError {}
