#ifndef GIDGEE_FFI_H
#define GIDGEE_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by all zero-unwind `gd_*` functions */
#define GD_OK                        0
#define GD_ERR_NULL_PTR             -1
#define GD_ERR_BUFFER_TOO_SMALL     -2
#define GD_ERR_INVALID_TAG          -3
#define GD_ERR_UNSUPPORTED_VERSION  -4
#define GD_ERR_HASH_MISMATCH        -5
#define GD_ERR_CORRUPTED_HEADER     -6
#define GD_ERR_INVALID_ARGS         -7
#define GD_ERR_TRACK_TYPE_MISMATCH  -8
#define GD_ERR_DATABASE_MISMATCH    -9
#define GD_ERR_NON_TOPOLOGICAL      -10

/* ACL v2.2.0 track_type8 constants */
#define GD_TRACK_FLOAT1F   0u
#define GD_TRACK_FLOAT2F   1u
#define GD_TRACK_FLOAT3F   2u
#define GD_TRACK_FLOAT4F   3u
#define GD_TRACK_VECTOR4F  4u
#define GD_TRACK_VQVF      12u
#define GD_TRACK_QVVF      12u
#define GD_TRACK_VQF       14u
#define GD_TRACK_VQSF      15u

/* ACL v2.2.0 rotation_format8 constants */
#define GD_ROT_QUATF_FULL                   0u
#define GD_ROT_QUATF_DROP_W_FULL            2u
#define GD_ROT_QUATF_DROP_W_VARIABLE        3u
#define GD_ROT_QUATF_DROP_LARGEST_FULL      4u
#define GD_ROT_QUATF_DROP_LARGEST_VARIABLE  5u

/* ACL v2.2.0 sample_rounding_policy constants */
#define GD_ROUND_NONE       0
#define GD_ROUND_FLOOR      1
#define GD_ROUND_CEIL       2
#define GD_ROUND_NEAREST    3
#define GD_ROUND_PER_TRACK  4

/* ACL v2.2.0 sample_looping_policy constants */
#define GD_LOOP_CLAMP          0
#define GD_LOOP_WRAP           1
#define GD_LOOP_AS_COMPRESSED  2

typedef struct GdTracksInfo {
    uint32_t byte_size;
    uint32_t payload_hash;
    uint32_t num_tracks;
    uint32_t num_samples;
    float    sample_rate;
    float    duration;
    uint16_t version;
    uint8_t  track_type;
    uint8_t  has_scale;
} GdTracksInfo;

typedef struct GdVqv {
    float rotation[4];    /* [x, y, z, w] */
    float translation[3]; /* [x, y, z] */
    float scale[3];       /* [x, y, z] */
} GdVqv;

typedef struct GdCompressOptions {
    float    precision;
    float    shell_distance;
    uint32_t ideal_segment_samples;
    uint8_t  level;
    uint8_t  rotation_format;
    uint8_t  translation_format;
    uint8_t  scale_format;
    uint8_t  strip_keyframes;
    uint8_t  optimize_loops;
    uint8_t  reserved[2];
} GdCompressOptions;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(GdTracksInfo) == 28, "GdTracksInfo must be 28 bytes");
_Static_assert(_Alignof(GdTracksInfo) == 4, "GdTracksInfo must be 4-byte aligned");
_Static_assert(offsetof(GdTracksInfo, byte_size) == 0, "GdTracksInfo.byte_size");
_Static_assert(offsetof(GdTracksInfo, payload_hash) == 4, "GdTracksInfo.payload_hash");
_Static_assert(offsetof(GdTracksInfo, num_tracks) == 8, "GdTracksInfo.num_tracks");
_Static_assert(offsetof(GdTracksInfo, num_samples) == 12, "GdTracksInfo.num_samples");
_Static_assert(offsetof(GdTracksInfo, sample_rate) == 16, "GdTracksInfo.sample_rate");
_Static_assert(offsetof(GdTracksInfo, duration) == 20, "GdTracksInfo.duration");
_Static_assert(offsetof(GdTracksInfo, version) == 24, "GdTracksInfo.version");
_Static_assert(offsetof(GdTracksInfo, track_type) == 26, "GdTracksInfo.track_type");
_Static_assert(offsetof(GdTracksInfo, has_scale) == 27, "GdTracksInfo.has_scale");

_Static_assert(sizeof(GdVqv) == 40, "GdVqv must be 40 bytes (10 x f32)");
_Static_assert(_Alignof(GdVqv) == 4, "GdVqv must be 4-byte aligned");
_Static_assert(offsetof(GdVqv, rotation) == 0, "GdVqv.rotation");
_Static_assert(offsetof(GdVqv, translation) == 16, "GdVqv.translation");
_Static_assert(offsetof(GdVqv, scale) == 28, "GdVqv.scale");

_Static_assert(sizeof(GdCompressOptions) == 20, "GdCompressOptions must be 20 bytes");
_Static_assert(_Alignof(GdCompressOptions) == 4, "GdCompressOptions must be 4-byte aligned");
#endif

void gd_compress_options_init(GdCompressOptions *out_opts);

int32_t gd_validate_tracks(
    const uint8_t *buf,
    size_t         len,
    int32_t        check_hash,
    GdTracksInfo  *out_info
);

int32_t gd_decompress_vqvf(
    const uint8_t *buf,
    size_t         len,
    float          sample_time,
    int32_t        rounding_policy,
    int32_t        looping_policy,
    GdVqv         *out_poses,
    size_t         out_pose_cap
);

int32_t gd_decompress_vqvf_with_database(
    const uint8_t *tracks_buf,
    size_t         tracks_len,
    const uint8_t *db_buf,
    size_t         db_len,
    int32_t        medium_loaded,
    int32_t        low_loaded,
    float          sample_time,
    int32_t        rounding_policy,
    GdVqv         *out_poses,
    size_t         out_pose_cap
);

int32_t gd_decompress_track_vqvf(
    const uint8_t *buf,
    size_t         len,
    uint32_t       track_index,
    float          sample_time,
    int32_t        rounding_policy,
    GdVqv         *out_pose
);

int32_t gd_decompress_scalarf(
    const uint8_t *buf,
    size_t         len,
    float          sample_time,
    int32_t        rounding_policy,
    float         *out_floats,
    size_t         out_float_cap
);

int32_t gd_compress_vqvf(
    const GdVqv             *samples_pose_major,
    const uint32_t          *parent_indices,
    uint32_t                 num_tracks,
    uint32_t                 num_samples,
    float                    sample_rate,
    uint8_t                  track_type,
    const GdCompressOptions *opts,
    uint8_t                 *out_buf,
    size_t                   out_cap,
    size_t                  *out_written
);

int32_t gd_compress_scalarf(
    const float *samples_major,
    uint32_t     num_tracks,
    uint32_t     num_samples,
    float        sample_rate,
    uint8_t      track_type,
    float        precision,
    uint8_t     *out_buf,
    size_t       out_cap,
    size_t      *out_written
);

#ifdef __cplusplus
}
#endif

#endif /* GIDGEE_FFI_H */
