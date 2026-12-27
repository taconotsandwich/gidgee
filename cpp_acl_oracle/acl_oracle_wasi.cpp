#ifndef RTM_NO_INTRINSICS
#define RTM_NO_INTRINSICS
#endif
#include "acl/core/ansi_allocator.h"
#include "acl/core/compressed_tracks.h"
#include "acl/compression/compress.h"
#include "acl/compression/track_array.h"
#include "acl/decompression/decompress.h"

#include <cstdint>
#include <cstring>

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace {

static float g_pose_in[256 * 10];
static float g_pose_out[64 * 10];
static uint32_t g_parents[64];
static uint8_t g_bin_buf[65536];

struct FlatVqvfWriter final : public acl::track_writer {
    float* dst;
    uint32_t num_tracks;
    bool has_scale;

    FlatVqvfWriter(float* out, uint32_t n, bool hs)
        : dst(out), num_tracks(n), has_scale(hs) {
        for (uint32_t i = 0; i < n; ++i) {
            float* p = dst + i * 10;
            p[0] = 0.0F; p[1] = 0.0F; p[2] = 0.0F; p[3] = 1.0F;
            p[4] = 0.0F; p[5] = 0.0F; p[6] = 0.0F;
            const float s = hs ? 1.0F : 0.0F;
            p[7] = s; p[8] = s; p[9] = s;
        }
    }

    void RTM_SIMD_CALL write_rotation(uint32_t idx, rtm::quatf_arg0 q) {
        if (idx < num_tracks) rtm::quat_store(q, dst + idx * 10);
    }
    void RTM_SIMD_CALL write_translation(uint32_t idx, rtm::vector4f_arg0 t) {
        if (idx < num_tracks) rtm::vector_store3(t, dst + idx * 10 + 4);
    }
    void RTM_SIMD_CALL write_scale(uint32_t idx, rtm::vector4f_arg0 s) {
        if (idx < num_tracks && has_scale) rtm::vector_store3(s, dst + idx * 10 + 7);
    }
};

struct FlatScalarWriter final : public acl::track_writer {
    float* dst;
    uint32_t num_tracks;

    FlatScalarWriter(float* out, uint32_t n) : dst(out), num_tracks(n) {}

    void RTM_SIMD_CALL write_float1(uint32_t idx, rtm::scalarf_arg0 v) {
        if (idx < num_tracks) dst[idx] = rtm::scalar_cast(v);
    }
    void RTM_SIMD_CALL write_float2(uint32_t idx, rtm::vector4f_arg0 v) {
        if (idx < num_tracks) rtm::vector_store2(v, dst + idx * 2);
    }
    void RTM_SIMD_CALL write_float3(uint32_t idx, rtm::vector4f_arg0 v) {
        if (idx < num_tracks) rtm::vector_store3(v, dst + idx * 3);
    }
    void RTM_SIMD_CALL write_float4(uint32_t idx, rtm::vector4f_arg0 v) {
        if (idx < num_tracks) rtm::vector_store(v, dst + idx * 4);
    }
    void RTM_SIMD_CALL write_vector4(uint32_t idx, rtm::vector4f_arg0 v) {
        if (idx < num_tracks) rtm::vector_store(v, dst + idx * 4);
    }
};

acl::sample_rounding_policy to_rounding(int r) {
    switch (r) {
        case 1: return acl::sample_rounding_policy::floor;
        case 2: return acl::sample_rounding_policy::ceil;
        case 3: return acl::sample_rounding_policy::nearest;
        default: return acl::sample_rounding_policy::none;
    }
}

} // namespace

EXPORT float* acl_oracle_pose_in_ptr() { return g_pose_in; }
EXPORT float* acl_oracle_pose_out_ptr() { return g_pose_out; }
EXPORT uint32_t* acl_oracle_parents_ptr() { return g_parents; }
EXPORT uint8_t* acl_oracle_bin_ptr() { return g_bin_buf; }
EXPORT uint32_t acl_oracle_bin_cap() { return static_cast<uint32_t>(sizeof(g_bin_buf)); }

EXPORT int acl_oracle_validate_tracks(const uint8_t* buf, uint32_t len) {
    if (!buf || len < 32) return 0;
    acl::ansi_allocator alloc;
    uint8_t* aligned = static_cast<uint8_t*>(alloc.allocate(len, 16));
    if (!aligned) return 0;
    std::memcpy(aligned, buf, len);
    acl::error_result err;
    const acl::compressed_tracks* ct = acl::make_compressed_tracks(aligned, &err);
    const int ok = (ct != nullptr && err.empty() && ct->is_valid(true).empty()) ? 1 : 0;
    alloc.deallocate(aligned, len);
    return ok;
}

EXPORT uint32_t acl_oracle_compress_vqvf(
    const float* qvv_10f_sample_major,
    const uint32_t* parents,
    uint32_t num_tracks,
    uint32_t num_samples,
    float sample_rate,
    uint8_t rot_fmt,
    uint8_t strip_keyframes,
    uint8_t* out_buf,
    uint32_t out_cap
) {
    if (!qvv_10f_sample_major || !out_buf || num_tracks == 0 || num_samples == 0) return 0;
    acl::ansi_allocator alloc;
    acl::track_array_vqvf tracks(alloc, num_tracks);
    for (uint32_t b = 0; b < num_tracks; ++b) {
        acl::track_desc_transformf desc;
        desc.output_index = b;
        desc.parent_index = parents ? parents[b] : acl::k_invalid_track_index;
        desc.precision = 0.0001F;
        desc.shell_distance = 1.0F;
        acl::track_vqvf tr = acl::track_vqvf::make_reserve(desc, alloc, num_samples, sample_rate);
        for (uint32_t s = 0; s < num_samples; ++s) {
            const float* p = qvv_10f_sample_major + (s * num_tracks + b) * 10;
            const rtm::quatf q = rtm::quat_normalize(rtm::quat_set(p[0], p[1], p[2], p[3]));
            const rtm::vector4f t = rtm::vector_set(p[4], p[5], p[6]);
            const rtm::vector4f sc = rtm::vector_set(p[7], p[8], p[9]);
            tr[s] = rtm::vqv_set(q, t, sc);
        }
        tracks[b] = std::move(tr);
    }

    acl::compression_settings settings = acl::get_default_compression_settings();
    settings.rotation_format = static_cast<acl::rotation_format8>(rot_fmt);
    if (strip_keyframes) {
        settings.keyframe_stripping.proportion = 0.25F;
        settings.keyframe_stripping.threshold = 0.005F;
        settings.keyframe_stripping.strip_trivial = true;
    }

    acl::compressed_tracks* compressed = nullptr;
    acl::output_stats stats;
    acl::error_result err = acl::compress_track_list(alloc, tracks, settings, compressed, stats);
    if (err.any() || !compressed) return 0;

    const uint32_t sz = compressed->get_size();
    if (sz <= out_cap) {
        std::memcpy(out_buf, compressed, sz);
    }
    alloc.deallocate(compressed, sz);
    return (sz <= out_cap) ? sz : 0;
}

EXPORT uint32_t acl_oracle_compress_scalarf(
    const float* data_sample_major,
    uint32_t num_tracks,
    uint32_t num_samples,
    float sample_rate,
    uint8_t track_type,
    uint8_t* out_buf,
    uint32_t out_cap
) {
    if (!data_sample_major || !out_buf || num_tracks == 0 || num_samples == 0) return 0;
    acl::ansi_allocator alloc;
    acl::compression_settings settings = acl::get_default_compression_settings();
    acl::compressed_tracks* compressed = nullptr;
    acl::output_stats stats;
    acl::error_result err;

    if (track_type == 0) {
        acl::track_array_float1f arr(alloc, num_tracks);
        for (uint32_t t = 0; t < num_tracks; ++t) {
            acl::track_desc_scalarf d; d.output_index = t; d.precision = 0.0001F;
            acl::track_float1f tr = acl::track_float1f::make_reserve(d, alloc, num_samples, sample_rate);
            for (uint32_t s = 0; s < num_samples; ++s) tr[s] = data_sample_major[s * num_tracks + t];
            arr[t] = std::move(tr);
        }
        err = acl::compress_track_list(alloc, arr, settings, compressed, stats);
    } else if (track_type == 2) {
        acl::track_array_float3f arr(alloc, num_tracks);
        for (uint32_t t = 0; t < num_tracks; ++t) {
            acl::track_desc_scalarf d; d.output_index = t; d.precision = 0.0001F;
            acl::track_float3f tr = acl::track_float3f::make_reserve(d, alloc, num_samples, sample_rate);
            for (uint32_t s = 0; s < num_samples; ++s) {
                const float* v = data_sample_major + (s * num_tracks + t) * 3;
                tr[s] = { v[0], v[1], v[2] };
            }
            arr[t] = std::move(tr);
        }
        err = acl::compress_track_list(alloc, arr, settings, compressed, stats);
    } else {
        return 0;
    }

    if (err.any() || !compressed) return 0;
    const uint32_t sz = compressed->get_size();
    if (sz <= out_cap) {
        std::memcpy(out_buf, compressed, sz);
    }
    alloc.deallocate(compressed, sz);
    return (sz <= out_cap) ? sz : 0;
}

EXPORT int acl_oracle_decompress_vqvf(
    const uint8_t* buf,
    uint32_t len,
    float sample_time,
    int rounding_policy,
    float* out_qvv_10f
) {
    if (!buf || !out_qvv_10f || len < 32) return -1;
    acl::ansi_allocator alloc;
    uint8_t* aligned = static_cast<uint8_t*>(alloc.allocate(len, 16));
    if (!aligned) return -1;
    std::memcpy(aligned, buf, len);
    acl::error_result err;
    const acl::compressed_tracks* ct = acl::make_compressed_tracks(aligned, &err);
    if (!ct || err.any() || ct->is_valid(true).any()) {
        alloc.deallocate(aligned, len);
        return -2;
    }
    acl::decompression_context<acl::debug_transform_decompression_settings> ctx;
    if (!ctx.initialize(*ct)) {
        alloc.deallocate(aligned, len);
        return -3;
    }
    ctx.seek(sample_time, to_rounding(rounding_policy));
    const bool has_scale = (ct->get_track_type() != acl::track_type8::vqf);
    FlatVqvfWriter writer(out_qvv_10f, ct->get_num_tracks(), has_scale);
    ctx.decompress_tracks(writer);
    alloc.deallocate(aligned, len);
    return 0;
}

EXPORT int acl_oracle_decompress_scalarf(
    const uint8_t* buf,
    uint32_t len,
    float sample_time,
    int rounding_policy,
    float* out_floats
) {
    if (!buf || !out_floats || len < 32) return -1;
    acl::ansi_allocator alloc;
    uint8_t* aligned = static_cast<uint8_t*>(alloc.allocate(len, 16));
    if (!aligned) return -1;
    std::memcpy(aligned, buf, len);
    acl::error_result err;
    const acl::compressed_tracks* ct = acl::make_compressed_tracks(aligned, &err);
    if (!ct || err.any() || ct->is_valid(true).any()) {
        alloc.deallocate(aligned, len);
        return -2;
    }
    acl::decompression_context<acl::debug_scalar_decompression_settings> ctx;
    if (!ctx.initialize(*ct)) {
        alloc.deallocate(aligned, len);
        return -3;
    }
    ctx.seek(sample_time, to_rounding(rounding_policy));
    FlatScalarWriter writer(out_floats, ct->get_num_tracks());
    ctx.decompress_tracks(writer);
    alloc.deallocate(aligned, len);
    return 0;
}
