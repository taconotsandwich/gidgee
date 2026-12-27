#include "gidgee_ffi.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    GdCompressOptions opts;
    gd_compress_options_init(&opts);
    assert(opts.rotation_format == GD_ROT_QUATF_DROP_LARGEST_VARIABLE);
    assert(fabsf(opts.precision - 0.0001f) < 1e-8f);

    /* Null & invalid buffer rejection */
    assert(gd_validate_tracks(NULL, 0, 1, NULL) == GD_ERR_NULL_PTR);
    uint8_t tiny[16] = {0};
    assert(gd_validate_tracks(tiny, sizeof(tiny), 1, NULL) == GD_ERR_BUFFER_TOO_SMALL);

    /* 3-bone hierarchical skeletal clip across 40 samples (multi-segment!) */
    enum { NUM_BONES = 3, NUM_SAMPLES = 40 };
    GdVqv poses[NUM_SAMPLES * NUM_BONES];
    uint32_t parents[NUM_BONES] = { UINT32_MAX, 0u, 1u };

    for (uint32_t s = 0; s < NUM_SAMPLES; ++s) {
        float t = (float)s * 0.08f;
        for (uint32_t b = 0; b < NUM_BONES; ++b) {
            GdVqv *p = &poses[s * NUM_BONES + b];
            float half_ang = 0.25f * t * (float)(b + 1);
            p->rotation[0] = 0.0f;
            p->rotation[1] = sinf(half_ang);
            p->rotation[2] = 0.0f;
            p->rotation[3] = cosf(half_ang);
            p->translation[0] = (float)b * 0.5f + 0.1f * t;
            p->translation[1] = 1.0f - 0.05f * t;
            p->translation[2] = -0.25f;
            p->scale[0] = 1.0f;
            p->scale[1] = 1.0f;
            p->scale[2] = 1.0f;
        }
    }

    uint8_t compressed[8192];
    size_t written = 0;
    int32_t rc = gd_compress_vqvf(
        poses, parents, NUM_BONES, NUM_SAMPLES, 30.0f,
        GD_TRACK_VQVF, &opts, compressed, sizeof(compressed), &written
    );
    assert(rc == GD_OK && written > 64);

    GdTracksInfo info;
    assert(gd_validate_tracks(compressed, written, 1, &info) == GD_OK);
    assert(info.num_tracks == NUM_BONES);
    assert(info.num_samples == NUM_SAMPLES);
    assert(info.version == 13);
    assert(info.track_type == GD_TRACK_VQVF);
    assert(info.has_scale == 1);

    /* Corrupt 1 payload byte -> GD_ERR_HASH_MISMATCH */
    compressed[written - 1] ^= 0x55u;
    assert(gd_validate_tracks(compressed, written, 1, &info) == GD_ERR_HASH_MISMATCH);
    compressed[written - 1] ^= 0x55u;

    /* Decompress full pose + single track and verify match */
    GdVqv out_poses[NUM_BONES];
    assert(gd_decompress_vqvf(compressed, written, 17.0f / 30.0f, GD_ROUND_NONE, GD_LOOP_CLAMP, out_poses, NUM_BONES) == GD_OK);
    for (uint32_t b = 0; b < NUM_BONES; ++b) {
        const GdVqv *ref = &poses[17 * NUM_BONES + b];
        for (int k = 0; k < 3; ++k) {
            assert(fabsf(out_poses[b].translation[k] - ref->translation[k]) < 2.0e-3f);
            assert(fabsf(out_poses[b].scale[k] - ref->scale[k]) < 2.0e-3f);
        }
        GdVqv single_pose;
        assert(gd_decompress_track_vqvf(compressed, written, b, 17.0f / 30.0f, GD_ROUND_NONE, &single_pose) == GD_OK);
        for (int k = 0; k < 4; ++k) {
            assert(fabsf(single_pose.rotation[k] - out_poses[b].rotation[k]) < 1.0e-6f);
        }
    }

    /* Scalar float3f compress + decompress */
    float scalar_in[12 * 2 * 3];
    for (int s = 0; s < 12; ++s) {
        for (int t = 0; t < 2; ++t) {
            float *dst = &scalar_in[(s * 2 + t) * 3];
            dst[0] = (float)s * 0.25f + (float)t;
            dst[1] = -1.0f + (float)s * 0.1f;
            dst[2] = 3.5f;
        }
    }
    uint8_t s_buf[2048];
    size_t s_written = 0;
    assert(gd_compress_scalarf(scalar_in, 2, 12, 30.0f, GD_TRACK_FLOAT3F, 1.0e-4f, s_buf, sizeof(s_buf), &s_written) == GD_OK);
    float s_out[6] = {0};
    assert(gd_decompress_scalarf(s_buf, s_written, 5.0f / 30.0f, GD_ROUND_FLOOR, s_out, 6) == GD_OK);
    assert(fabsf(s_out[0] - scalar_in[(5 * 2 + 0) * 3 + 0]) < 1.0e-3f);
    assert(fabsf(s_out[3] - scalar_in[(5 * 2 + 1) * 3 + 0]) < 1.0e-3f);

    printf("ALL PURE C11 GIDGEE FFI ABI TESTS PASSED!\n");
    return 0;
}
