#include "gidgee_ffi.h"

#include "acl/core/ansi_allocator.h"
#include "acl/core/compressed_tracks.h"
#include "acl/compression/compress.h"
#include "acl/compression/track_array.h"
#include "acl/decompression/decompress.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct CppPoseWriter final : public acl::track_writer {
    std::vector<GdVqv>& out;
    bool has_scale;

    CppPoseWriter(std::vector<GdVqv>& dst, uint32_t n, bool hs) : out(dst), has_scale(hs) {
        out.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].rotation[0] = 0.0F; out[i].rotation[1] = 0.0F;
            out[i].rotation[2] = 0.0F; out[i].rotation[3] = 1.0F;
            out[i].translation[0] = 0.0F; out[i].translation[1] = 0.0F; out[i].translation[2] = 0.0F;
            const float s = hs ? 1.0F : 0.0F;
            out[i].scale[0] = s; out[i].scale[1] = s; out[i].scale[2] = s;
        }
    }

    void RTM_SIMD_CALL write_rotation(uint32_t idx, rtm::quatf_arg0 q) {
        rtm::quat_store(q, out[idx].rotation);
    }
    void RTM_SIMD_CALL write_translation(uint32_t idx, rtm::vector4f_arg0 t) {
        rtm::vector_store3(t, out[idx].translation);
    }
    void RTM_SIMD_CALL write_scale(uint32_t idx, rtm::vector4f_arg0 s) {
        if (has_scale) rtm::vector_store3(s, out[idx].scale);
    }
};

struct CppScalarWriter final : public acl::track_writer {
    float* dst;
    explicit CppScalarWriter(float* p) : dst(p) {}
    void RTM_SIMD_CALL write_float1(uint32_t idx, rtm::scalarf_arg0 v) { dst[idx] = rtm::scalar_cast(v); }
    void RTM_SIMD_CALL write_float2(uint32_t idx, rtm::vector4f_arg0 v) { rtm::vector_store2(v, dst + idx * 2); }
    void RTM_SIMD_CALL write_float3(uint32_t idx, rtm::vector4f_arg0 v) { rtm::vector_store3(v, dst + idx * 3); }
    void RTM_SIMD_CALL write_float4(uint32_t idx, rtm::vector4f_arg0 v) { rtm::vector_store(v, dst + idx * 4); }
    void RTM_SIMD_CALL write_vector4(uint32_t idx, rtm::vector4f_arg0 v) { rtm::vector_store(v, dst + idx * 4); }
};

float max_pose_diff(const std::vector<GdVqv>& a, const std::vector<GdVqv>& b, bool check_scale) {
    assert(a.size() == b.size());
    float worst = 0.0F;
    for (size_t i = 0; i < a.size(); ++i) {
        float dot = 0.0F;
        for (int k = 0; k < 4; ++k) dot += a[i].rotation[k] * b[i].rotation[k];
        const float sgn = (dot < 0.0F) ? -1.0F : 1.0F;
        for (int k = 0; k < 4; ++k) {
            worst = std::fmax(worst, std::fabs(a[i].rotation[k] - sgn * b[i].rotation[k]));
        }
        for (int k = 0; k < 3; ++k) {
            worst = std::fmax(worst, std::fabs(a[i].translation[k] - b[i].translation[k]));
            if (check_scale) {
                worst = std::fmax(worst, std::fabs(a[i].scale[k] - b[i].scale[k]));
            }
        }
    }
    return worst;
}

std::vector<GdVqv> build_test_poses(uint32_t num_bones, uint32_t num_samples) {
    std::vector<GdVqv> out(static_cast<size_t>(num_bones) * num_samples);
    for (uint32_t s = 0; s < num_samples; ++s) {
        const float t = static_cast<float>(s) * 0.07F;
        for (uint32_t b = 0; b < num_bones; ++b) {
            GdVqv& p = out[static_cast<size_t>(s) * num_bones + b];
            if (b == 0) {
                // Constant non-identity root rotation (exercises constant_track_data SOA!)
                const rtm::quatf q = rtm::quat_normalize(rtm::quat_set(0.65F, -0.25F, 0.35F, 0.62F));
                rtm::quat_store(q, p.rotation);
                p.translation[0] = 0.0F; p.translation[1] = 0.0F; p.translation[2] = 0.0F; // default!
                p.scale[0] = 1.0F; p.scale[1] = 1.0F; p.scale[2] = 1.0F; // default!
            } else {
                const float ang = t * static_cast<float>(b) * 0.6F + 0.4F * static_cast<float>(b);
                const rtm::vector4f axis = rtm::vector_normalize3(
                    rtm::vector_set(0.3F * static_cast<float>(b), 1.0F, -0.45F * static_cast<float>(b)));
                const rtm::quatf q = rtm::quat_from_axis_angle(axis, ang);
                rtm::quat_store(q, p.rotation);
                p.translation[0] = static_cast<float>(b) * 0.4F + 0.2F * std::sin(t);
                p.translation[1] = -0.3F * std::cos(t);
                p.translation[2] = 0.15F * t;
                const float sc = (b % 2 == 1) ? (1.0F + 0.15F * std::sin(t * 0.5F)) : 1.25F;
                p.scale[0] = sc; p.scale[1] = sc; p.scale[2] = sc;
            }
        }
    }
    return out;
}

} // namespace

int main() {
    acl::ansi_allocator alloc;
    const uint8_t rot_fmts[5] = {
        GD_ROT_QUATF_FULL,
        GD_ROT_QUATF_DROP_W_FULL,
        GD_ROT_QUATF_DROP_W_VARIABLE,
        GD_ROT_QUATF_DROP_LARGEST_FULL,
        GD_ROT_QUATF_DROP_LARGEST_VARIABLE,
    };

    uint32_t total_checks = 0;

    // =========================================================================
    // 1. Bidirectional Transform Binary Parity (vqvf, vqf, vqsf; 1-seg & multi-seg; stripped)
    // =========================================================================
    const uint32_t sample_counts[2] = { 14, 52 }; // single-segment (14) and multi-segment (52)
    for (uint32_t ns : sample_counts) {
        const uint32_t nb = 5; // 5 bones -> tests unpadded SOA tail (5 = 4 + 1) AND 4-byte rot pad!
        const uint32_t parents[5] = { acl::k_invalid_track_index, 0, 1, 1, 3 };
        const std::vector<GdVqv> poses = build_test_poses(nb, ns);

        for (uint8_t rf : rot_fmts) {
            for (int strip = 0; strip <= 1; ++strip) {
                if (strip == 1 && rf != GD_ROT_QUATF_DROP_LARGEST_VARIABLE) continue;

                // --- Direction A: C++ ACL v2.2.0 compresses -> Rust gidgee decompresses ---
                acl::track_array_vqvf cpp_arr(alloc, nb);
                for (uint32_t b = 0; b < nb; ++b) {
                    acl::track_desc_transformf d;
                    d.output_index = b;
                    d.parent_index = parents[b];
                    d.precision = 0.0001F;
                    d.shell_distance = 1.0F;
                    acl::track_vqvf tr = acl::track_vqvf::make_reserve(d, alloc, ns, 30.0F);
                    for (uint32_t s = 0; s < ns; ++s) {
                        const GdVqv& p = poses[static_cast<size_t>(s) * nb + b];
                        tr[s] = rtm::vqv_set(
                            rtm::quat_load(p.rotation),
                            rtm::vector_set(p.translation[0], p.translation[1], p.translation[2]),
                            rtm::vector_set(p.scale[0], p.scale[1], p.scale[2])
                        );
                    }
                    cpp_arr[b] = std::move(tr);
                }

                acl::compression_settings cset = acl::get_default_compression_settings();
                cset.rotation_format = static_cast<acl::rotation_format8>(rf);
                if (strip) {
                    cset.keyframe_stripping.proportion = 0.25F;
                    cset.keyframe_stripping.strip_trivial = true;
                    cset.keyframe_stripping.threshold = 0.01F;
                }

                acl::compressed_tracks* cpp_ct = nullptr;
                acl::output_stats stats;
                acl::error_result cerr = acl::compress_track_list(alloc, cpp_arr, cset, cpp_ct, stats);
                assert(cerr.empty() && cpp_ct != nullptr);

                const auto* raw_cpp_bytes = reinterpret_cast<const uint8_t*>(cpp_ct);
                const size_t raw_cpp_len = cpp_ct->get_size();

                GdTracksInfo ginfo{};
                assert(gd_validate_tracks(raw_cpp_bytes, raw_cpp_len, 1, &ginfo) == GD_OK);
                assert(ginfo.num_tracks == nb && ginfo.num_samples == ns && ginfo.version == 13);

                acl::decompression_context<acl::debug_transform_decompression_settings> cpp_ctx;
                assert(cpp_ctx.initialize(*cpp_ct));

                const float probe_times[4] = {
                    0.0F,
                    0.15F,
                    (static_cast<float>(ns) * 0.53F) / 30.0F,
                    static_cast<float>(ns - 1) / 30.0F
                };
                for (float pt : probe_times) {
                    for (int rp = 0; rp <= 3; ++rp) {
                        cpp_ctx.seek(pt, static_cast<acl::sample_rounding_policy>(rp));
                        std::vector<GdVqv> cpp_out;
                        CppPoseWriter cw(cpp_out, nb, true);
                        cpp_ctx.decompress_tracks(cw);

                        std::vector<GdVqv> rust_out(nb);
                        assert(gd_decompress_vqvf(raw_cpp_bytes, raw_cpp_len, pt, rp, GD_LOOP_CLAMP, rust_out.data(), nb) == GD_OK);

                        const float diff = max_pose_diff(cpp_out, rust_out, true);
                        if (diff >= 2.5e-5F) {
                            std::fprintf(stderr, "DIFF A: ns=%u rf=%u strip=%d pt=%.5f rp=%d diff=%.7f\n", ns, rf, strip, pt, rp, diff);
                            for (uint32_t b = 0; b < nb; ++b) {
                                std::fprintf(stderr, "  bone %u CPP R=[%.5f,%.5f,%.5f,%.5f] T=[%.5f,%.5f,%.5f] S=[%.5f,%.5f,%.5f]\n",
                                    b, cpp_out[b].rotation[0], cpp_out[b].rotation[1], cpp_out[b].rotation[2], cpp_out[b].rotation[3],
                                    cpp_out[b].translation[0], cpp_out[b].translation[1], cpp_out[b].translation[2],
                                    cpp_out[b].scale[0], cpp_out[b].scale[1], cpp_out[b].scale[2]);
                                std::fprintf(stderr, "  bone %u RST R=[%.5f,%.5f,%.5f,%.5f] T=[%.5f,%.5f,%.5f] S=[%.5f,%.5f,%.5f]\n",
                                    b, rust_out[b].rotation[0], rust_out[b].rotation[1], rust_out[b].rotation[2], rust_out[b].rotation[3],
                                    rust_out[b].translation[0], rust_out[b].translation[1], rust_out[b].translation[2],
                                    rust_out[b].scale[0], rust_out[b].scale[1], rust_out[b].scale[2]);
                            }
                        }
                        assert(diff < 2.5e-5F);
                        ++total_checks;
                    }
                }
                alloc.deallocate(cpp_ct, raw_cpp_len);

                // --- Direction B: Rust gidgee compresses -> C++ ACL v2.2.0 `is_valid(true)` & decompresses ---
                GdCompressOptions gopts;
                gd_compress_options_init(&gopts);
                gopts.rotation_format = rf;
                gopts.strip_keyframes = static_cast<uint8_t>(strip);
                gopts.precision = 0.0001F;

                std::vector<uint8_t> rust_blob(65536);
                size_t rust_len = 0;
                assert(gd_compress_vqvf(
                    poses.data(), parents, nb, ns, 30.0F,
                    GD_TRACK_VQVF, &gopts, rust_blob.data(), rust_blob.size(), &rust_len
                ) == GD_OK);

                uint8_t* aligned_rust = static_cast<uint8_t*>(alloc.allocate(rust_len, 16));
                std::memcpy(aligned_rust, rust_blob.data(), rust_len);
                acl::error_result rerr;
                const acl::compressed_tracks* from_rust = acl::make_compressed_tracks(aligned_rust, &rerr);
                assert(from_rust != nullptr && rerr.empty());
                acl::error_result verr = from_rust->is_valid(true);
                if (verr.any()) {
                    std::fprintf(stderr, "C++ ACL rejected Rust blob (rf=%u ns=%u strip=%d): %s\n",
                                 rf, ns, strip, verr.c_str());
                }
                assert(verr.empty());

                acl::decompression_context<acl::debug_transform_decompression_settings> cpp_from_rust_ctx;
                assert(cpp_from_rust_ctx.initialize(*from_rust));

                for (float pt : probe_times) {
                    cpp_from_rust_ctx.seek(pt, acl::sample_rounding_policy::none);
                    std::vector<GdVqv> cpp_out;
                    CppPoseWriter cw(cpp_out, nb, true);
                    cpp_from_rust_ctx.decompress_tracks(cw);

                    std::vector<GdVqv> rust_out(nb);
                    assert(gd_decompress_vqvf(rust_blob.data(), rust_len, pt, GD_ROUND_NONE, GD_LOOP_CLAMP, rust_out.data(), nb) == GD_OK);
                    const float diff = max_pose_diff(cpp_out, rust_out, true);
                    assert(diff < 2.5e-5F);
                    ++total_checks;
                }
                alloc.deallocate(aligned_rust, rust_len);
            }
        }

        // Also test Vqf (6-DOF rigid) and Vqsf (7-DOF uniform scale) bidirectional parity!
        for (uint8_t tt : { GD_TRACK_VQF, GD_TRACK_VQSF }) {
            GdCompressOptions gopts;
            gd_compress_options_init(&gopts);
            std::vector<uint8_t> rust_blob(65536);
            size_t rust_len = 0;
            assert(gd_compress_vqvf(
                poses.data(), parents, nb, ns, 30.0F,
                tt, &gopts, rust_blob.data(), rust_blob.size(), &rust_len
            ) == GD_OK);
            uint8_t* aligned_rust = static_cast<uint8_t*>(alloc.allocate(rust_len, 16));
            std::memcpy(aligned_rust, rust_blob.data(), rust_len);
            acl::error_result rerr;
            const acl::compressed_tracks* from_rust = acl::make_compressed_tracks(aligned_rust, &rerr);
            assert(from_rust != nullptr && rerr.empty() && from_rust->is_valid(true).empty());

            acl::decompression_context<acl::debug_transform_decompression_settings> cctx;
            assert(cctx.initialize(*from_rust));
            const float pt = (static_cast<float>(ns) * 0.41F) / 30.0F;
            cctx.seek(pt, acl::sample_rounding_policy::none);
            std::vector<GdVqv> cpp_out;
            CppPoseWriter cw(cpp_out, nb, tt == GD_TRACK_VQSF);
            cctx.decompress_tracks(cw);

            std::vector<GdVqv> rust_out(nb);
            assert(gd_decompress_vqvf(rust_blob.data(), rust_len, pt, GD_ROUND_NONE, GD_LOOP_CLAMP, rust_out.data(), nb) == GD_OK);
            assert(max_pose_diff(cpp_out, rust_out, tt == GD_TRACK_VQSF) < 2.5e-5F);
            ++total_checks;
            alloc.deallocate(aligned_rust, rust_len);
        }
    }

    // =========================================================================
    // 2. Strict 1:1 Scalar Compression Parity (`float1f..vector4f` across precisions)
    // =========================================================================
    {
        const uint8_t scalar_types[5] = {
            GD_TRACK_FLOAT1F, GD_TRACK_FLOAT2F, GD_TRACK_FLOAT3F, GD_TRACK_FLOAT4F, GD_TRACK_VECTOR4F
        };
        const char* scalar_names[5] = {
            "float1f", "float2f", "float3f", "float4f", "vector4f"
        };
        const uint32_t scalar_comps[5] = { 1, 2, 3, 4, 4 };
        const float precisions[4] = { 0.0F, 0.00000001F, 0.00001F, 0.001F };
        const uint32_t nt = 6, ns = 24;
        const float sr = 30.0F;

        uint32_t scalar_failures = 0;

        for (int si = 0; si < 5; ++si) {
            const uint8_t st = scalar_types[si];
            const uint32_t comps = scalar_comps[si];
            std::vector<float> sdata(static_cast<size_t>(nt) * ns * comps, 0.0F);
            for (uint32_t s = 0; s < ns; ++s) {
                const float sf = static_cast<float>(s);
                for (uint32_t t = 0; t < nt; ++t) {
                    for (uint32_t c = 0; c < comps; ++c) {
                        const float cf = static_cast<float>(c);
                        float v = 0.0F;
                        if (t == 0) {
                            // Strictly constant across all samples
                            v = 2.5F + cf;
                        } else if (t == 1) {
                            // Tiny drift (~5e-7): animated at prec=0 / 1e-8, constant at 1e-5 / 1e-3
                            v = 1.0F + cf + 5.0e-7F * std::sin(sf * 0.3F + cf);
                        } else if (t == 2) {
                            // Medium drift (~2e-4): animated at prec=0 / 1e-8 / 1e-5, constant at 1e-3
                            v = -3.0F + cf * 0.5F + 2.0e-4F * std::cos(sf * 0.2F + cf);
                        } else if (t == 3) {
                            // Standard smooth animated track
                            v = std::sin(sf * 0.15F + cf) * 2.0F;
                        } else if (t == 4) {
                            // Wide dynamic range track
                            v = 1000.0F * std::sin(sf * 0.25F + cf * 0.7F) + 0.0002F * sf;
                        } else {
                            // Mixed: component 0 constant, other components animated
                            v = (c == 0) ? -7.25F : (std::cos(sf * 0.19F + cf) * 4.5F);
                        }
                        sdata[(static_cast<size_t>(s) * nt + t) * comps + c] = v;
                    }
                }
            }

            for (float prec : precisions) {
                // --- A. Compress with upstream C++ ACL v2.2.0 ---
                acl::track_array cpp_arr(alloc, nt);
                for (uint32_t t = 0; t < nt; ++t) {
                    acl::track_desc_scalarf desc;
                    desc.output_index = t;
                    desc.precision = prec;
                    if (st == GD_TRACK_FLOAT1F) {
                        auto tr = acl::track_float1f::make_reserve(desc, alloc, ns, sr);
                        for (uint32_t s = 0; s < ns; ++s) {
                            tr[s] = sdata[(static_cast<size_t>(s) * nt + t) * comps];
                        }
                        cpp_arr[t] = std::move(tr);
                    } else if (st == GD_TRACK_FLOAT2F) {
                        auto tr = acl::track_float2f::make_reserve(desc, alloc, ns, sr);
                        for (uint32_t s = 0; s < ns; ++s) {
                            const float* p = &sdata[(static_cast<size_t>(s) * nt + t) * comps];
                            tr[s] = rtm::float2f{ p[0], p[1] };
                        }
                        cpp_arr[t] = std::move(tr);
                    } else if (st == GD_TRACK_FLOAT3F) {
                        auto tr = acl::track_float3f::make_reserve(desc, alloc, ns, sr);
                        for (uint32_t s = 0; s < ns; ++s) {
                            const float* p = &sdata[(static_cast<size_t>(s) * nt + t) * comps];
                            tr[s] = rtm::float3f{ p[0], p[1], p[2] };
                        }
                        cpp_arr[t] = std::move(tr);
                    } else if (st == GD_TRACK_FLOAT4F) {
                        auto tr = acl::track_float4f::make_reserve(desc, alloc, ns, sr);
                        for (uint32_t s = 0; s < ns; ++s) {
                            const float* p = &sdata[(static_cast<size_t>(s) * nt + t) * comps];
                            tr[s] = rtm::float4f{ p[0], p[1], p[2], p[3] };
                        }
                        cpp_arr[t] = std::move(tr);
                    } else {
                        auto tr = acl::track_vector4f::make_reserve(desc, alloc, ns, sr);
                        for (uint32_t s = 0; s < ns; ++s) {
                            const float* p = &sdata[(static_cast<size_t>(s) * nt + t) * comps];
                            tr[s] = rtm::vector_set(p[0], p[1], p[2], p[3]);
                        }
                        cpp_arr[t] = std::move(tr);
                    }
                }

                acl::compression_settings cset = acl::get_default_compression_settings();
                acl::compressed_tracks* cpp_ct = nullptr;
                acl::output_stats cstats;
                acl::error_result cerr = acl::compress_track_list(alloc, cpp_arr, cset, cpp_ct, cstats);
                assert(cerr.empty() && cpp_ct != nullptr);
                const size_t cpp_len = cpp_ct->get_size();

                // --- B. Compress the EXACT same data with Rust `gidgee` ---
                std::vector<uint8_t> rbuf(65536);
                size_t rlen = 0;
                const int32_t grc = gd_compress_scalarf(
                    sdata.data(), nt, ns, sr, st, prec, rbuf.data(), rbuf.size(), &rlen
                );
                if (grc != GD_OK) {
                    std::fprintf(stderr, "SCALAR FAIL [%s prec=%.8g]: gd_compress_scalarf rc=%d\n",
                                 scalar_names[si], prec, grc);
                    ++scalar_failures;
                    alloc.deallocate(cpp_ct, cpp_len);
                    continue;
                }

                uint8_t* aligned = static_cast<uint8_t*>(alloc.allocate(rlen, 16));
                std::memcpy(aligned, rbuf.data(), rlen);
                acl::error_result err;
                const acl::compressed_tracks* rust_ct = acl::make_compressed_tracks(aligned, &err);
                assert(rust_ct != nullptr && err.empty() && rust_ct->is_valid(true).empty());

                // --- C. Compare bit rates, metadata, bits/frame, and compressed size ---
                const acl::acl_impl::scalar_tracks_header& cpp_sh = acl::acl_impl::get_scalar_tracks_header(*cpp_ct);
                const acl::acl_impl::scalar_tracks_header& rust_sh = acl::acl_impl::get_scalar_tracks_header(*rust_ct);
                const acl::acl_impl::track_metadata* cpp_meta = cpp_sh.get_track_metadata();
                const acl::acl_impl::track_metadata* rust_meta = rust_sh.get_track_metadata();

                bool meta_match = (cpp_sh.num_bits_per_frame == rust_sh.num_bits_per_frame);
                for (uint32_t t = 0; t < nt; ++t) {
                    if (cpp_meta[t].packed != rust_meta[t].packed) {
                        meta_match = false;
                    }
                }
                const bool size_match = (cpp_len == rlen);

                // --- D. Compare decoded values vs ORIGINAL data and vs EACH OTHER ---
                acl::decompression_context<acl::debug_scalar_decompression_settings> cpp_ctx;
                acl::decompression_context<acl::debug_scalar_decompression_settings> rust_via_acl_ctx;
                assert(cpp_ctx.initialize(*cpp_ct));
                assert(rust_via_acl_ctx.initialize(*rust_ct));

                float max_cpp_orig_err = 0.0F;
                float max_rust_orig_err = 0.0F;
                float max_cross_diff = 0.0F;
                float max_interp_diff = 0.0F;

                std::vector<float> cpp_s(static_cast<size_t>(nt) * comps, 0.0F);
                std::vector<float> rust_acl_s(static_cast<size_t>(nt) * comps, 0.0F);
                std::vector<float> rust_gd_s(static_cast<size_t>(nt) * comps, 0.0F);
                std::vector<float> cpp_gd_s(static_cast<size_t>(nt) * comps, 0.0F);

                for (uint32_t s = 0; s < ns; ++s) {
                    const float pt = static_cast<float>(s) / sr;
                    cpp_ctx.seek(pt, acl::sample_rounding_policy::none);
                    rust_via_acl_ctx.seek(pt, acl::sample_rounding_policy::none);
                    CppScalarWriter w_cpp(cpp_s.data());
                    CppScalarWriter w_racl(rust_acl_s.data());
                    cpp_ctx.decompress_tracks(w_cpp);
                    rust_via_acl_ctx.decompress_tracks(w_racl);

                    assert(gd_decompress_scalarf(rbuf.data(), rlen, pt, GD_ROUND_NONE, rust_gd_s.data(), rust_gd_s.size()) == GD_OK);
                    assert(gd_decompress_scalarf(reinterpret_cast<const uint8_t*>(cpp_ct), cpp_len, pt, GD_ROUND_NONE, cpp_gd_s.data(), cpp_gd_s.size()) == GD_OK);

                    for (uint32_t t = 0; t < nt; ++t) {
                        for (uint32_t c = 0; c < comps; ++c) {
                            const size_t k = static_cast<size_t>(t) * comps + c;
                            const float orig = sdata[(static_cast<size_t>(s) * nt + t) * comps + c];
                            max_cpp_orig_err = std::fmax(max_cpp_orig_err, std::fabs(cpp_s[k] - orig));
                            max_rust_orig_err = std::fmax(max_rust_orig_err, std::fabs(rust_gd_s[k] - orig));
                            max_cross_diff = std::fmax(max_cross_diff, std::fabs(cpp_s[k] - rust_gd_s[k]));
                            max_cross_diff = std::fmax(max_cross_diff, std::fabs(rust_acl_s[k] - rust_gd_s[k]));
                            max_cross_diff = std::fmax(max_cross_diff, std::fabs(cpp_s[k] - cpp_gd_s[k]));
                        }
                    }
                }

                // Mid-sample linear interpolation check
                {
                    const float pt = 7.35F / sr;
                    cpp_ctx.seek(pt, acl::sample_rounding_policy::none);
                    rust_via_acl_ctx.seek(pt, acl::sample_rounding_policy::none);
                    CppScalarWriter w_cpp(cpp_s.data());
                    CppScalarWriter w_racl(rust_acl_s.data());
                    cpp_ctx.decompress_tracks(w_cpp);
                    rust_via_acl_ctx.decompress_tracks(w_racl);
                    assert(gd_decompress_scalarf(rbuf.data(), rlen, pt, GD_ROUND_NONE, rust_gd_s.data(), rust_gd_s.size()) == GD_OK);
                    for (size_t k = 0; k < cpp_s.size(); ++k) {
                        max_interp_diff = std::fmax(max_interp_diff, std::fabs(cpp_s[k] - rust_gd_s[k]));
                        max_interp_diff = std::fmax(max_interp_diff, std::fabs(rust_acl_s[k] - rust_gd_s[k]));
                    }
                }

                // Tolerance: exact <= prec (with 0.0F exact for prec == 0.0F; allow tiny float rounding slack only for non-zero prec if ACL itself exceeds by <= 1 ULP, though ACL enforces <= prec strictly!)
                const bool orig_err_ok = (max_rust_orig_err <= prec) && (max_cpp_orig_err <= prec);
                const bool cross_ok = (max_cross_diff <= 1.0e-6F) && (max_interp_diff <= 1.0e-5F);
                const bool byte_exact = (cpp_len == rlen) && (std::memcmp(cpp_ct, rbuf.data(), cpp_len) == 0);

                if (!meta_match || !size_match || !orig_err_ok || !cross_ok || !byte_exact) {
                    ++scalar_failures;
                    std::fprintf(stderr,
                        "SCALAR MISMATCH [%s prec=%.8g]: size cpp=%zu rust=%zu | bpf cpp=%u rust=%u | byte_exact=%d | orig_err cpp=%.3e rust=%.3e (lim=%.3e) | cross_diff=%.3e interp=%.3e\n"
                        "  bit_rates cpp : [%u, %u, %u, %u, %u, %u]\n"
                        "  bit_rates rust: [%u, %u, %u, %u, %u, %u]\n",
                        scalar_names[si], prec, cpp_len, rlen,
                        cpp_sh.num_bits_per_frame, rust_sh.num_bits_per_frame,
                        byte_exact ? 1 : 0,
                        max_cpp_orig_err, max_rust_orig_err, prec,
                        max_cross_diff, max_interp_diff,
                        cpp_meta[0].get_bit_rate(), cpp_meta[1].get_bit_rate(), cpp_meta[2].get_bit_rate(),
                        cpp_meta[3].get_bit_rate(), cpp_meta[4].get_bit_rate(), cpp_meta[5].get_bit_rate(),
                        rust_meta[0].get_bit_rate(), rust_meta[1].get_bit_rate(), rust_meta[2].get_bit_rate(),
                        rust_meta[3].get_bit_rate(), rust_meta[4].get_bit_rate(), rust_meta[5].get_bit_rate()
                    );
                } else {
                    ++total_checks;
                }

                alloc.deallocate(aligned, rlen);
                alloc.deallocate(cpp_ct, cpp_len);
            }
        }

        if (scalar_failures > 0) {
            std::fprintf(stderr, "TOTAL SCALAR PARITY FAILURES: %u / 20\n", scalar_failures);
            return 1;
        }
    }

    // =========================================================================
    // 3. Bidirectional 2.0 s Loop Optimization & Duration Parity (ACL <-> gidgee)
    // =========================================================================
    for (int exact_loop = 0; exact_loop <= 1; ++exact_loop) {
        const uint32_t nb = 8, ns = 61;
        const float sr = 30.0F;
        std::vector<GdVqv> lposes(static_cast<size_t>(nb) * ns);
        std::vector<uint32_t> lparents(nb);
        for (uint32_t b = 0; b < nb; ++b) {
            lparents[b] = (b == 0) ? 0xFFFFFFFFU : (b - 1);
        }
        const float two_pi = 6.283185307179586F;
        for (uint32_t s = 0; s < ns; ++s) {
            const float phase = exact_loop
                ? (static_cast<float>(s % 60) / 60.0F) * two_pi
                : (static_cast<float>(s) / 60.0F) * 2.1F;
            for (uint32_t b = 0; b < nb; ++b) {
                GdVqv& p = lposes[static_cast<size_t>(s) * nb + b];
                const float ha = 0.2F * std::sin(phase + static_cast<float>(b) * 0.4F);
                p.rotation[0] = 0.0F;
                p.rotation[1] = std::sin(ha);
                p.rotation[2] = 0.0F;
                p.rotation[3] = std::cos(ha);
                p.translation[0] = 0.1F * std::cos(phase + static_cast<float>(b));
                p.translation[1] = 0.5F + 0.05F * std::sin(phase);
                p.translation[2] = -0.2F;
                p.scale[0] = 1.0F;
                p.scale[1] = 1.0F;
                p.scale[2] = 1.0F;
            }
        }

        // A. ACL compresses with optimize_loops = true -> verify in gidgee
        acl::track_array_vqvf acl_loop_arr(alloc, nb);
        for (uint32_t b = 0; b < nb; ++b) {
            acl::track_desc_transformf d;
            d.output_index = b;
            d.parent_index = lparents[b];
            d.precision = 0.0001F;
            d.shell_distance = 0.5F;
            acl_loop_arr[b] = acl::track_vqvf::make_reserve(d, alloc, ns, sr);
            for (uint32_t s = 0; s < ns; ++s) {
                const GdVqv& p = lposes[static_cast<size_t>(s) * nb + b];
                acl_loop_arr[b][s] = rtm::vqv_set(
                    rtm::quat_load(p.rotation),
                    rtm::vector_load3(p.translation),
                    rtm::vector_load3(p.scale)
                );
            }
        }
        acl::compression_settings lset = acl::get_default_compression_settings();
        lset.optimize_loops = true;
        acl::output_stats lstats;
        acl::compressed_tracks* acl_ct = nullptr;
        assert(acl::compress_track_list(alloc, acl_loop_arr, lset, acl_ct, lstats).empty());
        const uint32_t expected_stored = exact_loop ? 60U : 61U;
        assert(acl_ct->get_num_samples_per_track() == expected_stored);
        assert(std::fabs(acl_ct->get_duration() - 2.0F) < 1.0e-5F);

        GdTracksInfo gd_loop_info{};
        assert(gd_validate_tracks(
            reinterpret_cast<const uint8_t*>(acl_ct), acl_ct->get_size(), 1, &gd_loop_info) == GD_OK);
        assert(gd_loop_info.num_samples == expected_stored);
        assert(std::fabs(gd_loop_info.duration - 2.0F) < 1.0e-5F);

        // B. gidgee compresses with optimize_loops = 1 -> verify in ACL
        GdCompressOptions gopts;
        gd_compress_options_init(&gopts);
        gopts.precision = 0.0001F;
        gopts.shell_distance = 0.5F;
        gopts.optimize_loops = 1;
        std::vector<uint8_t> gbuf(65536);
        size_t glen = 0;
        assert(gd_compress_vqvf(
            lposes.data(), lparents.data(), nb, ns, sr,
            GD_TRACK_VQVF, &gopts, gbuf.data(), gbuf.size(), &glen) == GD_OK);

        GdTracksInfo gself_info{};
        assert(gd_validate_tracks(gbuf.data(), glen, 1, &gself_info) == GD_OK);
        assert(gself_info.num_samples == expected_stored);
        assert(std::fabs(gself_info.duration - 2.0F) < 1.0e-5F);

        uint8_t* g_aligned = static_cast<uint8_t*>(alloc.allocate(glen, 16));
        std::memcpy(g_aligned, gbuf.data(), glen);
        acl::error_result gerr;
        const acl::compressed_tracks* g_as_acl = acl::make_compressed_tracks(g_aligned, &gerr);
        assert(g_as_acl != nullptr && gerr.empty() && g_as_acl->is_valid(true).empty());
        assert(g_as_acl->get_num_samples_per_track() == expected_stored);
        assert(std::fabs(g_as_acl->get_duration() - 2.0F) < 1.0e-5F);

        // Verify wrap-boundary interpolation at t = 59.5 / 30 = 1.983333 s and t = 2.0 s
        const float test_times[2] = { 59.5F / 30.0F, 2.0F };
        for (int ti = 0; ti < 2; ++ti) {
            const float tt = test_times[ti];
            acl::decompression_context<acl::default_transform_decompression_settings> actx1, actx2;
            assert(actx1.initialize(*acl_ct));
            assert(actx2.initialize(*g_as_acl));
            actx1.seek(tt, acl::sample_rounding_policy::none);
            actx2.seek(tt, acl::sample_rounding_policy::none);
            std::vector<GdVqv> p_acl_acl, p_acl_gd;
            CppPoseWriter w1(p_acl_acl, nb, true), w2(p_acl_gd, nb, true);
            actx1.decompress_tracks(w1);
            actx2.decompress_tracks(w2);

            std::vector<GdVqv> p_gd_acl(nb), p_gd_gd(nb);
            assert(gd_decompress_vqvf(
                reinterpret_cast<const uint8_t*>(acl_ct), acl_ct->get_size(),
                tt, GD_ROUND_NONE, GD_LOOP_AS_COMPRESSED, p_gd_acl.data(), nb) == GD_OK);
            assert(gd_decompress_vqvf(
                gbuf.data(), glen,
                tt, GD_ROUND_NONE, GD_LOOP_AS_COMPRESSED, p_gd_gd.data(), nb) == GD_OK);

            assert(max_pose_diff(p_acl_acl, p_gd_acl, true) < 1.0e-4F);
            assert(max_pose_diff(p_acl_gd, p_gd_gd, true) < 1.0e-4F);
            assert(max_pose_diff(p_acl_acl, p_gd_gd, true) < 5.0e-4F);
            ++total_checks;
        }

        alloc.deallocate(g_aligned, glen);
        alloc.deallocate(acl_ct, acl_ct->get_size());
    }

    std::printf("ALL %u UPSTREAM C++ ACL v2.2.0 <-> RUST GIDGEE BIDIRECTIONAL CHECKS PASSED!\n", total_checks);
    return 0;
}
