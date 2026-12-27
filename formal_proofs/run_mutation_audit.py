#!/usr/bin/env python3
"""
Automated 24-Mutant Semantic Mutation Testing Suite for `gidgee`, `gidgee-ffi`, and `gidgee-wasm`.

Stages an isolated copy of `gidgee` (paired with sibling `mulga`), injects 24 load-bearing
semantic mutations across `bitstream`, `types`, `track_array`, `decompress`, `compress`,
`gidgee-ffi`, and `gidgee-wasm`, and enforces a 100% (24/24) mutation kill score.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

WS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MULGA_ROOT = os.path.abspath(os.path.join(WS_ROOT, "..", "mulga"))
SHARED_TARGET = os.environ.get("CARGO_TARGET_DIR", os.path.join(WS_ROOT, "target"))

MUTANTS = [
    # --- crates/gidgee/src/bitstream.rs ---
    (
        "M01_fnv1a_offset_basis",
        "crates/gidgee/src/bitstream.rs",
        "let mut acc: u32 = 0x811c_9dc5;",
        "let mut acc: u32 = 0x811c_9dc4;",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M02_fnv1a_prime_multiplier",
        "crates/gidgee/src/bitstream.rs",
        "acc = acc.wrapping_mul(0x0100_0193);",
        "acc = acc.wrapping_mul(0x0100_0195);",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M03_align_to_power_of_two_mask",
        "crates/gidgee/src/bitstream.rs",
        "Some(v) => Some(v & !mask),",
        "Some(v) => Some(v & mask),",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M04_segment_raw_bitrate_31_remap",
        "crates/gidgee/src/bitstream.rs",
        "K_SEGMENT_RAW_BITS_MARKER => Some(32),",
        "K_SEGMENT_RAW_BITS_MARKER => Some(31),",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M05_pack_scalar_unsigned_symmetric_round",
        "crates/gidgee/src/bitstream.rs",
        "let rounded = scaled.round_symmetric() as u32;",
        "let rounded = (scaled * 0.5).round_symmetric() as u32;",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M06_encode_dropped_component_mapping",
        "crates/gidgee/src/bitstream.rs",
        "(component.wrapping_add(1)) & 3",
        "(component.wrapping_add(2)) & 3",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M07_quat_extract_kept_hemisphere_sign",
        "crates/gidgee/src/bitstream.rs",
        "let sign = if arr[idx].is_sign_negative() {\n        -1.0\n    } else {\n        1.0\n    };",
        "let sign = if arr[idx].is_sign_negative() {\n        1.0\n    } else {\n        -1.0\n    };",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M08_bit30_x_lo_y_hi_swap",
        "crates/gidgee/src/bitstream.rs",
        "let enc_hi = u8::from((yb & DROPPED_COMPONENT_FLOAT_BIT) != 0) << 1;",
        "let enc_hi = u8::from((yb & DROPPED_COMPONENT_FLOAT_BIT) != 0);",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M09_bitstream_oob_guard",
        "crates/gidgee/src/bitstream.rs",
        "if end_bit > total_bits {",
        "if end_bit > total_bits + 8 {",
        ["-p", "gidgee", "--lib"],
    ),
    # --- crates/gidgee/src/types.rs ---
    (
        "M10_rounding_policy_floor_vs_ceil",
        "crates/gidgee/src/types.rs",
        "Self::Floor => 0.0,\n            Self::Ceil => 1.0,",
        "Self::Floor => 1.0,\n            Self::Ceil => 0.0,",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M11_rounding_policy_nearest_threshold",
        "crates/gidgee/src/types.rs",
        "Self::Nearest => libm::floorf(clamped + 0.5),",
        "Self::Nearest => libm::floorf(clamped + 0.1),",
        ["-p", "gidgee", "--lib"],
    ),
    # --- crates/gidgee/src/track_array.rs ---
    (
        "M12_shell_metric_parent_composition",
        "crates/gidgee/src/track_array.rs",
        "let combined = parent * norm_local;",
        "let combined = norm_local;",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    (
        "M13_shell_metric_distance_sqrt",
        "crates/gidgee/src/track_array.rs",
        "wide::f32x4::splat(max_sq).sqrt().to_array()[0]",
        "0.0",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    # --- crates/gidgee/src/decompress.rs ---
    (
        "M14_tracks_view_hash_verification",
        "crates/gidgee/src/decompress.rs",
        "if actual_hash != expected_hash {",
        "if false && actual_hash != expected_hash {",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    (
        "M15_uninitialized_context_seek_guard",
        "crates/gidgee/src/decompress.rs",
        "self.alpha = 0.0;\n            self.ctx_flags |= CTX_HAS_SEEKED;",
        "self.alpha = 0.0;\n            self.ctx_flags &= !CTX_HAS_SEEKED;",
        ["-p", "gidgee", "--lib"],
    ),
    (
        "M16_sub_track_type_msb_shift",
        "crates/gidgee/src/decompress.rs",
        "let shift = (15 - (track_idx % 16)) * 2;",
        "let shift = (track_idx % 16) * 2;",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    (
        "M17_clip_rot_range_soa_extent_offset",
        "crates/gidgee/src/decompress.rs",
        "read_f32_le_fast(blk, stride * 3 + l4),",
        "read_f32_le_fast(blk, l4),",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    (
        "M18_stripped_keyframe_msb_prefix_popcount",
        "crates/gidgee/src/decompress.rs",
        "let stored = (tier0_mask & prefix_mask).count_ones() as usize;",
        "let stored = 0_usize;",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    # --- crates/gidgee/src/compress.rs ---
    (
        "M19_num_anim_var_4track_rot_padding",
        "crates/gidgee/src/compress.rs",
        "num_anim_r.next_multiple_of(4)",
        "num_anim_r",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    (
        "M20_segment_range_u8_extent",
        "crates/gidgee/src/compress.rs",
        "out[k + 3] = max_u8.saturating_sub(min_u8);",
        "out[k + 3] = 0;",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    (
        "M21_uniform_scale_vqsf_flag",
        "crates/gidgee/src/compress.rs",
        "let has_uniform_scale = ttype == TrackType8::Vqsf;",
        "let has_uniform_scale = false;",
        ["-p", "gidgee", "--test", "behavior_parity"],
    ),
    # --- crates/gidgee-ffi/src/lib.rs ---
    (
        "M22_ffi_null_pointer_rejection",
        "crates/gidgee-ffi/src/lib.rs",
        "if buf.is_null() {\n        return GD_ERR_NULL_PTR;\n    }",
        "if buf.is_null() {\n        return GD_OK;\n    }",
        ["-p", "gidgee-ffi", "--lib"],
    ),
    (
        "M23_ffi_default_rotation_format_v13",
        "crates/gidgee-ffi/src/lib.rs",
        "rotation_format: 5, // QuatfDropLargestVariable",
        "rotation_format: 0, // QuatfFull",
        ["-p", "gidgee-ffi", "--lib"],
    ),
    # --- crates/gidgee-wasm/src/lib.rs ---
    (
        "M24_wasm_decompress_translation_offset",
        "crates/gidgee-wasm/src/lib.rs",
        "dst[4..7].copy_from_slice(&t);",
        "dst[4..7].copy_from_slice(&[0.0, 0.0, 0.0]);",
        ["-p", "gidgee-wasm", "--lib"],
    ),
]


def main() -> None:
    assert len(MUTANTS) == 24, f"Expected 24 mutants, found {len(MUTANTS)}"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="gidgee_mutants_") as tmp_parent:
        if os.path.exists(MULGA_ROOT):
            os.symlink(MULGA_ROOT, os.path.join(tmp_parent, "mulga"))
        work = os.path.join(tmp_parent, "gidgee")
        shutil.copytree(
            WS_ROOT,
            work,
            ignore=shutil.ignore_patterns("target", "node_modules", "pkg", "dist", ".git"),
        )

        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = os.path.join(SHARED_TARGET, "mutants_cache")
        env["PROPTEST_CASES"] = "8"

        # Warm baseline build & confirm green baseline
        for args in (
            ["-p", "gidgee", "--lib"],
            ["-p", "gidgee", "--test", "behavior_parity"],
            ["-p", "gidgee-ffi", "--lib"],
            ["-p", "gidgee-wasm", "--lib"],
        ):
            r = subprocess.run(
                ["cargo", "test", "--quiet"] + args,
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                print(f"[FAIL] Baseline test failed on {args}:\n{r.stdout}\n{r.stderr}")
                sys.exit(1)

        survived = []
        killed = 0
        for mid, rel_file, orig, mut, test_args in MUTANTS:
            fpath = os.path.join(work, rel_file)
            with open(fpath) as f:
                src = f.read()
            if orig not in src:
                print(f"[ERROR] Anchor snippet not found for {mid} in {rel_file}")
                sys.exit(1)
            with open(fpath, "w") as f:
                f.write(src.replace(orig, mut, 1))

            try:
                res = subprocess.run(
                    ["cargo", "test", "--quiet"] + test_args,
                    cwd=work,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if res.returncode == 0:
                    print(f"[SURVIVED] {mid:<44} ({rel_file})")
                    survived.append(mid)
                else:
                    killed += 1
                    print(f"[KILLED]   {mid:<44} ({rel_file})")
            except subprocess.TimeoutExpired:
                killed += 1
                print(f"[KILLED/TIMEOUT] {mid:<38} ({rel_file})")
            finally:
                with open(fpath, "w") as f:
                    f.write(src)

        dt = time.perf_counter() - t0
        print(
            f"Gidgee Mutation Audit Summary: {killed}/{len(MUTANTS)} killed, "
            f"{len(survived)} survived ({dt:.1f}s)."
        )
        if survived:
            print(f"[FAIL] Surviving mutants: {survived}")
            sys.exit(1)
        print("100.0% mutation kill score achieved (24/24 killed, 0 surviving mutants).")


if __name__ == "__main__":
    main()
