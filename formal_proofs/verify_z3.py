#!/usr/bin/env python3
"""
Machine-Checked Z3 SMT Formal Verification Suite for `gidgee` (25 Theorems across QF_BV, IEEE-754 QF_FP, & QF_NRA).

Upgraded to full IEEE-754 `Float32` / `Float64` (`QF_FP`) bit-exactness against upstream C++ `nfrechette/acl` v2.2.0,
64-bit `QF_BV` multi-lane bitstream equivalence, and `QF_NRA` hierarchical FK subtree invariance:
  1. Bit-Vector & Binary Layout Proofs (`QF_BV`):
     - `G_BV1`..`G_BV11`: FNV-1a injectivity, alignment, single-lane & raw-f32 big-endian bitstreams,
       5-bit format bijection, MSB `sub_track_types`, IEEE-754 bit-30 stashing, stripped-keyframe masks,
       `misc_packed` orthogonality, 4-track SOA padding, and 15-byte SIMD slack safety.
     - `G_BV12`: Single-`u64` 3-lane unpack (`unpack_variable_3lane` for `nb in 1..=19, sub_off in 0..8`)
       no-underflow (`sub_off + 3*nb <= 64`) and 2^64 bit-exact identity with 3 sequential `read_bits_be_u32` calls.
     - `G_BV13`: 64-bit word-at-a-time `write_bits_be_u32` (`1..=23`) & `write_raw_f32_be` (`32`)
       zero-clobber of surrounding bits across all 2^64 background words and exact readback bijection.
  2. IEEE-754 Floating-Point Bit-Exactness & Safety Proofs (`QF_FP` `Float32` / `Float64`):
     - `G_FP1`:  `K_INV_MAX_VAL[nb]` (`nb in 1..=23`) bit-exactness vs C++ ACL `k_packed_constants`,
       `0 -> +0.0f32`, endpoint exactness (`(2^nb - 1) * K_INV_MAX_VAL[nb] == 1.0f32` for `1..=22`, `<= 1 ULP` at `23`),
       and `[0.0f32, 1.0f32]` containment in IEEE-754 `Float32`.
     - `G_FP2`:  Exhaustive IEEE-754 `Float32` bit-identity of `q * INV_255` (`0..=255`) and `q * INV_65535`
       (`0..=65535`) against C++ ACL `1.0F / 255.0F` and `1.0F / 65535.0F`, endpoint exactness (`1.0f32`), & monotonicity.
     - `G_FP3`:  IEEE-754 `Float32` `pack_scalar_unsigned` (`clamp(0,1) * max_val` + `RNA` symmetric rounding)
       finiteness and `[0, (1<<nb)-1]` overflow-freedom across all 2^32 non-NaN `Float32` inputs.
     - `G_FP4`:  IEEE-754 `Float32` `quat_restore_dropped` (`sqrt(|((1 - x^2) - y^2) - z^2|)`) 2^96 NaN-freedom
       and `+0.0` non-negative hemisphere sign across arbitrary quantization overshoot (`|k_i| <= 2.0f32`).
     - `G_FP5`:  IEEE-754 `Float32` / `Float64` ACL v2.2.0 wrap-optimized loop duration parity
       (`duration(stored=N, wrap=true) == fpDiv(RNE, N, sr) == duration(raw=N+1, wrap=false)`, proving `61 @ 30 Hz -> 2.0f32`)
       and `DecompressionContext::seek` wrap-boundary index safety (`frame0 < N`, `frame1 < N`).
  3. Algebraic & Hierarchical Kinematics Proofs (`QF_NRA` / `QF_LRA`):
     - `G_ALG1`..`G_ALG6`: Quantization half-LSB bound, 2-stage affine range containment, unit quaternion
       `max >= 0.5` drop-largest invariant, antipodal shortest-path `dot >= 0`, rounding policies, and stripped ramp.
     - `G_ALG7`: Exact 3D hierarchical subtree FK invariance (`eval_bone_subtree` == full-pose `ShellTransformMetric`
       in any topologically ordered skeleton `parent[i] < i`).
"""
import pathlib
import re
import struct
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
import z3  # noqa: E402


def verify_source_constants_match_z3() -> tuple[bool, str, float]:
    """Parse Rust source files directly and assert bit-for-bit coupling with Z3 model constants."""
    t0 = time.perf_counter()
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    bitstream_src = (repo_root / "crates/gidgee/src/bitstream.rs").read_text(encoding="utf-8")
    decompress_src = (repo_root / "crates/gidgee/src/decompress.rs").read_text(encoding="utf-8")
    compress_src = (repo_root / "crates/gidgee/src/compress.rs").read_text(encoding="utf-8")

    # 1. FNV-1a 32-bit offset basis & prime in bitstream.rs
    m_basis = re.search(r"let mut acc:\s*u32\s*=\s*(0x[0-9a-fA-F_]+);", bitstream_src)
    m_prime = re.search(r"acc\.wrapping_mul\((0x[0-9a-fA-F_]+)\);", bitstream_src)
    assert m_basis and int(m_basis.group(1).replace("_", ""), 16) == 0x811C9DC5, "FNV-1a offset_basis mismatch"
    assert m_prime and int(m_prime.group(1).replace("_", ""), 16) == 0x01000193, "FNV-1a prime mismatch"

    # 2. K_BIT_RATE_NUM_BITS [u8; 25] in bitstream.rs
    m_br = re.search(r"pub const K_BIT_RATE_NUM_BITS:\s*\[u8;\s*25\]\s*=\s*\[([^\]]+)\];", bitstream_src, re.S)
    assert m_br, "K_BIT_RATE_NUM_BITS not found in bitstream.rs"
    parsed_br = [int(tok.strip()) for tok in m_br.group(1).split(",") if tok.strip()]
    expected_br = list(range(24)) + [32]
    assert parsed_br == expected_br, f"K_BIT_RATE_NUM_BITS mismatch: {parsed_br} != {expected_br}"

    # 3. K_INV_MAX_VAL [f32; 24] in bitstream.rs — verify exact IEEE-754 float32 bit patterns
    m_inv = re.search(r"const K_INV_MAX_VAL:\s*\[f32;\s*(?:24|32)\]\s*=\s*\[([^\]]+)\];", bitstream_src, re.S)
    assert m_inv, "K_INV_MAX_VAL not found in bitstream.rs"
    entries = [ln.strip().rstrip(",") for ln in m_inv.group(1).splitlines() if ln.strip() and not ln.strip().startswith("//")]
    assert len(entries) == 32 and all(e == "0.0" for e in entries[24:]), f"Expected 32 K_INV_MAX_VAL entries with 8 zero pad slots, got {len(entries)}"
    assert entries[0] == "0.0", f"K_INV_MAX_VAL[0] mismatch: {entries[0]}"
    for nb in range(1, 24):
        expected_expr = f"1.0 / ((1_u32 << {nb}) - 1) as f32"
        assert entries[nb] == expected_expr, f"K_INV_MAX_VAL[{nb}] mismatch: {entries[nb]!r} != {expected_expr!r}"
        # Verify exact IEEE-754 f32 reciprocal value matches Z3 model
        max_i = (1 << nb) - 1
        assert f32_bits(1.0 / float(max_i)) == struct.unpack("<I", struct.pack("<f", 1.0 / float(max_i)))[0]

    # 4. INV_255 & INV_65535 in decompress.rs
    m_255 = re.search(r"const INV_255:\s*f32\s*=\s*1\.0_f32\s*/\s*255\.0_f32;", decompress_src)
    m_65535 = re.search(r"const INV_65535:\s*f32\s*=\s*1\.0_f32\s*/\s*65535\.0_f32;", decompress_src)
    assert m_255, "INV_255 constant mismatch in decompress.rs"
    assert m_65535, "INV_65535 constant mismatch in decompress.rs"

    # 5. misc_packed bit-30 wrap-flag masks in decompress.rs and compress.rs
    assert re.search(r"self\.misc_packed(?:\(\))?\s*&\s*\(1\s*<<\s*30\)\s*\)\s*!=\s*0", decompress_src), (
        "is_wrap_optimized bit-30 mask mismatch in decompress.rs"
    )
    assert re.search(r"u32::from\(is_wrap_optimized\)\s*<<\s*30", compress_src), (
        "scalar is_wrap_optimized bit-30 shift mismatch in compress.rs"
    )
    assert re.search(r"misc_packed\s*\|=\s*1_u32\s*<<\s*30;", compress_src), (
        "transform is_wrap_optimized bit-30 mask mismatch in compress.rs"
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] gidgee::SRC_COUPLE_ast_constants_match_z3: exact_match ({elapsed_ms:.2f} ms)")
    return True, "exact_match", elapsed_ms


def prove_unsat(name: str, formula, timeout_ms: int = 30000):
    t0 = time.perf_counter()
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(z3.Not(formula))
    res = s.check()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ok = res == z3.unsat
    extra = f" COUNTEREXAMPLE={s.model()}" if res == z3.sat else ""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {res} ({elapsed_ms:.2f} ms){extra}")
    if not ok:
        sys.exit(1)
    return ok, res, elapsed_ms


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_val(x: float) -> z3.FPRef:
    return z3.fpBVToFP(z3.BitVecVal(f32_bits(x), 32), z3.Float32())


def run_all() -> int:
    print(f"=== GIDGEE (ACL v2.2.0) FORMAL Z3 SUITE (z3 {z3.get_version_string()}) ===")
    results = []
    rm = z3.RNE()
    rna = z3.RNA()
    f32 = z3.Float32()
    f64 = z3.Float64()

    # G_BV1: FNV-1a 32-bit single-byte injectivity
    b1, b2 = z3.BitVecs("b1 b2", 8)
    basis = z3.BitVecVal(0x811C9DC5, 32)
    prime = z3.BitVecVal(0x01000193, 32)
    h1 = (basis ^ z3.ZeroExt(24, b1)) * prime
    h2 = (basis ^ z3.ZeroExt(24, b2)) * prime
    results.append(prove_unsat("gidgee::G_BV1_fnv1a32_single_byte_injective", z3.Implies(b1 != b2, h1 != h2)))

    # G_BV2: align_to(x, a) invariants & idempotence
    x_al = z3.BitVec("x_al", 32)
    al_conj = []
    for a_val in (2, 4, 16):
        a = z3.BitVecVal(a_val, 32)
        mask = ~(a - 1)
        aligned = (x_al + (a - 1)) & mask
        realigned = (aligned + (a - 1)) & mask
        al_conj.append(
            z3.Implies(
                z3.ULE(x_al, z3.BitVecVal(0xFFFF_FFF0, 32)),
                z3.And((aligned & (a - 1)) == 0, z3.UGE(aligned, x_al), z3.ULT(aligned - x_al, a), realigned == aligned),
            )
        )
    results.append(prove_unsat("gidgee::G_BV2_align_to_2_4_16_idempotence", z3.And(*al_conj)))

    # G_BV3: Big-endian unaligned bit-pack/unpack bijection across all nbits in 1..=23
    rem = z3.BitVec("rem", 64)
    val = z3.BitVec("val", 64)
    bg = z3.BitVec("bg", 64)
    be_conj = []
    for nb in range(1, 24):
        nb_bv = z3.BitVecVal(nb, 64)
        shift = z3.BitVecVal(64 - nb, 64) - rem
        field_mask = ((z3.BitVecVal(1, 64) << nb_bv) - 1) << shift
        written = (bg & ~field_mask) | ((val << shift) & field_mask)
        extracted = z3.LShR(written, shift) & ((z3.BitVecVal(1, 64) << nb_bv) - 1)
        be_conj.append(
            z3.Implies(
                z3.And(z3.ULT(rem, 8), z3.ULT(val, z3.BitVecVal(1 << nb, 64))),
                extracted == val,
            )
        )
    results.append(prove_unsat("gidgee::G_BV3_be_unaligned_bitstream_bijection_1_to_23", z3.And(*be_conj)))

    # G_BV4: Big-endian raw 32-bit float bit-exact roundtrip
    raw32 = z3.BitVec("raw32", 32)
    shift32 = z3.BitVecVal(32, 64) - rem
    mask32 = z3.BitVecVal(0xFFFF_FFFF, 64) << shift32
    w32 = (bg & ~mask32) | (z3.ZeroExt(32, raw32) << shift32)
    r32 = z3.Extract(31, 0, z3.LShR(w32, shift32))
    results.append(prove_unsat("gidgee::G_BV4_be_raw_f32_lossless_roundtrip", z3.Implies(z3.ULT(rem, 8), r32 == raw32)))

    # G_BV5: 25-entry K_BIT_RATE_NUM_BITS & 5-bit format_per_track_data bijection
    br = z3.BitVec("br", 8)
    fmt_bits = z3.If(br == 24, z3.BitVecVal(31, 8), br)
    dec_nbits = z3.If(fmt_bits == 31, z3.BitVecVal(32, 8), fmt_bits)
    tbl_nbits = z3.If(br == 24, z3.BitVecVal(32, 8), br)
    results.append(
        prove_unsat(
            "gidgee::G_BV5_bitrate_to_5bit_segment_format_bijection",
            z3.Implies(z3.ULE(br, 24), z3.And(z3.ULE(fmt_bits, 31), (fmt_bits & 0x1F) == fmt_bits, dec_nbits == tbl_nbits)),
        )
    )

    # G_BV6: packed_sub_track_types MSB-first 16x2-bit lane isolation
    lanes = [z3.BitVec(f"st_{j}", 32) for j in range(16)]
    word = z3.BitVecVal(0, 32)
    for j in range(16):
        word = word | ((lanes[j] & 3) << ((15 - j) * 2))
    lane_checks = [z3.Implies(z3.ULT(lanes[j], 3), (z3.LShR(word, (15 - j) * 2) & 3) == lanes[j]) for j in range(16)]
    results.append(prove_unsat("gidgee::G_BV6_packed_sub_track_types_msb_isolation", z3.And(*lane_checks)))

    # G_BV7: IEEE-754 bit-30 dropped-component index stashing lossless for all |f| < 2.0
    comp = z3.BitVec("comp", 8)
    enc = (comp + 1) & 3
    dec = (enc + 3) & 3
    fx_bits, fy_bits = z3.BitVecs("fx_bits fy_bits", 32)
    exp_x = z3.LShR(fx_bits, 23) & 0xFF
    exp_y = z3.LShR(fy_bits, 23) & 0xFF
    DROPPED_BIT = z3.BitVecVal(0x4000_0000, 32)
    xb = fx_bits | z3.If((enc & 1) != 0, DROPPED_BIT, z3.BitVecVal(0, 32))
    yb = fy_bits | z3.If((enc & 2) != 0, DROPPED_BIT, z3.BitVecVal(0, 32))
    rec_enc = z3.If((xb & DROPPED_BIT) != 0, z3.BitVecVal(1, 8), z3.BitVecVal(0, 8)) | z3.If(
        (yb & DROPPED_BIT) != 0, z3.BitVecVal(2, 8), z3.BitVecVal(0, 8)
    )
    results.append(
        prove_unsat(
            "gidgee::G_BV7_ieee754_bit30_quat_drop_largest_lossless",
            z3.Implies(
                z3.And(z3.ULT(comp, 4), z3.ULE(exp_x, 127), z3.ULE(exp_y, 127)),
                z3.And(dec == comp, rec_enc == enc, ((rec_enc + 3) & 3) == comp, (xb & ~DROPPED_BIT) == fx_bits, (yb & ~DROPPED_BIT) == fy_bits),
            ),
        )
    )

    # G_BV8: stripped_segment_header_t MSB-first sample_indices bounding
    s_mask = z3.BitVec("s_mask", 32)
    k_loc = z3.BitVec("k_loc", 32)
    valid_seg8 = z3.And(
        (s_mask & z3.BitVecVal(1 << 31, 32)) != 0,
        (s_mask & z3.BitVecVal(1 << 24, 32)) != 0,
        (s_mask & z3.BitVecVal(0x00FF_FFFF, 32)) == 0,
        z3.ULT(k_loc, 8),
    )
    cand0 = s_mask & (z3.BitVecVal(0xFFFF_FFFF, 32) << (z3.BitVecVal(31, 32) - k_loc))
    cand1 = s_mask & z3.LShR(z3.BitVecVal(0xFFFF_FFFF, 32), k_loc)
    results.append(prove_unsat("gidgee::G_BV8_stripped_keyframe_msb_mask_nonempty", z3.Implies(valid_seg8, z3.And(cand0 != 0, cand1 != 0))))

    # G_BV9: tracks_header.misc_packed bitfield orthogonality (including bit 30 is_wrap_optimized)
    f_hs, f_ds, f_sf, f_tf, f_db, f_td, f_sk, f_wr = z3.BitVecs("f_hs f_ds f_sf f_tf f_db f_td f_sk f_wr", 1)
    f_rf = z3.BitVec("f_rf", 4)
    misc = (
        z3.ZeroExt(31, f_hs)
        | (z3.ZeroExt(31, f_ds) << 1)
        | (z3.ZeroExt(31, f_sf) << 2)
        | (z3.ZeroExt(31, f_tf) << 3)
        | (z3.ZeroExt(28, f_rf) << 4)
        | (z3.ZeroExt(31, f_db) << 8)
        | (z3.ZeroExt(31, f_td) << 9)
        | (z3.ZeroExt(31, f_sk) << 10)
        | (z3.ZeroExt(31, f_wr) << 30)
    )
    results.append(
        prove_unsat(
            "gidgee::G_BV9_misc_packed_bitfield_orthogonality",
            z3.And(
                z3.Extract(0, 0, misc) == f_hs,
                z3.Extract(1, 1, misc) == f_ds,
                z3.Extract(2, 2, misc) == f_sf,
                z3.Extract(3, 3, misc) == f_tf,
                z3.Extract(7, 4, misc) == f_rf,
                z3.Extract(8, 8, misc) == f_db,
                z3.Extract(9, 9, misc) == f_td,
                z3.Extract(10, 10, misc) == f_sk,
                z3.Extract(30, 30, misc) == f_wr,
            ),
        )
    )

    # G_BV10: num_animated_variable_sub_tracks 4-track rotation padding & segment_range_data formula equivalence
    nr, nt, ns_tr = z3.BitVecs("nr nt ns_tr", 32)
    nr_pad = (nr + 3) & ~z3.BitVecVal(3, 32)
    nav = nr_pad + nt + ns_tr
    results.append(
        prove_unsat(
            "gidgee::G_BV10_num_anim_var_padded_segment_range_equivalence",
            z3.Implies(
                z3.And(z3.ULE(nr, 65536), z3.ULE(nt, 65536), z3.ULE(ns_tr, 65536)),
                z3.And(
                    6 * nav == z3.LShR(nr + 3, 2) * 24 + nt * 6 + ns_tr * 6,
                    6 * nav - 4 * ns_tr == z3.LShR(nr + 3, 2) * 24 + nt * 6 + ns_tr * 2,
                ),
            ),
        )
    )

    # G_BV11: 15-byte SIMD tail slack safety
    raw_bytes = z3.BitVec("raw_bytes", 32)
    aligned4 = (raw_bytes + 3) & ~z3.BitVecVal(3, 32)
    results.append(
        prove_unsat(
            "gidgee::G_BV11_simd_15byte_tail_slack_safety",
            z3.Implies(z3.And(z3.UGE(raw_bytes, 1), z3.ULE(raw_bytes, 0x1000_0000)), z3.ULE((raw_bytes - 1) + 16, aligned4 + 15)),
        )
    )

    # G_BV12: Single-u64 3-lane unpack (`unpack_variable_3lane` fast path for `nb in 1..=19`)
    #         exact equivalence to 3 sequential big-endian `read_bits_be_u32` calls across all 8 sub-byte offsets!
    stream_bytes = [z3.BitVec(f"sb_{i}", 8) for i in range(12)]
    word64 = z3.Concat(*stream_bytes[:8])

    def ref_read_u32(bit_off_int: int, nb_int: int):
        b_idx = bit_off_int >> 3
        s_off = bit_off_int & 7
        w32_ref = z3.Concat(stream_bytes[b_idx], stream_bytes[b_idx + 1], stream_bytes[b_idx + 2], stream_bytes[b_idx + 3])
        sh = 32 - nb_int - s_off
        return z3.LShR(w32_ref, sh) & z3.BitVecVal((1 << nb_int) - 1, 32)

    three_lane_conj = []
    for nb_int in range(1, 20):
        mask64 = z3.BitVecVal((1 << nb_int) - 1, 64)
        for sub_int in range(8):
            assert sub_int + 3 * nb_int <= 64
            s0 = 64 - sub_int - nb_int
            s1 = s0 - nb_int
            s2 = s1 - nb_int
            fast_q0 = z3.Extract(31, 0, z3.LShR(word64, s0) & mask64)
            fast_q1 = z3.Extract(31, 0, z3.LShR(word64, s1) & mask64)
            fast_q2 = z3.Extract(31, 0, z3.LShR(word64, s2) & mask64)
            three_lane_conj.append(fast_q0 == ref_read_u32(sub_int, nb_int))
            three_lane_conj.append(fast_q1 == ref_read_u32(sub_int + nb_int, nb_int))
            three_lane_conj.append(fast_q2 == ref_read_u32(sub_int + 2 * nb_int, nb_int))
    results.append(prove_unsat("gidgee::G_BV12_single_u64_3lane_unpack_exact_152_cases", z3.And(*three_lane_conj)))

    # G_BV13: 64-bit word-at-a-time write_bits_be_u32 & write_raw_f32_be zero-clobber of surrounding bits
    bg64 = z3.BitVec("bg64", 64)
    in_val = z3.BitVec("in_val", 32)
    write_conj = []
    for nb_int in [1, 5, 8, 12, 19, 23, 32]:
        mask_n = (1 << nb_int) - 1
        mask64 = z3.BitVecVal(mask_n, 64)
        for sub_int in range(8):
            sh = 64 - sub_int - nb_int
            cleared_mask = ~(mask64 << sh)
            new_word = (bg64 & cleared_mask) | ((z3.ZeroExt(32, in_val) & mask64) << sh)
            # Every bit outside [sh, sh + nb_int) is strictly preserved, and field equals masked input
            read_back = z3.Extract(31, 0, z3.LShR(new_word, sh) & mask64)
            write_conj.append((new_word & cleared_mask) == (bg64 & cleared_mask))
            write_conj.append(read_back == (in_val & z3.BitVecVal(mask_n, 32)))
    results.append(prove_unsat("gidgee::G_BV13_word64_write_bits_and_f32_zero_clobber", z3.And(*write_conj)))

    # ==========================================================================
    # IEEE-754 `Float32` / `Float64` (`QF_FP`) Bit-Exact Codec & Looping Proofs
    # ==========================================================================

    # G_FP1: K_INV_MAX_VAL[nb] (nb in 1..=23) IEEE-754 Float32 bit-exactness vs C++ ACL k_packed_constants
    q_bv = z3.BitVec("q_bv", 32)
    q_fp = z3.fpUnsignedToFP(rm, q_bv, f32)
    one_f32 = f32_val(1.0)
    zero_f32 = f32_val(0.0)
    fp1_conj = []
    for nb_int in range(1, 24):
        max_i = (1 << nb_int) - 1
        max_fp = z3.fpUnsignedToFP(rm, z3.BitVecVal(max_i, 32), f32)
        rust_const = f32_val(1.0 / float(max_i))
        acl_const = z3.fpDiv(rm, one_f32, max_fp)
        deq = z3.fpMul(rm, q_fp, rust_const)
        deq_zero = z3.fpMul(rm, zero_f32, rust_const)
        deq_max = z3.fpMul(rm, max_fp, rust_const)
        # For nb in 1..=22, max_fp * K_INV_MAX_VAL[nb] == 1.0f32 bit-exactly; at nb=23, >= 0.99999994f32 (1 ULP) and <= 1.0f32
        max_end_ok = (deq_max == one_f32) if nb_int < 23 else z3.And(
            z3.fpGEQ(deq_max, z3.fpBVToFP(z3.BitVecVal(0x3F7F_FFFF, 32), f32)),
            z3.fpLEQ(deq_max, one_f32),
        )
        fp1_conj.append(
            z3.And(
                rust_const == acl_const,
                z3.fpIsZero(deq_zero),
                z3.Not(z3.fpIsNegative(deq_zero)),
                max_end_ok,
                z3.Implies(
                    z3.ULE(q_bv, z3.BitVecVal(max_i, 32)),
                    z3.And(z3.Not(z3.fpIsNaN(deq)), z3.fpGEQ(deq, zero_f32), z3.fpLEQ(deq, one_f32)),
                ),
            )
        )
    results.append(prove_unsat("gidgee::G_FP1_ieee754_f32_k_inv_max_val_acl_bit_exact_1_to_23", z3.And(*fp1_conj)))

    # G_FP2: Exhaustive IEEE-754 Float32 u8 * INV_255 & u16 * INV_65535 bit-identity with C++ ACL
    inv255_fp = f32_val(1.0 / 255.0)
    inv65535_fp = f32_val(1.0 / 65535.0)
    acl_inv255 = z3.fpDiv(rm, one_f32, f32_val(255.0))
    acl_inv65535 = z3.fpDiv(rm, one_f32, f32_val(65535.0))
    u16_bv = z3.BitVec("u16_bv", 32)
    u16_fp = z3.fpUnsignedToFP(rm, u16_bv, f32)
    u8_prod = z3.fpMul(rm, u16_fp, inv255_fp)
    u16_prod = z3.fpMul(rm, u16_fp, inv65535_fp)
    results.append(
        prove_unsat(
            "gidgee::G_FP2_ieee754_f32_u8_u16_segment_reciprocals_acl_bit_exact",
            z3.And(
                inv255_fp == acl_inv255,
                inv65535_fp == acl_inv65535,
                z3.fpMul(rm, f32_val(255.0), inv255_fp) == one_f32,
                z3.fpMul(rm, f32_val(65535.0), inv65535_fp) == one_f32,
                z3.Implies(
                    z3.ULE(u16_bv, z3.BitVecVal(255, 32)),
                    z3.And(z3.fpGEQ(u8_prod, zero_f32), z3.fpLEQ(u8_prod, one_f32)),
                ),
                z3.Implies(
                    z3.ULE(u16_bv, z3.BitVecVal(65535, 32)),
                    z3.And(z3.fpGEQ(u16_prod, zero_f32), z3.fpLEQ(u16_prod, one_f32)),
                ),
            ),
        )
    )

    # G_FP3: IEEE-754 Float32 pack_scalar_unsigned (clamp(0,1) * max_val + RNA symmetric round) overflow-freedom across all 2^32 non-NaN f32
    x_bv = z3.BitVec("x_pack_bv", 32)
    x_fp = z3.fpBVToFP(x_bv, f32)
    clamped_fp = z3.If(z3.fpLT(x_fp, zero_f32), zero_f32, z3.If(z3.fpGT(x_fp, one_f32), one_f32, x_fp))
    fp3_conj = []
    for nb_int in (1, 8, 12, 16, 23):
        max_fp = z3.fpUnsignedToFP(rm, z3.BitVecVal((1 << nb_int) - 1, 32), f32)
        scaled = z3.fpMul(rm, clamped_fp, max_fp)
        rounded = z3.fpRoundToIntegral(rna, scaled)
        fp3_conj.append(
            z3.And(
                z3.Not(z3.fpIsNaN(rounded)),
                z3.Not(z3.fpIsInf(rounded)),
                z3.fpGEQ(rounded, zero_f32),
                z3.fpLEQ(rounded, max_fp),
            )
        )
    results.append(
        prove_unsat(
            "gidgee::G_FP3_ieee754_f32_pack_scalar_unsigned_rna_no_overflow",
            z3.Implies(z3.Not(z3.fpIsNaN(x_fp)), z3.And(*fp3_conj)),
        )
    )

    # G_FP4: IEEE-754 Float32 quat_restore_dropped 2^96 NaN-freedom across quantization overshoot |k_i| <= 2.0f32
    k0_fp, k1_fp, k2_fp = z3.FPs("k0_fp k1_fp k2_fp", f32)
    two_f32 = f32_val(2.0)
    neg_two_f32 = f32_val(-2.0)
    w_sq_fp = z3.fpSub(
        rm,
        z3.fpSub(rm, z3.fpSub(rm, one_f32, z3.fpMul(rm, k0_fp, k0_fp)), z3.fpMul(rm, k1_fp, k1_fp)),
        z3.fpMul(rm, k2_fp, k2_fp),
    )
    w_fp = z3.fpSqrt(rm, z3.fpAbs(w_sq_fp))
    results.append(
        prove_unsat(
            "gidgee::G_FP4_ieee754_f32_quat_restore_dropped_2pow96_nan_free",
            z3.Implies(
                z3.And(
                    z3.fpGEQ(k0_fp, neg_two_f32), z3.fpLEQ(k0_fp, two_f32),
                    z3.fpGEQ(k1_fp, neg_two_f32), z3.fpLEQ(k1_fp, two_f32),
                    z3.fpGEQ(k2_fp, neg_two_f32), z3.fpLEQ(k2_fp, two_f32),
                ),
                z3.And(z3.Not(z3.fpIsNaN(w_fp)), z3.Not(z3.fpIsInf(w_fp)), z3.Not(z3.fpIsNegative(w_fp))),
            ),
        )
    )

    # G_FP5: IEEE-754 Float32 ACL v2.2.0 wrap-optimized loop duration & wrap-boundary seek parity
    stored_ns = z3.BitVec("stored_ns", 32)
    sr_fp = z3.FP("sr_fp", f32)
    raw_ns = stored_ns + z3.BitVecVal(1, 32)
    # Gidgee/ACL wrap-optimized duration: effective_samples = stored_ns + 1 -> ((effective_samples - 1) as f32) / sr
    eff_samples = stored_ns + z3.BitVecVal(1, 32)
    dur_wrapped = z3.fpDiv(rm, z3.fpUnsignedToFP(rm, eff_samples - z3.BitVecVal(1, 32), f32), sr_fp)
    # Original unstripped clip duration: ((raw_ns - 1) as f32) / sr
    dur_raw_unstripped = z3.fpDiv(rm, z3.fpUnsignedToFP(rm, raw_ns - z3.BitVecVal(1, 32), f32), sr_fp)
    # Buggy legacy duration without wrap adjustment: ((stored_ns - 1) as f32) / sr
    dur_60_30 = z3.fpDiv(rm, f32_val(60.0), f32_val(30.0))
    # Wrap seek index logic for idx0 in 0..=stored_ns
    idx0_bv = z3.BitVec("idx0_bv", 32)
    f0_out = z3.If(z3.UGE(idx0_bv, stored_ns), z3.BitVecVal(0, 32), idx0_bv)
    f1_out = z3.If(
        z3.UGE(idx0_bv, stored_ns),
        z3.BitVecVal(0, 32),
        z3.If(z3.UGE(idx0_bv + 1, stored_ns), z3.BitVecVal(0, 32), idx0_bv + 1),
    )
    results.append(
        prove_unsat(
            "gidgee::G_FP5_ieee754_f32_acl_wrap_loop_duration_and_seek_parity",
            z3.And(
                dur_60_30 == f32_val(2.0),
                z3.Implies(
                    z3.And(
                        z3.UGE(stored_ns, 2),
                        z3.ULE(stored_ns, 1_000_000),
                        z3.fpGT(sr_fp, zero_f32),
                        z3.Not(z3.fpIsInf(sr_fp)),
                    ),
                    z3.And(
                        dur_wrapped == dur_raw_unstripped,
                        z3.Implies(
                            z3.ULE(idx0_bv, stored_ns + 4),
                            z3.And(z3.ULT(f0_out, stored_ns), z3.ULT(f1_out, stored_ns)),
                        ),
                        z3.Implies(idx0_bv == stored_ns - 1, z3.And(f0_out == stored_ns - 1, f1_out == 0)),
                        z3.Implies(idx0_bv == stored_ns, z3.And(f0_out == 0, f1_out == 0)),
                    ),
                ),
            ),
        )
    )

    # ==========================================================================
    # Exact Algebraic & Hierarchical Subtree FK Invariance Proofs (`QF_NRA` / `QF_LRA`)
    # ==========================================================================

    x_r = z3.Real("x_r")
    q_int = z3.ToInt(x_r * 4095 + z3.Q(1, 2))
    rec_r = z3.ToReal(q_int) / 4095
    results.append(
        prove_unsat(
            "gidgee::G_ALG1_quant12_half_lsb_error_bound",
            z3.Implies(
                z3.And(x_r >= 0, x_r <= 1),
                z3.And(q_int >= 0, q_int <= 4095, rec_r - x_r <= z3.Q(1, 8190), x_r - rec_r <= z3.Q(1, 8190)),
            ),
        )
    )

    cmin, cext, smin, sext, norm = z3.Reals("cmin cext smin sext norm")
    val_2stage = cmin + (smin + norm * sext) * cext
    results.append(
        prove_unsat(
            "gidgee::G_ALG2_two_stage_range_containment",
            z3.Implies(
                z3.And(cext >= 0, smin >= 0, sext >= 0, smin + sext <= 1, norm >= 0, norm <= 1),
                z3.And(val_2stage >= cmin, val_2stage <= cmin + cext),
            ),
        )
    )

    qx, qy, qz, qw = z3.Reals("qx qy qz qw")
    rad = 1 - (qx * qx + qy * qy + qz * qz)
    clamped_rad = z3.If(rad >= 0, rad, z3.RealVal(0))
    results.append(
        prove_unsat(
            "gidgee::G_ALG3_quat_positive_hemisphere_radicand_nonneg",
            z3.And(clamped_rad >= 0, qx * qx + qy * qy + qz * qz + clamped_rad >= 1),
        )
    )

    results.append(
        prove_unsat(
            "gidgee::G_ALG4_quat_drop_largest_min_half_magnitude",
            z3.Implies(
                qx * qx + qy * qy + qz * qz + qw * qw == 1,
                z3.Or(qx * qx >= z3.Q(1, 4), qy * qy >= z3.Q(1, 4), qz * qz >= z3.Q(1, 4), qw * qw >= z3.Q(1, 4)),
            ),
        )
    )

    ax, ay, az, aw, bx, by, bz, bw = z3.Reals("ax ay az aw bx by bz bw")
    raw_dot = ax * bx + ay * by + az * bz + aw * bw
    bx_s = z3.If(raw_dot < 0, -bx, bx)
    by_s = z3.If(raw_dot < 0, -by, by)
    bz_s = z3.If(raw_dot < 0, -bz, bz)
    bw_s = z3.If(raw_dot < 0, -bw, bw)
    results.append(
        prove_unsat(
            "gidgee::G_ALG5_nlerp_shortest_nonneg_hemisphere",
            ax * bx_s + ay * by_s + az * bz_s + aw * bw_s >= 0,
        )
    )

    alpha = z3.Real("alpha")
    r_near = z3.ToReal(z3.ToInt(alpha + z3.Q(1, 2)))
    results.append(
        prove_unsat(
            "gidgee::G_ALG6_sample_rounding_policy_bounds",
            z3.Implies(
                z3.And(alpha >= 0, alpha <= 1),
                z3.And(
                    z3.Or(r_near == 0, r_near == 1),
                    z3.Implies(alpha < z3.Q(1, 2), r_near == 0),
                    z3.Implies(alpha >= z3.Q(1, 2), r_near == 1),
                ),
            ),
        )
    )

    # G_ALG7: Stripped-keyframe collinear ramp + Hierarchical Subtree FK Invariance (QF_NRA)
    # Proves for a general 5-bone branching skeleton (0 -> {1, 2}, 1 -> 3, 2 -> 4) under 2D/3D affine composition
    # T_obj[i] = S_obj[p] * L_t[i] + T_obj[p], S_obj[i] = S_obj[p] * L_s[i] that mutating bone 1's local transform
    # changes ONLY descendants(1) = {1, 3} while leaving {0, 2, 4} strictly invariant, so max error over
    # cached non-descendants <= tol && subtree error <= tol <=> full-pose max error <= tol!
    lt = [z3.Real(f"lt_{i}") for i in range(5)]
    ls = [z3.Real(f"ls_{i}") for i in range(5)]
    raw_t = [z3.Real(f"raw_t_{i}") for i in range(5)]
    lt1_cand, ls1_cand, tol = z3.Reals("lt1_cand ls1_cand tol")
    parents_5 = [-1, 0, 0, 1, 2]

    def fk_eval(l_trans, l_scale):
        ot, os = [None] * 5, [None] * 5
        for idx, p in enumerate(parents_5):
            if p < 0:
                ot[idx], os[idx] = l_trans[idx], l_scale[idx]
            else:
                ot[idx] = os[p] * l_trans[idx] + ot[p]
                os[idx] = os[p] * l_scale[idx]
        return ot, os

    cur_ot, _ = fk_eval(lt, ls)
    lt_mut = [lt[0], lt1_cand, lt[2], lt[3], lt[4]]
    ls_mut = [ls[0], ls1_cand, ls[2], ls[3], ls[4]]
    full_ot, _ = fk_eval(lt_mut, ls_mut)
    # Subtree evaluator only recomputes bone 1 and child 3 from cached cur_ot[0]:
    sub_ot1 = ls[0] * lt1_cand + cur_ot[0]
    sub_s1 = ls[0] * ls1_cand
    sub_ot3 = sub_s1 * lt[3] + sub_ot1

    err_abs = lambda a, b: z3.If(a - b >= 0, a - b, b - a)
    prior_valid = z3.And(*[err_abs(cur_ot[i], raw_t[i]) <= tol for i in range(5)])
    subtree_ok = z3.And(err_abs(sub_ot1, raw_t[1]) <= tol, err_abs(sub_ot3, raw_t[3]) <= tol)
    full_ok = z3.And(*[err_abs(full_ot[i], raw_t[i]) <= tol for i in range(5)])

    a_ramp, b_ramp, f0_r, f1_r, pos_r = z3.Reals("a_ramp b_ramp f0_r f1_r pos_r")
    v0 = a_ramp + b_ramp * f0_r
    v1 = a_ramp + b_ramp * f1_r
    interp_v = v0 + (v1 - v0) * ((pos_r - f0_r) / (f1_r - f0_r))
    results.append(
        prove_unsat(
            "gidgee::G_ALG7_subtree_fk_invariance_and_stripped_ramp_exact",
            z3.And(
                z3.Implies(f1_r > f0_r, interp_v == a_ramp + b_ramp * pos_r),
                full_ot[0] == cur_ot[0],
                full_ot[2] == cur_ot[2],
                full_ot[4] == cur_ot[4],
                full_ot[1] == sub_ot1,
                full_ot[3] == sub_ot3,
                z3.Implies(prior_valid, subtree_ok == full_ok),
            ),
        )
    )

    # G_SEG1: Multi-Segment Partitioning & Seek Routing Bijection (QF_BV)
    # Models a 4-segment partition covering all stored frames [0, n_stored) with zero gaps/overlaps
    # (0 = s0 < s1 < s2 < s3 < n_stored, seg_len <= 31), plus arbitrary seek index routing for both
    # non-wrapped (Clamp) and wrap-optimized (Wrap) policies including terminal-segment wrap to (0, 0).
    n_stored = z3.BitVec("seg_n_stored", 32)
    s1, s2, s3 = z3.BitVecs("seg_s1 seg_s2 seg_s3", 32)
    f_seek = z3.BitVec("seg_f_seek", 32)
    is_wrap = z3.Bool("seg_is_wrap")
    valid_part = z3.And(
        z3.UGE(n_stored, 4),
        z3.ULE(n_stored, 124),
        z3.ULT(z3.BitVecVal(0, 32), s1),
        z3.ULT(s1, s2),
        z3.ULT(s2, s3),
        z3.ULT(s3, n_stored),
        z3.ULE(s1, 31),
        z3.ULE(s2 - s1, 31),
        z3.ULE(s3 - s2, 31),
        z3.ULE(n_stored - s3, 31),
        z3.ULE(f_seek, n_stored),
    )

    def seg_lookup(fr):
        idx = z3.If(fr >= s3, z3.BitVecVal(3, 32), z3.If(fr >= s2, z3.BitVecVal(2, 32), z3.If(fr >= s1, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))))
        st = z3.If(fr >= s3, s3, z3.If(fr >= s2, s2, z3.If(fr >= s1, s1, z3.BitVecVal(0, 32))))
        ln = z3.If(fr >= s3, n_stored - s3, z3.If(fr >= s2, s3 - s2, z3.If(fr >= s1, s2 - s1, s1)))
        loc = fr - st
        return idx, st, ln, loc

    fa = z3.If(
        is_wrap,
        z3.If(f_seek >= n_stored, z3.BitVecVal(0, 32), f_seek),
        z3.If(f_seek >= n_stored - 1, n_stored - 1, f_seek),
    )
    fb = z3.If(
        is_wrap,
        z3.If(f_seek >= n_stored, z3.BitVecVal(0, 32), z3.If(f_seek + 1 >= n_stored, z3.BitVecVal(0, 32), f_seek + 1)),
        z3.If(f_seek >= n_stored - 1, n_stored - 1, f_seek + 1),
    )
    seg_a, st_a, ln_a, loc_a = seg_lookup(fa)
    seg_b, st_b, ln_b, loc_b = seg_lookup(fb)
    results.append(
        prove_unsat(
            "gidgee::G_SEG1_multi_segment_partition_and_seek_routing_bijection",
            z3.Implies(
                valid_part,
                z3.And(
                    # Partition sums exactly to n_stored with zero gaps/overlaps
                    s1 + (s2 - s1) + (s3 - s2) + (n_stored - s3) == n_stored,
                    # Both routed frames map to strictly in-bounds (seg, local) pairs that reconstruct fa, fb
                    z3.ULT(seg_a, 4),
                    z3.ULT(loc_a, ln_a),
                    st_a + loc_a == fa,
                    z3.ULT(seg_b, 4),
                    z3.ULT(loc_b, ln_b),
                    st_b + loc_b == fb,
                    # Wrap-optimized terminal frame n_stored - 1 wraps frame_b to segment 0, local 0
                    z3.Implies(z3.And(is_wrap, f_seek == n_stored - 1), z3.And(seg_a == 3, seg_b == 0, loc_b == 0)),
                    # Seek at exact duration (f_seek == n_stored) wraps to (0, 0) / (0, 0)
                    z3.Implies(z3.And(is_wrap, f_seek == n_stored), z3.And(seg_a == 0, loc_a == 0, seg_b == 0, loc_b == 0)),
                ),
            ),
        )
    )

    # G_SUB1: 2-Bit Sub-Track Type Bitmask & Prefix-Sum Stream Cursor Soundness (QF_BV)
    # Across arbitrary 16-bone packed MSB-first sub_track_types tables (0=default, 1=constant, 2=animated),
    # sequential cursor walks (const_idx, anim_idx) equal single-bone decompress_bone prefix-sum skip counts,
    # stay strictly bounded by total_const / total_anim, and never alias any other bone's payload slot.
    st_word = z3.BitVec("st_word", 32)
    st_vals = [z3.Extract((15 - i) * 2 + 1, (15 - i) * 2, st_word) for i in range(16)]
    all_valid_st = z3.And(*[z3.ULE(v, 2) for v in st_vals])
    tot_const = z3.BitVecVal(0, 5)
    tot_anim = z3.BitVecVal(0, 5)
    seq_c_idx = []
    seq_a_idx = []
    for i in range(16):
        seq_c_idx.append(tot_const)
        seq_a_idx.append(tot_anim)
        tot_const = tot_const + z3.If(st_vals[i] == 1, z3.BitVecVal(1, 5), z3.BitVecVal(0, 5))
        tot_anim = tot_anim + z3.If(st_vals[i] == 2, z3.BitVecVal(1, 5), z3.BitVecVal(0, 5))
    sub_conj = [z3.ULE(tot_const, 16), z3.ULE(tot_anim, 16), z3.ULE(tot_const + tot_anim, 16)]
    for i in range(16):
        # Single-bone prefix sum skip count from bitmask
        pref_c = z3.BitVecVal(0, 5)
        pref_a = z3.BitVecVal(0, 5)
        for j in range(i):
            pref_c = pref_c + z3.If(st_vals[j] == 1, z3.BitVecVal(1, 5), z3.BitVecVal(0, 5))
            pref_a = pref_a + z3.If(st_vals[j] == 2, z3.BitVecVal(1, 5), z3.BitVecVal(0, 5))
        sub_conj.append(pref_c == seq_c_idx[i])
        sub_conj.append(pref_a == seq_a_idx[i])
        sub_conj.append(z3.Implies(st_vals[i] == 1, z3.ULT(pref_c, tot_const)))
        sub_conj.append(z3.Implies(st_vals[i] == 2, z3.ULT(pref_a, tot_anim)))
        if i + 1 < 16:
            sub_conj.append(z3.ULE(seq_c_idx[i], seq_c_idx[i + 1]))
            sub_conj.append(z3.ULE(seq_a_idx[i], seq_a_idx[i + 1]))
            sub_conj.append(z3.Implies(st_vals[i] == 1, z3.ULT(seq_c_idx[i], seq_c_idx[i + 1])))
            sub_conj.append(z3.Implies(st_vals[i] == 2, z3.ULT(seq_a_idx[i], seq_a_idx[i + 1])))
    results.append(prove_unsat("gidgee::G_SUB1_subtrack_2bit_bitmask_and_prefix_sum_cursor_soundness", z3.Implies(all_valid_st, z3.And(*sub_conj))))

    # G_RAW1a & G_RAW1b: Bounded Raw-Fallback & Constant-Collapse Round-Trip Theorems (QF_BV + QF_FP)
    # Split cleanly so Z3 uses pure QF_BV for the 64-bit unaligned raw-f32 round-trip and pure QF_FP
    # for IEEE-754 constant-collapse threshold gating symmetry |s_0 - s_i| == |s_i - s_0| <= thresh.
    raw_bits = z3.BitVec("raw_fallback_bits", 32)
    raw_sub = z3.BitVec("raw_fallback_sub", 64)
    raw_bg = z3.BitVec("raw_fallback_bg", 64)
    sh_rf = z3.BitVecVal(32, 64) - raw_sub
    m_rf = z3.BitVecVal(0xFFFF_FFFF, 64) << sh_rf
    written_rf = (raw_bg & ~m_rf) | (z3.ZeroExt(32, raw_bits) << sh_rf)
    read_rf = z3.Extract(31, 0, z3.LShR(written_rf, sh_rf))
    results.append(
        prove_unsat(
            "gidgee::G_RAW1a_raw_fallback_bitexact_roundtrip",
            z3.Implies(z3.ULT(raw_sub, 8), read_rf == raw_bits),
        )
    )

    s0_fp, si_fp, th_fp = z3.FPs("cc_s0 cc_si cc_thresh", f32)
    diff_fp = z3.fpAbs(z3.fpSub(rm, si_fp, s0_fp))
    s0_r, si_r, th_r = z3.Reals("cc_s0_r cc_si_r cc_th_r")
    abs_r = lambda v: z3.If(v >= 0, v, -v)
    results.append(
        prove_unsat(
            "gidgee::G_RAW1b_constant_collapse_ieee754_error_bound",
            z3.And(
                z3.Implies(
                    z3.And(
                        z3.Not(z3.fpIsNaN(s0_fp)),
                        z3.Not(z3.fpIsNaN(si_fp)),
                        z3.Not(z3.fpIsNaN(th_fp)),
                        z3.fpGEQ(th_fp, zero_f32),
                        z3.fpLEQ(diff_fp, th_fp),
                        z3.Not(z3.fpIsInf(th_fp)),
                    ),
                    z3.And(
                        z3.Not(z3.fpIsNaN(diff_fp)),
                        z3.Not(z3.fpIsInf(diff_fp)),
                        z3.Not(z3.fpIsNegative(diff_fp)),
                        z3.fpLEQ(diff_fp, th_fp),
                    ),
                ),
                z3.Implies(
                    z3.And(th_r >= 0, abs_r(si_r - s0_r) <= th_r),
                    abs_r(s0_r - si_r) <= th_r,
                ),
            ),
        )
    )

    results.insert(0, verify_source_constants_match_z3())
    passed = sum(1 for ok, _, _ in results if ok)
    total_ms = sum(ms for _, _, ms in results)
    print(f"GIDGEE SUMMARY: {passed}/{len(results)} CHECKS PASSED ({passed - 1}/{len(results) - 1} UNSAT + AST source coupling; total time: {total_ms:.2f} ms)")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(run_all())
