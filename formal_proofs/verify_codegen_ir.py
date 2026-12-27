#!/usr/bin/env python3
"""
Codegen IR / Disassembly (ELF / Mach-O / COFF), Zero-`fmaf` WASM SIMD Gate,
& Multi-Architecture (`x86_64 == ARM64 == WASM simd128`) Bit-Exact Parity Gate for `gidgee`.
"""
import argparse
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

PANIC_PATTERNS = re.compile(
    r"(rust_begin_unwind|panic_bounds_check|slice_index_len_fail|"
    r"unwrap_failed|_Unwind_Resume|core::panicking)"
)
FMA_SW_RE = re.compile(r"(?:call\s+\$|\(func\s+\$)[^\s)]*(?:fmaf|3fma\b|_fma\b|\bfmaf?\b)")


def cargo_base_args() -> list[str]:
    return ["cargo"] + (["--offline"] if os.environ.get("CARGO_NET_OFFLINE") == "true" else [])


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, cwd: pathlib.Path | None = None) -> str:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    p = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=merged, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"[FAIL] Command failed: {' '.join(str(c) for c in cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
        sys.exit(1)
    return p.stdout


def has_rust_target(triple: str) -> bool:
    p = subprocess.run(["rustc", "--print", "sysroot"], text=True, capture_output=True)
    if p.returncode == 0:
        tlib = pathlib.Path(p.stdout.strip()) / "lib" / "rustlib" / triple / "lib"
        if tlib.is_dir() and any(tlib.iterdir()):
            return True
    if shutil.which("rustup"):
        pr = subprocess.run(["rustup", "target", "list", "--installed"], text=True, capture_output=True)
        if pr.returncode == 0:
            return triple in pr.stdout.splitlines()
    return False


def find_objdump(for_triple: str | None = None) -> list[str] | None:
    if for_triple and for_triple.startswith("aarch64") and "linux" in for_triple:
        if shutil.which("aarch64-linux-gnu-objdump"):
            return ["aarch64-linux-gnu-objdump"]
    for cand in ("llvm-objdump", "llvm-objdump-18", "llvm-objdump-17", "llvm-objdump-16", "objdump"):
        if shutil.which(cand):
            return [cand]
    if sys.platform == "darwin" and shutil.which("xcrun"):
        p = subprocess.run(["xcrun", "-f", "llvm-objdump"], text=True, capture_output=True)
        if p.returncode == 0 and p.stdout.strip():
            return [p.stdout.strip()]
    return None


def extract_symbol_bodies(disasm: str, prefixes: tuple[str, ...]) -> dict[str, str]:
    header_re = re.compile(r"^[0-9a-fA-F]+\s+<_?([^>]+)>:\s*$")
    symbols: dict[str, list[str]] = {}
    current = None
    for line in disasm.splitlines():
        m = header_re.match(line)
        if m:
            sym = m.group(1)
            current = sym if sym.startswith(prefixes) else None
            if current is not None:
                symbols[current] = []
        elif current is not None:
            symbols[current].append(line)
    return {k: "\n".join(v) for k, v in symbols.items()}


def locate_ffi_lib(target_dir: pathlib.Path, triple: str | None) -> pathlib.Path | None:
    lib_dir = (target_dir / triple / "release") if triple else (target_dir / "release")
    for nm in ("libgidgee_ffi.a", "gidgee_ffi.lib", "libgidgee_ffi.dylib", "libgidgee_ffi.so", "gidgee_ffi.dll"):
        cand = lib_dir / nm
        if cand.exists():
            return cand
    return None


def check_native_artifact(
    label: str, objdump_cmd: list[str], lib_path: pathlib.Path, prefixes: tuple[str, ...]
) -> int:
    if not lib_path.exists():
        print(f"[FAIL] {label}: missing artifact {lib_path}")
        return 1
    disasm = run_cmd(objdump_cmd + ["-d", str(lib_path)])
    bodies = extract_symbol_bodies(disasm, prefixes)
    if not bodies:
        print(f"[FAIL] {label}: no exported symbols matching {prefixes} in {lib_path}")
        return 1
    failures = 0
    for sym, body in sorted(bodies.items()):
        hits = PANIC_PATTERNS.findall(body)
        if hits:
            print(f"[FAIL] {label}::{sym}: panic/unwind hits={sorted(set(hits))}")
            failures += 1
    print(f"[{'PASS' if failures == 0 else 'FAIL'}] {label}: checked {len(bodies)} symbols, {failures} violations")
    return failures


def check_wasm_simd_and_zero_fmaf(wasm_path: pathlib.Path, min_v128: int, ws_root: pathlib.Path, target_dir: pathlib.Path, strict_ci: bool) -> int:
    if not shutil.which("wasm2wat"):
        if strict_ci:
            print("[FAIL] --strict-ci requires wasm2wat")
            return 1
        print("[SKIP] wasm2wat not installed; skipping WASM text check.")
        return 0
    if not wasm_path.exists() and has_rust_target("wasm32-unknown-unknown"):
        run_cmd(
            cargo_base_args() + ["build", "--locked", "--release", "-p", "gidgee-wasm", "--target", "wasm32-unknown-unknown"],
            env={"CARGO_TARGET_DIR": str(target_dir), "RUSTFLAGS": "-C target-feature=+simd128"},
            cwd=ws_root,
        )
    if not wasm_path.exists():
        print(f"[FAIL] wasm32: missing artifact {wasm_path}")
        return 1
    wat = run_cmd(["wasm2wat", str(wasm_path)])
    v128_hits = len(re.findall(r"\b(?:f32x4|f64x2|i32x4|i8x16|v128)\.[a-z0-9_]+", wat))
    fma_hits = FMA_SW_RE.findall(wat)
    if fma_hits:
        print(f"[FAIL] wasm32 ({wasm_path.name}): found {len(fma_hits)} software fmaf/fma hits: {fma_hits[:5]}")
        return 1
    ok = v128_hits >= min_v128
    print(f"[{'PASS' if ok else 'FAIL'}] wasm32 ({wasm_path.name}): v128_ops={v128_hits} (min={min_v128}), software_fmaf=0")
    return 0 if ok else 1


def check_cross_arch_bit_parity(ws_root: pathlib.Path, strict_ci: bool) -> int:
    mulga_path = (ws_root.parent / "mulga/crates/mulga").resolve()
    gidgee_path = (ws_root / "crates/gidgee").resolve()
    if not mulga_path.exists():
        if strict_ci:
            print(f"[FAIL] --strict-ci: sibling mulga crate missing at {mulga_path}")
            return 1
        print(f"[SKIP] sibling mulga crate not at {mulga_path}; skipping cross-arch bit parity probe.")
        return 0

    probe_lib = r"""
use gidgee::{
    compress_transform_tracks, CompressedTracksView, CompressionSettings, DecompressionContext,
    SampleRoundingPolicy, SliceVqvWriter, TrackArrayTransformf, TrackDescTransformf, TrackWriter,
    INVALID_TRACK_INDEX,
};
use mulga::prelude::*;

fn fnv1a(mut h: u64, bits: u32) -> u64 {
    h ^= u64::from(bits);
    h.wrapping_mul(0x1000_0000_01B3)
}

struct OneWriter(Vqv);
impl TrackWriter for OneWriter {
    fn write_rotation(&mut self, _: u32, r: Quat) { self.0.rotation = r; }
    fn write_translation(&mut self, _: u32, t: Vec3) { self.0.translation = Vec3A::from(t); }
    fn write_scale(&mut self, _: u32, s: Vec3) { self.0.scale = Vec3A::from(s); }
}

pub fn build_test_clip() -> Vec<u8> {
    let num_bones = 65_u32;
    let num_samples = 61_u32;
    let mut descs = Vec::with_capacity(num_bones as usize);
    for b in 0..num_bones {
        let parent = if b == 0 { INVALID_TRACK_INDEX } else if b < 5 { 0 } else { (b - 1) / 2 };
        descs.push(TrackDescTransformf {
            output_index: b,
            parent_index: parent,
            precision: 0.0001,
            shell_distance: 0.5,
            constant_threshold: 0.00001,
            ..TrackDescTransformf::default()
        });
    }
    let mut seed: u64 = 0x243F_6A88_85A3_08D3;
    let mut next_f = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
    };
    let mut poses = Vec::with_capacity((num_bones * num_samples) as usize);
    for s in 0..num_samples {
        if s + 1 == num_samples {
            for b in 0..(num_bones as usize) {
                poses.push(poses[b]);
            }
            break;
        }
        for b in 0..num_bones {
            let q = Quat::from_xyzw(next_f() * 0.5, next_f() * 0.4, next_f() * 0.3, 1.0)
                .normalize_deterministic();
            let tr = Vec3::new(next_f() * 0.4, next_f() * 0.3, 0.05);
            let sc = if b % 4 == 0 {
                Vec3::new(1.0 + next_f() * 0.1, 1.0, 1.0)
            } else {
                Vec3::ONE
            };
            poses.push(Vqv::new(tr, q, sc));
        }
    }
    let arr = TrackArrayTransformf::from_vqvf(
        num_bones as usize,
        num_samples as usize,
        30.0,
        descs,
        poses,
    )
    .unwrap();
    let (buf, _) = compress_transform_tracks(&arr, &CompressionSettings::default()).unwrap();
    buf.as_bytes().to_vec()
}

pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h = fnv1a(h, u32::from(b));
    }
    h
}

pub fn decode_clip_checksum(bytes: &[u8]) -> u64 {
    let view = CompressedTracksView::from_bytes(bytes, true).unwrap();
    let num_bones = view.num_tracks();
    let mut ctx = DecompressionContext::new();
    ctx.initialize(view);
    let mut out = vec![Vqv::IDENTITY; num_bones as usize];
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for step in 0..25_u32 {
        let t = (step as f32) * 0.081_25;
        ctx.seek(t, SampleRoundingPolicy::None).unwrap();
        let mut w = SliceVqvWriter::new(&mut out);
        ctx.decompress_tracks(&mut w).unwrap();
        for p in &out {
            for c in p.rotation.to_array() { hash = fnv1a(hash, c.to_bits()); }
            for c in Vec3::from(p.translation).to_array() { hash = fnv1a(hash, c.to_bits()); }
            for c in Vec3::from(p.scale).to_array() { hash = fnv1a(hash, c.to_bits()); }
        }
        let probe = step % num_bones;
        let mut ow = OneWriter(Vqv::IDENTITY);
        ctx.decompress_track(probe, &mut ow).unwrap();
        assert_eq!(ow.0.rotation.to_array(), out[probe as usize].rotation.to_array());
        assert_eq!(Vec3::from(ow.0.translation).to_array(), Vec3::from(out[probe as usize].translation).to_array());
        assert_eq!(Vec3::from(ow.0.scale).to_array(), Vec3::from(out[probe as usize].scale).to_array());
    }
    hash
}

static EMBEDDED_CLIP: &[u8] = include_bytes!("../clip.bin");

#[no_mangle]
pub extern "C" fn compute_gidgee_decode_checksum() -> u64 {
    decode_clip_checksum(EMBEDDED_CLIP)
}
"""
    probe_main = """
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--gen") {
        std::fs::write("clip.bin", gd_parity::build_test_clip()).unwrap();
        return;
    }
    let clip = std::fs::read("clip.bin").unwrap();
    let dec_h = gd_parity::decode_clip_checksum(&clip);
    let comp_h = gd_parity::hash_bytes(&gd_parity::build_test_clip());
    println!("0x{:016X} 0x{:016X}", dec_h, comp_h);
}
"""
    mach = platform.machine().lower()
    is_x86 = mach in ("x86_64", "amd64")

    with tempfile.TemporaryDirectory(prefix="gidgee_arch_eq_") as tmp_s:
        tmp = pathlib.Path(tmp_s)
        shutil.copy(ws_root / "Cargo.lock", tmp / "Cargo.lock")
        (tmp / "Cargo.toml").write_text(
            f'[package]\nname = "gd_parity"\nversion = "0.1.0"\nedition = "2021"\n'
            f'[lib]\ncrate-type = ["rlib", "cdylib"]\n'
            f'[dependencies]\n'
            f'gidgee = {{ path = "{gidgee_path.as_posix()}", features = ["std"] }}\n'
            f'mulga = {{ path = "{mulga_path.as_posix()}", features = ["std", "precise_math"] }}\n'
        )
        (tmp / "src").mkdir()
        (tmp / "src/lib.rs").write_text(probe_lib)
        (tmp / "src/main.rs").write_text(probe_main)
        (tmp / "clip.bin").write_bytes(b"")

        tdir = tmp / "target"
        dec_hashes: dict[str, str] = {}
        comp_hashes: dict[str, str] = {}

        host_flag = "-C target-cpu=x86-64-v3" if is_x86 else ""
        run_cmd(
            cargo_base_args() + ["run", "--quiet", "--release", "--", "--gen"],
            env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": host_flag},
            cwd=tmp,
        )
        host_out = run_cmd(
            cargo_base_args() + ["run", "--quiet", "--release"],
            env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": host_flag},
            cwd=tmp,
        ).strip().split()
        dec_hashes[f"host-{mach}"] = host_out[0]
        comp_hashes[f"host-{mach}"] = host_out[1]
        shutil.rmtree(tdir, ignore_errors=True)

        if sys.platform.startswith("linux") and is_x86:
            if has_rust_target("aarch64-unknown-linux-gnu") and shutil.which("qemu-aarch64") and shutil.which("aarch64-linux-gnu-gcc"):
                run_cmd(
                    cargo_base_args() + ["build", "--quiet", "--release", "--bin", "gd_parity", "--target", "aarch64-unknown-linux-gnu"],
                    env={
                        "CARGO_TARGET_DIR": str(tdir),
                        "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER": "aarch64-linux-gnu-gcc",
                        "RUSTFLAGS": "",
                    },
                    cwd=tmp,
                )
                arm_bin = tdir / "aarch64-unknown-linux-gnu/release/gd_parity"
                arm_out = run_cmd(["qemu-aarch64", "-L", "/usr/aarch64-linux-gnu", str(arm_bin)], cwd=tmp).strip().split()
                dec_hashes["aarch64-neon"] = arm_out[0]
                comp_hashes["aarch64-neon"] = arm_out[1]
                shutil.rmtree(tdir, ignore_errors=True)
            elif strict_ci:
                print("[FAIL] --strict-ci on Linux x86_64 requires qemu-aarch64 and aarch64-unknown-linux-gnu")
                return 1

        if has_rust_target("wasm32-unknown-unknown") and shutil.which("node"):
            run_cmd(
                cargo_base_args() + ["build", "--quiet", "--release", "--lib", "--target", "wasm32-unknown-unknown"],
                env={"CARGO_TARGET_DIR": str(tdir), "RUSTFLAGS": "-C target-feature=+simd128"},
                cwd=tmp,
            )
            wasm_bin = (tdir / "wasm32-unknown-unknown/release/gd_parity.wasm").as_posix()
            js = (
                "const fs=require('fs');"
                f"const buf=fs.readFileSync({wasm_bin!r});"
                "WebAssembly.instantiate(buf).then(({instance})=>{"
                "const h=BigInt.asUintN(64,instance.exports.compute_gidgee_decode_checksum());"
                "console.log('0x'+h.toString(16).toUpperCase().padStart(16,'0'));"
                "});"
            )
            dec_hashes["wasm32-simd128"] = run_cmd(["node", "-e", js], cwd=tmp).strip()
            shutil.rmtree(tdir, ignore_errors=True)
        elif strict_ci:
            print("[FAIL] --strict-ci requires node and wasm32-unknown-unknown target")
            return 1

        if len(set(comp_hashes.values())) != 1:
            print(f"[FAIL] gidgee native compression bitstream mismatch: {comp_hashes}")
            return 1
        if len(set(dec_hashes.values())) != 1:
            print(f"[FAIL] gidgee cross-arch decompression bit mismatch: {dec_hashes}")
            return 1
        print(f"[PASS] native compression parity ({' == '.join(comp_hashes.keys())}): 100% bit-identical ({next(iter(comp_hashes.values()))})")
        print(f"[PASS] cross-arch decompression bit parity ({' == '.join(dec_hashes.keys())}): 16,250 decompressed floats 100% bit-identical ({next(iter(dec_hashes.values()))})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify panic-free FFI codegen, zero-fmaf WASM SIMD, and cross-arch bit parity")
    ap.add_argument("--workspace", default="gidgee")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    ap.add_argument("--target-dir", type=pathlib.Path, default=None)
    ap.add_argument("--min-v128", type=int, default=500)
    ap.add_argument("--skip-aarch64", action="store_true")
    ap.add_argument("--skip-wasm", action="store_true")
    ap.add_argument("--skip-bit-parity", action="store_true")
    ap.add_argument("--extra-ffi", action="append", default=[])
    ap.add_argument("--only-extra-ffi", action="store_true")
    ap.add_argument("--only-bit-parity", action="store_true")
    ap.add_argument("--strict-ci", action="store_true")
    args = ap.parse_args()

    ws_root = args.root.resolve()
    target_dir = args.target_dir if args.target_dir is not None else pathlib.Path(os.environ.get("CARGO_TARGET_DIR", str(ws_root / "target")))
    prefixes = ("gd_",)
    errs = 0

    if args.only_bit_parity:
        return 0 if check_cross_arch_bit_parity(ws_root, args.strict_ci) == 0 else 1

    if args.extra_ffi:
        objdump_cmd = find_objdump(None)
        if not objdump_cmd:
            print("[FAIL] No objdump/llvm-objdump found for --extra-ffi")
            return 1
        for spec in args.extra_ffi:
            lbl, p_str = spec.split("=", 1)
            errs += check_native_artifact(lbl, objdump_cmd, pathlib.Path(p_str), prefixes)
        if args.only_extra_ffi:
            return 0 if errs == 0 else 1

    mach = platform.machine().lower()
    host_objdump = find_objdump(None)
    host_lib = locate_ffi_lib(target_dir, None)
    if host_lib is None:
        run_cmd(cargo_base_args() + ["build", "--locked", "--release", "-p", "gidgee-ffi"], env={"CARGO_TARGET_DIR": str(target_dir)}, cwd=ws_root)
        host_lib = locate_ffi_lib(target_dir, None)
    if host_objdump and host_lib:
        errs += check_native_artifact(f"host-{mach}", host_objdump, host_lib, prefixes)
    elif args.strict_ci:
        print("[FAIL] --strict-ci: missing host objdump or libgidgee_ffi")
        return 1

    if not args.skip_aarch64 and sys.platform.startswith("linux") and mach in ("x86_64", "amd64"):
        arm_lib = locate_ffi_lib(target_dir, "aarch64-unknown-linux-gnu")
        arm_objdump = find_objdump("aarch64-unknown-linux-gnu")
        if arm_lib and arm_objdump:
            errs += check_native_artifact("aarch64-linux-gnu", arm_objdump, arm_lib, prefixes)
        elif args.strict_ci:
            print("[FAIL] --strict-ci: missing aarch64-unknown-linux-gnu libgidgee_ffi.a or objdump")
            return 1

    if not args.skip_wasm:
        errs += check_wasm_simd_and_zero_fmaf(
            target_dir / "wasm32-unknown-unknown/release/gidgee_wasm.wasm",
            args.min_v128,
            ws_root,
            target_dir,
            args.strict_ci,
        )
    if not args.skip_bit_parity:
        errs += check_cross_arch_bit_parity(ws_root, args.strict_ci)
    return 0 if errs == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
