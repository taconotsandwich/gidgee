# gidgee

[![Crates.io](https://img.shields.io/crates/v/gidgee.svg)](https://crates.io/crates/gidgee)
[![Docs.rs](https://docs.rs/gidgee/badge.svg)](https://docs.rs/gidgee)
[![CI](https://github.com/taconotsandwich/gidgee/actions/workflows/ci.yml/badge.svg)](https://github.com/taconotsandwich/gidgee/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`gidgee` (*Acacia cambagei*) is a 100% safe (`#![forbid(unsafe_code)]`), `#![no_std]` Rust port of Nicholas Frechette's [Animation Compression Library (`nfrechette/acl` v2.2.0)](https://github.com/nfrechette/acl), built on [`mulga`](https://github.com/taconotsandwich/mulga) with 1:1 binary compatibility (`0xac11ac11`, `version = 13`).

## Installation

```toml
[dependencies]
gidgee = "0.1"
```

For zero-allocation `#![no_std]` runtime decompression only (no `alloc` required):

```toml
[dependencies]
gidgee = { version = "0.1", default-features = false }
```

## Quick Start

```rust
use gidgee::mulga::{Quat, Vec3, Vqv};
use gidgee::prelude::*;

let descs = vec![TrackDescTransformf::default()];
let samples = vec![
    Vqv::new(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
    Vqv::new(Vec3::new(0.0, 1.0, 0.0), Quat::from_rotation_y(0.5), Vec3::ONE),
];
let tracks = TrackArrayTransformf::from_vqvf(1, 2, 30.0, descs, samples).unwrap();
let (compressed, _stats) =
    compress_transform_tracks(&tracks, &CompressionSettings::default()).unwrap();

let mut ctx = DecompressionContext::new();
ctx.initialize(compressed.as_view().unwrap());
ctx.seek(0.0, SampleRoundingPolicy::None).unwrap();

let mut pose = [Vqv::IDENTITY];
ctx.decompress_tracks(&mut SliceVqvWriter::new(&mut pose)).unwrap();
assert!(pose[0].acl_shell_error(Vqv::IDENTITY, 1.0) < 1e-3);
```

## Features & Capabilities

- **1:1 ACL v2.2.0 Binary Compatibility**: Reads and writes `0xac11ac11` (`version = 13`, FNV-1a `0x811c9dc5`) transform (`Vqvf`/`Qvvf`, `Vqf`, `Vqsf`) and scalar (`Float1f..Vector4f`) buffers interoperable byte-for-byte with C++ `acl::compressed_tracks`.
- **Zero-Allocation Runtime Decompression**: `DecompressionContext` (`128 B`), `CompressedTracksView` (`24 B`), `CompressedDatabaseView` (`24 B`), and `TrackWriter` / `Slice*Writer` compile with `--no-default-features` and allocate `0 B` at runtime.
- **Full Compression Pipeline (`alloc`)**: All 5 rotation formats (`QuatfFull`, `QuatfDropWFull`, `QuatfDropWVariable`, `QuatfDropLargestFull`, `QuatfDropLargestVariable`), balanced multi-segment 8-bit range reduction, hierarchical `mulga::Vqv` shell-error bit-rate selection, keyframe stripping, and 3-tier streaming databases (`0xac11db01`).

### Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `std` | Yes | Enables `alloc` and forwards `std` to `mulga`, `glam`, `bytemuck`, and `half` |
| `alloc` | via `std` | Enables compression (`TrackArray*`, `compress_*`, `Compressed*Buf`) |
| `serde` | No | Enables `#![no_std]` `Serialize` / `Deserialize` |

## Workspace Crates

- **`crates/gidgee`**: Publishable core animation codec (`#![no_std]`, `#![forbid(unsafe_code)]`).
- **`crates/gidgee-ffi`**: Zero-unwind `#![no_std]` C11 ABI (`include/gidgee_ffi.h`) verified bidirectionally against C++17 `nfrechette/acl` v2.2.0 (`publish = false`).
- **`crates/gidgee-wasm`** & **`ts/`**: WebAssembly SIMD128 (`+simd128`) bindings with integrated `decompressAndSkinHierarchyInto` skeletal skinning (`publish = false`).

## Benchmarks

See **[`BENCHMARKS.md`](BENCHMARKS.md)** for the full head-to-head speed, compressed wire-size, peak heap, and multi-ISA determinism report against C++17 `nfrechette/acl` v2.2.0:
- **37 / 37 (`100%`)** speed benchmarks strictly faster than C++ ACL (geomean **`0.703x` / `1.42x` faster**; offline 68-bone humanoid baking **`12.853 ms` vs `134.716 ms` = `10.48x` faster**).
- **Smaller compressed wire bytes (`0.978x`–`0.995x`)** and **2.2x–3.0x lower baker peak heap (`0.329x`–`0.454x`)**, with **`128 B` `DecompressionContext`** and **`0 B` runtime decompression heap**.

## Verification

- **Lint & Docs**: `cargo clippy --workspace --all-targets --all-features -- -D warnings -D clippy::pedantic` and `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features`.
- **Bidirectional C11 / C++17 Parity (`c_acl_tests/`)**: 253 cross-codec checks (`C++ ACL v2.2.0 <-> Rust gidgee`) across `x86-64-v3`, `SSE2`, Clang `ASan + UBSan`, and `aarch64`.
- **WASM SIMD128 Lockstep (`ts/`)**: Verified against `cpp_acl_oracle.wasm` in Node.js across unaligned `Float32Array` subviews.
- **Formal Proofs (`formal_proofs/`)**: 30 Z3 SMT checks, 13 Kani harnesses, zero-unwind & multi-ISA bit-exact parity (`x86_64 == aarch64 == wasm32`), Nightly Miri, 1M corrupt-bitstream fuzzing, and 24/24 killed semantic mutants.

## Credits & License

All compression algorithms and the ACL v2.2.0 binary format specification are the work of **Nicholas Frechette** and the [`nfrechette/acl`](https://github.com/nfrechette/acl) contributors. For C++ projects, use upstream [`nfrechette/acl`](https://github.com/nfrechette/acl) directly.

Licensed under the [MIT License](LICENSE).
