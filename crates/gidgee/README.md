# gidgee

[![Crates.io](https://img.shields.io/crates/v/gidgee.svg)](https://crates.io/crates/gidgee)
[![Docs.rs](https://docs.rs/gidgee/badge.svg)](https://docs.rs/gidgee)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/taconotsandwich/gidgee/blob/main/LICENSE)

`gidgee` (*Acacia cambagei*) is a **100% safe (`#![forbid(unsafe_code)]`)**, **`#![no_std]`** Rust port of Nicholas Frechette's [Animation Compression Library (`nfrechette/acl` v2.2.0)](https://github.com/nfrechette/acl), built on [`mulga`](https://crates.io/crates/mulga) with 1:1 binary compatibility (`0xac11ac11`, `version = 13`).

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

## Highlights

- **1:1 ACL v2.2.0 Binary Compatibility**: Reads and writes `0xac11ac11` (`version = 13`, FNV-1a `0x811c9dc5`) transform (`Vqvf`, `Vqf`, `Vqsf`) and scalar (`Float1f..Vector4f`) buffers interoperable byte-for-byte with C++ `acl::compressed_tracks`.
- **Zero-Allocation Runtime Decompression**: `CompressedTracksView` (`24 B`), `CompressedDatabaseView` (`24 B`), and `DecompressionContext` (`128 B`) operate in `#![no_std]` with `0 B` heap allocation.
- **Hierarchical Compression (`alloc`)**: Uses `mulga::Vqv` world-space shell error metrics across all 5 ACL rotation formats, multi-segment 8-bit range reduction, keyframe stripping, and 3-tier streaming databases (`0xac11db01`).

## Cargo Features

| Feature | Default | Description |
| :--- | :---: | :--- |
| `std` | Yes | Enables `alloc` and forwards `std` to upstream dependencies |
| `alloc` | via `std` | Enables offline compression (`TrackArray*`, `compress_*`, `Compressed*Buf`) |
| `serde` | No | Enables `#![no_std]` `Serialize` / `Deserialize` |

C11 FFI (`gidgee-ffi`), WebAssembly SIMD128 (`gidgee-wasm`), formal proofs, and [benchmarks](https://github.com/taconotsandwich/gidgee/blob/main/BENCHMARKS.md) live in the [GitHub repository](https://github.com/taconotsandwich/gidgee).

## Credits & License

All compression algorithms and the ACL v2.2.0 binary format specification originate from **Nicholas Frechette** and the [`nfrechette/acl`](https://github.com/nfrechette/acl) contributors. Licensed under the [MIT License](https://github.com/taconotsandwich/gidgee/blob/main/LICENSE).
