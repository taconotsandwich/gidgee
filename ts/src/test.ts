import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  gidgeeVersionInfo,
  validateTracksWasm,
  compressVqvfWasm,
  decompressVqvfWasm,
  decompressVqvfInto,
  compressScalarfWasm,
  decompressScalarfInto,
  decompressAndSkinHierarchyInto,
} from "../pkg/gidgee_wasm";

interface CppAclExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  _initialize(): void;
  acl_oracle_pose_in_ptr(): number;
  acl_oracle_pose_out_ptr(): number;
  acl_oracle_parents_ptr(): number;
  acl_oracle_bin_ptr(): number;
  acl_oracle_bin_cap(): number;
  acl_oracle_validate_tracks(bufPtr: number, len: number): number;
  acl_oracle_compress_vqvf(
    posesPtr: number,
    parentsPtr: number,
    numTracks: number,
    numSamples: number,
    sampleRate: number,
    rotFmt: number,
    stripKeyframes: number,
    outBufPtr: number,
    outCap: number,
  ): number;
  acl_oracle_compress_scalarf(
    dataPtr: number,
    numTracks: number,
    numSamples: number,
    sampleRate: number,
    trackType: number,
    outBufPtr: number,
    outCap: number,
  ): number;
  acl_oracle_decompress_vqvf(
    bufPtr: number,
    len: number,
    sampleTime: number,
    rounding: number,
    outPtr: number,
  ): number;
  acl_oracle_decompress_scalarf(
    bufPtr: number,
    len: number,
    sampleTime: number,
    rounding: number,
    outPtr: number,
  ): number;
}

function maxPoseDiff(a: Float32Array, b: Float32Array, numTracks: number): number {
  let worst = 0;
  for (let t = 0; t < numTracks; t++) {
    const o = t * 10;
    let dot = 0;
    for (let k = 0; k < 4; k++) dot += a[o + k] * b[o + k];
    const sgn = dot < 0 ? -1 : 1;
    for (let k = 0; k < 4; k++) worst = Math.max(worst, Math.abs(a[o + k] - sgn * b[o + k]));
    for (let k = 4; k < 10; k++) worst = Math.max(worst, Math.abs(a[o + k] - b[o + k]));
  }
  return worst;
}

async function runTests(): Promise<void> {
  const wasmPath = path.join(__dirname, "../pkg/cpp_acl_oracle.wasm");
  const wasiImports: WebAssembly.Imports = {
    wasi_snapshot_preview1: {
      proc_exit: (code: number) => { throw new Error(`wasi exit ${code}`); },
      fd_close: () => 0,
      fd_seek: () => 0,
      fd_write: () => 0,
      fd_fdstat_get: () => 0,
      environ_sizes_get: () => 0,
      environ_get: () => 0,
      clock_time_get: () => 0,
    },
  };
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), wasiImports);
  const cpp = instance.exports as CppAclExports;
  if (typeof cpp._initialize === "function") cpp._initialize();

  const ver = gidgeeVersionInfo();
  assert.ok(ver.includes("acl 2.2.0 / v13"), `unexpected version: ${ver}`);
  console.log(`Testing gidgee-wasm [${ver}] <-> WASI C++17 nfrechette/acl v2.2.0...`);

  const numBones = 4;
  const numSamples = 42; // Multi-segment!
  const poses = new Float32Array(numBones * numSamples * 10);
  const parents = new Uint32Array([0xffffffff, 0, 1, 2]);
  const parentsI32 = new Int32Array([-1, 0, 1, 2]);

  for (let s = 0; s < numSamples; s++) {
    const t = s * 0.08;
    for (let b = 0; b < numBones; b++) {
      const o = (s * numBones + b) * 10;
      const halfAng = 0.25 * t * (b + 1);
      poses[o + 0] = 0;
      poses[o + 1] = Math.sin(halfAng);
      poses[o + 2] = 0;
      poses[o + 3] = Math.cos(halfAng);
      poses[o + 4] = b * 0.35 + 0.1 * t;
      poses[o + 5] = 0.5 - 0.04 * t;
      poses[o + 6] = -0.2;
      poses[o + 7] = 1.0;
      poses[o + 8] = 1.0;
      poses[o + 9] = 1.0;
    }
  }

  let lockstepChecks = 0;
  for (const rotFmt of [0, 2, 3, 4, 5]) {
    // 1. Rust WASM compresses -> C++ WASI validates (`is_valid(true)`) & decompresses in lockstep
    const rustBin = compressVqvfWasm(poses, parents, numBones, numSamples, 30.0, rotFmt, 1e-4, false);
    const stats = validateTracksWasm(rustBin);
    assert.equal(stats[0], numBones);
    assert.equal(stats[1], numSamples);
    assert.equal(stats[3], 13);

    const binPtr = cpp.acl_oracle_bin_ptr();
    new Uint8Array(cpp.memory.buffer, binPtr, rustBin.length).set(rustBin);
    assert.equal(cpp.acl_oracle_validate_tracks(binPtr, rustBin.length), 1, `C++ rejected rotFmt=${rotFmt}`);

    for (const sampleTime of [0.0, 0.21, 0.77, (numSamples - 1) / 30.0]) {
      const outPtr = cpp.acl_oracle_pose_out_ptr();
      assert.equal(cpp.acl_oracle_decompress_vqvf(binPtr, rustBin.length, sampleTime, 0, outPtr), 0);
      const cppPose = new Float32Array(cpp.memory.buffer, outPtr, numBones * 10);
      const rustPose = decompressVqvfWasm(rustBin, sampleTime, 0);
      const diff = maxPoseDiff(cppPose, rustPose, numBones);
      assert.ok(diff < 2.5e-5, `Rust->CPP rotFmt=${rotFmt} t=${sampleTime} diff=${diff}`);
      lockstepChecks++;
    }

    // 2. C++ WASI compresses -> Rust WASM validates, decompresses into odd-offset subarray, & skins!
    const inPtr = cpp.acl_oracle_pose_in_ptr();
    const parPtr = cpp.acl_oracle_parents_ptr();
    new Float32Array(cpp.memory.buffer, inPtr, poses.length).set(poses);
    new Uint32Array(cpp.memory.buffer, parPtr, parents.length).set(parents);
    const cppLen = cpp.acl_oracle_compress_vqvf(
      inPtr,
      parPtr,
      numBones,
      numSamples,
      30.0,
      rotFmt,
      rotFmt === 5 ? 1 : 0,
      binPtr,
      cpp.acl_oracle_bin_cap(),
    );
    assert.ok(cppLen > 64);
    const cppBin = new Uint8Array(cpp.memory.buffer, binPtr, cppLen).slice();

    const backing = new Float32Array(numBones * 10 + 3);
    const oddSub = backing.subarray(1, 1 + numBones * 10); // 4-byte-aligned, NOT 16-byte-aligned!
    decompressVqvfInto(cppBin, 0.45, 0, 0, oddSub);

    const outPtr = cpp.acl_oracle_pose_out_ptr();
    assert.equal(cpp.acl_oracle_decompress_vqvf(binPtr, cppLen, 0.45, 0, outPtr), 0);
    const cppPose = new Float32Array(cpp.memory.buffer, outPtr, numBones * 10);
    assert.ok(maxPoseDiff(cppPose, oddSub, numBones) < 2.5e-5);

    const skinBacking = new Float32Array(numBones * 16 + 1);
    const skinSub = skinBacking.subarray(1);
    decompressAndSkinHierarchyInto(cppBin, 0.45, parentsI32, new Float32Array(0), skinSub);
    for (let i = 0; i < skinSub.length; i++) {
      assert.ok(Number.isFinite(skinSub[i]));
    }
    lockstepChecks++;
  }

  // 3. Scalar float3f bidirectional WASM <-> WASI lockstep
  const sTracks = 3;
  const sSamples = 18;
  const sData = new Float32Array(sTracks * sSamples * 3);
  for (let s = 0; s < sSamples; s++) {
    for (let t = 0; t < sTracks; t++) {
      const o = (s * sTracks + t) * 3;
      sData[o + 0] = Math.sin(s * 0.2) * (t + 1);
      sData[o + 1] = -0.5 + s * 0.1;
      sData[o + 2] = 2.25;
    }
  }
  const sBin = compressScalarfWasm(sData, sTracks, sSamples, 30.0, 2, 1e-4);
  const binPtr = cpp.acl_oracle_bin_ptr();
  new Uint8Array(cpp.memory.buffer, binPtr, sBin.length).set(sBin);
  assert.equal(cpp.acl_oracle_validate_tracks(binPtr, sBin.length), 1);
  const outPtr = cpp.acl_oracle_pose_out_ptr();
  assert.equal(cpp.acl_oracle_decompress_scalarf(binPtr, sBin.length, 0.22, 0, outPtr), 0);
  const cppScalars = new Float32Array(cpp.memory.buffer, outPtr, sTracks * 3);
  const rustScalars = new Float32Array(sTracks * 3);
  decompressScalarfInto(sBin, 0.22, 0, rustScalars);
  for (let k = 0; k < rustScalars.length; k++) {
    assert.ok(Math.abs(cppScalars[k] - rustScalars[k]) < 1e-5);
  }

  // 4. Clean error boundaries (undersized buffer, non-finite sampleTime, corrupted FNV-1a)
  assert.throws(() => decompressVqvfInto(sBin, 0.0, 0, 0, new Float32Array(2)));
  assert.throws(() => decompressScalarfInto(sBin, Number.NaN, 0, rustScalars));
  const corrupted = sBin.slice();
  corrupted[corrupted.length - 1] ^= 0xff;
  assert.throws(() => validateTracksWasm(corrupted));

  console.log(`PASS: ${lockstepChecks} WASM (+simd128) <-> WASI C++17 ACL v2.2.0 lockstep checks passed!`);
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
