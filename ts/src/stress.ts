import assert from "node:assert/strict";
import { gidgeeVersionInfo, runAclStressBenchWasm } from "../pkg/gidgee_wasm";

function runStress(): void {
  console.log(`Running gidgee-wasm [${gidgeeVersionInfo()}] SIMD128 Stress Suite...`);
  const t0 = performance.now();
  const res = runAclStressBenchWasm(64, 0xC0FFEE12);
  const elapsedMs = performance.now() - t0;
  const [worstShellErr, totalCompressedBytes, totalSeeks] = [res[0], res[1], res[2]];
  assert.equal(totalSeeks, 64 * 16);
  assert.ok(worstShellErr < 1.5e-3, `unexpectedly high shell error: ${worstShellErr}`);
  assert.ok(totalCompressedBytes > 0);
  console.log(
    `PASS: 64 clips (${totalSeeks} seeks, ${totalCompressedBytes} compressed bytes) ` +
      `worst_shell_err=${worstShellErr.toExponential(3)} in ${elapsedMs.toFixed(1)} ms`,
  );
}

runStress();
