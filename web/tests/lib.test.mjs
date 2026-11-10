// Unit tests for web/lib.js that need no Python: `node --test web/tests`.
// Cross-checks against the Python implementations live in tests/test_web.py.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as lib from "../lib.js";

test("noise is seeded: same seed, same values; different seed, different values", () => {
  const a = lib.gaussianNoise(4, 128, 7);
  const b = lib.gaussianNoise(4, 128, 7);
  const c = lib.gaussianNoise(4, 128, 8);
  assert.deepEqual(a, b);
  assert.notDeepEqual(a, c);
  assert.equal(a.length, 512);
});

test("noise is roughly standard normal", () => {
  const x = lib.gaussianNoise(1000, 128, 0);
  const { mean, std } = lib.meanStd(Array.from(x));
  assert.ok(Math.abs(mean) < 0.01, `mean ${mean}`);
  assert.ok(Math.abs(std - 1) < 0.01, `std ${std}`);
  assert.ok(x.every(Number.isFinite));
});

test("packRows and unpackRows round-trip in big-endian bit order", () => {
  const dim = 16;
  const values = new Float32Array(2 * dim);
  values[0] = 0.9; // row 0, bit 0 -> 0b1000_0000 in byte 0
  values[dim + 15] = 0.7; // row 1, bit 15 -> 0b0000_0001 in byte 1
  values[3] = 0.5; // exactly the threshold: not set (strictly greater, as in Python)
  const packed = lib.packRows(values, 2, dim, 0.5);
  assert.deepEqual(Array.from(packed), [0x80, 0, 0, 0x01]);
  const bits = lib.unpackRows(packed, 2, 2);
  assert.equal(bits[0], 1);
  assert.equal(bits[3], 0);
  assert.equal(bits[dim + 15], 1);
});

test("validity flags an all-identical sample set as collapsed", () => {
  const row = [0b1010_0000, 0b0000_0011];
  const syn = Uint8Array.from([...row, ...row, ...row]);
  const real = Uint8Array.from([0b1000_0000, 0, ...row]);
  const v = lib.validity(real, 2, syn, 3, 2, {
    max_all_zero_frac: 0.5,
    min_unique_frac: 0.5,
    max_internal_tanimoto: 0.9,
  });
  assert.equal(v.unique_frac, 1 / 3);
  assert.equal(v.internal_tanimoto_mean, 1);
  assert.equal(v.exact_copy_frac, 1);
  assert.equal(v.collapse, true);
  assert.deepEqual(v.collapse_reasons, ["low_unique", "high_internal_similarity"]);
});

test("scaler round-trips for both kinds", () => {
  const minmax = { kind: "minmax", scale: [0.5, 2], min: [-1, 0.25] };
  const standard = { kind: "standard", mean: [3, -1], scale: [2, 0.5] };
  for (const params of [minmax, standard]) {
    const back = lib.applyScaler(params, lib.applyScaler(params, [4, 1.5]), true);
    assert.ok(Math.abs(back[0] - 4) < 1e-12 && Math.abs(back[1] - 1.5) < 1e-12);
  }
  assert.throws(() => lib.applyScaler({ kind: "robust" }, [1]), /Unknown scaler/);
});

test("npy header is 64-byte aligned and describes the array", () => {
  const out = lib.npyBytes(new Uint8Array(6), [2, 3], "|u1");
  const headerLength = out[8] + (out[9] << 8);
  assert.equal((10 + headerLength) % 64, 0);
  const header = String.fromCharCode(...out.subarray(10, 10 + headerLength));
  assert.match(header, /'descr': '\|u1', 'fortran_order': False, 'shape': \(2, 3\)/);
  assert.equal(out.length, 10 + headerLength + 6);
});
