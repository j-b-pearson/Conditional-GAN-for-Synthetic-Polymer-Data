// Runs web/lib.js on inputs written by tests/test_web.py and prints the results as JSON,
// so the Python test suite can compare the browser logic with the Python reference.
// Usage: node web/tests/parity_cli.mjs <input.json>
import { readFileSync } from "node:fs";
import * as lib from "../lib.js";

const input = JSON.parse(readFileSync(process.argv[2], "utf8"));
const bytes = input.bytes_per_row;
const fromList = (rows) => Uint8Array.from(rows.flat());
const real = fromList(input.real_packed);
const syn = fromList(input.syn_packed);
const nReal = input.real_packed.length;
const nSyn = input.syn_packed.length;

const output = {
  validity: lib.validity(real, nReal, syn, nSyn, bytes, input.collapse),
  packed: Array.from(lib.packRows(Float32Array.from(input.continuous.flat()), nSyn, bytes * 8, input.threshold)),
  scaled: input.rows.map((row) => lib.applyScaler(input.scaler, row)),
  unscaled: input.scaled_rows.map((row) => lib.applyScaler(input.scaler, row, true)),
  projection: Array.from(
    lib.project(real, nReal, bytes, Float32Array.from(input.pca_mean), Float32Array.from(input.pca_components.flat())),
  ),
  slider: input.slider_cases.map(([lo, hi, v]) => lib.sliderBounds(lo, hi, v)),
  npy: Array.from(lib.npyBytes(Float32Array.from([1.5, -2, 0.25, 3]), [2, 2], "<f4")),
};
// JSON has no NaN; send it as null and let the test map it back.
process.stdout.write(JSON.stringify(output, (_, v) => (Number.isNaN(v) ? null : v)));
