// Pure logic for the in-browser demo (T6.3): no DOM, no ONNX Runtime, so Node can test it.
//
// Each function mirrors a Python implementation, and tests/test_web.py checks them against it:
//   applyScaler        <- cgan_polymer.web_export.apply_scaler_params (the persisted scaler)
//   validity           <- cgan_polymer.evaluation.validity.validity_metrics (summary keys)
//   project            <- cgan_polymer.web_export.fit_projection (PCA, applied to new samples)
//   sliderBounds       <- app/app.py slider_bounds
// Bits are packed 8 per byte in NumPy's big-endian bit order (np.packbits).

/** Seeded uniform RNG in [0, 1) (mulberry32). Not the PyTorch generator: seeds differ. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard-normal noise, Float32Array of n * dim (Box-Muller on mulberry32(seed)). */
export function gaussianNoise(n, dim, seed) {
  const rand = mulberry32(seed);
  const out = new Float32Array(n * dim);
  for (let i = 0; i < out.length; i += 2) {
    const u = 1 - rand(); // (0, 1]: log(u) is finite
    const v = rand();
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < out.length) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

/** Apply (or invert) the exported training scaler to one row of real-unit values. */
export function applyScaler(params, row, inverse = false) {
  if (params.kind === "minmax") {
    return row.map((x, j) =>
      inverse ? (x - params.min[j]) / params.scale[j] : x * params.scale[j] + params.min[j],
    );
  }
  if (params.kind === "standard") {
    return row.map((x, j) =>
      inverse ? x * params.scale[j] + params.mean[j] : (x - params.mean[j]) / params.scale[j],
    );
  }
  throw new Error(`Unknown scaler kind '${params.kind}'.`);
}

/** Pack continuous rows [n, dim] into bits (> threshold), Uint8Array [n, dim / 8]. */
export function packRows(values, n, dim, threshold) {
  if (dim % 8 !== 0) throw new Error(`dim ${dim} is not a multiple of 8.`);
  const bytes = dim / 8;
  const out = new Uint8Array(n * bytes);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < dim; k++) {
      if (values[i * dim + k] > threshold) out[i * bytes + (k >> 3)] |= 0x80 >> (k & 7);
    }
  }
  return out;
}

/** Unpack bits [n, bytes] into a 0/1 Uint8Array [n, bytes * 8]. */
export function unpackRows(packed, n, bytes) {
  const out = new Uint8Array(n * bytes * 8);
  for (let i = 0; i < n * bytes; i++) {
    for (let b = 0; b < 8; b++) out[i * 8 + b] = (packed[i] >> (7 - b)) & 1;
  }
  return out;
}

const POPCOUNT = new Uint8Array(256);
for (let i = 1; i < 256; i++) POPCOUNT[i] = (i & 1) + POPCOUNT[i >> 1];

function rowCounts(packed, n, bytes) {
  const counts = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let k = i * bytes; k < (i + 1) * bytes; k++) c += POPCOUNT[packed[k]];
    counts[i] = c;
  }
  return counts;
}

function intersection(a, ia, b, ib, bytes) {
  let c = 0;
  const oa = ia * bytes;
  const ob = ib * bytes;
  for (let k = 0; k < bytes; k++) c += POPCOUNT[a[oa + k] & b[ob + k]];
  return c;
}

/** Tanimoto from an intersection and two bit counts; two empty rows score 0 (as in Python). */
function tanimoto(inter, ca, cb) {
  const union = ca + cb - inter;
  return union > 0 ? inter / union : 0;
}

function bitProfile(packed, n, bytes) {
  const profile = new Float64Array(bytes * 8);
  const bits = unpackRows(packed, n, bytes);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < bytes * 8; k++) profile[k] += bits[i * bytes * 8 + k];
  }
  for (let k = 0; k < profile.length; k++) profile[k] /= n;
  return profile;
}

function pearson(x, y) {
  const n = x.length;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += x[i];
    my += y[i];
  }
  mx /= n;
  my /= n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
    syy += (y[i] - my) ** 2;
  }
  if (sxx === 0 || syy === 0) return NaN;
  return sxy / Math.sqrt(sxx * syy);
}

/**
 * Tier-2 bit statistics of synthetic vs real packed fingerprints (the app's summary keys).
 * @param {Uint8Array} real packed real rows [nReal, bytes]
 * @param {Uint8Array} syn packed synthetic rows [nSyn, bytes]
 * @param {object} collapse {max_all_zero_frac, min_unique_frac, max_internal_tanimoto}
 */
export function validity(real, nReal, syn, nSyn, bytes, collapse) {
  if (nReal < 1 || nSyn < 1) throw new Error("Both fingerprint sets must be non-empty.");
  const realCounts = rowCounts(real, nReal, bytes);
  const synCounts = rowCounts(syn, nSyn, bytes);
  let nnSum = 0;
  let copies = 0;
  for (let i = 0; i < nSyn; i++) {
    let best = 0;
    for (let j = 0; j < nReal; j++) {
      const s = tanimoto(intersection(syn, i, real, j, bytes), synCounts[i], realCounts[j]);
      if (s > best) best = s;
    }
    nnSum += best;
    if (best === 1) copies += 1;
  }
  let internal = NaN;
  if (nSyn >= 2) {
    let sum = 0;
    for (let i = 0; i < nSyn; i++) {
      for (let j = i + 1; j < nSyn; j++) {
        sum += tanimoto(intersection(syn, i, syn, j, bytes), synCounts[i], synCounts[j]);
      }
    }
    internal = (2 * sum) / (nSyn * (nSyn - 1));
  }
  const distinct = new Set();
  for (let i = 0; i < nSyn; i++) {
    distinct.add(Array.from(syn.subarray(i * bytes, (i + 1) * bytes)).join(","));
  }
  const mean = (counts) => counts.reduce((a, b) => a + b, 0) / counts.length;
  const allZero = synCounts.filter((c) => c === 0).length / nSyn;
  const unique = distinct.size / nSyn;
  const reasons = [];
  if (allZero > collapse.max_all_zero_frac) reasons.push("all_zero");
  if (unique < collapse.min_unique_frac) reasons.push("low_unique");
  if (internal > collapse.max_internal_tanimoto) reasons.push("high_internal_similarity");
  return {
    mean_bits_set_real: mean(realCounts),
    mean_bits_set_synthetic: mean(synCounts),
    bit_profile_corr: pearson(bitProfile(real, nReal, bytes), bitProfile(syn, nSyn, bytes)),
    nn_tanimoto_mean: nnSum / nSyn,
    exact_copy_frac: copies / nSyn,
    all_zero_frac: allZero,
    unique_frac: unique,
    internal_tanimoto_mean: internal,
    collapse: reasons.length > 0,
    collapse_reasons: reasons,
  };
}

/** 2-D PCA coordinates of packed rows: (bits - mean) @ components.T, Float64Array [n, 2]. */
export function project(packed, n, bytes, mean, components) {
  const dim = bytes * 8;
  const bits = unpackRows(packed, n, bytes);
  const out = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 2; c++) {
      let s = 0;
      for (let k = 0; k < dim; k++) s += (bits[i * dim + k] - mean[k]) * components[c * dim + k];
      out[i * 2 + c] = s;
    }
  }
  return out;
}

/** Mean and population standard deviation (NumPy's default std). */
export function meanStd(values) {
  const n = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
  return { mean, std: Math.sqrt(variance) };
}

/** Slider (min, max, value, step) inside [low, high]; mirrors app/app.py slider_bounds. */
export function sliderBounds(low, high, value) {
  const step = 10 ** Math.floor(Math.log10((high - low) / 100));
  const digits = Math.max(0, -Math.floor(Math.log10(step)));
  const round = (x) => Number(x.toFixed(digits));
  const minimum = round(Math.ceil(low / step - 1e-9) * step);
  const maximum = round(Math.floor(high / step + 1e-9) * step);
  const snapped = round(Math.round(value / step) * step);
  return { min: minimum, max: maximum, value: Math.min(Math.max(snapped, minimum), maximum), step };
}

/** A .npy file (format 1.0, C order) for a typed array; dtype '<f4' or '|u1'. */
export function npyBytes(data, shape, dtype) {
  const shapeText = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(", ")})`;
  let header = `{'descr': '${dtype}', 'fortran_order': False, 'shape': ${shapeText}, }`;
  const total = 10 + header.length + 1;
  header += " ".repeat((64 - (total % 64)) % 64) + "\n";
  const body = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const out = new Uint8Array(10 + header.length + body.length);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0); // \x93NUMPY v1.0
  out[8] = header.length & 0xff;
  out[9] = header.length >> 8;
  for (let i = 0; i < header.length; i++) out[10 + i] = header.charCodeAt(i);
  out.set(body, 10 + header.length);
  return out;
}
