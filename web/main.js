// In-browser demo (T6.3): loads the exported model assets and runs them with ONNX Runtime Web.
// The assets come from scripts/export_web.py (cgan_polymer.web_export); pure logic is in lib.js.
import * as lib from "./lib.js";

const ort = window.ort;
const ortScript = document.querySelector('script[src*="onnxruntime-web"]');
ort.env.wasm.wasmPaths = ortScript.src.replace(/[^/]*$/, "");
// Static hosting is not cross-origin isolated, so the multi-threaded WASM build is unavailable.
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;

const VIRIDIS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];
const BIT_ROWS = [
  ["mean_bits_set_synthetic", "Bits set per fingerprint (generated)"],
  ["mean_bits_set_real", "Bits set per fingerprint (real training set)"],
  ["bit_profile_corr", "Bit-frequency correlation with the real set"],
  ["nn_tanimoto_mean", "Mean Tanimoto to the nearest real fingerprint"],
  ["exact_copy_frac", "Fraction that exactly copy a real fingerprint"],
  ["unique_frac", "Fraction of distinct fingerprints"],
  ["internal_tanimoto_mean", "Mean Tanimoto between samples"],
];

const $ = (id) => document.getElementById(id);
const state = { meta: null, refPacked: null, pcaMean: null, pcaComponents: null, last: null };
let generatorSession;
let oracleSession;

function fmt(x, digits = 4) {
  if (x === null || x === undefined || Number.isNaN(x)) return "n/a";
  if (typeof x === "boolean") return x ? "yes" : "no";
  const abs = Math.abs(x);
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e5)) return x.toExponential(2);
  return Number(x.toPrecision(digits)).toString();
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function setStatus(text, isError = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

function label(column) {
  const unit = state.meta.units[column];
  return unit ? `${column} (${unit})` : column;
}

async function fetchBytes(name) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(`Could not load ${name} (HTTP ${response.status}).`);
  return new Uint8Array(await response.arrayBuffer());
}

async function loadModel() {
  setStatus("Downloading the model (about 20 MB, once)…");
  const metaResponse = await fetch("meta.json");
  if (!metaResponse.ok) throw new Error(`Could not load meta.json (HTTP ${metaResponse.status}).`);
  const meta = await metaResponse.json();
  if (meta.format_version !== 1) throw new Error(`Unsupported asset format ${meta.format_version}.`);
  const [refPacked, projection, generatorBytes, oracleBytes] = await Promise.all([
    fetchBytes("reference_bits.bin"),
    fetchBytes("projection.bin"),
    fetchBytes("generator.onnx"),
    fetchBytes("oracles.onnx"),
  ]);
  const floats = new Float32Array(projection.buffer, projection.byteOffset, projection.byteLength / 4);
  if (floats.length !== 3 * meta.fp_dim) throw new Error("projection.bin has the wrong size.");
  if (refPacked.length !== meta.reference.n * meta.reference.bytes_per_row) {
    throw new Error("reference_bits.bin has the wrong size.");
  }
  setStatus("Starting ONNX Runtime…");
  const options = { executionProviders: ["wasm"] };
  generatorSession = await ort.InferenceSession.create(generatorBytes, options);
  oracleSession = await ort.InferenceSession.create(oracleBytes, options);
  Object.assign(state, {
    meta,
    refPacked,
    pcaMean: floats.subarray(0, meta.fp_dim),
    pcaComponents: floats.subarray(meta.fp_dim),
  });
}

/** Run the generator and oracles on explicit inputs. z: [n, z_dim], cond: [n, d_c] (scaled). */
async function runModels(z, cond, n) {
  const { meta } = state;
  const d = meta.columns.length;
  const out = await generatorSession.run({
    z: new ort.Tensor("float32", z, [n, meta.z_dim]),
    cond: new ort.Tensor("float32", cond, [n, d]),
  });
  const fingerprint = out.fingerprint.data;
  let oracleInput = fingerprint;
  if (meta.oracle_binarize_inputs) {
    oracleInput = fingerprint.map((v) => (v > meta.binarize_threshold ? 1 : 0));
  }
  const props = await oracleSession.run({
    x: new ort.Tensor("float32", oracleInput, [n, meta.fp_dim]),
  });
  return { fingerprint, properties: props.properties.data };
}

function buildControls() {
  const { meta } = state;
  const container = $("sliders");
  container.innerHTML = "";
  for (const column of meta.columns) {
    const [low, high] = meta.ranges[column];
    const b = lib.sliderBounds(low, high, meta.medians[column]);
    const id = `target-${column}`;
    const field = document.createElement("div");
    field.className = "field";
    field.innerHTML = `
      <label for="${id}">${escapeHtml(label(column))} <output id="${id}-out" for="${id}"></output></label>
      <input id="${id}" type="range" min="${b.min}" max="${b.max}" step="${b.step}" value="${b.value}">
      <div class="range-ends"><span>${fmt(b.min)}</span><span>${fmt(b.max)}</span></div>`;
    container.append(field);
    const input = field.querySelector("input");
    const output = field.querySelector("output");
    const show = () => (output.textContent = fmt(Number(input.value)));
    input.addEventListener("input", show);
    show();
  }
  const count = $("count");
  count.max = meta.app.max_n;
  count.value = meta.app.default_n;
  const showCount = () => ($("count-out").textContent = count.value);
  count.addEventListener("input", showCount);
  showCount();
  $("seed").value = meta.app.seed;
}

function readRequest() {
  const { meta } = state;
  const requested = meta.columns.map((column) => {
    const value = Number($(`target-${column}`).value);
    const [low, high] = meta.ranges[column];
    if (!Number.isFinite(value) || value < low || value > high) {
      throw new Error(`${column} must be within the training range [${fmt(low)}, ${fmt(high)}].`);
    }
    return value;
  });
  const n = Number($("count").value);
  if (!Number.isInteger(n) || n < 1 || n > meta.app.max_n) {
    throw new Error(`The number of fingerprints must be between 1 and ${meta.app.max_n}.`);
  }
  const seed = Number($("seed").value);
  if (!Number.isInteger(seed) || seed < 0 || seed > 2 ** 32 - 1) {
    throw new Error("The seed must be a whole number from 0 to 4294967295.");
  }
  return { requested, n, seed };
}

async function generate() {
  const { meta } = state;
  const { requested, n, seed } = readRequest();
  const d = meta.columns.length;
  const scaled = lib.applyScaler(meta.scaler, requested);
  const cond = new Float32Array(n * d);
  for (let i = 0; i < n; i++) cond.set(scaled, i * d);
  const z = lib.gaussianNoise(n, meta.z_dim, seed);
  const { fingerprint, properties } = await runModels(z, cond, n);
  const recovered = [];
  for (let i = 0; i < n; i++) {
    recovered.push(lib.applyScaler(meta.scaler, Array.from(properties.subarray(i * d, (i + 1) * d)), true));
  }
  const bytes = meta.reference.bytes_per_row;
  const packed = lib.packRows(fingerprint, n, meta.fp_dim, meta.binarize_threshold);
  const summary = lib.validity(state.refPacked, meta.reference.n, packed, n, bytes, meta.collapse);
  const coords = lib.project(packed, n, bytes, state.pcaMean, state.pcaComponents);
  return { requested, n, seed, fingerprint, packed, recovered, summary, coords };
}

function renderSummary(result) {
  const { meta } = state;
  const rows = meta.columns.map((column, j) => {
    const { mean, std } = lib.meanStd(result.recovered.map((r) => r[j]));
    return `<tr><td>${escapeHtml(label(column))}</td><td class="num">${fmt(result.requested[j])}</td>
      <td class="num">${fmt(mean)} ± ${fmt(std, 2)}</td></tr>`;
  });
  $("summary").innerHTML = `<table>
    <thead><tr><th>Property</th><th class="num">Requested</th><th class="num">Recovered (mean ± sd)</th></tr></thead>
    <tbody>${rows.join("")}</tbody></table>
    <p class="caption" style="margin-top:10px">${result.n} fingerprints, seed ${result.seed}.</p>`;
  $("collapse").hidden = !result.summary.collapse;
  $("bitstats").innerHTML = `<table><tbody>${BIT_ROWS.map(
    ([key, text]) => `<tr><td>${text}</td><td class="num">${fmt(result.summary[key], 3)}</td></tr>`,
  ).join("")}</tbody></table>`;
}

function niceTicks(lo, hi, count = 4) {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) {
    ticks.push(Number(t.toPrecision(10)));
  }
  return ticks;
}

function histogramSvg(values, requested, title) {
  const W = 320;
  const H = 190;
  const m = { l: 34, r: 10, t: 10, b: 38 };
  let lo = Math.min(...values, requested);
  let hi = Math.max(...values, requested);
  if (lo === hi) {
    lo -= 1;
    hi += 1;
  }
  const pad = (hi - lo) * 0.05;
  lo -= pad;
  hi += pad;
  const bins = 20;
  const counts = new Array(bins).fill(0);
  for (const v of values) counts[Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins))] += 1;
  const maxCount = Math.max(...counts);
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const y = (c) => H - m.b - (c / maxCount) * (H - m.t - m.b);
  const bw = (W - m.l - m.r) / bins;
  const bars = counts
    .map((c, i) =>
      c ? `<rect class="bar" x="${m.l + i * bw + 0.5}" y="${y(c)}" width="${bw - 1}" height="${H - m.b - y(c)}"/>` : "",
    )
    .join("");
  const xt = niceTicks(lo, hi)
    .map((t) => `<text x="${x(t)}" y="${H - m.b + 15}" text-anchor="middle">${fmt(t, 3)}</text>`)
    .join("");
  const yt = niceTicks(0, maxCount, 3)
    .filter((t) => Number.isInteger(t))
    .map(
      (t) => `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}"/>
        <text x="${m.l - 6}" y="${y(t) + 4}" text-anchor="end">${t}</text>`,
    )
    .join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(title)}">
    ${yt}${bars}
    <line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>
    <line class="requested" x1="${x(requested)}" x2="${x(requested)}" y1="${m.t}" y2="${H - m.b}"/>
    ${xt}
    <text x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">${escapeHtml(title)} · dashed = requested</text>
  </svg>`;
}

function renderHistograms(result) {
  const { meta } = state;
  $("histograms").innerHTML = meta.columns
    .map((column, j) =>
      histogramSvg(result.recovered.map((r) => r[j]), result.requested[j], `recovered ${label(column)}`),
    )
    .join("");
}

function rampColor(t) {
  const s = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(s));
  const f = s - i;
  const a = VIRIDIS[i].match(/\w\w/g).map((h) => parseInt(h, 16));
  const b = VIRIDIS[i + 1].match(/\w\w/g).map((h) => parseInt(h, 16));
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}

function renderScatter(result) {
  const { meta } = state;
  const W = 640;
  const H = 420;
  const m = { l: 40, r: 12, t: 12, b: 36 };
  const ref = meta.projection.coords;
  const j = meta.columns.indexOf(meta.color_by);
  const colorValues = meta.reference.properties.map((p) => p[j]);
  const [cLo, cHi] = meta.ranges[meta.color_by];
  const gen = [];
  for (let i = 0; i < result.n; i++) gen.push([result.coords[2 * i], result.coords[2 * i + 1]]);
  const all = ref.concat(gen);
  const xs = all.map((p) => p[0]);
  const ys = all.map((p) => p[1]);
  const [xLo, xHi] = [Math.min(...xs), Math.max(...xs)];
  const [yLo, yHi] = [Math.min(...ys), Math.max(...ys)];
  const px = (v) => m.l + ((v - xLo) / (xHi - xLo || 1)) * (W - m.l - m.r);
  const py = (v) => H - m.b - ((v - yLo) / (yHi - yLo || 1)) * (H - m.t - m.b);
  const unit = meta.units[meta.color_by] ? ` ${meta.units[meta.color_by]}` : "";
  const realDots = ref
    .map(
      (p, i) =>
        `<circle cx="${px(p[0]).toFixed(1)}" cy="${py(p[1]).toFixed(1)}" r="3.4" fill="${rampColor(
          (colorValues[i] - cLo) / (cHi - cLo),
        )}" fill-opacity="0.85"><title>Real polymer, ${meta.color_by} ${fmt(colorValues[i])}${unit}</title></circle>`,
    )
    .join("");
  const cross = (x, y, cls) =>
    `<path class="${cls}" d="M${x - 3.5},${y - 3.5}L${x + 3.5},${y + 3.5}M${x - 3.5},${y + 3.5}L${x + 3.5},${y - 3.5}"/>`;
  const genMarks = gen
    .map((p) => {
      const x = Number(px(p[0]).toFixed(1));
      const y = Number(py(p[1]).toFixed(1));
      return cross(x, y, "gen-halo") + cross(x, y, "gen");
    })
    .join("");
  $("scatter").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img"
      aria-label="PCA projection of ${meta.reference.n} real fingerprints and ${result.n} generated ones">
    <line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>
    <line class="axis" x1="${m.l}" x2="${m.l}" y1="${m.t}" y2="${H - m.b}"/>
    ${realDots}${genMarks}
    <text x="${(m.l + W - m.r) / 2}" y="${H - 8}" text-anchor="middle">principal component 1</text>
    <text x="12" y="${(m.t + H - m.b) / 2}" text-anchor="middle" transform="rotate(-90 12 ${(m.t + H - m.b) / 2})">principal component 2</text>
  </svg>`;
  $("legend").innerHTML = `
    <span>Real polymers by ${escapeHtml(label(meta.color_by))}: ${fmt(cLo)}<span class="ramp"
      style="background:linear-gradient(90deg,${VIRIDIS.join(",")})"></span>${fmt(cHi)}</span>
    <span><span class="cross">×</span>Generated at ${meta.color_by} = ${fmt(result.requested[j])}${unit}</span>`;
}

function download(result, kind) {
  const { meta } = state;
  const name = meta.columns.map((c, j) => `${c}${fmt(result.requested[j])}`).join("_");
  const base = `generated_${name}_n${result.n}_s${result.seed}`;
  const bytes =
    kind === "bits"
      ? lib.npyBytes(lib.unpackRows(result.packed, result.n, meta.reference.bytes_per_row), [result.n, meta.fp_dim], "|u1")
      : lib.npyBytes(Float32Array.from(result.fingerprint), [result.n, meta.fp_dim], "<f4");
  const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `${base}_${kind}.npy` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderStatic() {
  const { meta } = state;
  for (const el of document.querySelectorAll("[data-ref-n]")) el.textContent = meta.reference.n;
  const sizeNote = `${meta.reference.n} real training polymers · ${meta.fp_dim}-bit Morgan fingerprints · ONNX parity ${fmt(
    Math.max(meta.parity.generator_max_abs_diff, meta.parity.oracles_max_abs_diff),
    2,
  )}`;
  $("facts").textContent = sizeNote;
  $("scatter-caption").textContent =
    "Each dot is a real training polymer, coloured by its property; each × is one of your samples. " +
    "Axes are the first two principal components of the binarized fingerprints.";
  const headline = (meta.provenance && meta.provenance.headline) || [];
  $("headline").innerHTML = headline.length
    ? `<table><tbody>${headline
        .map((h) => `<tr><td>${escapeHtml(h.label)}</td><td class="num">${fmt(h.value, 3)}</td></tr>`)
        .join("")}</tbody></table>`
    : '<p class="caption">No evaluation report was bundled with this model.</p>';
  for (const [id, url] of [
    ["source-link", meta.links && meta.links.source],
    ["model-link", meta.links && meta.links.model],
  ]) {
    if (url) $(id).href = url;
    else $(id).removeAttribute("href");
  }
}

async function onSubmit(event) {
  event.preventDefault();
  const button = $("generate");
  button.disabled = true;
  button.textContent = "Generating…";
  setStatus("");
  try {
    const t0 = performance.now();
    const result = await generate();
    state.last = result;
    renderSummary(result);
    renderHistograms(result);
    renderScatter(result);
    $("dl-continuous").disabled = false;
    $("dl-bits").disabled = false;
    setStatus(`Done in ${Math.round(performance.now() - t0)} ms.`);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "Generate";
  }
}

async function start() {
  try {
    await loadModel();
  } catch (error) {
    setStatus(`The model could not be loaded: ${error.message}`, true);
    $("generate").textContent = "Unavailable";
    throw error;
  }
  renderStatic();
  buildControls();
  $("request").addEventListener("submit", onSubmit);
  $("dl-continuous").addEventListener("click", () => state.last && download(state.last, "continuous"));
  $("dl-bits").addEventListener("click", () => state.last && download(state.last, "bits"));
  $("generate").disabled = false;
  $("generate").textContent = "Generate";
  $("request").requestSubmit(); // show a result for the default request straight away
}

// For checks from the browser console (and the deployment verification): the loaded model.
window.cgan = { ready: start(), state, runModels, generate };
