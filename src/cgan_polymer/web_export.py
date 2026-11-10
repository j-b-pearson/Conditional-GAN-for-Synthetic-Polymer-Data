"""Export a serving bundle for the static, in-browser demo (T6.3, MLOPS.md §5.5).

Hugging Face only hosts Docker and Gradio Spaces on its free hardware for PRO accounts
(HTTP 402, 2026-11-10). Static Spaces are still free. So the hosted demo runs the model in
the visitor's browser with ONNX Runtime Web instead of on a server. This module turns a
:class:`~cgan_polymer.inference.ServingModel` into the files that page loads.

``generator.onnx``
    ``(z [B, z_dim], cond [B, d_c]) -> fingerprint [B, fp_dim]``, the generator in eval
    mode (BatchNorm uses its running statistics).
``oracles.onnx``
    ``x [B, fp_dim] -> properties [B, d_c]``: every frozen oracle stacked in column order,
    giving scaled-space predictions.
``meta.json``
    Columns, units, dims, the **persisted training scaler's parameters** (CLAUDE.md §3: the
    page applies exactly this scaler and never fits one), training ranges and medians, app
    defaults, collapse thresholds, the reference set's properties and 2-D coordinates, and
    provenance.
``reference_bits.bin``
    The real reference set as packed bits, ``uint8 [N_ref, fp_dim / 8]``, in NumPy's
    big-endian bit order (``np.packbits``).
``projection.bin``
    ``float32`` little-endian: the PCA mean ``[fp_dim]``, then the components
    ``[2, fp_dim]`` row-major.

The Gradio app fits UMAP on the reference set and places new samples with ``transform``. That
cannot run in a browser, so the page uses a **PCA** projection: it is linear, so new samples
are placed with ``(x - mean) @ components.T``. Every ONNX file is checked against PyTorch
before it is written out, and an export that disagrees raises.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn

from cgan_polymer.inference import ServingModel
from cgan_polymer.models.oracle import Oracle
from cgan_polymer.registry.hf_hub import (
    HEADLINE_METRICS,
    METRICS_FILENAME,
    pull_folder,
    resolve_repo,
)

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
GENERATOR_FILENAME = "generator.onnx"
ORACLES_FILENAME = "oracles.onnx"
META_FILENAME = "meta.json"
REFERENCE_BITS_FILENAME = "reference_bits.bin"
PROJECTION_FILENAME = "projection.bin"
WEB_ASSETS = (
    GENERATOR_FILENAME,
    ORACLES_FILENAME,
    META_FILENAME,
    REFERENCE_BITS_FILENAME,
    PROJECTION_FILENAME,
)
PROJECTIONS = ("pca",)
SOURCES = ("hub", "local")
_PROVENANCE_KEYS = ("selection", "checkpoint_epoch", "data_manifest_sha256", "git_commit")


class OracleStack(nn.Module):
    """All property oracles as one module: ``x [B, fp_dim] -> [B, d_c]`` (scaled space).

    Args:
        oracles: Frozen oracles keyed by column, in conditioning (column) order.
    """

    def __init__(self, oracles: dict[str, Oracle]) -> None:
        super().__init__()
        self.columns = list(oracles)
        self.oracles = nn.ModuleList(oracles.values())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Stack each oracle's ``[B, 1]`` prediction into ``[B, d_c]``."""
        return torch.cat([oracle(x) for oracle in self.oracles], dim=1)


def load_bundle(
    cfg: Any,
    *,
    source: str,
    bundle_dir: str | Path,
    repo: str | None = None,
    api: Any = None,
) -> tuple[ServingModel, dict[str, Any] | None]:
    """Pull the model repo into ``bundle_dir`` (``source="hub"``) or use it as is (``local``).

    Returns:
        The serving model on the CPU and the bundle's ``metrics.json`` (None if absent).

    Raises:
        ValueError: Unknown ``source``, or no model repo configured for ``hub``.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got '{source}'.")
    bundle_dir = Path(bundle_dir)
    if source == "hub":
        repo_id = resolve_repo(cfg, "model", repo)
        pull_folder(
            repo_id, bundle_dir, repo_type="model", revision=cfg.registry.get("revision"), api=api
        )
    metrics_path = bundle_dir / METRICS_FILENAME
    metrics = None
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return ServingModel.from_bundle(bundle_dir, device="cpu"), metrics


def scaler_params(scaler: Any) -> dict[str, Any]:
    """Parameters that reproduce a fitted scaler's transform outside Python.

    ``minmax``: ``scaled = x * scale + min`` (sklearn's ``scale_`` and ``min_``).
    ``standard``: ``scaled = (x - mean) / scale``. :func:`apply_scaler_params` is the
    reference implementation the page's JavaScript mirrors.

    Raises:
        TypeError: Any other scaler (the page would not know how to apply it).
    """
    if isinstance(scaler, MinMaxScaler):
        return {"kind": "minmax", "scale": scaler.scale_.tolist(), "min": scaler.min_.tolist()}
    if isinstance(scaler, StandardScaler):
        return {"kind": "standard", "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    raise TypeError(f"Cannot export a {type(scaler).__name__} for the web demo.")


def apply_scaler_params(
    params: dict[str, Any], x: np.ndarray, *, inverse: bool = False
) -> np.ndarray:
    """Apply exported scaler ``params`` to ``x [N, d_c]`` (or invert them); returns ``[N, d_c]``."""
    x = np.asarray(x, dtype=np.float64)
    if params["kind"] == "minmax":
        scale, offset = np.asarray(params["scale"]), np.asarray(params["min"])
        return (x - offset) / scale if inverse else x * scale + offset
    mean, scale = np.asarray(params["mean"]), np.asarray(params["scale"])
    return x * scale + mean if inverse else (x - mean) / scale


def fit_projection(bits: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a 2-D PCA on the real reference bits.

    Args:
        bits: Binary reference fingerprints, shape ``[N_ref, fp_dim]``.
        seed: Random state (the full SVD solver is deterministic; kept for clarity).

    Returns:
        ``(mean [fp_dim], components [2, fp_dim], coords [N_ref, 2])``, all ``float32``,
        where ``coords == (bits - mean) @ components.T``.
    """
    x = np.asarray(bits, dtype=np.float64)
    pca = PCA(n_components=2, svd_solver="full", random_state=seed).fit(x)
    mean = pca.mean_.astype(np.float32)
    components = pca.components_.astype(np.float32)
    coords = ((x - mean) @ components.T).astype(np.float32)
    return mean, components, coords


def export_onnx(
    module: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    path: str | Path,
    *,
    input_names: list[str],
    output_names: list[str],
    opset: int,
) -> Path:
    """Export ``module`` (eval mode) to a single ONNX file with a dynamic batch dimension.

    The exporter prints progress with emoji, which a Windows console encoding cannot print,
    so its stdout is captured and logged instead.
    """
    path = Path(path)
    module = module.eval()
    batch = torch.export.Dim("batch", min=1, max=4096)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), torch.no_grad():
        torch.onnx.export(
            module,
            inputs,
            str(path),
            input_names=input_names,
            output_names=output_names,
            dynamic_shapes=tuple({0: batch} for _ in inputs),
            opset_version=opset,
            dynamo=True,
            external_data=False,
            verbose=False,
        )
    logger.debug("ONNX export of %s: %s", type(module).__name__, captured.getvalue().strip())
    return path


def check_onnx_parity(
    module: nn.Module,
    path: str | Path,
    inputs: dict[str, np.ndarray],
    *,
    atol: float,
) -> float:
    """Run the ONNX file and ``module`` on the same ``inputs``; return the max abs difference.

    Raises:
        ValueError: The outputs differ by more than ``atol`` (a broken export would make the
            web demo show a different model than the one evaluated).
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, inputs)[0]
    with torch.no_grad():
        torch_out = module.eval()(*(torch.from_numpy(v) for v in inputs.values())).numpy()
    if onnx_out.shape != torch_out.shape:
        raise ValueError(f"{path}: ONNX shape {onnx_out.shape} != PyTorch {torch_out.shape}.")
    diff = float(np.abs(onnx_out - torch_out).max())
    if not diff <= atol:
        raise ValueError(f"{path}: ONNX and PyTorch differ by {diff:.3g} (> {atol:g}).")
    return diff


def _provenance(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Selection record, provenance and headline report metrics from ``metrics.json``."""
    if not metrics:
        return {}
    record = {k: metrics[k] for k in _PROVENANCE_KEYS if k in metrics}
    report = metrics.get("report", {})
    record["headline"] = [
        {"key": key, "label": label, "value": report[key]}
        for key, label in HEADLINE_METRICS
        if key in report
    ]
    return record


def export_web(
    model: ServingModel,
    out_dir: str | Path,
    *,
    web_cfg: Any,
    app_cfg: Any,
    metrics: dict[str, Any] | None = None,
    model_repo: str | None = None,
) -> Path:
    """Write the web demo's model assets (see the module docstring) into ``out_dir``.

    Args:
        model: A serving model **with oracles** (load it with ``ServingModel.from_bundle``).
        out_dir: Output directory (created; existing asset files are overwritten).
        web_cfg: The ``web`` config section (``onnx_opset``, ``parity_atol``,
            ``parity_batch``, ``projection``, ``units``, ``source_url``).
        app_cfg: The ``app`` config section (``default_n``, ``max_n``, ``seed``).
        metrics: The bundle's ``metrics.json``, recorded as provenance.
        model_repo: Hub model repo the bundle came from, linked from the page.

    Returns:
        ``out_dir``.

    Raises:
        ValueError: No oracles, an unknown projection, a fingerprint length that is not a
            multiple of 8, or an ONNX export that does not match PyTorch.
    """
    if model.oracles is None:
        raise ValueError("The web demo needs oracles: load a serving bundle, not a checkpoint.")
    if web_cfg.projection not in PROJECTIONS:
        raise ValueError(
            f"web.projection must be one of {PROJECTIONS}, got '{web_cfg.projection}'."
        )
    cfg = model.cfg
    fp_dim, z_dim, columns = cfg.model.fingerprint_dim, cfg.model.z_dim, model.columns
    if fp_dim % 8:
        raise ValueError(f"fingerprint_dim {fp_dim} is not a multiple of 8; cannot pack bits.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg.eval.seed

    rng = np.random.default_rng(seed)
    n = int(web_cfg.parity_batch)
    z = rng.standard_normal((n, z_dim)).astype(np.float32)
    cond = rng.uniform(-1.0, 1.0, (n, len(columns))).astype(np.float32)
    generator = model.generator.cpu().eval()
    export_onnx(
        generator,
        (torch.from_numpy(z[:2]), torch.from_numpy(cond[:2])),
        out_dir / GENERATOR_FILENAME,
        input_names=["z", "cond"],
        output_names=["fingerprint"],
        opset=web_cfg.onnx_opset,
    )
    gen_diff = check_onnx_parity(
        generator, out_dir / GENERATOR_FILENAME, {"z": z, "cond": cond}, atol=web_cfg.parity_atol
    )

    stack = OracleStack({c: model.oracles[c].cpu().eval() for c in columns})
    with torch.no_grad():
        fake = generator(torch.from_numpy(z), torch.from_numpy(cond)).numpy()
    export_onnx(
        stack,
        (torch.from_numpy(fake[:2]),),
        out_dir / ORACLES_FILENAME,
        input_names=["x"],
        output_names=["properties"],
        opset=web_cfg.onnx_opset,
    )
    oracle_diff = check_onnx_parity(
        stack, out_dir / ORACLES_FILENAME, {"x": fake}, atol=web_cfg.parity_atol
    )

    bits = model.reference_bits.astype(np.uint8)
    (out_dir / REFERENCE_BITS_FILENAME).write_bytes(np.packbits(bits, axis=1).tobytes())
    mean, components, coords = fit_projection(bits, seed)
    blob = np.concatenate([mean, components.ravel()]).astype("<f4")
    (out_dir / PROJECTION_FILENAME).write_bytes(blob.tobytes())

    ranges, medians = model.ranges(), model.medians()
    units = web_cfg.get("units", {}) or {}
    meta = {
        "format_version": FORMAT_VERSION,
        "columns": columns,
        "units": {c: units.get(c, "") for c in columns},
        "z_dim": z_dim,
        "fp_dim": fp_dim,
        "binarize_threshold": cfg.eval.binarize_threshold,
        "oracle_binarize_inputs": bool(cfg.eval.conditioning.binarize_inputs),
        "scaler": scaler_params(model.scaler),
        "ranges": {c: list(ranges[c]) for c in columns},
        "medians": medians,
        "color_by": cfg.eval.downstream.target,
        "app": {k: getattr(app_cfg, k) for k in ("default_n", "max_n", "seed")},
        "collapse": cfg.eval.validity.collapse.to_dict(),
        "reference": {
            "n": int(bits.shape[0]),
            "bytes_per_row": fp_dim // 8,
            "bit_order": "big",
            "properties": model.reference_properties.tolist(),
        },
        "projection": {
            "method": web_cfg.projection,
            "coords": coords.tolist(),
        },
        "parity": {"generator_max_abs_diff": gen_diff, "oracles_max_abs_diff": oracle_diff},
        "provenance": _provenance(metrics),
        "links": {
            "source": web_cfg.get("source_url"),
            "model": f"https://huggingface.co/{model_repo}" if model_repo else None,
        },
    }
    (out_dir / META_FILENAME).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    logger.info(
        "Web assets written to %s (ONNX parity: generator %.2g, oracles %.2g).",
        out_dir,
        gen_diff,
        oracle_diff,
    )
    return out_dir
