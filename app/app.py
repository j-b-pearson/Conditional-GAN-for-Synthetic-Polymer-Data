"""Gradio demo: pick target properties, generate fingerprints, inspect diagnostics (T6.1).

Usage::

    python app/app.py                                      # == `make app`; pulls the model repo
    python app/app.py --source local --bundle-dir artifacts/bundle   # a staged bundle, offline

The app serves a serving bundle (:mod:`cgan_polymer.registry.bundle`): the generator, the
**persisted training scaler**, frozen oracles and the real reference set. With
``app.source: hub`` it first pulls ``registry.model_repo`` (or ``--repo``, or the
``CGAN_MODEL_REPO`` environment variable, which is how a Space is pointed at its model) into
``app.bundle_dir``. A private model repo needs ``HF_TOKEN`` in the environment (a Space
secret); the token is used server-side only and never reaches the browser.

Per request the user picks a value per property (sliders limited to the training range), a
count and a seed. The app shows the bit statistics of the samples against the real set, the
property each sample's oracle recovers, a UMAP overlay on the real set, and offers the samples
as a download.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from cgan_polymer.inference import GenerationResult, ServingModel, resolve_device
from cgan_polymer.registry.hf_hub import pull_folder, resolve_repo
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger

REPO_ENV_VAR = "CGAN_MODEL_REPO"
SOURCES = ("hub", "local")

_SUMMARY_ROWS = (
    ("mean_bits_set_synthetic", "Bits set per fingerprint (generated)"),
    ("mean_bits_set_real", "Bits set per fingerprint (real training set)"),
    ("bit_profile_corr", "Bit-frequency correlation with the real set"),
    ("nn_tanimoto_mean", "Mean Tanimoto to the nearest real fingerprint"),
    ("exact_copy_frac", "Fraction that exactly copy a real fingerprint"),
    ("unique_frac", "Fraction of distinct fingerprints"),
    ("internal_tanimoto_mean", "Mean Tanimoto between samples"),
)


def load_model(
    cfg: Any,
    *,
    source: str,
    bundle_dir: str | Path,
    repo: str | None = None,
    device: str = "cpu",
    api: Any = None,
) -> ServingModel:
    """Pull the model repo into ``bundle_dir`` (``source="hub"``) and load the bundle.

    Raises:
        ValueError: Unknown ``source``, or no model repo configured for ``hub``.
    """
    if source not in SOURCES:
        raise ValueError(f"app.source must be one of {SOURCES}, got '{source}'.")
    if source == "hub":
        repo_id = resolve_repo(cfg, "model", repo or os.environ.get(REPO_ENV_VAR))
        pull_folder(
            repo_id, bundle_dir, repo_type="model", revision=cfg.registry.get("revision"), api=api
        )
    return ServingModel.from_bundle(bundle_dir, device=device)


def summary_markdown(result: GenerationResult) -> str:
    """Markdown summary of a generation: request, recovered properties, bit statistics."""
    lines = [f"### {len(result.bits)} fingerprints, seed {result.seed}", ""]
    lines += ["| Property | Requested | Oracle-recovered (mean ± sd) |", "|---|---|---|"]
    for j, column in enumerate(result.columns):
        if result.recovered is None:
            recovered = "n/a"
        else:
            values = result.recovered[:, j]
            recovered = f"{values.mean():.4g} ± {values.std():.2g}"
        lines.append(f"| {column} | {result.requested[j]:.4g} | {recovered} |")
    lines += ["", "| Bit statistic | Value |", "|---|---|"]
    lines += [f"| {label} | {float(result.summary[key]):.3g} |" for key, label in _SUMMARY_ROWS]
    if result.summary["collapse"]:
        lines += ["", "**Warning:** the samples look collapsed (see EVALUATION.md, Tier 2)."]
    lines += [
        "",
        (
            "Fingerprints are hashed and non-invertible: no molecule can be drawn from them. "
            "Recovered properties come from a frozen oracle with its own error."
        ),
    ]
    return "\n".join(lines)


def recovered_figure(result: GenerationResult) -> Figure | None:
    """Histogram of each oracle-recovered property, with the requested value marked."""
    if result.recovered is None:
        return None
    fig = Figure(figsize=(4.5 * len(result.columns), 3.4), layout="constrained")
    axes = fig.subplots(1, len(result.columns), squeeze=False)[0]
    for j, (ax, column) in enumerate(zip(axes, result.columns)):
        ax.hist(result.recovered[:, j], bins=20, alpha=0.8)
        ax.axvline(result.requested[j], color="black", linestyle="--", label="requested")
        ax.set_xlabel(f"oracle-recovered {column}")
        ax.set_ylabel("samples")
        ax.legend(loc="best")
    return fig


def save_samples(result: GenerationResult, directory: str | Path) -> Path:
    """Write the samples as ``.npz`` (continuous ``fingerprints`` + packed ``bits``)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    label = "_".join(f"{c}{v:g}" for c, v in zip(result.columns, result.requested))
    path = directory / f"generated_{label}_n{len(result.bits)}_s{result.seed}.npz"
    np.savez_compressed(
        path,
        fingerprints=result.fingerprints.astype(np.float32),
        bits_packed=np.packbits(result.bits, axis=1),
        requested=result.requested,
        columns=np.array(result.columns),
    )
    return path


def respond(
    model: ServingModel,
    values: list[float],
    n: int,
    seed: int,
    *,
    app_cfg: Any,
    out_dir: str | Path,
) -> tuple[str, Figure | None, Figure, str]:
    """Handle one request: slider ``values`` (in column order), count and seed.

    Returns the summary markdown, the recovered-property figure, the overlay figure and the
    download path (a ``str``: Gradio's ``File`` output rejects ``Path`` objects).

    Raises:
        ValueError: ``n`` outside ``[1, app.max_n]`` or a target outside the training range.
    """
    n, seed = int(n), int(seed)
    if not 1 <= n <= app_cfg.max_n:
        raise ValueError(f"Number of fingerprints must be between 1 and {app_cfg.max_n}.")
    targets = dict(zip(model.columns, (float(v) for v in values)))
    result = model.generate(targets, n, seed=seed, allow_extrapolation=app_cfg.allow_extrapolation)
    return (
        summary_markdown(result),
        recovered_figure(result),
        model.overlay(result),
        str(save_samples(result, out_dir)),
    )


def slider_bounds(low: float, high: float, value: float) -> tuple[float, float, float, float]:
    """Readable slider ``(minimum, maximum, value, step)`` that stays inside ``[low, high]``.

    The step is the power of ten near 1/100 of the range; the bounds are rounded *inwards* to
    it, so the slider can never produce a value the range check would refuse.
    """
    step = 10.0 ** math.floor(math.log10((high - low) / 100))
    digits = max(0, -math.floor(math.log10(step)))
    minimum = round(math.ceil(low / step - 1e-9) * step, digits)
    maximum = round(math.floor(high / step + 1e-9) * step, digits)
    value = min(max(round(round(value / step) * step, digits), minimum), maximum)
    return minimum, maximum, value, step


def build_demo(model: ServingModel, app_cfg: Any, out_dir: str | Path) -> Any:
    """Build the Gradio ``Blocks`` UI around :func:`respond`."""
    import gradio as gr

    ranges, medians = model.ranges(), model.medians()
    with gr.Blocks(title="Conditional WGAN-GP: polymer fingerprints") as demo:
        gr.Markdown(
            "# Synthetic polymer fingerprints on demand\n"
            "A conditional WGAN-GP generates 2048-bit Morgan fingerprints for the properties "
            "you choose. Values are limited to the training range of each property."
        )
        with gr.Row():
            with gr.Column(scale=1):
                sliders = []
                for column in model.columns:
                    low, high, value, step = slider_bounds(*ranges[column], medians[column])
                    sliders.append(gr.Slider(low, high, value=value, step=step, label=column))
                n = gr.Slider(1, app_cfg.max_n, value=app_cfg.default_n, step=1, label="Count")
                seed = gr.Number(value=app_cfg.seed, precision=0, label="Seed")
                button = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown()
                recovered = gr.Plot(label="Oracle-recovered properties")
        overlay = gr.Plot(label="UMAP overlay on the real training set")
        download = gr.File(label="Samples (.npz)")

        def _handler(*inputs: float) -> tuple[Any, ...]:
            *values, count, noise_seed = inputs
            try:
                return respond(model, values, count, noise_seed, app_cfg=app_cfg, out_dir=out_dir)
            except ValueError as error:
                raise gr.Error(str(error)) from error

        button.click(
            _handler, inputs=[*sliders, n, seed], outputs=[summary, recovered, overlay, download]
        )
    return demo


def main(argv: list[str] | None = None) -> int:
    """Parse args, load the model, and serve the demo (blocks until stopped)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml", help="Top-level YAML config.")
    parser.add_argument("--source", choices=SOURCES, default=None, help="Overrides app.source.")
    parser.add_argument("--bundle-dir", default=None, help="Overrides app.bundle_dir.")
    parser.add_argument("--repo", default=None, help=f"Model repo (else ${REPO_ENV_VAR}).")
    parser.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    app_cfg = cfg.app
    logger = get_logger("cgan_polymer")
    model = load_model(
        cfg,
        source=args.source or app_cfg.source,
        bundle_dir=args.bundle_dir or app_cfg.bundle_dir,
        repo=args.repo,
        device=resolve_device(args.device),
    )
    logger.info("Serving %s, ranges %s", model.columns, model.ranges())
    demo = build_demo(model, app_cfg, tempfile.mkdtemp(prefix="cgan_samples_"))
    demo.launch(server_name=app_cfg.host, server_port=app_cfg.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
