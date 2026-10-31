"""Tier-5 diagnostics: 2-D overlays of real vs synthetic fingerprints (EVALUATION.md Tier 5).

Fingerprints are binarized and projected with UMAP or t-SNE using the Jaccard distance
(``1 - Tanimoto``), the same similarity the Tier-2 metrics use. A healthy generator's cloud
overlaps the real cloud without duplicating it. Colouring by property (real values for real
points, requested values for synthetic ones) should show a smooth gradient if conditioning
works. These plots are for interpretation and the demo, not pass/fail gates.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cgan_polymer.evaluation.validity import ArrayLike, binarize, tanimoto_matrix, to_numpy

PROJECTION_METHODS = ("umap", "tsne")


def embed_2d(
    real: ArrayLike,
    synthetic: ArrayLike,
    *,
    method: str,
    threshold: float,
    seed: int,
    params: dict[str, Any],
) -> np.ndarray:
    """Project real and synthetic fingerprints jointly into 2-D.

    Args:
        real: Real fingerprints, shape ``[N_real, fp_dim]``.
        synthetic: Generated fingerprints, shape ``[N_syn, fp_dim]``.
        method: ``"umap"`` or ``"tsne"``.
        threshold: Binarization threshold.
        seed: Random state for the projection (UMAP is then single-threaded and deterministic).
        params: Extra keyword arguments for the projector (e.g. ``n_neighbors``,
            ``perplexity``), from ``eval.visualize.<method>``.

    Returns:
        Coordinates, shape ``[N_real + N_syn, 2]``: real rows first, then synthetic.
    """
    bits = np.concatenate([binarize(real, threshold), binarize(synthetic, threshold)])
    if method == "umap":
        import umap  # slow import (numba); keep it out of module import time

        reducer = umap.UMAP(n_components=2, metric="jaccard", random_state=seed, **params)
        with warnings.catch_warnings():
            # Expected and harmless: we never call inverse_transform, and seeding UMAP
            # deliberately makes it single-threaded.
            warnings.filterwarnings("ignore", message="gradient function is not yet implemented")
            warnings.filterwarnings("ignore", message="n_jobs value .* overridden")
            return reducer.fit_transform(bits)
    if method == "tsne":
        from sklearn.manifold import TSNE

        distances = 1.0 - tanimoto_matrix(bits, bits)
        np.fill_diagonal(distances, 0.0)  # empty rows have similarity 0 even with themselves
        tsne = TSNE(
            n_components=2, metric="precomputed", init="random", random_state=seed, **params
        )
        return tsne.fit_transform(distances)
    raise ValueError(f"Unknown projection method '{method}' (expected {PROJECTION_METHODS}).")


def overlay_figure(
    coords: np.ndarray,
    n_real: int,
    *,
    color_values: ArrayLike | None = None,
    color_label: str | None = None,
    title: str | None = None,
) -> Figure:
    """Scatter of the 2-D projection, coloured by source and optionally by a property.

    Args:
        coords: Output of :func:`embed_2d`, shape ``[N, 2]`` with real rows first.
        n_real: Number of real rows at the top of ``coords``.
        color_values: Optional per-point property values in real units, shape ``[N]``
            (real values for real points, requested values for synthetic points). Adds a
            second panel coloured by this value.
        color_label: Colour-bar label for the property panel.
        title: Optional figure title.

    Returns:
        A Matplotlib ``Figure`` (built without pyplot, so it needs no display).
    """
    coords = np.asarray(coords)
    panels = 1 if color_values is None else 2
    fig = Figure(figsize=(5.5 * panels, 4.8), layout="constrained")
    axes = fig.subplots(1, panels, squeeze=False)[0]

    source_ax = axes[0]
    source_ax.scatter(*coords[:n_real].T, s=10, alpha=0.6, label=f"real ({n_real})")
    source_ax.scatter(
        *coords[n_real:].T, s=10, alpha=0.6, marker="x", label=f"synthetic ({len(coords) - n_real})"
    )
    source_ax.set_title("by source")
    source_ax.legend(loc="best")

    if color_values is not None:
        values = to_numpy(color_values).reshape(-1)
        if len(values) != len(coords):
            raise ValueError(f"color_values has {len(values)} entries for {len(coords)} points.")
        prop_ax = axes[1]
        points = prop_ax.scatter(*coords.T, c=values, s=10, alpha=0.7, cmap="viridis")
        fig.colorbar(points, ax=prop_ax, label=color_label)
        prop_ax.set_title(f"by {color_label}" if color_label else "by property")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title)
    return fig


def overlay_from_config(
    real: ArrayLike,
    synthetic: ArrayLike,
    cfg: Any,
    *,
    color_values: ArrayLike | None = None,
    color_label: str | None = None,
) -> Figure:
    """Embed with ``cfg.eval.visualize`` settings and draw :func:`overlay_figure`."""
    vis = cfg.eval.visualize
    method = vis.method
    coords = embed_2d(
        real,
        synthetic,
        method=method,
        threshold=cfg.eval.binarize_threshold,
        seed=cfg.eval.seed,
        params=vis.get(method).to_dict(),
    )
    return overlay_figure(
        coords,
        len(to_numpy(real)),
        color_values=color_values,
        color_label=color_label,
        title=f"{method.upper()} of binarized fingerprints (Jaccard)",
    )


def figure_to_rgb(fig: Figure) -> np.ndarray:
    """Render a figure to an RGB image array, shape ``[H, W, 3]`` (uint8), without pyplot."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def log_figure(run: Any, key: str, fig: Figure, wandb_module: Any = None) -> None:
    """Log a figure to a W&B run as an image under ``key``.

    The figure is rendered to pixels first: ``wandb.Image(fig)`` would go through
    ``matplotlib.pyplot``, which our pyplot-free figures do not load.

    Args:
        run: An initialized W&B run (anything with ``log(dict)``).
        key: Metric key, e.g. ``"eval/umap_overlay"``.
        fig: The figure to log.
        wandb_module: The ``wandb`` module, injectable for tests; imported if omitted.
    """
    if wandb_module is None:
        import wandb as wandb_module
    run.log({key: wandb_module.Image(figure_to_rgb(fig))})
