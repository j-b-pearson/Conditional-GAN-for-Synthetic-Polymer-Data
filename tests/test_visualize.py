"""Tests for Tier-5 visualization (T4.5). W&B is a mock; no network."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from matplotlib.figure import Figure

from cgan_polymer.evaluation.visualize import (
    embed_2d,
    log_figure,
    overlay_figure,
    overlay_from_config,
)
from cgan_polymer.utils.config import load_config

_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _bits(n: int, seed: int, d: int = 32) -> np.ndarray:
    return (np.random.default_rng(seed).random((n, d)) < 0.3).astype(np.float32)


def test_tsne_embedding_shape_and_determinism() -> None:
    """Real rows first, then synthetic; same seed gives the same coordinates."""
    real, syn = _bits(20, 0), _bits(15, 1) * 0.9

    kwargs = {"method": "tsne", "threshold": 0.5, "seed": 0, "params": {"perplexity": 5}}
    a = embed_2d(real, syn, **kwargs)
    b = embed_2d(real, syn, **kwargs)

    assert a.shape == (35, 2)
    np.testing.assert_allclose(a, b)


def test_umap_embedding_shape() -> None:
    real, syn = _bits(25, 0), _bits(25, 1)

    coords = embed_2d(real, syn, method="umap", threshold=0.5, seed=0, params={"n_neighbors": 5})

    assert coords.shape == (50, 2)
    assert np.isfinite(coords).all()


def test_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="projection method"):
        embed_2d(_bits(5, 0), _bits(5, 1), method="pca", threshold=0.5, seed=0, params={})


def test_overlay_figure_panels() -> None:
    """One panel by source; a second panel (with colour bar) when property values are given."""
    coords = np.random.default_rng(0).normal(size=(30, 2))

    plain = overlay_figure(coords, n_real=20)
    coloured = overlay_figure(coords, n_real=20, color_values=np.arange(30), color_label="Tg")

    assert isinstance(plain, Figure) and len(plain.axes) == 1
    assert len(coloured.axes) == 3  # two panels + colour bar
    legend_labels = [t.get_text() for t in plain.axes[0].get_legend().get_texts()]
    assert legend_labels == ["real (20)", "synthetic (10)"]


def test_overlay_figure_rejects_mismatched_color_values() -> None:
    with pytest.raises(ValueError, match="color_values"):
        overlay_figure(np.zeros((10, 2)), n_real=5, color_values=np.zeros(9))


def test_overlay_from_config_uses_shipped_settings() -> None:
    """The shipped eval.visualize block drives the projection end to end."""
    cfg = load_config(_CONFIGS_DIR / "default.yaml")

    fig = overlay_from_config(_bits(20, 0), _bits(20, 1), cfg, color_values=np.arange(40))

    assert cfg.eval.visualize.method in ("umap", "tsne")
    assert "Jaccard" in fig.get_suptitle()


def test_log_figure_logs_a_wandb_image_under_key() -> None:
    run, wandb = MagicMock(), MagicMock()
    fig = overlay_figure(np.zeros((4, 2)), n_real=2)

    log_figure(run, "eval/umap_overlay", fig, wandb_module=wandb)

    image = wandb.Image.call_args.args[0]
    assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
    run.log.assert_called_once_with({"eval/umap_overlay": wandb.Image.return_value})
