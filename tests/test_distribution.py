"""Tests for Tier-2 distributional metrics (T4.2)."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from cgan_polymer.evaluation import distribution
from cgan_polymer.evaluation.distribution import (
    distribution_from_config,
    frechet_distance,
    mmd_squared,
)
from cgan_polymer.utils.config import load_config

_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _bits(n: int, p: float, d: int = 64, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).random((n, d)) < p).astype(np.float32)


@pytest.mark.parametrize("kernel", ["tanimoto", "rbf"])
def test_mmd_is_small_for_same_distribution_and_larger_for_shifted(kernel: str) -> None:
    """Same-distribution MMD^2 is near 0; a shifted distribution scores clearly higher."""
    real = _bits(150, 0.2, seed=0)
    same = _bits(150, 0.2, seed=1)
    shifted = _bits(150, 0.5, seed=2)

    mmd_same = mmd_squared(real, same, threshold=0.5, kernel=kernel)
    mmd_shift = mmd_squared(real, shifted, threshold=0.5, kernel=kernel)

    assert abs(mmd_same) < 0.01
    assert mmd_shift > 10 * max(abs(mmd_same), 1e-4)


def test_mmd_is_symmetric() -> None:
    """MMD^2(a, b) == MMD^2(b, a)."""
    a, b = _bits(40, 0.2, seed=0), _bits(50, 0.4, seed=1)

    assert mmd_squared(a, b, threshold=0.5, kernel="tanimoto") == pytest.approx(
        mmd_squared(b, a, threshold=0.5, kernel="tanimoto")
    )


def test_mmd_binarizes_continuous_input() -> None:
    """Soft values that binarize to the same bits give the same MMD as the bits themselves."""
    real, syn = _bits(40, 0.2, seed=0), _bits(40, 0.2, seed=1)
    soft = syn * 0.8 + 0.1

    assert mmd_squared(real, soft, threshold=0.5, kernel="tanimoto") == pytest.approx(
        mmd_squared(real, syn, threshold=0.5, kernel="tanimoto")
    )


def test_unknown_kernel_raises() -> None:
    with pytest.raises(ValueError, match="kernel"):
        mmd_squared(_bits(5, 0.2), _bits(5, 0.2), threshold=0.5, kernel="cosine")


@pytest.mark.parametrize("pca_dim", [None, 8])
def test_frechet_is_zero_for_identical_sets_and_grows_with_shift(pca_dim: int | None) -> None:
    """FD(x, x) ~ 0; FD grows as the synthetic distribution moves away."""
    real = _bits(200, 0.2, seed=0)
    kwargs = {"threshold": 0.5, "pca_dim": pca_dim, "eps": 1e-6}

    fd_self = frechet_distance(real, real, **kwargs)
    fd_near = frechet_distance(real, _bits(200, 0.25, seed=1), **kwargs)
    fd_far = frechet_distance(real, _bits(200, 0.6, seed=2), **kwargs)

    assert fd_self == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < fd_near < fd_far


def test_frechet_matches_closed_form_for_one_dimension() -> None:
    """In 1-D the formula reduces to (mu_r - mu_g)^2 + (sigma_r - sigma_g)^2."""
    real = np.array([[1], [1], [0], [0]], dtype=np.float32)  # mean .5, var 1/3
    syn = np.array([[1], [0], [0], [0]], dtype=np.float32)  # mean .25, var .25
    expected = (0.5 - 0.25) ** 2 + (np.sqrt(1 / 3) - np.sqrt(0.25)) ** 2

    got = frechet_distance(real, syn, threshold=0.5, pca_dim=None, eps=1e-6)

    assert got == pytest.approx(expected)


def test_frechet_rejects_pca_dim_not_below_real_set_size() -> None:
    with pytest.raises(ValueError, match="pca_dim"):
        frechet_distance(_bits(10, 0.2), _bits(10, 0.2), threshold=0.5, pca_dim=10, eps=1e-6)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shapes"):
        frechet_distance(
            _bits(10, 0.2, d=64), _bits(10, 0.2, d=32), threshold=0.5, pca_dim=None, eps=1e-6
        )


def test_distribution_from_config_reads_shipped_eval_section() -> None:
    cfg = load_config(_CONFIGS_DIR / "default.yaml")

    metrics = distribution_from_config(_bits(60, 0.2, seed=0), _bits(60, 0.2, seed=1), cfg)

    assert set(metrics) == {"mmd2", "frechet_fp"}
    assert all(np.isfinite(v) for v in metrics.values())


def test_no_fcd_metric_is_exposed() -> None:
    """FCD needs SMILES and must not exist here (EVALUATION.md Tier 2)."""
    public = [name for name, _ in inspect.getmembers(distribution, inspect.isfunction)]

    assert not any("fcd" in name.lower() or "chemnet" in name.lower() for name in public)
