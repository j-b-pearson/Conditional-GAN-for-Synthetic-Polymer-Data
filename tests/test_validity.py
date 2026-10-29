"""Tests for Tier-2 validity metrics (T4.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cgan_polymer.evaluation.validity import (
    binarize,
    bit_activation_profile,
    tanimoto_matrix,
    validity_from_config,
    validity_metrics,
)
from cgan_polymer.utils.config import load_config

_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
COLLAPSE = {"max_all_zero_frac": 0.5, "min_unique_frac": 0.5, "max_internal_tanimoto": 0.9}


def _random_bits(n: int, d: int = 64, p: float = 0.2, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).random((n, d)) < p).astype(np.float32)


def test_binarize_uses_strict_threshold_and_accepts_tensors() -> None:
    """Values above the threshold become 1; tensors are converted."""
    x = torch.tensor([[0.2, 0.5, 0.51, 0.99]])

    assert binarize(x, 0.5).tolist() == [[False, False, True, True]]


def test_tanimoto_known_values() -> None:
    """Hand-computed Tanimoto: identical = 1, disjoint = 0, partial overlap = |A&B|/|A|B|."""
    a = np.array([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=bool)
    b = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]], dtype=bool)

    sims = tanimoto_matrix(a, b)

    assert sims.shape == (2, 3)
    np.testing.assert_allclose(sims[0], [1.0, 0.0, 1.0 / 3.0])


def test_tanimoto_of_two_empty_fingerprints_is_zero() -> None:
    """Empty union is defined as similarity 0 (no division warning)."""
    empty = np.zeros((1, 8), dtype=bool)

    assert tanimoto_matrix(empty, empty)[0, 0] == 0.0


def test_bit_activation_profile() -> None:
    """Per-bit on-frequency, shape [fp_dim]."""
    bits = np.array([[1, 0, 1], [1, 0, 0]], dtype=bool)

    np.testing.assert_allclose(bit_activation_profile(bits), [1.0, 0.0, 0.5])


def test_matching_distributions_score_well_and_do_not_collapse() -> None:
    """Two samples from the same distribution: matching density, correlated profile, no flags."""
    real = _random_bits(200, seed=0)
    synthetic = _random_bits(200, seed=1) * 0.9 + 0.05  # continuous, binarizes to the bits

    metrics = validity_metrics(real, synthetic, threshold=0.5, **COLLAPSE)

    assert metrics["mean_bits_set_synthetic"] == pytest.approx(
        metrics["mean_bits_set_real"], rel=0.1
    )
    assert metrics["bit_profile_mae"] < 0.06
    assert metrics["collapse"] is False
    assert metrics["collapse_reasons"] == []
    assert 0.0 < metrics["mean_tanimoto"] < metrics["nn_tanimoto_mean"] <= 1.0
    assert metrics["exact_copy_frac"] == 0.0


def test_copies_of_real_data_are_flagged_as_exact_copies() -> None:
    """Synthetic == real gives nearest-neighbour similarity 1 for every sample."""
    real = _random_bits(50)

    metrics = validity_metrics(real, real.copy(), threshold=0.5, **COLLAPSE)

    assert metrics["exact_copy_frac"] == 1.0
    assert metrics["nn_tanimoto_mean"] == 1.0


def test_all_zero_output_is_flagged_as_collapse() -> None:
    """A generator emitting only sub-threshold values collapses to empty fingerprints."""
    real = _random_bits(50)
    synthetic = np.full((50, 64), 0.1, dtype=np.float32)

    metrics = validity_metrics(real, synthetic, threshold=0.5, **COLLAPSE)

    assert metrics["collapse"] is True
    assert "all_zero" in metrics["collapse_reasons"]
    assert "low_unique" in metrics["collapse_reasons"]
    assert np.isnan(metrics["bit_profile_corr"])  # constant profile: undefined, not 0


def test_mode_collapse_onto_one_fingerprint_is_flagged() -> None:
    """Every sample identical: low uniqueness and internal similarity 1."""
    real = _random_bits(50)
    synthetic = np.repeat(_random_bits(1, seed=3), 50, axis=0)

    metrics = validity_metrics(real, synthetic, threshold=0.5, **COLLAPSE)

    assert metrics["internal_tanimoto_mean"] == pytest.approx(1.0)
    assert set(metrics["collapse_reasons"]) == {"low_unique", "high_internal_similarity"}


def test_shape_mismatch_raises() -> None:
    """Different fingerprint lengths fail loudly."""
    with pytest.raises(ValueError, match="shapes"):
        validity_metrics(_random_bits(5, d=64), _random_bits(5, d=32), threshold=0.5, **COLLAPSE)


def test_validity_from_config_reads_shipped_eval_section() -> None:
    """The shipped config provides every threshold the metric needs."""
    cfg = load_config(_CONFIGS_DIR / "default.yaml")
    real = _random_bits(30)

    metrics = validity_from_config(real, _random_bits(30, seed=5), cfg)

    assert cfg.eval.binarize_threshold == 0.5
    assert metrics["collapse"] is False
