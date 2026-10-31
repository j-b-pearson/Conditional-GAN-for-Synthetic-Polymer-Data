"""Tests for Tier-3 conditioning fidelity (T4.3). CPU only, tiny models."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn

from cgan_polymer.data.dataset import PolymerFPDataset
from cgan_polymer.data.preprocess import SCALER_FILENAME, build_processed, load_scaler
from cgan_polymer.evaluation.conditioning import (
    conditioning_fidelity,
    conditioning_from_config,
    fit_oracles,
    generate,
    oracle_noise_floor,
    scatter_figure,
    sweep_conditions,
)
from cgan_polymer.models.generator import Generator
from cgan_polymer.utils.seed import seed_everything
from conftest import TINY_TRAINING

FP_DIM, Z_DIM = 16, 4


class EncodingGenerator(nn.Module):
    """Writes each scaled condition c into bit j as (c + 1) / 2: perfectly conditioned."""

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = torch.sigmoid(z.repeat(1, FP_DIM // Z_DIM))
        out[:, : cond.shape[1]] = (cond + 1) / 2
        return out


class IgnoringGenerator(nn.Module):
    """Output depends only on the noise: ignores its conditioning entirely."""

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(z.repeat(1, FP_DIM // Z_DIM))


class DecodingOracle(nn.Module):
    """Reads property j back from bit j: an exact oracle for EncodingGenerator."""

    def __init__(self, j: int) -> None:
        super().__init__()
        self.j = j
        self.anchor = nn.Parameter(torch.zeros(1))  # gives the module a device

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return (x[:, self.j : self.j + 1] * 2 - 1).detach()


def _scaler_and_pool(n: int = 200, seed: int = 0) -> tuple[MinMaxScaler, np.ndarray]:
    rng = np.random.default_rng(seed)
    tg = rng.uniform(200, 500, n)
    density = 0.9 + 0.001 * tg + rng.normal(0, 0.05, n)  # correlated, like the real data
    real = np.stack([tg, density], axis=1)
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(real)
    return scaler, scaler.transform(real).astype(np.float32)


def _fidelity(generator: nn.Module, **overrides):
    scaler, pool = _scaler_and_pool()
    oracles = {"Tg": DecodingOracle(0), "density": DecodingOracle(1)}
    kwargs = {
        "z_dim": Z_DIM,
        "n_bins": 5,
        "samples_per_bin": 40,
        "binarize_inputs": False,
        "threshold": 0.5,
        "seed": 0,
    }
    kwargs.update(overrides)
    return conditioning_fidelity(generator, oracles, pool, scaler, **kwargs)


def test_perfect_conditioning_has_zero_error_and_beats_shuffled() -> None:
    """An exactly conditioned generator recovers requested values in real units."""
    result = _fidelity(EncodingGenerator())

    for column in ("Tg", "density"):
        assert result.metrics[f"{column}/mae"] == pytest.approx(0.0, abs=1e-4)
        assert result.metrics[f"{column}/shuffled_mae"] > 0
        assert result.metrics[f"{column}/beats_shuffled"] is True
        assert result.requested[column].shape == (5 * 40,)
    # Real units, not scaled: requested Tg spans the 200-500 K range.
    assert result.requested["Tg"].min() >= 199 and result.requested["Tg"].max() <= 501


def test_generator_that_ignores_conditioning_does_not_beat_shuffled() -> None:
    """Same noise, shuffled conditions: identical outputs, so identical error."""
    result = _fidelity(IgnoringGenerator())

    for column in ("Tg", "density"):
        assert result.metrics[f"{column}/mae"] == pytest.approx(
            result.metrics[f"{column}/shuffled_mae"]
        )
        assert result.metrics[f"{column}/beats_shuffled"] is False


def test_per_bin_metrics_are_reported() -> None:
    result = _fidelity(EncodingGenerator(), n_bins=4)

    assert {f"Tg/bin_{b:02d}_mae" for b in range(4)} <= set(result.metrics)
    assert "Tg/bin_04_mae" not in result.metrics


def test_binarized_inputs_lose_the_continuous_encoding() -> None:
    """With binarize_inputs the oracle only sees 0/1, so error rises: the switch is honoured."""
    continuous = _fidelity(EncodingGenerator())
    binary = _fidelity(EncodingGenerator(), binarize_inputs=True)

    assert binary.metrics["Tg/mae"] > continuous.metrics["Tg/mae"] + 1.0


def test_sweep_conditions_are_bin_balanced_real_rows_ordered_by_property() -> None:
    """Each bin has samples_per_bin real rows; bins are ordered by the swept property."""
    _, pool = _scaler_and_pool(n=50)

    cond, bins = sweep_conditions(
        pool, 0, n_bins=5, samples_per_bin=7, rng=np.random.default_rng(0)
    )

    assert cond.shape == (35, 2) and np.bincount(bins).tolist() == [7] * 5
    pool_rows = {tuple(row) for row in pool}
    assert all(tuple(row) in pool_rows for row in cond)  # whole real pairs, no grid
    for b in range(4):
        assert cond[bins == b, 0].max() <= cond[bins == b + 1, 0].min()


def test_sweep_conditions_needs_at_least_n_bins_rows() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        sweep_conditions(
            np.zeros((3, 2)), 0, n_bins=5, samples_per_bin=2, rng=np.random.default_rng(0)
        )


def test_generate_is_reproducible_and_restores_train_mode() -> None:
    """Same seed -> same output; BatchNorm generator runs in eval mode and is restored."""
    gen = Generator(z_dim=Z_DIM, cond_dim=2, fp_dim=FP_DIM, hidden_dims=(8,))
    gen.train()
    cond = torch.zeros(5, 2)

    a = generate(gen, cond, z_dim=Z_DIM, seed=3)
    b = generate(gen, cond, z_dim=Z_DIM, seed=3)
    c = generate(gen, cond, z_dim=Z_DIM, seed=4)

    assert a.shape == (5, FP_DIM)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert gen.training


def _tiny_cfg(make_config):
    overrides = copy.deepcopy(TINY_TRAINING)
    overrides["model"]["oracle"] = {
        "hidden_dims": [16],
        "fit": {"epochs": 5, "batch_size": 16},
    }
    overrides["eval"] = {"conditioning": {"n_bins": 4, "samples_per_bin": 8}}
    cfg = make_config(overrides)
    build_processed(cfg)
    return cfg


def test_oracles_fit_noise_floor_and_full_sweep_from_config(make_config) -> None:
    """End to end on the fixture: one frozen oracle per column, noise floor, sweep, scatter."""
    cfg = _tiny_cfg(make_config)
    seed_everything(0)
    processed = cfg.data.processed_dir
    train = PolymerFPDataset.from_processed(processed, "train")
    val = PolymerFPDataset.from_processed(processed, "val")
    scaler = load_scaler(f"{processed}/{SCALER_FILENAME}", cfg.data.property_columns)

    oracles = fit_oracles(train.X, train.y, cfg)
    floor = oracle_noise_floor(oracles, val.X, val.y, scaler)
    result = conditioning_from_config(Generator.from_config(cfg), oracles, train.y, scaler, cfg)

    assert list(oracles) == list(cfg.data.property_columns)
    for oracle in oracles.values():
        assert not oracle.training
        assert not any(p.requires_grad for p in oracle.parameters())
    for column in cfg.data.property_columns:
        assert np.isfinite(floor[f"{column}/oracle_mae"])
        assert np.isfinite(result.metrics[f"{column}/mae"])
        assert result.requested[column].shape == (4 * 8,)
    fig = scatter_figure(result)
    assert len(fig.axes) == len(cfg.data.property_columns)


def test_fit_oracles_rejects_wrong_condition_width(make_config) -> None:
    cfg = _tiny_cfg(make_config)

    with pytest.raises(ValueError, match="expected"):
        fit_oracles(torch.zeros(10, 64), torch.zeros(10, 3), cfg)
