"""Tests for Tier-4 downstream augmentation lift (T4.4). CPU only, tiny models."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn

from cgan_polymer.data.dataset import PolymerFPDataset
from cgan_polymer.data.preprocess import SCALER_FILENAME, build_processed, load_scaler
from cgan_polymer.evaluation import downstream
from cgan_polymer.evaluation.downstream import (
    SELECTION_METRIC,
    condition_row_weights,
    downstream_from_config,
    downstream_lift,
    make_regressor,
)
from cgan_polymer.models.generator import Generator
from conftest import TINY_TRAINING

FP_DIM, Z_DIM = 8, 4
TG_LOW, TG_HIGH = 200.0, 500.0


class TargetEncodingGenerator(nn.Module):
    """Writes the scaled Tg condition into bit 0 as (c + 1) / 2, so Tg is linear in bit 0."""

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = torch.sigmoid(z.repeat(1, FP_DIM // Z_DIM))
        out[:, 0] = (cond[:, 0] + 1) / 2
        return out


class NoiseGenerator(nn.Module):
    """Ignores the condition: synthetic rows carry no information about their labels."""

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(z.repeat(1, FP_DIM // Z_DIM))


def _problem(n_train: int = 8, n_test: int = 60, label_noise: float = 60.0):
    """Tg = 200 + 300 * x0 exactly on test; the few real train labels are noisy."""
    rng = np.random.default_rng(0)

    def rows(n: int) -> np.ndarray:
        x = (rng.random((n, FP_DIM)) < 0.5).astype(np.float32)
        x[:, 0] = rng.random(n)  # bit 0 carries the target
        return x

    x_train, x_test = rows(n_train), rows(n_test)
    tg_train = TG_LOW + (TG_HIGH - TG_LOW) * x_train[:, 0] + rng.normal(0, label_noise, n_train)
    tg_test = TG_LOW + (TG_HIGH - TG_LOW) * x_test[:, 0]
    density = lambda n: rng.uniform(0.9, 1.5, n)
    # Fit the scaler on the exact Tg range so (c + 1) / 2 maps back onto x0.
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit([[TG_LOW, 0.9], [TG_HIGH, 1.5]])
    y_train = scaler.transform(np.stack([np.clip(tg_train, TG_LOW, TG_HIGH), density(n_train)], 1))
    y_test = scaler.transform(np.stack([tg_test, density(n_test)], 1))
    return x_train, y_train, x_test, y_test, scaler


def _lift(generator: nn.Module, **overrides) -> dict[str, float]:
    x_train, y_train, x_test, y_test, scaler = _problem()
    kwargs = {
        "target_index": 0,
        "z_dim": Z_DIM,
        "n_seeds": 3,
        "synthetic_ratio": 10.0,
        "condition_sampling": "train_rows",
        "balance_bins": 4,
        "binarize_synthetic": False,
        "threshold": 0.5,
        "regressor_name": "ridge",
        "regressor_params": {"alpha": 1e-3},
        "seed": 0,
    }
    kwargs.update(overrides)
    return downstream_lift(generator, x_train, y_train, x_test, y_test, scaler, **kwargs)


def test_informative_synthetic_data_gives_positive_lift() -> None:
    """Exact synthetic rows fix a noisy, tiny real train set: augmented beats real-only."""
    metrics = _lift(TargetEncodingGenerator())

    assert metrics[SELECTION_METRIC] > 0
    assert metrics[SELECTION_METRIC] == metrics["downstream/rmse_lift_mean"]
    assert metrics["downstream/lift_positive_frac"] == 1.0
    assert metrics["downstream/augmented_rmse_mean"] < metrics["downstream/baseline_rmse_mean"]
    assert metrics["downstream/rmse_lift_pct_mean"] > 0
    assert metrics["downstream/tstr_rmse_mean"] < metrics["downstream/baseline_rmse_mean"]


def test_uninformative_synthetic_data_gives_negative_lift() -> None:
    """Synthetic rows unrelated to their labels drag the regressor towards the mean."""
    metrics = _lift(NoiseGenerator())

    assert metrics[SELECTION_METRIC] < 0
    assert metrics["downstream/augmented_rmse_mean"] > metrics["downstream/baseline_rmse_mean"]
    assert metrics["downstream/tstr_rmse_mean"] > metrics["downstream/baseline_rmse_mean"]


def test_every_model_is_scored_on_the_untouched_real_test_split(monkeypatch) -> None:
    """All predictions are made on exactly the real test rows: the test set is never mixed."""
    x_train, y_train, x_test, y_test, scaler = _problem()
    predicted_on: list[np.ndarray] = []
    real_make = downstream.make_regressor

    class Spy:
        def __init__(self, inner):
            self.inner = inner

        def fit(self, x, y):
            self.inner.fit(x, y)
            return self

        def predict(self, x):
            predicted_on.append(np.array(x))
            return self.inner.predict(x)

    monkeypatch.setattr(downstream, "make_regressor", lambda *a: Spy(real_make(*a)))

    downstream_lift(
        TargetEncodingGenerator(), x_train, y_train, x_test, y_test, scaler,
        target_index=0, z_dim=Z_DIM, n_seeds=2, synthetic_ratio=2.0,
        condition_sampling="target_balanced", balance_bins=4, binarize_synthetic=False,
        threshold=0.5, regressor_name="ridge", regressor_params={}, seed=0,
    )  # fmt: skip

    assert len(predicted_on) == 2 * 3  # baseline, augmented, TSTR per seed
    for x in predicted_on:
        np.testing.assert_array_equal(x, x_test)


def test_seeds_are_reproducible_and_single_seed_has_zero_std() -> None:
    a = _lift(TargetEncodingGenerator(), n_seeds=1)
    b = _lift(TargetEncodingGenerator(), n_seeds=1)

    assert a == b
    assert a["downstream/rmse_lift_std"] == 0.0
    assert a["downstream/n_seeds"] == 1.0


def test_synthetic_ratio_sets_the_synthetic_set_size() -> None:
    metrics = _lift(TargetEncodingGenerator(), synthetic_ratio=2.5, n_seeds=1)

    assert metrics["downstream/n_synthetic"] == 20.0  # 2.5 * 8 real train rows
    assert metrics["downstream/n_test"] == 60.0


@pytest.mark.parametrize(
    ("overrides", "match"),
    [({"n_seeds": 0}, "n_seeds"), ({"synthetic_ratio": 0.0}, "synthetic_ratio")],
)
def test_invalid_settings_raise(overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _lift(TargetEncodingGenerator(), **overrides)


def test_make_regressor_known_and_unknown_names() -> None:
    assert make_regressor("random_forest", {"n_estimators": 3}, seed=1).random_state == 1
    assert make_regressor("hist_gb", {}, seed=2).random_state == 2
    with pytest.raises(ValueError, match="regressor"):
        make_regressor("xgboost", {}, seed=0)


def _tiny_cfg(make_config, target: str = "Tg"):
    overrides = copy.deepcopy(TINY_TRAINING)
    overrides["eval"] = {
        "downstream": {
            "target": target,
            "n_seeds": 2,
            "regressor": {"params": {"n_estimators": 5, "n_jobs": 1}},
        }
    }
    cfg = make_config(overrides)
    build_processed(cfg)
    return cfg


def test_downstream_from_config_end_to_end(make_config) -> None:
    """Shipped eval.downstream settings (shrunk) run on the fixture data and real splits."""
    cfg = _tiny_cfg(make_config)
    processed = cfg.data.processed_dir
    train = PolymerFPDataset.from_processed(processed, "train")
    test = PolymerFPDataset.from_processed(processed, "test")
    scaler = load_scaler(f"{processed}/{SCALER_FILENAME}", cfg.data.property_columns)

    metrics = downstream_from_config(
        Generator.from_config(cfg), train.X, train.y, test.X, test.y, scaler, cfg
    )

    assert cfg.eval.downstream.regressor.name == "random_forest"
    assert np.isfinite(metrics[SELECTION_METRIC])
    assert metrics["downstream/n_test"] == len(test)
    expected = round(cfg.eval.downstream.synthetic_ratio * len(train))
    assert metrics["downstream/n_synthetic"] == expected


def test_unknown_target_raises(make_config) -> None:
    cfg = _tiny_cfg(make_config, target="Mw")

    with pytest.raises(ValueError, match="target"):
        downstream_from_config(None, None, None, None, None, None, cfg)


def test_target_balanced_weights_give_each_target_bin_equal_mass() -> None:
    """Sparse target ranges get as much sampling mass as dense ones; rows share their bin's."""
    target = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 10.0])  # dense low bin, one high row

    weights = condition_row_weights(target, "target_balanced", n_bins=2)

    assert weights.sum() == pytest.approx(1.0)
    assert weights[-1] == pytest.approx(0.5)  # the lone high row carries half the mass
    np.testing.assert_allclose(weights[:-1], 0.5 / 7)


def test_train_rows_sampling_is_uniform_and_unknown_mode_raises() -> None:
    assert condition_row_weights(np.arange(5.0), "train_rows", n_bins=3) is None
    with pytest.raises(ValueError, match="condition_sampling"):
        condition_row_weights(np.arange(5.0), "smote", n_bins=3)


def test_target_balanced_sampling_runs_end_to_end() -> None:
    metrics = _lift(TargetEncodingGenerator(), condition_sampling="target_balanced")

    assert metrics[SELECTION_METRIC] > 0
