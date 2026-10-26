"""Tests for the eval-only Property Oracle (T2.4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from cgan_polymer.models.oracle import Oracle
from cgan_polymer.utils.config import load_config
from cgan_polymer.utils.seed import seed_everything

FP_DIM = 64  # small for fast, deterministic tests
BATCH = 16
LR = 1.0e-3
WEIGHT_DECAY = 1.0e-5

_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_oracle_output_shape() -> None:
    """Oracle(x[B, fp_dim]) returns [B, 1]."""
    oracle = Oracle(fp_dim=FP_DIM, hidden_dims=(32,), dropout=0.0)
    x = torch.rand(BATCH, FP_DIM)

    out = oracle(x)

    assert out.shape == (BATCH, 1)


def test_oracle_fit_reduces_loss() -> None:
    """fit() on a learnable linear mapping lowers training loss end-to-end."""
    seed_everything(0)
    # y is a fixed linear function of x -> the MLP can fit it.
    weight = torch.randn(FP_DIM, 1)
    x = torch.rand(256, FP_DIM)
    y = x @ weight

    oracle = Oracle(fp_dim=FP_DIM, hidden_dims=(64,), dropout=0.0)
    history = oracle.fit(x, y, epochs=15, lr=LR, weight_decay=WEIGHT_DECAY, batch_size=64)

    assert len(history) == 15
    assert history[-1] < history[0]  # loss decreased


def test_oracle_freeze_disables_gradients() -> None:
    """freeze() switches to eval mode and disables all parameter gradients."""
    oracle = Oracle(fp_dim=FP_DIM, hidden_dims=(32,), dropout=0.1)

    returned = oracle.freeze()

    assert returned is oracle  # chainable
    assert not oracle.training
    assert all(not p.requires_grad for p in oracle.parameters())


def test_oracle_predict_is_gradless_and_shaped() -> None:
    """predict() returns [B, 1] and does not track gradients."""
    oracle = Oracle(fp_dim=FP_DIM, hidden_dims=(32,), dropout=0.0).freeze()
    x = torch.rand(BATCH, FP_DIM)

    preds = oracle.predict(x)

    assert preds.shape == (BATCH, 1)
    assert not preds.requires_grad


def test_oracle_fit_accepts_1d_targets() -> None:
    """fit() accepts targets shaped [N] as well as [N, 1]."""
    seed_everything(1)
    x = torch.rand(64, FP_DIM)
    y = torch.rand(64)  # 1-D targets

    oracle = Oracle(fp_dim=FP_DIM, hidden_dims=(16,), dropout=0.0)
    history = oracle.fit(x, y, epochs=3, lr=LR, weight_decay=WEIGHT_DECAY, batch_size=32)

    assert len(history) == 3


def test_oracle_from_config_reads_model_oracle_block() -> None:
    """from_config builds the oracle from model.fingerprint_dim and model.oracle.*."""
    cfg = load_config(_CONFIGS_DIR / "default.yaml")

    oracle = Oracle.from_config(cfg)

    linears = [m for m in oracle.net if isinstance(m, nn.Linear)]
    dropouts = [m for m in oracle.net if isinstance(m, nn.Dropout)]
    assert linears[0].in_features == cfg.model.fingerprint_dim
    assert [m.out_features for m in linears[:-1]] == cfg.model.oracle.hidden_dims
    assert linears[-1].out_features == 1
    assert all(d.p == cfg.model.oracle.dropout for d in dropouts)


def test_oracle_from_config_requires_oracle_block(tmp_path: Path) -> None:
    """A config without model.oracle fails loudly instead of using hidden defaults."""
    flat = tmp_path / "flat.yaml"
    flat.write_text(
        yaml.safe_dump(
            {
                "data": {"property_columns": ["Tg", "Mw"]},
                "model": {"z_dim": 128, "cond_dim": 2, "fingerprint_dim": FP_DIM},
                "train": {"epochs": 1},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(flat)

    with pytest.raises(AttributeError, match="oracle"):
        Oracle.from_config(cfg)


def test_oracle_fit_accepts_config_hyperparameters() -> None:
    """The shipped model.oracle.fit block maps 1:1 onto fit()'s keyword arguments."""
    seed_everything(2)
    cfg = load_config(_CONFIGS_DIR / "default.yaml")
    fit_kwargs = {**cfg.model.oracle.fit.to_dict(), "epochs": 2}  # keep the test fast
    x = torch.rand(32, FP_DIM)
    y = torch.rand(32, 1)

    oracle = Oracle(fp_dim=FP_DIM, hidden_dims=(16,), dropout=0.0)
    history = oracle.fit(x, y, **fit_kwargs)

    assert len(history) == 2
