"""Tests for the eval-only Property Oracle (T2.4)."""

from __future__ import annotations

import torch

from cgan_polymer.models.oracle import Oracle
from cgan_polymer.utils.seed import seed_everything

FP_DIM = 64  # small for fast, deterministic tests
BATCH = 16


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
    history = oracle.fit(x, y, epochs=15, batch_size=64)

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
    history = oracle.fit(x, y, epochs=3, batch_size=32)

    assert len(history) == 3
