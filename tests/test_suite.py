"""Tests for the evaluation suite and the in-training selection hook (T4.6)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.evaluation import suite
from cgan_polymer.evaluation.conditioning import fit_oracles
from cgan_polymer.evaluation.suite import EvalData, evaluate_generator, make_selection_eval_fn
from cgan_polymer.models.generator import Generator
from cgan_polymer.utils.seed import seed_everything
from conftest import TINY_TRAINING


@pytest.fixture
def tiny(make_config):
    """A tiny config with processed fixture data, its EvalData, and an untrained generator."""
    cfg = make_config(copy.deepcopy(TINY_TRAINING))
    build_processed(cfg)
    seed_everything(0)
    return cfg, EvalData.from_config(cfg), Generator.from_config(cfg)


def test_evaluate_generator_reports_every_tier(tiny) -> None:
    """Tier 2-4 metrics, summary checks, and both figures; Tier 4 is scored on test."""
    cfg, data, generator = tiny

    result = evaluate_generator(generator, data, cfg)

    m = result.metrics
    for key in ("tier2/nn_tanimoto_mean", "tier2/mmd2", "tier2/frechet_fp", "tier2/collapse"):
        assert key in m
    assert isinstance(m["tier2/collapse_reasons"], str)  # list flattened for W&B/JSON
    for column in cfg.data.property_columns:
        assert np.isfinite(m[f"tier3/{column}/oracle_mae"])
        assert np.isfinite(m[f"tier3/{column}/mae"])
        assert f"summary/tier3_{column}_beats_shuffled" in m
    assert np.isfinite(m["test/downstream_rmse_lift"])
    assert m["test/downstream/n_test"] == len(data.test)
    assert "test/downstream/tstr_rmse_mean" in m
    assert {"summary/tier2_no_collapse", "summary/tier4_positive_lift"} <= set(m)
    assert not any(key.startswith("val/") for key in m)  # val is only for selection
    assert set(result.figures) == {"tier3/conditioning_scatter", "tier5/overlay"}


def test_evaluate_generator_reuses_given_oracles(tiny, monkeypatch) -> None:
    cfg, data, generator = tiny
    oracles = fit_oracles(data.train.X, data.train.y, cfg)

    def no_refit(*args, **kwargs):
        raise AssertionError("oracles were refit")

    monkeypatch.setattr(suite, "fit_oracles", no_refit)
    result = evaluate_generator(generator, data, cfg, oracles=oracles, with_figures=False)

    assert result.figures == {}


def test_selection_eval_fn_scores_on_val_with_faster_settings(tiny) -> None:
    """Only val/ keys, scored on the val rows, selection settings merged over downstream."""
    cfg, data, generator = tiny
    eval_fn = make_selection_eval_fn(cfg, data)

    metrics = eval_fn(generator, 1)

    assert all(key.startswith("val/") for key in metrics)
    assert cfg.train.checkpoint.monitor in metrics  # val/downstream_rmse_lift
    assert metrics["val/downstream/n_test"] == len(data.val)
    assert metrics["val/downstream/n_seeds"] == cfg.eval.selection.downstream.n_seeds
    assert not any("tstr" in key for key in metrics)  # include_tstr: false
