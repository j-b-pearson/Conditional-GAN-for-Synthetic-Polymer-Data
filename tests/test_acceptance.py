"""Tests for the independent-bits baseline and the §6.2 acceptance checks (T7.1)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.evaluation.acceptance import (
    acceptance_checks,
    generator_seed_check,
    tier2_check,
    tier3_check,
    tier4_check,
)
from cgan_polymer.evaluation.distribution import independent_bits_baseline, mmd_squared
from cgan_polymer.evaluation.suite import EvalData, evaluate_generator
from cgan_polymer.models.generator import Generator
from cgan_polymer.utils.config import load_config
from cgan_polymer.utils.seed import seed_everything
from conftest import TINY_TRAINING

ACCEPTANCE = load_config(
    Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
).eval.acceptance


def _passing_metrics() -> dict:
    return {
        "tier2/mmd2": 0.01, "tier2/baseline_mmd2": 0.05,
        "tier2/frechet_fp": 1.0, "tier2/baseline_frechet_fp": 3.0, "tier2/collapse": False,
        "tier3/Tg/mae": 28.0, "tier3/Tg/shuffled_mae": 130.0, "tier3/Tg/oracle_mae": 21.0,
        "test/downstream/rmse_lift_pct_mean": 4.2, "test/downstream/lift_positive_frac": 0.8,
    }  # fmt: skip


def test_baseline_matches_bit_frequencies_but_not_correlations() -> None:
    rng = np.random.default_rng(0)
    half = (rng.random((400, 1)) < 0.5).astype(np.float32)
    real = np.repeat(half, 8, axis=1)  # 8 perfectly correlated bits

    baseline = independent_bits_baseline(real, 4000, threshold=0.5, seed=1)

    np.testing.assert_allclose(baseline.mean(0), real.mean(0), atol=0.03)
    assert np.corrcoef(baseline[:, 0], baseline[:, 1])[0, 1] == pytest.approx(0, abs=0.06)
    assert set(np.unique(baseline)) <= {0.0, 1.0}
    # A perfect generator (fresh draws of the real process) beats the baseline on MMD.
    fresh = np.repeat((rng.random((400, 1)) < 0.5).astype(np.float32), 8, axis=1)
    kw = {"threshold": 0.5, "kernel": "tanimoto"}
    assert mmd_squared(real, fresh, **kw) < mmd_squared(real, baseline[:400], **kw)


def test_baseline_is_seeded() -> None:
    real = np.eye(10, dtype=np.float32)
    a = independent_bits_baseline(real, 20, threshold=0.5, seed=3)

    np.testing.assert_array_equal(a, independent_bits_baseline(real, 20, threshold=0.5, seed=3))


def test_shipped_bars_pass_a_good_run() -> None:
    metrics = _passing_metrics()

    assert tier2_check(metrics, ACCEPTANCE)
    assert tier3_check(metrics, ACCEPTANCE, "Tg")
    assert tier4_check(metrics, ACCEPTANCE)


@pytest.mark.parametrize(
    ("key", "value", "check"),
    [
        ("tier2/mmd2", 0.06, "tier2"),             # worse than the baseline
        ("tier2/collapse", True, "tier2"),
        ("tier3/Tg/mae", 66.0, "tier3"),           # > 0.5 x shuffled
        ("tier3/Tg/mae", 43.0, "tier3"),           # > 2 x oracle floor
        ("test/downstream/rmse_lift_pct_mean", 0.5, "tier4"),
        ("test/downstream/lift_positive_frac", 0.4, "tier4"),
    ],
)  # fmt: skip
def test_each_bar_can_fail(key: str, value, check: str) -> None:
    metrics = {**_passing_metrics(), key: value}
    run = {
        "tier2": lambda: tier2_check(metrics, ACCEPTANCE),
        "tier3": lambda: tier3_check(metrics, ACCEPTANCE, "Tg"),
        "tier4": lambda: tier4_check(metrics, ACCEPTANCE),
    }

    assert run[check]() is False


def test_generator_seed_check_uses_a_t_interval() -> None:
    confirmed = generator_seed_check([1.58, 1.87, 0.86, 0.66], ACCEPTANCE)

    assert confirmed["mean"] == pytest.approx(1.2425)
    assert confirmed["ci_low"] == pytest.approx(0.33, abs=0.01)  # the 2026-10-31 result
    assert confirmed["passed"] and confirmed["all_positive"]
    assert not generator_seed_check([2.0, -1.5, 0.5], ACCEPTANCE)["passed"]
    assert not generator_seed_check([1.0, 1.1], ACCEPTANCE)["passed"]  # too few seeds
    assert np.isnan(generator_seed_check([1.0], ACCEPTANCE)["ci_low"])


def test_suite_reports_baseline_and_acceptance(make_config) -> None:
    cfg = make_config(copy.deepcopy(TINY_TRAINING))
    build_processed(cfg)
    seed_everything(0)

    m = evaluate_generator(
        Generator.from_config(cfg), EvalData.from_config(cfg), cfg, with_figures=False
    ).metrics

    # Unbiased MMD^2 may dip below 0 on a tiny fixture; it only has to be computed.
    assert np.isfinite(m["tier2/baseline_mmd2"]) and m["tier2/baseline_frechet_fp"] > 0
    checks = acceptance_checks(m, cfg)
    assert {k: m[k] for k in checks} == checks
    assert set(checks) == {
        "summary/accept_tier2", "summary/accept_tier3_Tg", "summary/accept_tier4",
        "summary/acceptance_pass",
    }  # fmt: skip
    assert m["summary/acceptance_pass"] == all(v for k, v in checks.items() if "pass" not in k)
