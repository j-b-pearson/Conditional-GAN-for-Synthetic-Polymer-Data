"""Acceptance checks: the fixed success bars of EVALUATION.md §6.2, applied to a report.

The bars live in ``eval.acceptance`` and were set once, from stated reasons, before the
numbers they judge were computed; they are not tuning knobs. Single-run checks read the
metric keys :func:`cgan_polymer.evaluation.suite.evaluate_generator` produces:

- **Tier 2:** MMD² and Fréchet-FP each at most ``tier2_max_ratio_vs_baseline`` times the
  independent-bits baseline, and no collapse.
- **Tier 3:** for each property in ``tier3.columns``, conditioning MAE at most
  ``max_mae_ratio_vs_shuffled`` times the shuffled-condition MAE and at most
  ``max_mae_over_oracle_floor`` times the oracle's own error on real val data.
- **Tier 4:** mean test RMSE lift at least ``min_lift_pct`` % of the baseline RMSE, and
  positive for at least ``min_positive_frac`` of the regressor seeds.

The across-generator-seed Tier-4 bar needs several training runs and is checked by
:func:`generator_seed_check` (``scripts/robustness.py seeds``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def tier2_check(metrics: dict[str, Any], acceptance: Any) -> bool:
    """MMD² and Fréchet-FP beat the baseline by the configured ratio, and no collapse."""
    ratio = acceptance.tier2_max_ratio_vs_baseline
    return (
        metrics["tier2/mmd2"] <= ratio * metrics["tier2/baseline_mmd2"]
        and metrics["tier2/frechet_fp"] <= ratio * metrics["tier2/baseline_frechet_fp"]
        and not metrics["tier2/collapse"]
    )


def tier3_check(metrics: dict[str, Any], acceptance: Any, column: str) -> bool:
    """``column``'s conditioning MAE is within both Tier-3 bars."""
    bars = acceptance.tier3
    mae = metrics[f"tier3/{column}/mae"]
    return (
        mae <= bars.max_mae_ratio_vs_shuffled * metrics[f"tier3/{column}/shuffled_mae"]
        and mae <= bars.max_mae_over_oracle_floor * metrics[f"tier3/{column}/oracle_mae"]
    )


def tier4_check(metrics: dict[str, Any], acceptance: Any, prefix: str = "test/") -> bool:
    """The run's mean RMSE lift clears the percentage bar with enough positive seeds."""
    bars = acceptance.tier4
    return (
        metrics[f"{prefix}downstream/rmse_lift_pct_mean"] >= bars.min_lift_pct
        and metrics[f"{prefix}downstream/lift_positive_frac"] >= bars.min_positive_frac
    )


def acceptance_checks(metrics: dict[str, Any], cfg: Any) -> dict[str, bool]:
    """All single-run checks as ``summary/accept_*`` booleans plus ``summary/acceptance_pass``.

    Args:
        metrics: Suite metrics (``tier2/*``, ``tier3/*``, ``test/*``).
        cfg: Resolved config (reads ``eval.acceptance``).
    """
    acceptance = cfg.eval.acceptance
    checks = {
        "summary/accept_tier2": tier2_check(metrics, acceptance),
        **{
            f"summary/accept_tier3_{column}": tier3_check(metrics, acceptance, column)
            for column in acceptance.tier3.columns
        },
        "summary/accept_tier4": tier4_check(metrics, acceptance),
    }
    checks["summary/acceptance_pass"] = all(checks.values())
    return checks


def generator_seed_check(lifts: list[float], acceptance: Any) -> dict[str, Any]:
    """Across-generator Tier-4 bar: the mean lift's t-interval must exclude 0.

    Args:
        lifts: One test RMSE lift per independently trained generator (each already a mean
            over regressor seeds).
        acceptance: ``eval.acceptance``.

    Returns:
        ``n``, ``mean``, ``sd``, ``ci_low``, ``ci_high``, ``all_positive`` and ``passed``.
    """
    values = np.asarray(lifts, dtype=np.float64)
    bars = acceptance.tier4
    n = len(values)
    mean = float(values.mean()) if n else math.nan
    if n >= 2:
        sd = float(values.std(ddof=1))
        half = stats.t.ppf(0.5 + bars.confidence / 2, n - 1) * sd / math.sqrt(n)
    else:
        sd, half = math.nan, math.nan
    low, high = mean - half, mean + half
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci_low": low,
        "ci_high": high,
        "all_positive": bool(n and (values > 0).all()),
        "passed": bool(n >= bars.min_generator_seeds and low > 0),
    }
