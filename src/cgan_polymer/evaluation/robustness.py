"""Robustness of the Tier-4 result: across generator seeds, and across synthetic:real ratios.

One training run's Tier-4 ± covers only the regressor seeds. Two follow-ups (T7.2):

- :func:`seed_summary` aggregates the ``make eval`` reports of several independently trained
  generators (e.g. ``train.py --set train.seed=3``) and applies the across-seed acceptance bar
  (:func:`cgan_polymer.evaluation.acceptance.generator_seed_check`).
- :func:`ratio_curve` re-scores one generator's augmentation lift at several synthetic:real
  ratios. It defaults to the **val** split: the ratio is a tuned setting, and the test split
  is for the single reported result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from cgan_polymer.evaluation.acceptance import generator_seed_check
from cgan_polymer.evaluation.downstream import SELECTION_METRIC, downstream_from_config
from cgan_polymer.evaluation.suite import REPORT_SPLIT, SELECTION_SPLIT, EvalData
from cgan_polymer.models.generator import Generator
from cgan_polymer.utils.config import merge_config

LIFT_KEY = f"{REPORT_SPLIT}/{SELECTION_METRIC}"


def load_reports(paths: list[str | Path]) -> list[dict[str, Any]]:
    """Load ``report.json`` files and check they are comparable.

    Raises:
        ValueError: Fewer than one report, a report without a Tier-4 lift, reports on
            different processed datasets, or the same checkpoint twice.
    """
    if not paths:
        raise ValueError("Give at least one report.json.")
    reports = []
    for path in paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if LIFT_KEY not in report["metrics"]:
            raise ValueError(f"{path} has no '{LIFT_KEY}' (not a `make eval` report?).")
        report["path"] = str(path)
        reports.append(report)
    hashes = {r["meta"]["provenance"]["data_manifest_sha256"] for r in reports}
    if len(hashes) > 1:
        raise ValueError("Reports were computed on different processed datasets.")
    checkpoints = [r["meta"]["checkpoint"] for r in reports]
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("The same checkpoint appears twice; each report must be its own run.")
    return reports


def seed_summary(reports: list[dict[str, Any]], acceptance: Any) -> dict[str, Any]:
    """Per-generator Tier-4 rows plus the across-seed check (mean, t-interval, pass/fail)."""
    rows = []
    for report in reports:
        m = report["metrics"]
        rows.append(
            {
                "report": report["path"],
                "checkpoint_epoch": report["meta"]["checkpoint_epoch"],
                "lift": m[LIFT_KEY],
                "lift_std": m[f"{REPORT_SPLIT}/downstream/rmse_lift_std"],
                "lift_pct": m[f"{REPORT_SPLIT}/downstream/rmse_lift_pct_mean"],
                "positive_frac": m[f"{REPORT_SPLIT}/downstream/lift_positive_frac"],
                "baseline_rmse": m[f"{REPORT_SPLIT}/downstream/baseline_rmse_mean"],
                "acceptance_pass": m.get("summary/acceptance_pass"),
            }
        )
    return {
        "generators": rows,
        "across_seeds": generator_seed_check([r["lift"] for r in rows], acceptance),
    }


def ratio_curve(
    generator: Generator,
    data: EvalData,
    cfg: Any,
    ratios: list[float],
    *,
    split: str = SELECTION_SPLIT,
    device: str = "cpu",
) -> list[dict[str, float]]:
    """Augmentation lift of ``generator`` at each synthetic:real ``ratio`` on ``split``.

    Every other ``eval.downstream`` setting is kept, so only the ratio varies. TSTR is skipped
    (it does not depend on the ratio).

    Returns:
        One row per ratio: ``ratio``, ``lift``, ``lift_std``, ``lift_pct``,
        ``positive_frac``, ``n_synthetic``.

    Raises:
        ValueError: An unknown ``split`` or a non-positive ratio.
    """
    if split not in (SELECTION_SPLIT, REPORT_SPLIT):
        raise ValueError(f"split must be '{SELECTION_SPLIT}' or '{REPORT_SPLIT}', got '{split}'.")
    held_out = data.val if split == SELECTION_SPLIT else data.test
    rows = []
    for ratio in ratios:
        if ratio <= 0:
            raise ValueError(f"Ratios must be positive, got {ratio}.")
        section = merge_config(cfg.eval.downstream, {"synthetic_ratio": float(ratio)})
        m = downstream_from_config(
            generator,
            data.train.X,
            data.train.y,
            held_out.X,
            held_out.y,
            data.scaler,
            cfg,
            device,
            section=section,
            include_tstr=False,
        )
        rows.append(
            {
                "ratio": float(ratio),
                "lift": m[SELECTION_METRIC],
                "lift_std": m["downstream/rmse_lift_std"],
                "lift_pct": m["downstream/rmse_lift_pct_mean"],
                "positive_frac": m["downstream/lift_positive_frac"],
                "n_synthetic": m["downstream/n_synthetic"],
            }
        )
    return rows


def ratio_curve_figure(rows: list[dict[str, float]], *, split: str, target: str) -> Figure:
    """Lift (mean ± std over regressor seeds) against the synthetic:real ratio, log x-axis."""
    ratios = np.array([r["ratio"] for r in rows])
    lift = np.array([r["lift"] for r in rows])
    std = np.array([r["lift_std"] for r in rows])
    fig = Figure(figsize=(5.5, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.errorbar(ratios, lift, yerr=std, marker="o", capsize=3)
    ax.axhline(0.0, color="grey", linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.set_xlabel("synthetic rows per real train row")
    ax.set_ylabel(f"{target} RMSE lift ({split} split)")
    ax.set_title("Augmentation lift vs synthetic:real ratio")
    return fig
