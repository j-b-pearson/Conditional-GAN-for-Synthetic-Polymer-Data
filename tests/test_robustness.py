"""Tests for the Tier-4 robustness reports (T7.2): generator-seed summary and ratio curve."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cgan_polymer.evaluation.robustness import load_reports, ratio_curve, seed_summary
from cgan_polymer.evaluation.suite import EvalData
from cgan_polymer.models.generator import Generator
from cgan_polymer.training.callbacks import load_checkpoint
from cgan_polymer.utils.config import load_config
from conftest import load_script

robustness = load_script("robustness")
ACCEPTANCE = load_config(
    Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
).eval.acceptance


def _report(tmp_path: Path, name: str, lift: float, data_hash: str = "h") -> Path:
    report = {
        "meta": {"checkpoint": f"{name}/best.pt", "checkpoint_epoch": 900,
                 "provenance": {"data_manifest_sha256": data_hash}},
        "metrics": {
            "test/downstream_rmse_lift": lift, "test/downstream/rmse_lift_std": 1.0,
            "test/downstream/rmse_lift_pct_mean": lift / 38 * 100,
            "test/downstream/lift_positive_frac": 0.8,
            "test/downstream/baseline_rmse_mean": 38.0,
        },
    }  # fmt: skip
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_seed_summary_reproduces_the_confirmation(tmp_path) -> None:
    paths = [_report(tmp_path, f"s{i}", v) for i, v in enumerate([1.58, 1.87, 0.86, 0.66])]

    summary = seed_summary(load_reports(paths), ACCEPTANCE)

    assert [row["lift"] for row in summary["generators"]] == [1.58, 1.87, 0.86, 0.66]
    assert summary["across_seeds"]["passed"]
    assert summary["across_seeds"]["ci_low"] == pytest.approx(0.33, abs=0.01)


def test_reports_must_be_comparable(tmp_path) -> None:
    with pytest.raises(ValueError, match="different processed datasets"):
        load_reports([_report(tmp_path, "a", 1.0), _report(tmp_path, "b", 1.0, data_hash="x")])
    same = _report(tmp_path, "a", 1.0)
    with pytest.raises(ValueError, match="same checkpoint"):
        load_reports([same, same])
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"meta": {}, "metrics": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no 'test/downstream_rmse_lift'"):
        load_reports([bad])


def test_ratio_curve_varies_only_the_ratio(trained_run) -> None:
    _, best, cfg = trained_run
    generator = Generator.from_config(cfg)
    generator.load_state_dict(load_checkpoint(best)["generator"])
    data = EvalData.from_config(cfg)

    rows = ratio_curve(generator, data, cfg, [0.5, 2.0])

    assert [r["ratio"] for r in rows] == [0.5, 2.0]
    assert [r["n_synthetic"] for r in rows] == [round(0.5 * len(data.train)),
                                                round(2.0 * len(data.train))]  # fmt: skip
    with pytest.raises(ValueError, match="split"):
        ratio_curve(generator, data, cfg, [1.0], split="train")
    with pytest.raises(ValueError, match="positive"):
        ratio_curve(generator, data, cfg, [0.0])


def test_robustness_script_writes_both_reports(trained_run, tmp_path) -> None:
    config, best, _ = trained_run
    paths = [str(_report(tmp_path, f"s{i}", v)) for i, v in enumerate([1.0, 1.2, 0.9])]
    out = tmp_path / "out"

    robustness.main(["--config", str(config), "--out", str(out), "seeds", *paths])
    robustness.main(["--config", str(config), "--out", str(out), "ratios", "--checkpoint",
                     str(best), "--ratios", "1", "2", "--device", "cpu"])  # fmt: skip

    seeds = json.loads((out / "robustness_seeds.json").read_text())
    assert seeds["across_seeds"]["n"] == 3
    ratios = json.loads((out / "robustness_ratios.json").read_text())
    assert ratios["split"] == "val" and len(ratios["rows"]) == 2
    assert (out / "robustness_ratios.png").is_file()
