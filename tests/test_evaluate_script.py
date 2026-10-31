"""Tests for the ``scripts/evaluate.py`` entrypoint (T4.6). W&B is a mock; no network."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.training.callbacks import BEST_FILENAME, load_checkpoint
from conftest import TINY_TRAINING

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", _SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trained(make_config, tmp_path: Path) -> tuple[Path, Path]:
    """(config path, best.pt path) after a tiny training run through scripts/train.py."""
    cfg = make_config(copy.deepcopy(TINY_TRAINING))
    build_processed(cfg)
    config_path = tmp_path / "test_config.yaml"
    wandb = MagicMock()
    wandb.init.return_value.url = "https://wandb.ai/entity/cgan-polymer/runs/train123"
    _load("train").main(
        ["--config", str(config_path), "--device", "cpu", "--wandb-mode", "disabled"],
        wandb_module=wandb,
    )
    return config_path, Path(cfg.train.checkpoint.dir) / BEST_FILENAME


def _args(config: Path, checkpoint: Path, out: Path) -> list[str]:
    return [
        "--config", str(config), "--checkpoint", str(checkpoint), "--device", "cpu",
        "--wandb-mode", "disabled", "--out", str(out),
    ]  # fmt: skip


def test_training_selects_best_checkpoint_on_val(trained) -> None:
    """train.py wires the val selection metric, so best.pt is promoted on it."""
    _, best = trained

    ckpt = load_checkpoint(best)

    assert ckpt["monitor"]["name"] == "val/downstream_rmse_lift"
    assert "val/downstream_rmse_lift" in ckpt["metrics"]


def test_evaluate_writes_report_and_logs_to_wandb(trained, tmp_path: Path) -> None:
    config, best = trained
    wandb = MagicMock()
    out = tmp_path / "report"

    exit_code = _load("evaluate").main(_args(config, best, out), wandb_module=wandb)

    assert exit_code == 0
    report = json.loads((out / "report.json").read_text())
    metrics = report["metrics"]
    assert "test/downstream_rmse_lift" in metrics
    assert any(key.startswith("tier1/train/") for key in metrics)  # from the checkpoint
    assert any(key.startswith("tier2/") for key in metrics)
    assert report["meta"]["checkpoint"] == str(best)
    assert report["meta"]["provenance"]["data_manifest_sha256"]
    assert {p.name for p in out.glob("*.png")} == {
        "tier3__conditioning_scatter.png",
        "tier5__overlay.png",
    }
    assert wandb.init.call_args.kwargs["job_type"] == "eval"
    run = wandb.init.return_value
    logged = run.log.call_args_list[0].args[0]  # first log call carries the metrics
    assert logged["test/downstream_rmse_lift"] == pytest.approx(
        metrics["test/downstream_rmse_lift"]
    )
    assert wandb.Image.call_count == 2
    run.summary.update.assert_called_once()
    run.finish.assert_called_once_with(exit_code=0)


def test_checkpoint_from_other_dataset_is_refused(trained, tmp_path: Path) -> None:
    """A manifest-hash mismatch fails before any W&B run starts."""
    config, best = trained
    ckpt = load_checkpoint(best)
    ckpt["extra"]["data_manifest_sha256"] = "0" * 64
    other = tmp_path / "other.pt"
    torch.save(ckpt, other)
    wandb = MagicMock()

    with pytest.raises(ValueError, match="different processed dataset"):
        _load("evaluate").main(_args(config, other, tmp_path / "r"), wandb_module=wandb)
    wandb.init.assert_not_called()


def test_missing_checkpoint_raises(trained, tmp_path: Path) -> None:
    config, _ = trained

    with pytest.raises(FileNotFoundError, match="make train"):
        _load("evaluate").main(_args(config, tmp_path / "nope.pt", tmp_path / "r"))


def test_failed_evaluation_marks_the_run_failed(trained, tmp_path: Path, monkeypatch) -> None:
    config, best = trained
    wandb = MagicMock()
    script = _load("evaluate")

    def boom(*args, **kwargs):
        raise RuntimeError("tier failed")

    monkeypatch.setattr(script, "evaluate_generator", boom)  # the script's own reference
    with pytest.raises(RuntimeError):
        script.main(_args(config, best, tmp_path / "r"), wandb_module=wandb)
    wandb.init.return_value.finish.assert_called_once_with(exit_code=1)
