"""Tests for the ``scripts/train.py`` entrypoint (T3.4). W&B is a mock; no network."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cgan_polymer.data.preprocess import MANIFEST_FILENAME, build_processed
from cgan_polymer.training.callbacks import checkpoint_filename, load_checkpoint
from cgan_polymer.training.trainer import Trainer
from conftest import TINY_TRAINING

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "train.py"
RUN_URL = "https://wandb.ai/entity/cgan-polymer/runs/abc123"


def _load_script():
    spec = importlib.util.spec_from_file_location("train_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_wandb() -> MagicMock:
    wandb = MagicMock()
    wandb.init.return_value.url = RUN_URL
    return wandb


@pytest.fixture
def tiny_config_path(make_config, tmp_path: Path) -> Path:
    """Path to a tiny-model config whose processed data is built."""
    build_processed(make_config(copy.deepcopy(TINY_TRAINING)))
    return tmp_path / "test_config.yaml"  # written by the make_config fixture


def test_train_runs_logs_provenance_and_writes_checkpoint(tiny_config_path: Path) -> None:
    """A short run completes, logs config + manifest hash to W&B, and writes a checkpoint."""
    wandb = _fake_wandb()
    script = _load_script()

    exit_code = script.main(
        ["--config", str(tiny_config_path), "--device", "cpu", "--wandb-mode", "disabled"],
        wandb_module=wandb,
    )

    assert exit_code == 0
    init_kwargs = wandb.init.call_args.kwargs
    cfg = script.load_config(tiny_config_path)
    manifest = json.loads((Path(cfg.data.processed_dir) / MANIFEST_FILENAME).read_text())
    logged = init_kwargs["config"]
    assert logged["provenance"]["data_manifest_sha256"] == manifest["processed_sha256"]
    assert logged["train"]["n_critic"] == cfg.train.n_critic
    assert init_kwargs["mode"] == "disabled"
    assert init_kwargs["project"] == cfg.train.log.wandb_project
    assert wandb.init.return_value.log.called
    wandb.init.return_value.finish.assert_called_once_with(exit_code=0)

    ckpt = load_checkpoint(Path(cfg.train.checkpoint.dir) / checkpoint_filename(cfg.train.epochs))
    assert ckpt["extra"]["data_manifest_sha256"] == manifest["processed_sha256"]
    assert ckpt["extra"]["wandb_run_url"] == RUN_URL


def test_wandb_mode_defaults_to_config(tiny_config_path: Path) -> None:
    """Without --wandb-mode, train.log.wandb_mode is used."""
    wandb = _fake_wandb()
    script = _load_script()

    script.main(["--config", str(tiny_config_path), "--device", "cpu"], wandb_module=wandb)

    expected = script.load_config(tiny_config_path).train.log.wandb_mode
    assert wandb.init.call_args.kwargs["mode"] == expected


def test_failed_training_marks_the_run_failed(tiny_config_path: Path, monkeypatch) -> None:
    """If training raises, the W&B run is closed with exit_code=1 and the error propagates."""
    wandb = _fake_wandb()

    def boom(self):
        raise FloatingPointError("Non-finite critic loss")

    monkeypatch.setattr(Trainer, "fit", boom)

    with pytest.raises(FloatingPointError):
        _load_script().main(
            ["--config", str(tiny_config_path), "--device", "cpu"], wandb_module=wandb
        )
    wandb.init.return_value.finish.assert_called_once_with(exit_code=1)


def test_missing_processed_data_fails_before_wandb(make_config, tmp_path: Path) -> None:
    """Training without `make data` fails loudly and never starts a W&B run."""
    make_config(copy.deepcopy(TINY_TRAINING))  # config written, data not built
    wandb = _fake_wandb()

    with pytest.raises(FileNotFoundError, match="make data"):
        _load_script().main(
            ["--config", str(tmp_path / "test_config.yaml"), "--device", "cpu"],
            wandb_module=wandb,
        )
    wandb.init.assert_not_called()


def test_set_overrides_reach_the_run_and_the_checkpoint(tiny_config_path: Path, tmp_path) -> None:
    """--set changes the resolved config that is trained, logged and snapshotted."""
    wandb = _fake_wandb()
    out = (tmp_path / "seed7").as_posix()
    argv = ["--config", str(tiny_config_path), "--device", "cpu", "--wandb-mode", "disabled",
            "--set", "train.seed=7", "--set", f"train.checkpoint.dir={out}"]  # fmt: skip

    _load_script().main(argv, wandb_module=wandb)

    assert wandb.init.call_args.kwargs["config"]["train"]["seed"] == 7
    ckpt = load_checkpoint(Path(out) / checkpoint_filename(TINY_TRAINING["train"]["epochs"]))
    assert ckpt["config"]["train"]["seed"] == 7
