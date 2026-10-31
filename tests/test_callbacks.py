"""Tests for checkpointing and best-checkpoint promotion (T3.3)."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import pytest
import torch

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.models.generator import Generator
from cgan_polymer.training.callbacks import (
    BEST_FILENAME,
    CheckpointCallback,
    checkpoint_filename,
    load_checkpoint,
)
from cgan_polymer.training.trainer import Trainer
from conftest import TINY_TRAINING


class FakeTrainer:
    """Minimal stand-in exposing ``state_dict()`` with a tensor that tracks the epoch."""

    def __init__(self) -> None:
        self.epoch = 0

    def state_dict(self) -> dict:
        return {"generator": {"w": torch.tensor([float(self.epoch)])}, "epoch": self.epoch}


def _callback(tmp_path: Path, **overrides) -> CheckpointCallback:
    kwargs = {
        "directory": tmp_path / "ckpt",
        "save_every_epochs": 2,
        "keep_last": 2,
        "monitor": "score",
        "mode": "max",
    }
    kwargs.update(overrides)
    return CheckpointCallback(**kwargs)


def _run(callback: CheckpointCallback, scores: list[float | None]) -> None:
    trainer = FakeTrainer()
    for epoch, score in enumerate(scores, start=1):
        trainer.epoch = epoch
        metrics = {} if score is None else {"score": score}
        callback.on_epoch_end(trainer, epoch, metrics, is_last=epoch == len(scores))


def test_saves_every_n_epochs_and_always_the_last(tmp_path: Path) -> None:
    """Periodic saves at multiples of save_every_epochs, plus the final epoch."""
    callback = _callback(tmp_path, keep_last=10)

    _run(callback, [None] * 5)

    names = sorted(p.name for p in (tmp_path / "ckpt").glob("epoch_*.pt"))
    assert names == [checkpoint_filename(e) for e in (2, 4, 5)]


def test_keeps_only_the_newest_periodic_checkpoints(tmp_path: Path) -> None:
    """Older periodic checkpoints beyond keep_last are deleted."""
    callback = _callback(tmp_path, save_every_epochs=1, keep_last=2)

    _run(callback, [None] * 5)

    names = sorted(p.name for p in (tmp_path / "ckpt").glob("epoch_*.pt"))
    assert names == [checkpoint_filename(4), checkpoint_filename(5)]


@pytest.mark.parametrize(
    ("mode", "scores", "best_epoch"),
    [("max", [0.1, 0.5, 0.3, 0.4], 2), ("min", [0.4, 0.2, 0.3, 0.1], 4)],
)
def test_best_follows_monitor_and_mode(tmp_path: Path, mode, scores, best_epoch) -> None:
    """best.pt holds the epoch with the best monitored value under mode."""
    callback = _callback(tmp_path, mode=mode)

    _run(callback, scores)

    best = load_checkpoint(callback.best_path)
    assert callback.best_epoch == best_epoch
    assert best["epoch"] == best_epoch
    assert best["metrics"]["score"] == scores[best_epoch - 1]
    assert torch.equal(best["generator"]["w"], torch.tensor([float(best_epoch)]))


def test_missing_monitor_warns_once_and_writes_no_best(tmp_path: Path, caplog) -> None:
    """Without the selection metric there is no best.pt, but the gap is logged loudly."""
    callback = _callback(tmp_path)

    with caplog.at_level(logging.WARNING, logger="cgan_polymer.training.callbacks"):
        _run(callback, [None] * 4)

    assert not callback.best_path.exists()
    assert caplog.text.count("Selection metric 'score'") == 1
    assert (tmp_path / "ckpt" / checkpoint_filename(4)).exists()


def test_non_finite_monitor_raises(tmp_path: Path) -> None:
    """A NaN selection metric is a failure, not a silent non-improvement."""
    with pytest.raises(FloatingPointError):
        _run(_callback(tmp_path), [float("nan")])


def test_invalid_settings_raise(tmp_path: Path) -> None:
    """Bad mode or intervals fail at construction."""
    with pytest.raises(ValueError, match="mode"):
        _callback(tmp_path, mode="best")
    with pytest.raises(ValueError):
        _callback(tmp_path, keep_last=0)


def test_config_snapshot_is_scrubbed(tmp_path: Path) -> None:
    """The stored config never contains credential values."""
    callback = _callback(tmp_path, config={"train": {"epochs": 1}, "HF_TOKEN": "hf_secret"})

    _run(callback, [1.0])

    saved = load_checkpoint(callback.best_path)
    assert saved["config"]["train"]["epochs"] == 1
    assert "hf_secret" not in str(saved)


def test_real_trainer_checkpoint_round_trips(make_config) -> None:
    """A real training checkpoint loads (weights_only) and restores the generator exactly."""
    overrides = copy.deepcopy(TINY_TRAINING)
    overrides["train"]["checkpoint"] = {
        "save_every_epochs": 1,
        "monitor": "train/gp_epoch",
        "mode": "min",
    }
    cfg = make_config(overrides)
    build_processed(cfg)
    callback = CheckpointCallback.from_config(cfg, extra={"data_manifest_sha256": "abc"})
    trainer = Trainer(cfg, device="cpu", callbacks=[callback])

    trainer.fit()

    ckpt = load_checkpoint(Path(cfg.train.checkpoint.dir) / BEST_FILENAME)
    assert {"generator", "critic", "opt_g", "opt_d", "config", "metrics", "extra"} <= ckpt.keys()
    assert ckpt["extra"] == {"data_manifest_sha256": "abc"}
    assert ckpt["config"]["model"]["z_dim"] == cfg.model.z_dim
    restored = Generator.from_config(cfg)
    restored.load_state_dict(ckpt["generator"])
    last = load_checkpoint(Path(cfg.train.checkpoint.dir) / checkpoint_filename(cfg.train.epochs))
    for key, tensor in trainer.generator.state_dict().items():
        assert torch.equal(last["generator"][key], tensor)
