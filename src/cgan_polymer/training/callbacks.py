"""Checkpointing and selection-metric promotion (MLOPS.md §5.4).

:class:`CheckpointCallback` saves ``epoch_XXXX.pt`` every ``checkpoint.save_every_epochs``
epochs and always on the final epoch, keeps only the newest ``checkpoint.keep_last`` of them,
and writes ``best.pt`` whenever the ``checkpoint.monitor`` metric improves under
``checkpoint.mode`` (``max`` or ``min``).

A checkpoint holds the generator, critic, optimizer and AMP-scaler states, progress counters,
the epoch's metrics, the resolved config snapshot (secrets scrubbed), and any provenance
passed as ``extra`` (e.g. the dataset manifest hash). Checkpoints are written under
``artifacts/``, which is git-ignored: weights are never committed.

If the monitored metric is absent from an epoch's metrics (for example
``downstream_rmse_lift`` before the Phase 4 evaluation is wired), ``best.pt`` is not written
and a warning is logged once; periodic and final checkpoints are unaffected.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch

from cgan_polymer.utils.logging import scrub_secrets

logger = logging.getLogger(__name__)

BEST_FILENAME = "best.pt"
_MODES = ("max", "min")


def checkpoint_filename(epoch: int) -> str:
    """Name of the periodic checkpoint for ``epoch`` (zero-padded so names sort by epoch)."""
    return f"epoch_{epoch:04d}.pt"


class CheckpointCallback:
    """Save periodic checkpoints and promote the best one by a selection metric.

    Args:
        directory: Where checkpoints are written.
        save_every_epochs: Periodic save interval (the final epoch is always saved).
        keep_last: Number of periodic checkpoints to keep (``best.pt`` is never pruned).
        monitor: Metric key used to select ``best.pt``.
        mode: ``"max"`` (higher is better) or ``"min"``.
        config: Resolved config dict stored in each checkpoint (secrets are scrubbed).
        extra: Extra provenance stored in each checkpoint.

    Raises:
        ValueError: Unknown ``mode`` or a non-positive interval / ``keep_last``.
    """

    def __init__(
        self,
        directory: str | Path,
        save_every_epochs: int,
        keep_last: int,
        monitor: str,
        mode: str,
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"checkpoint.mode must be one of {_MODES}, got '{mode}'.")
        if save_every_epochs < 1 or keep_last < 1:
            raise ValueError("checkpoint.save_every_epochs and keep_last must be >= 1.")
        self.directory = Path(directory)
        self.save_every_epochs = save_every_epochs
        self.keep_last = keep_last
        self.monitor = monitor
        self.mode = mode
        self.config = scrub_secrets(config or {})
        self.extra = dict(extra or {})
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self._warned_missing = False

    @classmethod
    def from_config(cls, cfg: Any, extra: dict[str, Any] | None = None) -> CheckpointCallback:
        """Build from ``train.checkpoint`` and snapshot the resolved config."""
        ckpt = cfg.train.checkpoint
        return cls(
            directory=ckpt.dir,
            save_every_epochs=ckpt.save_every_epochs,
            keep_last=ckpt.keep_last,
            monitor=ckpt.monitor,
            mode=ckpt.mode,
            config=cfg.to_dict(),
            extra=extra,
        )

    @property
    def best_path(self) -> Path:
        """Path of the promoted checkpoint (exists once a monitored value was seen)."""
        return self.directory / BEST_FILENAME

    def _improved(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return value > self.best_value if self.mode == "max" else value < self.best_value

    def _payload(self, trainer: Any, metrics: dict[str, float]) -> dict[str, Any]:
        return {
            **trainer.state_dict(),
            "metrics": dict(metrics),
            "config": self.config,
            "extra": self.extra,
            "monitor": {"name": self.monitor, "mode": self.mode},
        }

    def _prune(self) -> None:
        periodic = sorted(self.directory.glob("epoch_*.pt"))
        for stale in periodic[: -self.keep_last]:
            stale.unlink()

    def on_epoch_end(
        self, trainer: Any, epoch: int, metrics: dict[str, float], is_last: bool
    ) -> None:
        """Save/prune periodic checkpoints and promote ``best.pt`` if the metric improved."""
        payload: dict[str, Any] | None = None
        if epoch % self.save_every_epochs == 0 or is_last:
            self.directory.mkdir(parents=True, exist_ok=True)
            payload = self._payload(trainer, metrics)
            path = self.directory / checkpoint_filename(epoch)
            torch.save(payload, path)
            self._prune()
            logger.info("Saved checkpoint %s", path)

        value = metrics.get(self.monitor)
        if value is None:
            if not self._warned_missing:
                logger.warning(
                    "Selection metric '%s' is not in the epoch metrics; best.pt will not be "
                    "written until it is (Phase 4 evaluation).",
                    self.monitor,
                )
                self._warned_missing = True
            return
        if not math.isfinite(value):
            raise FloatingPointError(
                f"Selection metric '{self.monitor}' is {value} at epoch {epoch}."
            )
        if self._improved(value):
            self.directory.mkdir(parents=True, exist_ok=True)
            torch.save(payload or self._payload(trainer, metrics), self.best_path)
            self.best_value, self.best_epoch = value, epoch
            logger.info(
                "New best %s=%.6g at epoch %d -> %s", self.monitor, value, epoch, self.best_path
            )


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint written by :class:`CheckpointCallback` (tensors + plain data only).

    Raises:
        FileNotFoundError: ``path`` does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=True)
