"""Train the conditional WGAN-GP from config, streaming Tier-1 metrics to W&B.

Usage::

    python scripts/train.py --config configs/default.yaml   # == `make train`
    python scripts/train.py --config configs/default.yaml --wandb-mode disabled --device cpu

Requires ``make data`` first. Seeds everything, logs the resolved config (secrets scrubbed)
plus provenance (dataset manifest hash, git commit, package version) to W&B, and writes
checkpoints under ``train.checkpoint.dir``. Credentials come from the environment only
(``WANDB_API_KEY``; ``WANDB_ENTITY`` when ``train.log.wandb_entity`` is null).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cgan_polymer
from cgan_polymer.data.preprocess import MANIFEST_FILENAME
from cgan_polymer.training.callbacks import CheckpointCallback
from cgan_polymer.training.trainer import Trainer
from cgan_polymer.utils.config import load_config
from cgan_polymer.utils.logging import get_logger, init_wandb
from cgan_polymer.utils.seed import seed_everything

WANDB_MODES = ("online", "offline", "disabled")


def _git_commit() -> str | None:
    """Current git commit of the checkout this script lives in, or None outside git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def provenance(cfg: Any) -> dict[str, Any]:
    """Dataset manifest hashes, git commit, and package version for this run.

    Raises:
        FileNotFoundError: The processed dataset (and its manifest) has not been built.
    """
    manifest_path = Path(cfg.data.processed_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; run `make data` first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "data_manifest_sha256": manifest["processed_sha256"],
        "raw_data_sha256": manifest["raw_sha256"],
        "data_source": manifest["source"],
        "git_commit": _git_commit(),
        "package_version": cgan_polymer.__version__,
    }


def main(argv: list[str] | None = None, wandb_module: Any = None) -> int:
    """Parse args, seed, start W&B, train, and close the run (failed if training raised)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    parser.add_argument(
        "--wandb-mode", choices=WANDB_MODES, default=None, help="Overrides train.log.wandb_mode."
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seed_everything(cfg.train.seed)
    logger = get_logger("cgan_polymer")

    extra = provenance(cfg)
    log_cfg = cfg.train.log
    run = init_wandb(
        {**cfg.to_dict(), "provenance": extra},
        project=log_cfg.wandb_project,
        entity=log_cfg.wandb_entity,
        wandb_module=wandb_module,
        mode=args.wandb_mode or log_cfg.wandb_mode,
    )
    url = getattr(run, "url", None)
    if url:
        extra["wandb_run_url"] = url
        logger.info("W&B run: %s", url)

    checkpoint = CheckpointCallback.from_config(cfg, extra=extra)
    trainer = Trainer(cfg, device=args.device, run=run, callbacks=[checkpoint])
    exit_code = 1
    try:
        trainer.fit()
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)

    logger.info("Checkpoints in %s (best: %s)", checkpoint.directory, checkpoint.best_epoch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
