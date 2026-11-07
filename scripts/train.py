"""Train the conditional WGAN-GP from config, streaming Tier-1 metrics to W&B.

Usage::

    python scripts/train.py --config configs/default.yaml   # == `make train`
    python scripts/train.py --config configs/default.yaml --wandb-mode disabled --device cpu
    python scripts/train.py --config configs/default.yaml --set train.seed=3 \\
        --set train.checkpoint.dir=artifacts/seeds/s3/checkpoints    # one-off overrides

Requires ``make data`` first. Seeds everything, logs the resolved config (secrets scrubbed)
plus provenance (dataset manifest hash, git commit, package version) to W&B, and writes
checkpoints under ``train.checkpoint.dir``. Every ``train.log.eval_every_epochs`` epochs it
computes the selection metric ``val/downstream_rmse_lift`` on the val split and promotes
``best.pt`` on it (MLOPS.md §5.4). Credentials come from the environment only
(``WANDB_API_KEY``; ``WANDB_ENTITY`` when ``train.log.wandb_entity`` is null).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from cgan_polymer.evaluation.suite import EvalData, make_selection_eval_fn
from cgan_polymer.training.callbacks import CheckpointCallback
from cgan_polymer.training.trainer import Trainer
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger, init_wandb
from cgan_polymer.utils.provenance import provenance
from cgan_polymer.utils.seed import seed_everything

WANDB_MODES = ("online", "offline", "disabled")


def main(argv: list[str] | None = None, wandb_module: Any = None) -> int:
    """Parse args, seed, start W&B, train, and close the run (failed if training raised)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    parser.add_argument(
        "--wandb-mode", choices=WANDB_MODES, default=None, help="Overrides train.log.wandb_mode."
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set train.seed=3 (repeatable).",
    )
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    seed_everything(cfg.train.seed)
    logger = get_logger("cgan_polymer")

    extra = provenance(cfg)
    eval_fn = make_selection_eval_fn(cfg, EvalData.from_config(cfg))  # fails before W&B starts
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
    trainer = Trainer(cfg, device=args.device, run=run, callbacks=[checkpoint], eval_fn=eval_fn)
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
