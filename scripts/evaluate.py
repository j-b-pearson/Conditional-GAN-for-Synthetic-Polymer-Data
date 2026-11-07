"""Run the five-tier evaluation suite against a checkpoint and emit a consolidated report.

Usage::

    python scripts/evaluate.py --config configs/default.yaml \\
        --checkpoint artifacts/checkpoints/best.pt                      # == `make eval`
    python scripts/evaluate.py --config configs/default.yaml \\
        --checkpoint artifacts/checkpoints/epoch_0300.pt --wandb-mode disabled --device cpu

Tier 1 (training health) is read from the checkpoint's final epoch metrics; Tiers 2-5 are
computed by :func:`cgan_polymer.evaluation.suite.evaluate_generator`. Tier 4 is scored on the
real test split: this is the reported result (checkpoints were selected on val). The report
goes to W&B (metrics, run summary, figures) and to ``eval.report_dir`` as ``report.json`` plus
PNG figures. The checkpoint must have been trained on the same processed dataset (manifest
hash), otherwise the script refuses to run. Credentials come from the environment only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cgan_polymer.evaluation.downstream import SELECTION_METRIC
from cgan_polymer.evaluation.suite import REPORT_SPLIT, EvalData, evaluate_generator
from cgan_polymer.evaluation.visualize import log_figure
from cgan_polymer.models.generator import Generator
from cgan_polymer.training.callbacks import load_checkpoint
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger, init_wandb
from cgan_polymer.utils.provenance import provenance
from cgan_polymer.utils.seed import seed_everything

WANDB_MODES = ("online", "offline", "disabled")
REPORT_FILENAME = "report.json"


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _json_value(value: Any) -> Any:
    """Make NumPy scalars JSON-serializable."""
    return value.item() if isinstance(value, np.generic) else value


def load_generator(cfg: Any, checkpoint: dict[str, Any], device: str) -> Generator:
    """Build the generator from config and load the checkpoint's weights (strict)."""
    generator = Generator.from_config(cfg)
    generator.load_state_dict(checkpoint["generator"])
    return generator.to(device).eval()


def check_same_dataset(checkpoint: dict[str, Any], current: dict[str, Any]) -> None:
    """Refuse a checkpoint trained on a different processed dataset (and so scaler).

    Raises:
        ValueError: The checkpoint's ``data_manifest_sha256`` differs from the current one.
    """
    trained_on = checkpoint.get("extra", {}).get("data_manifest_sha256")
    if trained_on is not None and trained_on != current["data_manifest_sha256"]:
        raise ValueError(
            "Checkpoint was trained on a different processed dataset "
            f"(manifest {trained_on[:12]}..., current {current['data_manifest_sha256'][:12]}...). "
            "Evaluating it would use the wrong splits and scaler."
        )


def write_report(
    out_dir: Path, metrics: dict[str, Any], figures: dict[str, Any], meta: dict[str, Any]
) -> Path:
    """Write ``report.json`` (metrics + run metadata) and one PNG per figure to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, fig in figures.items():
        fig.savefig(out_dir / f"{key.replace('/', '__')}.png", dpi=120)
    report = {"meta": meta, "metrics": {k: _json_value(v) for k, v in metrics.items()}}
    path = out_dir / REPORT_FILENAME
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None, wandb_module: Any = None) -> int:
    """Parse args, load the checkpoint, run all tiers, and log/write the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint (.pt) to evaluate.")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    parser.add_argument(
        "--wandb-mode", choices=WANDB_MODES, default=None, help="Overrides train.log.wandb_mode."
    )
    parser.add_argument("--out", default=None, help="Report directory (default eval.report_dir).")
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
    seed_everything(cfg.eval.seed)
    logger = get_logger("cgan_polymer")
    device = _resolve_device(args.device)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path} (run `make train` first).")
    checkpoint = load_checkpoint(ckpt_path)
    prov = provenance(cfg)
    check_same_dataset(checkpoint, prov)
    data = EvalData.from_config(cfg)
    generator = load_generator(cfg, checkpoint, device)

    meta = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "training_wandb_run_url": checkpoint.get("extra", {}).get("wandb_run_url"),
        "provenance": prov,
    }
    log_cfg = cfg.train.log
    run = init_wandb(
        {**cfg.to_dict(), **meta},
        project=log_cfg.wandb_project,
        entity=log_cfg.wandb_entity,
        wandb_module=wandb_module,
        mode=args.wandb_mode or log_cfg.wandb_mode,
        job_type="eval",
    )
    exit_code = 1
    try:
        result = evaluate_generator(generator, data, cfg, device=device)
        tier1 = {f"tier1/{key}": value for key, value in checkpoint.get("metrics", {}).items()}
        metrics = {**tier1, **result.metrics}
        out_dir = Path(args.out or cfg.eval.report_dir)
        report_path = write_report(out_dir, metrics, result.figures, meta)  # before W&B
        run.log(metrics)
        run.summary.update(metrics)
        for key, fig in result.figures.items():
            log_figure(run, key, fig, wandb_module=wandb_module)
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)

    lift = f"{REPORT_SPLIT}/{SELECTION_METRIC}"
    lift_std = f"{REPORT_SPLIT}/downstream/rmse_lift_std"
    logger.info(
        "Tier 4 (%s split): RMSE lift %.3f +/- %.3f | report: %s",
        REPORT_SPLIT,
        metrics[lift],
        metrics[lift_std],
        report_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
