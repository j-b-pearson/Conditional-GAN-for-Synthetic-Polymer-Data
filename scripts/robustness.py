"""Tier-4 robustness reports: across generator seeds, and a synthetic:real ratio curve.

Usage::

    # Several independently trained generators, each evaluated with `make eval`:
    python scripts/robustness.py seeds --config configs/default.yaml \\
        artifacts/eval/report.json artifacts/seeds/s3/eval/report.json ...

    # One generator's lift at several ratios (val split by default):
    python scripts/robustness.py ratios --config configs/default.yaml \\
        --checkpoint artifacts/checkpoints/best.pt --ratios 0.5 1 2 4

To train extra generators: ``python scripts/train.py --config configs/default.yaml --set
train.seed=3 --set train.checkpoint.dir=artifacts/seeds/s3/checkpoints``, then evaluate each
with ``scripts/evaluate.py --out artifacts/seeds/s3/eval``. Results go to
``<eval.report_dir>/robustness_seeds.json`` or ``robustness_ratios.{json,png}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cgan_polymer.evaluation.robustness import (
    load_reports,
    ratio_curve,
    ratio_curve_figure,
    seed_summary,
)
from cgan_polymer.evaluation.suite import SELECTION_SPLIT, EvalData
from cgan_polymer.inference import resolve_device
from cgan_polymer.models.generator import Generator
from cgan_polymer.training.callbacks import load_checkpoint
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger
from cgan_polymer.utils.seed import seed_everything


def main(argv: list[str] | None = None) -> int:
    """Parse args and write the requested robustness report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--out", default=None, help="Output directory (default eval.report_dir).")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    commands = parser.add_subparsers(dest="command", required=True)
    seeds = commands.add_parser("seeds", help="Aggregate reports of independent generators.")
    seeds.add_argument("reports", nargs="+", help="report.json files from make eval.")
    ratios = commands.add_parser("ratios", help="Lift of one generator at several ratios.")
    ratios.add_argument("--checkpoint", required=True)
    ratios.add_argument("--ratios", type=float, nargs="+", required=True)
    ratios.add_argument("--split", choices=("val", "test"), default=SELECTION_SPLIT)
    ratios.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    logger = get_logger("cgan_polymer")
    out_dir = Path(args.out or cfg.eval.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "seeds":
        summary = seed_summary(load_reports(args.reports), cfg.eval.acceptance)
        for row in summary["generators"]:
            logger.info(
                "epoch %4s | lift %+.3f ± %.3f (%+.1f%%) | positive %.0f%% | %s",
                row["checkpoint_epoch"], row["lift"], row["lift_std"], row["lift_pct"],
                100 * row["positive_frac"], row["report"],
            )  # fmt: skip
        across = summary["across_seeds"]
        logger.info(
            "Across %d generators: mean %+.3f, 95%% CI [%+.3f, %+.3f] -> %s",
            across["n"], across["mean"], across["ci_low"], across["ci_high"],
            "PASS" if across["passed"] else "FAIL",
        )  # fmt: skip
        path = out_dir / "robustness_seeds.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        seed_everything(cfg.eval.seed)
        device = resolve_device(args.device)
        checkpoint = load_checkpoint(args.checkpoint)
        generator = Generator.from_config(cfg)
        generator.load_state_dict(checkpoint["generator"])
        generator.to(device).eval()
        rows = ratio_curve(
            generator, EvalData.from_config(cfg), cfg, args.ratios, split=args.split, device=device
        )
        for row in rows:
            logger.info(
                "ratio %5g | lift %+.3f ± %.3f (%+.1f%%) | positive %.0f%%",
                row["ratio"], row["lift"], row["lift_std"], row["lift_pct"],
                100 * row["positive_frac"],
            )  # fmt: skip
        payload = {"checkpoint": args.checkpoint, "split": args.split, "rows": rows}
        path = out_dir / "robustness_ratios.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        fig = ratio_curve_figure(rows, split=args.split, target=cfg.eval.downstream.target)
        fig.savefig(out_dir / "robustness_ratios.png", dpi=120)
    logger.info("Wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
