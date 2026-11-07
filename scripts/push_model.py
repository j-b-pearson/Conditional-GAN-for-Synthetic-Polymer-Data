"""Promote a checkpoint to the Hugging Face Hub model repo, only if it beats the registry best.

Usage::

    python scripts/push_model.py --config configs/default.yaml \\
        --checkpoint artifacts/checkpoints/best.pt --report artifacts/eval/report.json
    python scripts/push_model.py --config configs/default.yaml --dry-run   # stage only, offline

The candidate's selection metric (``train.checkpoint.monitor``, computed on the val split and
stored in the checkpoint) is compared with the ``metrics.json`` of the model repo's current
version. Only a strict improvement on the same processed dataset is promoted; otherwise the
script exits 0 without uploading anything. A promotion stages the serving bundle in
``registry.bundle_dir`` (checkpoint, scaler, oracles, reference set, metrics, model card) and
uploads it as one commit. ``--report`` adds the test-split headline metrics from
``make eval`` to the card; it must belong to the same checkpoint.

The repo is created private if it does not exist; making it public, and rebuilding the public
Space, stay human steps (MLOPS.md §5.5). Auth is ``HF_TOKEN`` from the environment only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from cgan_polymer.registry.bundle import bundle_metrics, is_improvement, write_bundle
from cgan_polymer.registry.hf_hub import (
    fetch_registry_metrics,
    hf_token,
    push_folder,
    resolve_repo,
)
from cgan_polymer.training.callbacks import load_checkpoint
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger

DEFAULT_CHECKPOINT = "best.pt"


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def main(argv: list[str] | None = None, api: Any = None) -> int:
    """Parse args, compare with the registry, and stage + push the bundle on improvement."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint to promote (default <checkpoint.dir>/best.pt).",
    )
    parser.add_argument("--report", default=None, help="report.json from `make eval` (optional).")
    parser.add_argument("--repo", default=None, help="Overrides registry.model_repo.")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    parser.add_argument(
        "--dry-run", action="store_true", help="Stage the bundle locally; no network, no upload."
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    logger = get_logger("cgan_polymer")
    ckpt_path = Path(args.checkpoint or Path(cfg.train.checkpoint.dir) / DEFAULT_CHECKPOINT)
    checkpoint = load_checkpoint(ckpt_path)
    report = None
    if args.report:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    candidate = bundle_metrics(checkpoint, report)
    selection = candidate["selection"]
    logger.info(
        "Candidate: epoch %s, %s=%.4g (%s split)",
        candidate["checkpoint_epoch"],
        selection["metric"],
        selection["value"],
        selection["split"],
    )

    if not args.dry_run:
        hf_token(required=True)  # fail before any work; also needed to see a private repo
        repo_id = resolve_repo(cfg, "model", args.repo)
        current = fetch_registry_metrics(repo_id, api=api)
        if not is_improvement(candidate, current):
            logger.info(
                "Not promoted: registry best %s=%.4g is not beaten.",
                current["selection"]["metric"],
                current["selection"]["value"],
            )
            return 0
        if current is None:
            logger.info("Registry %s has no promoted model yet.", repo_id)

    bundle_dir = write_bundle(
        cfg,
        ckpt_path,
        cfg.registry.bundle_dir,
        metrics=candidate,
        device=_resolve_device(args.device),
    )
    if args.dry_run:
        logger.info("Dry run: bundle staged in %s; nothing uploaded.", bundle_dir)
        return 0

    message = (
        f"Promote epoch {candidate['checkpoint_epoch']}: {selection['metric']}="
        f"{selection['value']:.4g} (data {candidate['data_manifest_sha256'][:12]})"
    )
    url = push_folder(
        bundle_dir,
        repo_id,
        repo_type="model",
        private=cfg.registry.private,
        commit_message=message,
        api=api,
    )
    logger.info(
        "Promoted to %s: %s. Rebuilding the public demo Space is a separate, human-approved "
        "step (.github/workflows/deploy.yml).",
        repo_id,
        url,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
