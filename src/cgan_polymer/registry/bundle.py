"""The serving bundle: everything a promoted model version needs, in one directory.

A bundle is what ``scripts/push_model.py`` uploads to the model repo and what the demo app
(``app/app.py``) and :class:`cgan_polymer.inference.ServingModel` load:

==============================  ===========================================================
``checkpoint.pt``               the full training checkpoint (generator, critic, optimizers,
                                config snapshot, provenance)
``condition_scaler.json``       the exact scaler fitted in training (never re-fit; JSON)
``featurization_manifest.json`` fingerprint settings and data hashes
``oracles.pt``                  frozen per-property oracles (state dicts), for diagnostics
``reference.npz``               bit-packed real train fingerprints ``[N, fp_dim / 8]`` and
                                their raw properties ``[N, d_c]``, for overlays and ranges
``metrics.json``                selection metric, provenance and headline test metrics
``README.md``                   the model card
==============================  ===========================================================

Promotion compares the candidate's **selection record** (the val-split selection metric stored
in the checkpoint, MLOPS.md §5.4) with the registry's current one, and only a strict
improvement on the same processed dataset is promoted.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cgan_polymer.data.preprocess import (
    MANIFEST_FILENAME,
    SCALER_FILENAME,
    hash_processed_dir,
)
from cgan_polymer.evaluation.conditioning import fit_oracles
from cgan_polymer.evaluation.suite import SELECTION_SPLIT
from cgan_polymer.models.oracle import Oracle
from cgan_polymer.registry.hf_hub import CARD_FILENAME, METRICS_FILENAME, build_model_card
from cgan_polymer.utils.config import Config
from cgan_polymer.utils.seed import seed_everything

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "checkpoint.pt"
ORACLES_FILENAME = "oracles.pt"
REFERENCE_FILENAME = "reference.npz"
BUNDLE_FILES = (
    CHECKPOINT_FILENAME,
    SCALER_FILENAME,
    MANIFEST_FILENAME,
    ORACLES_FILENAME,
    REFERENCE_FILENAME,
    METRICS_FILENAME,
    CARD_FILENAME,
)


def selection_record(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint's selection metric: ``{metric, mode, value, split}``.

    Raises:
        ValueError: The checkpoint has no value for its monitored metric (e.g. a periodic
            checkpoint from an epoch without a selection evaluation).
    """
    monitor = checkpoint["monitor"]
    value = checkpoint.get("metrics", {}).get(monitor["name"])
    if value is None:
        raise ValueError(
            f"Checkpoint (epoch {checkpoint.get('epoch')}) has no '{monitor['name']}' value; "
            "promote best.pt, which is written only when the selection metric was computed."
        )
    return {
        "metric": monitor["name"],
        "mode": monitor["mode"],
        "value": float(value),
        "split": SELECTION_SPLIT,
    }


def is_improvement(candidate: dict[str, Any], current: dict[str, Any] | None) -> bool:
    """True if ``candidate`` beats the registry's ``current`` ``metrics.json`` (None: empty).

    Both are ``metrics.json``-shaped dicts (``selection`` + ``data_manifest_sha256``).

    Raises:
        ValueError: The two use a different selection metric or mode, or were trained on
            different processed datasets, so their values are not comparable.
    """
    if current is None:
        return True
    new, old = candidate["selection"], current["selection"]
    if (new["metric"], new["mode"]) != (old["metric"], old["mode"]):
        raise ValueError(
            f"Cannot compare selection metrics: candidate uses {new['metric']} ({new['mode']}), "
            f"the registry uses {old['metric']} ({old['mode']})."
        )
    if candidate["data_manifest_sha256"] != current["data_manifest_sha256"]:
        raise ValueError(
            "The registry's model was trained on a different processed dataset "
            f"({current['data_manifest_sha256'][:12]}... vs "
            f"{candidate['data_manifest_sha256'][:12]}...); its selection metric is not "
            "comparable. Promote to a new model repo instead."
        )
    if new["mode"] == "max":
        return new["value"] > old["value"]
    return new["value"] < old["value"]


def save_oracles(oracles: dict[str, Oracle], path: str | Path) -> None:
    """Save frozen oracles as ``{"columns": [...], "state_dicts": {column: state_dict}}``."""
    torch.save(
        {
            "columns": list(oracles),
            "state_dicts": {column: oracle.state_dict() for column, oracle in oracles.items()},
        },
        path,
    )


def load_oracles(path: str | Path, cfg: Any) -> dict[str, Oracle]:
    """Rebuild frozen oracles from :func:`save_oracles` output with ``cfg.model.oracle``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    oracles = {}
    for column in payload["columns"]:
        oracle = Oracle.from_config(cfg)
        oracle.load_state_dict(payload["state_dicts"][column])
        oracles[column] = oracle.freeze()
    return oracles


def _check_report(report: dict[str, Any], checkpoint: dict[str, Any], data_hash: str) -> None:
    meta = report.get("meta", {})
    if meta.get("checkpoint_epoch") != checkpoint.get("epoch"):
        raise ValueError(
            f"The evaluation report is for epoch {meta.get('checkpoint_epoch')}, but the "
            f"checkpoint is epoch {checkpoint.get('epoch')}: run `make eval` on this checkpoint."
        )
    report_hash = meta.get("provenance", {}).get("data_manifest_sha256")
    if report_hash != data_hash:
        raise ValueError("The evaluation report was computed on a different processed dataset.")


def bundle_metrics(
    checkpoint: dict[str, Any], report: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The bundle's ``metrics.json``: selection record, provenance and headline metrics.

    Raises:
        ValueError: No selection value in the checkpoint, or ``report`` belongs to a different
            checkpoint epoch or dataset.
    """
    extra = checkpoint.get("extra", {})
    data_hash = extra.get("data_manifest_sha256")
    if data_hash is None:
        raise ValueError(
            "Checkpoint has no data_manifest_sha256 provenance; retrain with train.py."
        )
    if report is not None:
        _check_report(report, checkpoint, data_hash)
    metrics = {
        "selection": selection_record(checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "data_manifest_sha256": data_hash,
        "raw_data_sha256": extra.get("raw_data_sha256"),
        "git_commit": extra.get("git_commit"),
        "package_version": extra.get("package_version"),
        "wandb_run_url": extra.get("wandb_run_url"),
    }
    if report is not None:
        metrics["report"] = report["metrics"]
    return metrics


def write_bundle(
    cfg: Any,
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    metrics: dict[str, Any],
    device: str = "cpu",
) -> Path:
    """Stage a serving bundle in ``out_dir`` (previous bundle files there are replaced).

    Oracles are fit on the real train split with ``eval.seed`` (the same recipe as the
    evaluation suite), so the demo's diagnostics match the reported Tier-3 setup.

    Args:
        cfg: Resolved config (paths, ``eval.seed``, ``registry.card``).
        checkpoint_path: The checkpoint to promote (normally ``best.pt``).
        out_dir: Staging directory.
        metrics: :func:`bundle_metrics` output.
        device: Device for fitting the oracles.

    Returns:
        ``out_dir``.

    Raises:
        ValueError: The processed data on disk is not the dataset the checkpoint was trained on.
    """
    processed_dir = Path(cfg.data.processed_dir)
    if hash_processed_dir(processed_dir) != metrics["data_manifest_sha256"]:
        raise ValueError(
            f"Processed data in {processed_dir} is not the dataset this checkpoint was trained "
            "on; the bundle would ship the wrong scaler."
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in BUNDLE_FILES:
        (out_dir / name).unlink(missing_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    train_cfg = Config(checkpoint["config"])
    shutil.copyfile(checkpoint_path, out_dir / CHECKPOINT_FILENAME)
    for name in (SCALER_FILENAME, MANIFEST_FILENAME):
        shutil.copyfile(processed_dir / name, out_dir / name)

    x_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    seed_everything(cfg.eval.seed)
    save_oracles(
        fit_oracles(x_train, y_train, train_cfg, device=device), out_dir / ORACLES_FILENAME
    )
    np.savez_compressed(
        out_dir / REFERENCE_FILENAME,
        bits=np.packbits(x_train > cfg.eval.binarize_threshold, axis=1),
        properties=np.load(processed_dir / "y_raw_train.npy"),
        columns=np.array(list(train_cfg.data.property_columns)),
        fp_dim=np.array(x_train.shape[1]),
    )
    (out_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    card = build_model_card(metrics, checkpoint["config"], cfg.registry.card)
    (out_dir / CARD_FILENAME).write_text(card, encoding="utf-8")
    logger.info("Staged serving bundle in %s", out_dir)
    return out_dir
