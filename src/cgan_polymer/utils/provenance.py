"""Run provenance: which data, code, and package version produced a run.

Logged to W&B by the training and evaluation entrypoints and stored in checkpoints, so every
result can be traced to the exact processed dataset (manifest hash) and git commit.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cgan_polymer
from cgan_polymer.data.preprocess import MANIFEST_FILENAME


def git_commit() -> str | None:
    """Current git commit of the checkout this package lives in, or None outside git."""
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
        "git_commit": git_commit(),
        "package_version": cgan_polymer.__version__,
    }
