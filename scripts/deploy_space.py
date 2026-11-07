"""Assemble the demo Space from this repo and (optionally) push it to Hugging Face Spaces.

Usage::

    python scripts/deploy_space.py --config configs/default.yaml --dry-run   # stage only
    python scripts/deploy_space.py --config configs/default.yaml \\
        --repo <owner>/<space> --model-repo <owner>/<model>

A Docker Space needs a ``Dockerfile`` and a ``README.md`` with Space front matter at its root.
This script stages exactly that in ``--staging`` (default ``artifacts/space``): the
``Dockerfile`` from ``app/Dockerfile``, the card from ``app/space/README.md``, plus
``pyproject.toml``, ``src/``, ``configs/`` and ``app/``. No data, weights or secrets are
included; the running Space pulls the model repo at start-up.

Without ``--dry-run`` it uploads the staging folder (creating the Space **private** if it does
not exist), sets the Space variable ``CGAN_MODEL_REPO`` to the model repo, and restarts the
Space so it serves the model repo's latest version. This is a publish step: in CI it runs only
behind the ``huggingface-space`` environment's manual approval (``.github/workflows/deploy.yml``).
Making the Space public, and giving it an ``HF_TOKEN`` secret for a private model repo, stay
manual. Auth is ``HF_TOKEN`` from the environment only.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from cgan_polymer.registry.hf_hub import hf_token, hub_api, push_folder, resolve_repo
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger
from cgan_polymer.utils.provenance import git_commit

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO_VARIABLE = "CGAN_MODEL_REPO"
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")


def _is_staging_dir(path: Path) -> bool:
    """True if ``path`` looks like a previous :func:`stage_space` output (safe to replace)."""
    card = path / "README.md"
    return (
        (path / "Dockerfile").is_file()
        and card.is_file()
        and "sdk: docker" in card.read_text(encoding="utf-8")
    )


def stage_space(staging: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """Copy the Space's files into ``staging`` (replacing a previous staging dir).

    Raises:
        FileExistsError: ``staging`` exists, is not empty, and is not a previous staging dir.
    """
    staging = Path(staging)
    if staging.exists() and any(staging.iterdir()):
        if not _is_staging_dir(staging):
            raise FileExistsError(f"{staging} is not empty and not a Space staging dir.")
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repo_root / "app" / "Dockerfile", staging / "Dockerfile")
    shutil.copyfile(repo_root / "app" / "space" / "README.md", staging / "README.md")
    shutil.copyfile(repo_root / "pyproject.toml", staging / "pyproject.toml")
    for name in ("src", "configs"):
        shutil.copytree(repo_root / name, staging / name, ignore=_IGNORE)
    shutil.copytree(
        repo_root / "app", staging / "app", ignore=shutil.ignore_patterns("space", "__pycache__")
    )
    return staging


def main(argv: list[str] | None = None, api: Any = None) -> int:
    """Stage the Space and, unless ``--dry-run``, push it, point it at the model and restart."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--repo", default=None, help="Space repo (overrides registry.space_repo).")
    parser.add_argument("--model-repo", default=None, help="Overrides registry.model_repo.")
    parser.add_argument("--staging", default="artifacts/space", help="Local staging directory.")
    parser.add_argument("--dry-run", action="store_true", help="Stage only; no network.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    logger = get_logger("cgan_polymer")
    staging = stage_space(args.staging)
    if args.dry_run:
        logger.info("Dry run: Space staged in %s; nothing uploaded.", staging)
        return 0

    token = hf_token(required=True)
    space_repo = resolve_repo(cfg, "space", args.repo)
    model_repo = resolve_repo(cfg, "model", args.model_repo)
    commit = (git_commit() or "unknown")[:12]
    url = push_folder(
        staging,
        space_repo,
        repo_type="space",
        private=cfg.registry.private,
        commit_message=f"Deploy demo from {commit}",
        space_sdk="docker",
        api=api,
    )
    client = hub_api(api)
    client.add_space_variable(space_repo, MODEL_REPO_VARIABLE, model_repo, token=token)
    client.restart_space(space_repo, token=token)
    logger.info("Deployed %s (%s), serving %s; restarting.", space_repo, url, model_repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
