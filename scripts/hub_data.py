"""Push or pull the processed dataset to/from the Hugging Face Hub dataset repo.

Usage::

    python scripts/hub_data.py push --config configs/default.yaml   # after `make data`
    python scripts/hub_data.py pull --config configs/default.yaml   # e.g. on Kaggle

The repo is ``registry.dataset_repo`` (or ``--repo``). ``push`` checks the arrays against
their manifest first and creates the repo private if it does not exist. ``pull`` writes into
``data.processed_dir`` and refuses a snapshot whose arrays do not match its manifest. Auth is
``HF_TOKEN`` from the environment only (optional for pulling a public repo).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from cgan_polymer.registry.hf_hub import pull_dataset, push_dataset, resolve_repo
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger


def main(argv: list[str] | None = None, api: Any = None) -> int:
    """Parse args and push or pull the processed data."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("push", "pull"))
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--repo", default=None, help="Overrides registry.dataset_repo.")
    parser.add_argument(
        "--revision", default=None, help="Pull revision (default registry.revision)."
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    logger = get_logger("cgan_polymer")
    repo_id = resolve_repo(cfg, "dataset", args.repo)
    processed_dir = cfg.data.processed_dir
    if args.action == "push":
        url = push_dataset(processed_dir, repo_id, private=cfg.registry.private, api=api)
        logger.info("Dataset pushed: %s", url)
    else:
        revision = args.revision or cfg.registry.get("revision")
        manifest = pull_dataset(repo_id, processed_dir, revision=revision, api=api)
        logger.info("Dataset %s verified in %s", manifest["processed_sha256"][:12], processed_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
