"""Build the static in-browser demo Space and (optionally) push it to Hugging Face Spaces.

Usage::

    python scripts/deploy_space.py --config configs/default.yaml --source local --dry-run
    python scripts/deploy_space.py --config configs/default.yaml        # pull model, push Space

Hugging Face hosts Docker and Gradio Spaces on its free hardware only for PRO accounts (HTTP
402 on 2026-11-10), but static Spaces are free. So the hosted demo is a static page that runs
the model in the browser (T6.3, MLOPS.md §5.5). This script

1. loads the serving bundle: it pulls ``registry.model_repo`` (``--source hub``, the default
   from ``app.source``) or uses ``--bundle-dir`` as is (``--source local``);
2. exports it with :func:`cgan_polymer.web_export.export_web` into ``web.out_dir``, which
   includes checking every ONNX file against PyTorch;
3. stages the Space in ``--staging`` (default ``web.staging_dir``): the page from ``web/``,
   the Space card from ``web/space/README.md`` and the exported assets. No data, checkpoints
   or secrets are included.

Without ``--dry-run`` it then uploads the staging folder as a **private** static Space (one
commit that also deletes files no longer staged). This is a publish step: in CI it runs only
behind the ``huggingface-space`` environment's manual approval
(``.github/workflows/deploy.yml``). Making the Space public stays manual. Auth is
``HF_TOKEN`` from the environment only. Preview a staged Space with ``python -m http.server
-d artifacts/space``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from cgan_polymer.registry.hf_hub import push_folder, resolve_repo
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger
from cgan_polymer.utils.provenance import git_commit
from cgan_polymer.utils.seed import seed_everything
from cgan_polymer.web_export import SOURCES, WEB_ASSETS, export_web, load_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent
PAGE_FILES = ("index.html", "main.js", "lib.js", "style.css")
SPACE_SDK = "static"


def _is_staging_dir(path: Path) -> bool:
    """True if ``path`` looks like a previous :func:`stage_space` output (safe to replace)."""
    card = path / "README.md"
    return (
        (path / "index.html").is_file()
        and card.is_file()
        and f"sdk: {SPACE_SDK}" in card.read_text(encoding="utf-8")
    )


def stage_space(staging: str | Path, assets: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """Copy the page, the Space card and the exported ``assets`` into ``staging``.

    Raises:
        FileExistsError: ``staging`` exists, is not empty, and is not a previous staging dir.
        FileNotFoundError: An exported asset is missing from ``assets``.
    """
    staging, assets = Path(staging), Path(assets)
    missing = [name for name in WEB_ASSETS if not (assets / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{assets} is missing exported assets {missing}.")
    if staging.exists() and any(staging.iterdir()):
        if not _is_staging_dir(staging):
            raise FileExistsError(f"{staging} is not empty and not a Space staging dir.")
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    web = repo_root / "web"
    for name in PAGE_FILES:
        shutil.copyfile(web / name, staging / name)
    shutil.copyfile(web / "space" / "README.md", staging / "README.md")
    for name in WEB_ASSETS:
        shutil.copyfile(assets / name, staging / name)
    return staging


def main(argv: list[str] | None = None, api: Any = None) -> int:
    """Load, export and stage the demo, and unless ``--dry-run`` push it as a static Space."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--repo", default=None, help="Space repo (overrides registry.space_repo).")
    parser.add_argument("--model-repo", default=None, help="Overrides registry.model_repo.")
    parser.add_argument("--source", choices=SOURCES, default=None, help="Overrides app.source.")
    parser.add_argument("--bundle-dir", default=None, help="Overrides app.bundle_dir.")
    parser.add_argument("--staging", default=None, help="Staging dir (default web.staging_dir).")
    parser.add_argument("--dry-run", action="store_true", help="Stage only; upload nothing.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    logger = get_logger("cgan_polymer")
    seed_everything(cfg.eval.seed)
    space_repo = None if args.dry_run else resolve_repo(cfg, "space", args.repo)
    source = args.source or cfg.app.source
    model_repo = args.model_repo or cfg.registry.get("model_repo")
    model, metrics = load_bundle(
        cfg,
        source=source,
        bundle_dir=args.bundle_dir or cfg.app.bundle_dir,
        repo=model_repo,
        api=api,
    )
    assets = export_web(
        model, cfg.web.out_dir, web_cfg=cfg.web, app_cfg=cfg.app, metrics=metrics,
        model_repo=model_repo,
    )  # fmt: skip
    staging = stage_space(args.staging or cfg.web.staging_dir, assets)
    if args.dry_run:
        logger.info("Dry run: Space staged in %s; nothing uploaded.", staging)
        return 0

    commit = (git_commit() or "unknown")[:12]
    url = push_folder(
        staging,
        space_repo,
        repo_type="space",
        private=cfg.registry.private,
        commit_message=f"Deploy static demo from {commit}",
        delete_patterns=["*"],
        space_sdk=SPACE_SDK,
        api=api,
    )
    logger.info("Deployed %s (%s), serving the model from %s.", space_repo, url, model_repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
