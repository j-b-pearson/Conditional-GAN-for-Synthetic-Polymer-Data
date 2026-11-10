"""Export a serving bundle as the model assets of the static in-browser demo (T6.3).

Usage::

    python scripts/export_web.py --config configs/default.yaml                # pull model repo
    python scripts/export_web.py --config configs/default.yaml --source local \\
        --bundle-dir artifacts/bundle                                        # a staged bundle

Writes ``generator.onnx``, ``oracles.onnx``, ``meta.json``, ``reference_bits.bin`` and
``projection.bin`` to ``--out`` (default ``web.out_dir``); see
:mod:`cgan_polymer.web_export`. Each ONNX file is checked against PyTorch first. To preview
the whole page locally, use ``python scripts/deploy_space.py --dry-run``, which also stages
``web/`` next to the assets, then serve that folder (``python -m http.server -d
artifacts/space``).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger
from cgan_polymer.utils.seed import seed_everything
from cgan_polymer.web_export import SOURCES, export_web, load_bundle


def main(argv: list[str] | None = None, api: Any = None) -> int:
    """Parse args, load the bundle, and export the web assets; returns 0 on success."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    parser.add_argument("--source", choices=SOURCES, default=None, help="Overrides app.source.")
    parser.add_argument("--bundle-dir", default=None, help="Overrides app.bundle_dir.")
    parser.add_argument("--repo", default=None, help="Model repo (overrides registry.model_repo).")
    parser.add_argument("--out", default=None, help="Output directory (default web.out_dir).")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    logger = get_logger("cgan_polymer")
    seed_everything(cfg.eval.seed)
    model, metrics = load_bundle(
        cfg,
        source=args.source or cfg.app.source,
        bundle_dir=args.bundle_dir or cfg.app.bundle_dir,
        repo=args.repo,
        api=api,
    )
    out = export_web(
        model,
        args.out or cfg.web.out_dir,
        web_cfg=cfg.web,
        app_cfg=cfg.app,
        metrics=metrics,
        model_repo=args.repo or cfg.registry.get("model_repo"),
    )
    logger.info("Web demo assets ready in %s.", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
