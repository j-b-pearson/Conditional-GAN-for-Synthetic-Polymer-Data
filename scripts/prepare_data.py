"""Build the processed dataset: raw polymer records -> fingerprints + scaled conditions.

Usage::

    python scripts/prepare_data.py --config configs/default.yaml   # == `make data`

Writes the ``data/processed/`` contract of DATA.md §3.6 (arrays, persisted scaler, split
indices, featurization manifest). Deterministic given the config's seed.
"""

from __future__ import annotations

import argparse
import json
import sys

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.utils.config import load_config
from cgan_polymer.utils.logging import get_logger
from cgan_polymer.utils.seed import seed_everything


def main(argv: list[str] | None = None) -> int:
    """Parse args, seed everything, and build the processed dataset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seed_everything(cfg.data.seed)
    logger = get_logger("cgan_polymer")

    manifest = build_processed(cfg)
    logger.info("Counts: %s", json.dumps(manifest["counts"]))
    logger.info("Processed data hash: %s", manifest["processed_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
