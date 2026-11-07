"""Sample synthetic fingerprints for a target property and save them.

Usage::

    python scripts/generate.py --config configs/default.yaml --n 1000 --target Tg=400
    python scripts/generate.py --config configs/default.yaml --bundle artifacts/bundle \\
        --target Tg=400 --target density=1.1

Loads the generator from ``--checkpoint`` (default ``<train.checkpoint.dir>/best.pt``, paired
with the processed data and persisted scaler it was trained on) or from a serving ``--bundle``
(which adds oracle-recovered properties). Targets are in real units; a property left out is
set to its training median, and values outside the training range are refused unless
``--allow-extrapolation``. Writes ``<generate.out_dir>/generated_<targets>_n<N>_s<seed>.npz``
with the continuous fingerprints ``[N, fp_dim]`` (what downstream models should consume), the
bit-packed binarized fingerprints, the requested targets and, from a bundle, the recovered
properties.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cgan_polymer.inference import ServingModel, resolve_device
from cgan_polymer.utils.config import apply_overrides, load_config
from cgan_polymer.utils.logging import get_logger
from cgan_polymer.utils.seed import seed_everything


def parse_targets(items: list[str]) -> dict[str, float]:
    """Parse ``["Tg=400", "density=1.1"]`` into ``{"Tg": 400.0, "density": 1.1}``.

    Raises:
        ValueError: An item is not ``COLUMN=NUMBER`` or a column is repeated.
    """
    targets: dict[str, float] = {}
    for item in items:
        column, sep, value = item.partition("=")
        if not sep or not column.strip():
            raise ValueError(f"Target must look like 'COLUMN=VALUE', got '{item}'.")
        if column.strip() in targets:
            raise ValueError(f"Target '{column.strip()}' given twice.")
        targets[column.strip()] = float(value)
    return targets


def main(argv: list[str] | None = None) -> int:
    """Parse args, generate, and write the ``.npz``; returns 0 on success."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the top-level YAML config.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", default=None, help="Local checkpoint (default best.pt).")
    source.add_argument("--bundle", default=None, help="Serving bundle directory instead.")
    parser.add_argument("--target", action="append", default=[], metavar="COLUMN=VALUE")
    parser.add_argument("--n", type=int, default=None, help="Count (default generate.default_n).")
    parser.add_argument(
        "--seed", type=int, default=None, help="Noise seed (default generate.seed)."
    )
    parser.add_argument("--allow-extrapolation", action="store_true")
    parser.add_argument("--out", default=None, help="Output directory (default generate.out_dir).")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.overrides)
    gen_cfg = cfg.generate
    seed = gen_cfg.seed if args.seed is None else args.seed
    n = gen_cfg.default_n if args.n is None else args.n
    seed_everything(seed)
    logger = get_logger("cgan_polymer")
    device = resolve_device(args.device)

    if args.bundle:
        model = ServingModel.from_bundle(args.bundle, device=device)
    else:
        checkpoint = args.checkpoint or Path(cfg.train.checkpoint.dir) / "best.pt"
        model = ServingModel.from_checkpoint(cfg, checkpoint, device=device)
    result = model.generate(
        parse_targets(args.target), n, seed=seed, allow_extrapolation=args.allow_extrapolation
    )

    out_dir = Path(args.out or gen_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = "_".join(f"{c}{v:g}" for c, v in zip(result.columns, result.requested))
    path = out_dir / f"generated_{label}_n{n}_s{seed}.npz"
    arrays = {
        "fingerprints": result.fingerprints.astype(np.float32),
        "bits_packed": np.packbits(result.bits, axis=1),
        "requested": result.requested,
        "columns": np.array(result.columns),
    }
    if result.recovered is not None:
        arrays["recovered"] = result.recovered
    np.savez_compressed(path, **arrays)
    logger.info(
        "Generated %d fingerprints for %s -> %s",
        n,
        dict(zip(result.columns, result.requested.tolist())),
        path,
    )
    logger.info("Summary: %s", json.dumps({k: float(v) for k, v in result.summary.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
