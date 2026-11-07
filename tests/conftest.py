"""Shared fixtures: a tiny synthetic raw table in the real source's format, and configs.

The raw fixture mimics ``HT_MD_polymer_properties.csv`` (long source column names,
``[Ce]``/``[Th]`` attachment placeholders) so the column map and token normalization are
exercised, but it is generated locally: unit tests never touch the network.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

from cgan_polymer.utils.config import Config, load_config

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
SCRIPTS_DIR = CONFIGS_DIR.parent / "scripts"


def load_script(name: str) -> ModuleType:
    """Import ``scripts/<name>.py`` as a module (scripts are not part of the package)."""
    spec = importlib.util.spec_from_file_location(f"{name}_script", SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RAW_SMILES = "SMILES (Atoms Ce and Th are placeholders for head and tail information, respectively)"
RAW_TG = "Experiment Tg (K)"
RAW_DENSITY = "Calculated density at 300K (g/cc)"

_SUBSTITUENTS = [
    "", "C", "CC", "CCC", "CCCC", "c1ccccc1", "Cl", "F", "O", "OC",
    "C(=O)OC", "C#N", "C(=O)O", "OC(=O)C", "N", "CO", "c1ccc(C)cc1", "C(C)(C)C", "Br", "OCC",
]  # fmt: skip
_BACKBONES = ["[Ce]CC({s})[Th]", "[Ce]C(C)C({s})[Th]", "[Ce]CCC({s})[Th]"]


def fixture_smiles() -> list[str]:
    """60 distinct, valid repeat-unit SMILES with ``[Ce]``/``[Th]`` placeholders."""
    smiles = []
    for backbone in _BACKBONES:
        for sub in _SUBSTITUENTS:
            smiles.append(backbone.format(s=sub).replace("()", ""))
    return smiles


def write_raw_csv(path: Path, extra_rows: list[dict[str, Any]] | None = None) -> Path:
    """Write the fixture raw CSV (plus optional extra rows, e.g. invalid SMILES)."""
    rows = [
        {
            "sl_num": i + 1,
            RAW_SMILES: smi,
            RAW_TG: 200.0 + 5.0 * i,
            RAW_DENSITY: 0.9 + 0.01 * (i % 13),
            "Unused column": "ignored",
        }
        for i, smi in enumerate(fixture_smiles())
    ]
    rows += extra_rows or []
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# Shrinks the model and run so trainer/entrypoint tests finish in seconds on CPU.
TINY_TRAINING: dict[str, Any] = {
    "data": {"fingerprint": {"n_bits": 64}},
    "model": {
        "z_dim": 8,
        "fingerprint_dim": 64,
        "generator": {"hidden_dims": [16, 32]},
        "discriminator": {"hidden_dims": [32, 16]},
        "oracle": {"hidden_dims": [16], "fit": {"epochs": 5, "batch_size": 16}},
    },
    "train": {
        "epochs": 2,
        "batch_size": 8,
        "n_critic": 2,
        "log": {"log_every_steps": 1, "sample_every_epochs": 1, "eval_every_epochs": 1},
    },
    "eval": {
        "distribution": {"frechet_pca_dim": 8},
        "conditioning": {"n_bins": 4, "samples_per_bin": 8},
        "visualize": {"method": "tsne", "tsne": {"perplexity": 5}},  # UMAP is slow to import
        "downstream": {"n_seeds": 2, "regressor": {"params": {"n_estimators": 5, "n_jobs": 1}}},
        "selection": {"downstream": {"n_seeds": 1, "regressor": {"params": {"n_estimators": 3}}}},
    },
}


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


@pytest.fixture(autouse=True)
def _isolate_package_logger():
    """Undo entrypoints' ``get_logger("cgan_polymer")`` after each test.

    That call gives the package logger its own handler and ``propagate=False``, which would
    hide later tests' library log records from ``caplog`` (it listens on the root logger).
    """
    package_logger = logging.getLogger("cgan_polymer")
    handlers, propagate, level = (
        list(package_logger.handlers),
        package_logger.propagate,
        package_logger.level,
    )
    yield
    package_logger.handlers[:] = handlers
    package_logger.propagate = propagate
    package_logger.setLevel(level)


@pytest.fixture
def raw_csv(tmp_path: Path) -> Path:
    """Path to the fixture raw CSV (60 valid rows)."""
    return write_raw_csv(tmp_path / "raw.csv")


@pytest.fixture
def make_config(tmp_path: Path, raw_csv: Path) -> Callable[..., Config]:
    """Factory: the shipped config, pointed at the local fixture, with deep overrides.

    Defaults to ``raw_source: local``, a tmp ``processed_dir``, a tmp checkpoint dir,
    5 stratification bins (60 rows), and a small batch size.
    """

    def _make(overrides: dict[str, Any] | None = None) -> Config:
        cfg = load_config(CONFIGS_DIR / "default.yaml").to_dict()
        _deep_update(
            cfg,
            {
                "data": {
                    "raw_source": "local",
                    "raw_path": str(raw_csv),
                    "processed_dir": str(tmp_path / "processed"),
                    "splits": {"stratify_bins": 5},
                },
                "train": {
                    "batch_size": 8,
                    "checkpoint": {"dir": str(tmp_path / "checkpoints")},
                },
            },
        )
        _deep_update(cfg, overrides or {})
        path = tmp_path / "test_config.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return load_config(path)

    return _make


@pytest.fixture
def trained_run(make_config, tmp_path: Path) -> tuple[Path, Path, Config]:
    """(config path, best.pt path, config) after a tiny CPU run of ``scripts/train.py``."""
    from cgan_polymer.data.preprocess import build_processed

    cfg = make_config(copy.deepcopy(TINY_TRAINING))
    build_processed(cfg)
    config_path = tmp_path / "test_config.yaml"
    wandb = MagicMock()
    wandb.init.return_value.url = "https://wandb.ai/entity/cgan-polymer/runs/train123"
    load_script("train").main(
        ["--config", str(config_path), "--device", "cpu", "--wandb-mode", "disabled"],
        wandb_module=wandb,
    )
    return config_path, Path(cfg.train.checkpoint.dir) / "best.pt", cfg


@pytest.fixture
def bundle_dir(trained_run) -> Path:
    """A serving bundle staged offline from the tiny run (``push_model.py --dry-run``)."""
    config_path, best, _ = trained_run
    out = best.parent / "bundle"
    load_script("push_model").main(
        ["--config", str(config_path), "--checkpoint", str(best), "--device", "cpu",
         "--dry-run", "--set", f"registry.bundle_dir={out.as_posix()}"]
    )  # fmt: skip
    return out
