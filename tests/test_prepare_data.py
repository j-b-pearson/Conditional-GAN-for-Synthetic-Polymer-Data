"""Tests for the ``scripts/prepare_data.py`` entrypoint (T1.6). Local fixture, no network."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from cgan_polymer.data.preprocess import MANIFEST_FILENAME

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prepare_data.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("prepare_data", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_data_writes_processed_contract(make_config, tmp_path: Path) -> None:
    """Running the entrypoint on a config writes the processed artifacts and exits 0."""
    cfg = make_config()
    config_path = tmp_path / "test_config.yaml"  # written by the make_config fixture

    exit_code = _load_script().main(["--config", str(config_path)])

    out = Path(cfg.data.processed_dir)
    assert exit_code == 0
    assert (out / MANIFEST_FILENAME).is_file()
    assert (out / "X_train.npy").is_file()
