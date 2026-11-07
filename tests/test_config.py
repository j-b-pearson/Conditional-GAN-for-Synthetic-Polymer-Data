"""Tests for the YAML config loader (T0.2).

Covers the required ``model.cond_dim == len(data.property_columns)`` assertion, plus
attribute access, ``defaults:`` composition, round-trip to dict, and error handling.
All filesystem-only; no network.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cgan_polymer.utils.config import Config, apply_overrides, load_config

# Repo root -> configs/ ships the real, composed config used by the pipeline.
_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _write(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def _valid_sections() -> dict[str, dict]:
    """A minimal, internally-consistent set of data/model/train sections."""
    return {
        "data": {"property_columns": ["Tg", "Mw"], "smiles_column": "smiles"},
        "model": {"z_dim": 128, "cond_dim": 2, "fingerprint_dim": 2048},
        "train": {"epochs": 50, "optimizer": {"betas": [0.0, 0.9]}},
    }


def test_flat_file_attribute_access(tmp_path: Path) -> None:
    """A flat file with inline sections loads and supports nested attribute access."""
    flat = tmp_path / "flat.yaml"
    _write(flat, _valid_sections())

    cfg = load_config(flat)

    assert cfg.model.z_dim == 128
    assert cfg.data.property_columns == ["Tg", "Mw"]
    # Arbitrary-depth access through a nested mapping.
    assert cfg.train.optimizer.betas == [0.0, 0.9]


def test_defaults_composition_matches_flat(tmp_path: Path) -> None:
    """A ``defaults:`` list merges sibling files into the same result as a flat file."""
    sections = _valid_sections()
    for name, body in sections.items():
        _write(tmp_path / f"{name}.yaml", {name: body})
    composed = tmp_path / "default.yaml"
    _write(composed, {"defaults": ["data", "model", "train"]})

    cfg = load_config(composed)

    assert cfg.model.cond_dim == 2
    assert cfg.data.smiles_column == "smiles"
    assert cfg.train.epochs == 50


def test_defaults_entry_dict_form(tmp_path: Path) -> None:
    """Hydra's list-of-dicts ``defaults`` form (``{data: null}``) is supported."""
    sections = _valid_sections()
    for name, body in sections.items():
        _write(tmp_path / f"{name}.yaml", {name: body})
    composed = tmp_path / "default.yaml"
    # Emit ``- data:`` style entries (parsed as {"data": None}).
    composed.write_text("defaults:\n  - data:\n  - model:\n  - train:\n", encoding="utf-8")

    cfg = load_config(composed)

    assert cfg.model.fingerprint_dim == 2048


def test_cond_dim_mismatch_raises(tmp_path: Path) -> None:
    """The core invariant: cond_dim must equal len(property_columns)."""
    sections = _valid_sections()
    sections["model"]["cond_dim"] = 3  # but property_columns has length 2
    flat = tmp_path / "flat.yaml"
    _write(flat, sections)

    with pytest.raises(ValueError, match="cond_dim"):
        load_config(flat)


def test_missing_section_raises(tmp_path: Path) -> None:
    """A config missing a required top-level section fails loudly."""
    sections = _valid_sections()
    del sections["train"]
    flat = tmp_path / "flat.yaml"
    _write(flat, sections)

    with pytest.raises(ValueError, match="train"):
        load_config(flat)


def test_missing_sibling_raises(tmp_path: Path) -> None:
    """A ``defaults`` entry pointing at a non-existent sibling raises FileNotFoundError."""
    composed = tmp_path / "default.yaml"
    _write(composed, {"defaults": ["data", "model", "train"]})  # no sibling files written

    with pytest.raises(FileNotFoundError):
        load_config(composed)


def test_missing_file_raises(tmp_path: Path) -> None:
    """Loading a path that does not exist raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_to_dict_round_trip(tmp_path: Path) -> None:
    """``to_dict`` recovers the exact merged mapping (lossless round-trip)."""
    sections = _valid_sections()
    flat = tmp_path / "flat.yaml"
    _write(flat, sections)

    cfg = load_config(flat)
    round_tripped = cfg.to_dict()

    assert round_tripped == sections
    # Nested structures are plain dicts/lists again, not Config objects.
    assert isinstance(round_tripped["train"], dict)
    assert isinstance(round_tripped["train"]["optimizer"]["betas"], list)


def test_config_is_read_only(tmp_path: Path) -> None:
    """Config rejects mutation to keep the YAML the single source of truth."""
    flat = tmp_path / "flat.yaml"
    _write(flat, _valid_sections())
    cfg = load_config(flat)

    with pytest.raises(AttributeError):
        cfg.model.z_dim = 999


def test_unknown_key_raises_clear_error(tmp_path: Path) -> None:
    """Accessing a missing key names the key in the error."""
    flat = tmp_path / "flat.yaml"
    _write(flat, _valid_sections())
    cfg = load_config(flat)

    with pytest.raises(AttributeError, match="nonexistent"):
        _ = cfg.data.nonexistent


def test_shipped_default_config_loads_and_validates() -> None:
    """The real configs/default.yaml composes and satisfies the cond_dim invariant."""
    cfg = load_config(_CONFIGS_DIR / "default.yaml")

    assert isinstance(cfg, Config)
    assert cfg.model.cond_dim == len(cfg.data.property_columns)
    assert cfg.data.fingerprint.n_bits == cfg.model.fingerprint_dim
    assert cfg.train.n_critic == 5


def test_merge_config_deep_merges_without_mutating_the_base() -> None:
    from cgan_polymer.utils.config import merge_config

    base = Config({"n_seeds": 5, "regressor": {"name": "rf", "params": {"n_estimators": 300}}})

    merged = merge_config(base, {"n_seeds": 2, "regressor": {"params": {"n_estimators": 100}}})

    assert merged.n_seeds == 2
    assert merged.regressor.name == "rf"  # untouched keys survive
    assert merged.regressor.params.n_estimators == 100
    assert base.regressor.params.n_estimators == 300


def test_apply_overrides_parses_yaml_values_and_leaves_the_original_alone() -> None:
    cfg = load_config(_CONFIGS_DIR / "default.yaml")

    out = apply_overrides(cfg, ["train.seed=3", "registry.model_repo=o/m", "train.amp=false"])

    assert (out.train.seed, out.registry.model_repo, out.train.amp) == (3, "o/m", False)
    assert cfg.train.seed == 42
    assert apply_overrides(cfg, []) is cfg


@pytest.mark.parametrize(
    ("override", "match"),
    [("train.sede=3", "Unknown config key"), ("train.seed", "section.key=value"),
     ("model.cond_dim=3", "cond_dim"), ("train.seed.x=1", "Unknown config key")],
)  # fmt: skip
def test_apply_overrides_rejects_typos_and_invalid_configs(override: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        apply_overrides(load_config(_CONFIGS_DIR / "default.yaml"), [override])
