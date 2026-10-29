"""Tests for the raw data loader (T1.2). The HF client is mocked; no network calls."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import cgan_polymer.data.download as download
from cgan_polymer.data.download import load_raw, normalize_attachment_tokens
from conftest import fixture_smiles


def test_load_raw_local_returns_canonical_columns(make_config) -> None:
    """Local source: columns renamed via column_map and restricted to smiles + properties."""
    cfg = make_config()

    frame = load_raw(cfg)

    assert list(frame.columns) == ["smiles", "Tg", "density"]
    assert len(frame) == len(fixture_smiles())
    assert frame["Tg"].dtype == "float64"
    assert list(frame.index) == list(range(len(frame)))  # raw row order preserved


def test_load_raw_normalizes_attachment_tokens(make_config) -> None:
    """[Ce]/[Th] placeholders become '*' dummy atoms; no placeholder survives."""
    frame = load_raw(make_config())

    assert frame["smiles"].str.count(r"\*").eq(2).all()
    assert not frame["smiles"].str.contains(r"\[Ce\]|\[Th\]").any()
    assert frame["smiles"].iloc[0] == "*CC*"


def test_normalize_attachment_tokens_unit() -> None:
    """Every listed token is replaced literally (no regex interpretation of brackets)."""
    out = normalize_attachment_tokens(pd.Series(["[Ce]CC(C)[Th]"]), ["[Ce]", "[Th]"])

    assert out.iloc[0] == "*CC(C)*"


def test_load_raw_huggingface_uses_pinned_revision(make_config, raw_csv: Path, monkeypatch) -> None:
    """HF source calls hf_hub_download with the configured repo/file/revision (mocked)."""
    calls = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        return str(raw_csv)

    monkeypatch.setattr(download, "hf_hub_download", fake_download)
    cfg = make_config({"data": {"raw_source": "huggingface"}})

    frame = load_raw(cfg)

    assert calls == {
        "repo_id": cfg.data.hf_dataset_repo,
        "filename": cfg.data.hf_filename,
        "repo_type": "dataset",
        "revision": cfg.data.hf_revision,
    }
    assert len(frame) == len(fixture_smiles())


def test_load_raw_missing_column_raises(make_config) -> None:
    """A configured column absent from the source fails loudly, naming the column."""
    cfg = make_config({"data": {"property_columns": ["Tg", "Mw"]}})  # source has no Mw

    with pytest.raises(KeyError, match="Mw"):
        load_raw(cfg)


def test_load_raw_missing_local_file_raises(make_config, tmp_path: Path) -> None:
    """A local source pointing at a missing file raises FileNotFoundError."""
    cfg = make_config({"data": {"raw_path": str(tmp_path / "nope.csv")}})

    with pytest.raises(FileNotFoundError):
        load_raw(cfg)


def test_load_raw_unknown_source_raises(make_config) -> None:
    """An unsupported raw_source is rejected."""
    with pytest.raises(ValueError, match="raw_source"):
        load_raw(make_config({"data": {"raw_source": "ftp"}}))
