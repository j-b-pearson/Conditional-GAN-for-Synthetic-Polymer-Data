"""Tests for preprocessing: cleaning, splits, train-only scaler, manifest (T1.4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from cgan_polymer.data.preprocess import (
    MANIFEST_FILENAME,
    SCALER_FILENAME,
    SPLIT_INDICES_FILENAME,
    build_processed,
    load_scaler,
    save_scaler,
)
from conftest import RAW_DENSITY, RAW_SMILES, RAW_TG, fixture_smiles, write_raw_csv

N_FIXTURE = len(fixture_smiles())
ARTIFACTS = [
    *(
        f"{prefix}_{split}.npy"
        for prefix in ("X", "y", "y_raw")
        for split in ("train", "val", "test")
    ),
    SCALER_FILENAME,
    SPLIT_INDICES_FILENAME,
    MANIFEST_FILENAME,
]


def _load(out: Path, name: str) -> np.ndarray:
    return np.load(out / f"{name}.npy")


def _bad_row(smiles: str, tg: float = 300.0) -> dict:
    return {RAW_SMILES: smiles, RAW_TG: tg, RAW_DENSITY: 1.0}


def test_build_processed_writes_full_contract(make_config) -> None:
    """All DATA.md §3.6 artifacts are written with the right shapes and dtypes."""
    cfg = make_config()
    out = Path(cfg.data.processed_dir)

    build_processed(cfg)

    assert sorted(p.name for p in out.iterdir()) == sorted(ARTIFACTS)
    n_total = 0
    for split in ("train", "val", "test"):
        X, y, y_raw = (_load(out, f"{p}_{split}") for p in ("X", "y", "y_raw"))
        assert X.dtype == np.float32 and X.shape[1] == cfg.data.fingerprint.n_bits
        assert y.dtype == np.float32 and y.shape == (len(X), cfg.model.cond_dim)
        assert y_raw.shape == y.shape
        n_total += len(X)
    assert n_total == N_FIXTURE


def test_splits_are_disjoint_cover_all_rows_and_match_fractions(make_config) -> None:
    """Split indices are disjoint, cover every cleaned row, and follow 80/10/10."""
    cfg = make_config()
    build_processed(cfg)

    splits = json.loads((Path(cfg.data.processed_dir) / SPLIT_INDICES_FILENAME).read_text())
    ids = [set(splits[name]) for name in ("train", "val", "test")]

    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert set().union(*ids) == set(range(N_FIXTURE))
    assert [len(s) for s in ids] == [48, 6, 6]


def test_every_split_spans_the_stratified_property_range(make_config) -> None:
    """Stratifying on Tg bins puts low- and high-Tg rows in every split."""
    cfg = make_config()
    build_processed(cfg)
    out = Path(cfg.data.processed_dir)
    tg_all = np.concatenate([_load(out, f"y_raw_{s}")[:, 0] for s in ("train", "val", "test")])
    low, high = np.quantile(tg_all, [0.2, 0.8])

    for split in ("train", "val", "test"):
        tg = _load(out, f"y_raw_{split}")[:, 0]
        assert tg.min() <= low and tg.max() >= high


def test_scaler_is_fit_on_train_only(make_config) -> None:
    """Train conditions span exactly [-1, 1]; the scaler's range is the train range."""
    cfg = make_config()
    build_processed(cfg)
    out = Path(cfg.data.processed_dir)
    scaler = load_scaler(out / SCALER_FILENAME, list(cfg.data.property_columns))

    y_train, y_raw_train = _load(out, "y_train"), _load(out, "y_raw_train")
    np.testing.assert_allclose(y_train.min(axis=0), -1.0, atol=1e-6)
    np.testing.assert_allclose(y_train.max(axis=0), 1.0, atol=1e-6)
    np.testing.assert_allclose(scaler.data_min_, y_raw_train.min(axis=0))
    np.testing.assert_allclose(scaler.data_max_, y_raw_train.max(axis=0))
    # val/test use the same transform (not re-fit), so they invert back to real units.
    np.testing.assert_allclose(
        scaler.inverse_transform(_load(out, "y_val")), _load(out, "y_raw_val"), rtol=1e-5
    )


def test_rerun_is_byte_identical(make_config, tmp_path: Path) -> None:
    """Two builds with the same config and seed produce identical files."""
    first = make_config({"data": {"processed_dir": str(tmp_path / "a")}})
    second = make_config({"data": {"processed_dir": str(tmp_path / "b")}})

    build_processed(first)
    build_processed(second)

    for name in ARTIFACTS:
        if name == SCALER_FILENAME:
            continue  # pickles are not guaranteed byte-stable; compared by value below
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    cols = list(first.data.property_columns)
    a = load_scaler(tmp_path / "a" / SCALER_FILENAME, cols)
    b = load_scaler(tmp_path / "b" / SCALER_FILENAME, cols)
    np.testing.assert_array_equal(a.data_min_, b.data_min_)
    np.testing.assert_array_equal(a.data_max_, b.data_max_)


def test_duplicate_smiles_rows_are_all_dropped_and_counted(make_config, tmp_path: Path) -> None:
    """A SMILES appearing twice with conflicting labels drops both copies."""
    duplicate = _bad_row(fixture_smiles()[0], tg=999.0)
    raw = write_raw_csv(tmp_path / "dup.csv", extra_rows=[duplicate])
    cfg = make_config({"data": {"raw_path": str(raw)}})

    manifest = build_processed(cfg)

    assert manifest["counts"]["raw"] == N_FIXTURE + 1
    assert manifest["counts"]["duplicate_smiles_rows"] == 2
    assert manifest["counts"]["final"] == N_FIXTURE - 1


def test_invalid_smiles_dropped_and_counted_below_threshold(make_config, tmp_path: Path) -> None:
    """Invalid SMILES under max_invalid_frac are dropped (not zero-filled) and counted."""
    bad = [_bad_row(s) for s in ("C1CC", "not_a_smiles", "c1cccc1")]  # 3 / 63 < 0.05
    cfg = make_config({"data": {"raw_path": str(write_raw_csv(tmp_path / "bad.csv", bad))}})

    manifest = build_processed(cfg)

    assert manifest["counts"]["invalid_smiles"] == 3
    assert manifest["counts"]["final"] == N_FIXTURE
    out = Path(cfg.data.processed_dir)
    for split in ("train", "val", "test"):
        assert (_load(out, f"X_{split}").sum(axis=1) > 0).all()  # no zero-filled rows


def test_invalid_fraction_above_threshold_aborts(make_config, tmp_path: Path) -> None:
    """Too many invalid SMILES abort the run loudly (signals a source/format problem)."""
    bad = [_bad_row(f"C1CC{'C' * i}") for i in range(4)]  # 4 / 64 > 0.05
    cfg = make_config({"data": {"raw_path": str(write_raw_csv(tmp_path / "bad.csv", bad))}})

    with pytest.raises(ValueError, match="max_invalid_frac"):
        build_processed(cfg)


def test_blank_smiles_are_counted_as_missing_not_invalid(make_config, tmp_path: Path) -> None:
    """An empty SMILES cell is a missing value; it must not become the text "nan"."""
    blank = [_bad_row(""), {RAW_SMILES: None, RAW_TG: 310.0, RAW_DENSITY: 1.1}]
    cfg = make_config({"data": {"raw_path": str(write_raw_csv(tmp_path / "blank.csv", blank))}})

    manifest = build_processed(cfg)

    counts = manifest["counts"]
    assert counts["missing_values"] == 2
    assert counts["invalid_smiles"] == 0
    assert counts["duplicate_smiles_rows"] == 0
    assert counts["final"] == N_FIXTURE


def test_manifest_records_policy_source_and_hashes(make_config) -> None:
    """The manifest makes the dataset self-describing (DATA.md §3.6)."""
    cfg = make_config()

    manifest = build_processed(cfg)

    assert manifest["attachment_policy"] == "as_is"
    assert manifest["attachment_tokens"] == ["[Ce]", "[Th]"]
    assert manifest["fingerprint"]["n_bits"] == cfg.data.fingerprint.n_bits
    assert manifest["source"] == {"raw_source": "local", "raw_path": cfg.data.raw_path}
    assert len(manifest["raw_sha256"]) == 64 and len(manifest["processed_sha256"]) == 64
    assert manifest["scaler"] == {"kind": "minmax", "fit_on": "train", "feature_range": [-1, 1]}


def test_load_scaler_rejects_mismatched_columns(make_config) -> None:
    """A scaler fit on other property columns is refused, never silently reused."""
    cfg = make_config()
    build_processed(cfg)
    path = Path(cfg.data.processed_dir) / SCALER_FILENAME

    with pytest.raises(ValueError, match="Scaler mismatch"):
        load_scaler(path, ["density", "Tg"])
    with pytest.raises(FileNotFoundError):
        load_scaler(path.with_name("missing.json"), ["Tg", "density"])


@pytest.mark.parametrize(
    "scaler",
    [MinMaxScaler((-1, 1)), StandardScaler(), StandardScaler(with_std=False)],
    ids=["minmax", "standard", "standard_no_std"],
)
def test_scaler_is_saved_as_json_and_reloads_bit_identical(scaler, tmp_path: Path) -> None:
    """The scaler file is plain JSON (no pickle) and its transform survives exactly."""
    x = np.random.default_rng(0).uniform([100, 0.8], [700, 2.0], (40, 2))
    scaler.fit(x)
    path = tmp_path / SCALER_FILENAME
    save_scaler(scaler, path, ["Tg", "density"])

    assert json.loads(path.read_text(encoding="utf-8"))["property_columns"] == ["Tg", "density"]
    back = load_scaler(path, ["Tg", "density"])
    new = np.random.default_rng(1).uniform([100, 0.8], [700, 2.0], (10, 2))
    np.testing.assert_array_equal(back.transform(new), scaler.transform(new))
    np.testing.assert_array_equal(back.inverse_transform(new), scaler.inverse_transform(new))


def test_load_scaler_refuses_unknown_kinds(tmp_path: Path) -> None:
    path = tmp_path / SCALER_FILENAME
    path.write_text(json.dumps({"kind": "pickle", "property_columns": ["Tg"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown scaler kind"):
        load_scaler(path, ["Tg"])
