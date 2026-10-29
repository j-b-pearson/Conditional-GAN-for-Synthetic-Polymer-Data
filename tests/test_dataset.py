"""Tests for the torch dataset and loaders (T1.5, CLAUDE.md §6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cgan_polymer.data.dataset import PolymerFPDataset, make_loaders
from cgan_polymer.data.preprocess import SCALER_FILENAME, build_processed, load_scaler


@pytest.fixture
def built_config(make_config):
    """A config whose processed_dir has been populated from the fixture raw data."""
    cfg = make_config()
    build_processed(cfg)
    return cfg


def test_dataset_yields_float32_pairs_of_right_shape(built_config) -> None:
    """Items are (fingerprint [fp_dim], condition [d_c]) float32 tensors."""
    dataset = PolymerFPDataset.from_processed(built_config.data.processed_dir, "train")

    fingerprint, condition = dataset[0]

    assert fingerprint.dtype == torch.float32 and condition.dtype == torch.float32
    assert fingerprint.shape == (built_config.model.fingerprint_dim,)
    assert condition.shape == (built_config.model.cond_dim,)


def test_make_loaders_batches(built_config) -> None:
    """Train batches are full [B, fp_dim] / [B, d_c]; val/test keep every row."""
    train, val, test = make_loaders(built_config)
    batch_size = built_config.train.batch_size

    fingerprints, conditions = next(iter(train))

    assert fingerprints.shape == (batch_size, built_config.model.fingerprint_dim)
    assert conditions.shape == (batch_size, built_config.model.cond_dim)
    assert all(len(fp) == batch_size for fp, _ in train)  # drop_last: no partial batch
    assert sum(len(fp) for fp, _ in val) == len(val.dataset)
    assert sum(len(fp) for fp, _ in test) == len(test.dataset)


def test_train_shuffle_is_seeded(built_config) -> None:
    """Two loaders from the same config yield the same first batch."""
    first = next(iter(make_loaders(built_config)[0]))[1]
    second = next(iter(make_loaders(built_config)[0]))[1]

    assert torch.equal(first, second)


def test_scaler_round_trip(built_config) -> None:
    """inverse_transform(transform(x)) == x for the persisted scaler (real units)."""
    out = Path(built_config.data.processed_dir)
    scaler = load_scaler(out / SCALER_FILENAME, list(built_config.data.property_columns))
    x = np.load(out / "y_raw_test.npy")

    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(x)), x, rtol=1e-10)


def test_scaled_conditions_match_persisted_scaler(built_config) -> None:
    """The y the loader serves is exactly the persisted scaler applied to y_raw."""
    out = Path(built_config.data.processed_dir)
    scaler = load_scaler(out / SCALER_FILENAME, list(built_config.data.property_columns))
    dataset = PolymerFPDataset.from_processed(out, "val")

    expected = scaler.transform(np.load(out / "y_raw_val.npy")).astype(np.float32)
    np.testing.assert_allclose(dataset.y.numpy(), expected, rtol=1e-6)


def test_batch_size_larger_than_train_set_raises(make_config) -> None:
    """drop_last with batch_size > n_train would yield nothing, so it fails loudly."""
    cfg = make_config({"train": {"batch_size": 1000}})
    build_processed(cfg)

    with pytest.raises(ValueError, match="batch_size"):
        make_loaders(cfg)


def test_mismatched_fingerprint_dim_raises(make_config) -> None:
    """Processed data built with a different width than the model expects is refused."""
    cfg = make_config({"model": {"fingerprint_dim": 1024}})  # data still has 2048 bits
    build_processed(cfg)

    with pytest.raises(ValueError, match="fingerprint_dim"):
        make_loaders(cfg)


def test_stale_processed_properties_raise(make_config) -> None:
    """Processed data built for other property columns is refused."""
    build_processed(make_config())
    stale = make_config({"data": {"property_columns": ["density", "Tg"]}})

    with pytest.raises(ValueError, match="Re-run `make data`"):
        make_loaders(stale)


def test_dataset_rejects_misaligned_arrays() -> None:
    """X and y with different row counts are rejected."""
    with pytest.raises(ValueError, match="rows"):
        PolymerFPDataset(np.zeros((4, 8)), np.zeros((3, 2)))
