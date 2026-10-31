"""Torch dataset and loaders over the processed contract (DATA.md §3.6).

:class:`PolymerFPDataset` yields ``(fingerprint, condition)`` pairs; :func:`make_loaders`
builds train/val/test loaders after checking that the processed data matches the config
(fingerprint width, conditioning width, and property columns per the manifest), so a stale
``data/processed/`` fails loudly instead of silently training on the wrong features.

The train loader shuffles with a generator seeded from ``train.seed`` and drops the last
partial batch: the generator's BatchNorm cannot train on a batch of one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cgan_polymer.data.preprocess import MANIFEST_FILENAME


class PolymerFPDataset(Dataset):
    """In-memory dataset of fingerprints and scaled conditions.

    Shapes: ``X: [N, fp_dim]``, ``y: [N, d_c]``; item ``i`` is
    ``(fingerprint [fp_dim], condition [d_c])``, both float32 tensors.

    Args:
        X: Fingerprint matrix (binary values, any float dtype).
        y: Scaled conditioning matrix.

    Raises:
        ValueError: ``X``/``y`` are not 2-D or have different row counts.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2 or y.ndim != 2:
            raise ValueError(f"Expected 2-D X and y, got shapes {X.shape} and {y.shape}.")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}.")
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))

    @classmethod
    def from_processed(cls, processed_dir: str | Path, split: str) -> PolymerFPDataset:
        """Load ``X_{split}.npy`` / ``y_{split}.npy`` (scaled conditions) from disk."""
        directory = Path(processed_dir)
        return cls(np.load(directory / f"X_{split}.npy"), np.load(directory / f"y_{split}.npy"))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


def _check_matches_config(
    processed_dir: Path, datasets: dict[str, PolymerFPDataset], cfg: Any
) -> None:
    """Raise if the processed data was built for a different fingerprint/conditioning setup."""
    manifest_path = processed_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No {MANIFEST_FILENAME} in {processed_dir} (run `make data`).")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["property_columns"] != list(cfg.data.property_columns):
        raise ValueError(
            f"Processed data was built for properties {manifest['property_columns']}, but the "
            f"config asks for {list(cfg.data.property_columns)}. Re-run `make data`."
        )
    for split, dataset in datasets.items():
        if dataset.X.shape[1] != cfg.model.fingerprint_dim:
            raise ValueError(
                f"{split}: fingerprints have {dataset.X.shape[1]} bits, but "
                f"model.fingerprint_dim={cfg.model.fingerprint_dim}."
            )
        if dataset.y.shape[1] != cfg.model.cond_dim:
            raise ValueError(
                f"{split}: conditions have width {dataset.y.shape[1]}, but "
                f"model.cond_dim={cfg.model.cond_dim}."
            )


def load_splits(cfg: Any) -> dict[str, PolymerFPDataset]:
    """Load the train/val/test datasets from ``data.processed_dir``, checked against the config.

    Raises:
        FileNotFoundError: Processed data or manifest missing.
        ValueError: Processed data does not match the config.
    """
    processed_dir = Path(cfg.data.processed_dir)
    datasets = {
        split: PolymerFPDataset.from_processed(processed_dir, split)
        for split in ("train", "val", "test")
    }
    _check_matches_config(processed_dir, datasets, cfg)
    return datasets


def make_loaders(cfg: Any) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build ``(train, val, test)`` loaders from ``data.processed_dir``.

    Batches are ``(fingerprint [B, fp_dim], condition [B, d_c])``. Train shuffles (seeded by
    ``train.seed``) and drops the last partial batch; val/test keep order and every row.

    Raises:
        FileNotFoundError: Processed data or manifest missing.
        ValueError: Processed data does not match the config, or ``train.batch_size``
            exceeds the training set (``drop_last`` would yield no batches).
    """
    datasets = load_splits(cfg)

    batch_size = cfg.train.batch_size
    if batch_size > len(datasets["train"]):
        raise ValueError(
            f"train.batch_size={batch_size} exceeds the {len(datasets['train'])} training rows; "
            "with drop_last the train loader would be empty. Lower train.batch_size."
        )
    generator = torch.Generator().manual_seed(cfg.train.seed)
    train = DataLoader(
        datasets["train"], batch_size=batch_size, shuffle=True, drop_last=True, generator=generator
    )
    val = DataLoader(datasets["val"], batch_size=batch_size, shuffle=False)
    test = DataLoader(datasets["test"], batch_size=batch_size, shuffle=False)
    return train, val, test
