"""Preprocessing: clean, featurize, stratified split, fit+persist scaler, manifest (DATA.md).

:func:`build_processed` turns the raw table into the ``data/processed/`` contract of
DATA.md §3.6. Every row that is dropped is counted in ``featurization_manifest.json``:

1. rows with a missing SMILES or property value;
2. **all** rows whose SMILES is duplicated (duplicates carry conflicting labels; see
   DATA.md §3.7);
3. invalid SMILES (the run aborts if their fraction exceeds ``data.max_invalid_frac``).

Splits are stratified on quantile bins of ``data.splits.stratify_by``. The conditioning
scaler is fit on the **training split only** and persisted with the property columns it was
fit on, so :func:`load_scaler` can refuse a mismatched scaler instead of silently corrupting
the conditioning (CLAUDE.md §3).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import rdkit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from cgan_polymer.data.download import load_raw
from cgan_polymer.data.featurize import featurize_smiles

logger = logging.getLogger(__name__)

SPLITS: tuple[str, ...] = ("train", "val", "test")
SCALER_FILENAME = "condition_scaler.joblib"
SPLIT_INDICES_FILENAME = "split_indices.json"
MANIFEST_FILENAME = "featurization_manifest.json"

Scaler = MinMaxScaler | StandardScaler


def make_scaler(data_cfg: Any) -> Scaler:
    """Build the unfitted conditioning scaler named by ``data.scaler``.

    Returns:
        ``MinMaxScaler(feature_range=data.minmax_range)`` or ``StandardScaler()``.

    Raises:
        ValueError: Unknown ``data.scaler``.
    """
    kind = data_cfg.scaler
    if kind == "minmax":
        low, high = data_cfg.minmax_range
        return MinMaxScaler(feature_range=(float(low), float(high)))
    if kind == "standard":
        return StandardScaler()
    raise ValueError(f"Unsupported data.scaler '{kind}' (minmax|standard).")


def save_scaler(scaler: Scaler, path: str | Path, property_columns: list[str]) -> None:
    """Persist a fitted scaler together with the property columns it was fit on."""
    joblib.dump({"scaler": scaler, "property_columns": list(property_columns)}, path)


def load_scaler(path: str | Path, property_columns: list[str]) -> Scaler:
    """Load the persisted scaler, refusing one fit on different property columns.

    Generation and evaluation must reuse the exact training scaler (CLAUDE.md §3); this is
    the only sanctioned way to obtain it.

    Args:
        path: Path to ``condition_scaler.joblib``.
        property_columns: The columns the caller will transform (``data.property_columns``).

    Returns:
        The fitted scaler; ``transform`` maps ``[N, d_c]`` real units to scaled space.

    Raises:
        FileNotFoundError: No scaler at ``path``.
        ValueError: The scaler was fit on different columns or a different ``d_c``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Conditioning scaler not found: {path} (run `make data`).")
    bundle = joblib.load(path)
    fitted_columns = bundle["property_columns"]
    scaler = bundle["scaler"]
    if list(fitted_columns) != list(property_columns):
        raise ValueError(
            f"Scaler mismatch: {path} was fit on {fitted_columns}, but the config asks for "
            f"{list(property_columns)}. Re-run `make data`; never re-fit at generation time."
        )
    if scaler.n_features_in_ != len(property_columns):
        raise ValueError(
            f"Scaler mismatch: fit on {scaler.n_features_in_} features, expected "
            f"{len(property_columns)}."
        )
    return scaler


def stratified_split(frame: pd.DataFrame, splits_cfg: Any, seed: int) -> dict[str, np.ndarray]:
    """Split ``frame`` into train/val/test, stratified on quantile bins of one column.

    Args:
        frame: Cleaned table indexed by raw row id.
        splits_cfg: ``data.splits`` (``train``/``val``/``test`` fractions, ``stratify_by``,
            ``stratify_bins``).
        seed: Random state for both split stages.

    Returns:
        ``{split: sorted raw row ids}``, disjoint and covering ``frame.index``.

    Raises:
        ValueError: Fractions do not sum to 1, or a stratum is too small to split.
    """
    fractions = {name: float(splits_cfg.get(name)) for name in SPLITS}
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"data.splits fractions must sum to 1, got {fractions}.")

    bins = pd.qcut(
        frame[splits_cfg.stratify_by], q=splits_cfg.stratify_bins, labels=False, duplicates="drop"
    )
    ids = frame.index.to_numpy()
    rest_ids, test_ids = train_test_split(
        ids, test_size=fractions["test"], stratify=bins.to_numpy(), random_state=seed
    )
    val_share = fractions["val"] / (fractions["train"] + fractions["val"])
    train_ids, val_ids = train_test_split(
        rest_ids, test_size=val_share, stratify=bins.loc[rest_ids].to_numpy(), random_state=seed
    )
    return {
        "train": np.sort(train_ids),
        "val": np.sort(val_ids),
        "test": np.sort(test_ids),
    }


def _source_info(data_cfg: Any) -> dict[str, Any]:
    """The config fields that identify the raw source, for the manifest."""
    keys = {
        "huggingface": ("hf_dataset_repo", "hf_filename", "hf_revision"),
        "url": ("raw_url",),
        "local": ("raw_path",),
    }[data_cfg.raw_source]
    return {"raw_source": data_cfg.raw_source, **{key: data_cfg.get(key) for key in keys}}


def _sha256_frame(frame: pd.DataFrame) -> str:
    """Content hash of a DataFrame (values + columns + index), stable across runs."""
    return hashlib.sha256(frame.to_csv().encode("utf-8")).hexdigest()


def _sha256_arrays(arrays: dict[str, np.ndarray]) -> str:
    """Content hash over named arrays (name, dtype, shape, bytes), in sorted name order."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{array.dtype}|{array.shape}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


SPLITS = ("train", "val", "test")
_ARRAY_PREFIXES = ("X", "y", "y_raw")


def hash_processed_dir(processed_dir: str | Path) -> str:
    """Recompute ``processed_sha256`` from the ``.npy`` arrays in ``processed_dir``.

    Matches the hash :func:`build_processed` writes to the manifest, so a copy of the
    processed data (e.g. pulled from the Hub) can be checked against its manifest.

    Raises:
        FileNotFoundError: An expected ``{X,y,y_raw}_{split}.npy`` file is missing.
    """
    directory = Path(processed_dir)
    arrays = {
        f"{prefix}_{split}": np.load(directory / f"{prefix}_{split}.npy", allow_pickle=False)
        for prefix in _ARRAY_PREFIXES
        for split in SPLITS
    }
    return _sha256_arrays(arrays)


def build_processed(cfg: Any) -> dict[str, Any]:
    """Build the processed dataset contract (DATA.md §3.6) under ``data.processed_dir``.

    Writes ``X_{split}.npy`` (float32 ``[N, n_bits]``), ``y_{split}.npy`` (scaled float32
    ``[N, d_c]``), ``y_raw_{split}.npy`` (float64 ``[N, d_c]``, real units),
    ``condition_scaler.joblib``, ``split_indices.json``, and ``featurization_manifest.json``.
    Deterministic given the config (no timestamps), so reruns are byte-identical.

    Args:
        cfg: Resolved config (reads ``data``).

    Returns:
        The manifest dict that was written.

    Raises:
        ValueError: Invalid-SMILES fraction above ``data.max_invalid_frac``, bad split
            config, or no rows left after cleaning.
    """
    data_cfg = cfg.data
    smiles_col = data_cfg.smiles_column
    prop_cols = list(data_cfg.property_columns)
    out_dir = Path(data_cfg.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(cfg)
    n_raw = len(raw)

    complete = raw.dropna(subset=[smiles_col, *prop_cols])
    n_missing = n_raw - len(complete)

    duplicated = complete[smiles_col].duplicated(keep=False)
    deduped = complete[~duplicated]
    n_duplicate_rows = int(duplicated.sum())
    if n_duplicate_rows:
        logger.warning(
            "Dropped %d rows sharing a SMILES (conflicting labels): %s",
            n_duplicate_rows,
            sorted(complete.loc[duplicated, smiles_col].unique()),
        )

    X_all, valid = featurize_smiles(deduped[smiles_col].tolist(), data_cfg.fingerprint)
    n_invalid = int((~valid).sum())
    invalid_frac = n_invalid / max(len(deduped), 1)
    logger.info("Invalid SMILES: %d / %d (%.2f%%)", n_invalid, len(deduped), 100 * invalid_frac)
    if invalid_frac > data_cfg.max_invalid_frac:
        raise ValueError(
            f"Invalid-SMILES fraction {invalid_frac:.3f} exceeds data.max_invalid_frac="
            f"{data_cfg.max_invalid_frac}; this usually means a source/format problem."
        )
    clean = deduped[valid]
    if clean.empty:
        raise ValueError("No rows left after cleaning; check the source and column config.")
    fingerprints = pd.DataFrame(X_all, index=clean.index)

    split_ids = stratified_split(clean, data_cfg.splits, data_cfg.seed)

    scaler = make_scaler(data_cfg)
    scaler.fit(clean.loc[split_ids["train"], prop_cols].to_numpy())  # train split only

    arrays: dict[str, np.ndarray] = {}
    for split, ids in split_ids.items():
        y_raw = clean.loc[ids, prop_cols].to_numpy(dtype=np.float64)
        arrays[f"X_{split}"] = fingerprints.loc[ids].to_numpy(dtype=np.float32)
        arrays[f"y_{split}"] = scaler.transform(y_raw).astype(np.float32)
        arrays[f"y_raw_{split}"] = y_raw
    for name, array in arrays.items():
        np.save(out_dir / f"{name}.npy", array)
    save_scaler(scaler, out_dir / SCALER_FILENAME, prop_cols)

    split_payload = {split: ids.tolist() for split, ids in split_ids.items()}
    (out_dir / SPLIT_INDICES_FILENAME).write_text(
        json.dumps(split_payload, indent=2), encoding="utf-8"
    )

    fp_cfg = data_cfg.fingerprint
    manifest = {
        "source": _source_info(data_cfg),
        "raw_sha256": _sha256_frame(raw),
        "processed_sha256": _sha256_arrays(arrays),
        "fingerprint": {
            "type": fp_cfg.type,
            "radius": fp_cfg.radius,
            "n_bits": fp_cfg.n_bits,
            "generator": "rdFingerprintGenerator.GetMorganGenerator",
        },
        "attachment_policy": fp_cfg.attachment_policy,
        "cap_atom": fp_cfg.get("cap_atom") if fp_cfg.attachment_policy == "cap" else None,
        "attachment_tokens": list(data_cfg.get("attachment_tokens") or []),
        "rdkit_version": rdkit.__version__,
        "smiles_column": smiles_col,
        "property_columns": prop_cols,
        "scaler": {"kind": data_cfg.scaler, "fit_on": "train"},
        "seed": data_cfg.seed,
        "counts": {
            "raw": n_raw,
            "missing_values": n_missing,
            "duplicate_smiles_rows": n_duplicate_rows,
            "invalid_smiles": n_invalid,
            "invalid_frac": invalid_frac,
            "final": len(clean),
            **{split: len(ids) for split, ids in split_ids.items()},
        },
    }
    if data_cfg.scaler == "minmax":
        manifest["scaler"]["feature_range"] = list(data_cfg.minmax_range)
    (out_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(
        "Wrote processed data to %s: %s",
        out_dir,
        {split: len(ids) for split, ids in split_ids.items()},
    )
    return manifest
