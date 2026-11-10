"""Raw data loading from the configured source (DATA.md §3.1-3.2, §3.7).

:func:`load_raw` fetches the raw polymer table from Hugging Face (pinned revision), a URL,
or a local file, renames source columns to the canonical names in ``data.column_map``,
normalizes source-specific attachment-point placeholders (``data.attachment_tokens``) to the
standard ``*`` dummy atom, and returns only the configured SMILES + property columns.

Cleaning (dropping NaN labels, duplicate SMILES, invalid SMILES) is deliberately *not* done
here; it belongs to preprocessing so every drop is counted in the featurization manifest.
The source, file, and revision all come from config; nothing is hardcoded. Hugging Face
auth, if ever needed, is read by ``huggingface_hub`` from the ``HF_TOKEN`` env var.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

ATTACHMENT_ATOM = "*"


def _read_table(source: str | Path) -> pd.DataFrame:
    """Read a CSV/TSV/Parquet table from a local path or URL, chosen by file suffix."""
    suffix = Path(str(source).split("?")[0]).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(source)
    if suffix == ".tsv":
        return pd.read_csv(source, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(source)
    raise ValueError(f"Unsupported raw data format '{suffix}' for {source} (csv|tsv|parquet).")


def _resolve_source(data_cfg: Any) -> str | Path:
    """Return the local path or URL of the raw table for ``data.raw_source``."""
    kind = data_cfg.raw_source
    if kind == "huggingface":
        path = hf_hub_download(
            repo_id=data_cfg.hf_dataset_repo,
            filename=data_cfg.hf_filename,
            repo_type="dataset",
            revision=data_cfg.hf_revision,
        )
        logger.info(
            "Fetched %s/%s @ %s",
            data_cfg.hf_dataset_repo,
            data_cfg.hf_filename,
            data_cfg.hf_revision,
        )
        return path
    if kind == "url":
        if not data_cfg.raw_url:
            raise ValueError("data.raw_source is 'url' but data.raw_url is empty.")
        return data_cfg.raw_url
    if kind == "local":
        if not data_cfg.raw_path:
            raise ValueError("data.raw_source is 'local' but data.raw_path is empty.")
        path = Path(data_cfg.raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Local raw data file not found: {path}")
        return path
    raise ValueError(f"Unsupported data.raw_source '{kind}' (huggingface|url|local).")


def normalize_attachment_tokens(smiles: pd.Series, tokens: list[str]) -> pd.Series:
    """Replace each source placeholder token (e.g. ``[Ce]``) with the ``*`` dummy atom.

    Args:
        smiles: SMILES strings, shape ``[N]``.
        tokens: Literal substrings marking attachment points in this source.

    Returns:
        A new Series of SMILES with every token replaced by ``*``. Missing cells stay missing
        (``pd.NA``), so cleaning counts them as missing values, not as invalid SMILES.
    """
    normalized = smiles.astype("string")
    for token in tokens:
        normalized = normalized.str.replace(token, ATTACHMENT_ATOM, regex=False)
    return normalized


def load_raw(cfg: Any) -> pd.DataFrame:
    """Load the raw table and return the canonical SMILES + property columns.

    Applies ``data.column_map`` (raw -> canonical names) and ``data.attachment_tokens``
    (placeholders -> ``*``), then selects ``[data.smiles_column, *data.property_columns]``
    with properties as float64. The original row order is kept as a ``RangeIndex`` so
    split indices can refer back to raw rows.

    Args:
        cfg: Resolved config (reads the ``data`` section).

    Returns:
        DataFrame of shape ``[N_raw, 1 + d_c]``.

    Raises:
        KeyError: A configured column is missing from the source after renaming.
        ValueError: Unsupported source/format, or a property column is non-numeric.
    """
    data_cfg = cfg.data
    raw = _read_table(_resolve_source(data_cfg)).reset_index(drop=True)

    column_map = data_cfg.get("column_map")
    if column_map is not None:
        raw = raw.rename(columns=column_map.to_dict())

    wanted = [data_cfg.smiles_column, *data_cfg.property_columns]
    missing = [col for col in wanted if col not in raw.columns]
    if missing:
        raise KeyError(
            f"Raw data is missing configured column(s) {missing}; available: {list(raw.columns)}. "
            "Check data.column_map / data.smiles_column / data.property_columns."
        )

    frame = raw[wanted].copy()
    tokens = data_cfg.get("attachment_tokens") or []
    frame[data_cfg.smiles_column] = normalize_attachment_tokens(
        frame[data_cfg.smiles_column], list(tokens)
    )
    for col in data_cfg.property_columns:
        try:
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype("float64")
        except (TypeError, ValueError) as err:
            raise ValueError(f"Property column '{col}' is not numeric: {err}") from err

    logger.info("Loaded %d raw rows with columns %s", len(frame), wanted)
    return frame
