# 3 · Data Pipeline

Covers where the real data comes from, its schema, how SMILES become fingerprints, how
conditioning variables are scaled, and how the dataset is split. The output of this stage is
a set of processed tensors plus a persisted scaler that the training and evaluation stages
consume unchanged.

---

## 3.1 Candidate data sources (human selects one)

The pipeline is source-agnostic; the maintainer chooses a dataset and records the choice
plus its license here. **Do not hardcode a source in module code — set it in
`configs/data.yaml`.** Candidates commonly used for polymer $T_g$ / property modeling
include community and academic repositories of polymer SMILES with measured or computed
properties (for example, polymer property collections associated with the Ramprasad group's
Polymer Genome / Khazana efforts, and NIMS PoLyInfo-derived datasets that have been
republished for ML use).

> ⚠️ **Verify before use.** Dataset availability, exact columns, units, and licensing change
> over time and vary by mirror. Confirm the download URL, the license (redistribution and
> commercial-use terms), the property units, and whether the "SMILES" are monomer/repeat-unit
> strings with attachment points. Record all of this in §3.7 before writing the loader.

**Minimum requirements for any chosen dataset:**
- A SMILES (or repeat-unit SMILES) column.
- At least one numeric property column to condition on (e.g. $T_g$). Two or more is better.
- Enough rows to form meaningful train/val/test splits (hundreds minimum).
- A license permitting your intended use and redistribution of derived fingerprints.

If no suitable public dataset is available at build time, ship a **small synthetic
placeholder** (a handful of valid SMILES with plausible property values) so the pipeline and
tests run end-to-end, and clearly mark it as a placeholder.

---

## 3.2 Raw schema (expected input)

A table (CSV/Parquet or a Hugging Face `datasets` split) with at least:

| Column | Type | Notes |
|---|---|---|
| `smiles` | string | Monomer / repeat-unit SMILES; may contain `*` / `[*]` attachment points. |
| `Tg` | float | Glass transition temperature. Record units (K vs °C) in §3.7. |
| `Mw` | float | Molecular weight (optional but recommended as a second condition). |
| … | float | Any additional numeric properties to condition on. |

Column names are configurable via `configs/data.yaml` (`smiles_column`, `property_columns`).

---

## 3.3 Featurization — SMILES → Morgan fingerprint (RDKit)

**Algorithm:** Morgan / circular fingerprint, **radius 2**, **2048 bits**, as a bit vector,
converted to a NumPy array. Both radius and bit count are configurable.

**Reference:**

```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def smiles_to_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray | None:
    """Return an n_bits Morgan fingerprint as a float array, or None if SMILES is invalid."""
    mol = Chem.MolFromSmiles(smiles)          # returns None on parse failure
    if mol is None:
        return None
    bitvect = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    from rdkit.DataStructs import ConvertToNumpyArray
    ConvertToNumpyArray(bitvect, arr)
    return arr
```

> Note: newer RDKit versions expose `rdFingerprintGenerator.GetMorganGenerator`, which is the
> forward-looking API; `GetMorganFingerprintAsBitVect` remains widely used. Pick one and keep
> it consistent. Do **not** mix generators across real and comparison data.

### Attachment-point handling (polymer-specific)
Repeat-unit SMILES frequently contain wildcard atoms `*` / `[*]` marking polymerization
attachment points. RDKit will parse these as dummy atoms. Define one policy and apply it
uniformly:

- **Option A (featurize as-is):** keep dummy atoms; they contribute their own bits. Simplest,
  and fine as long as it is consistent.
- **Option B (cap):** replace `*` with a placeholder atom (e.g. hydrogen or methyl) before
  fingerprinting, to approximate the local chemistry of a capped repeat unit.

Record the chosen policy in §3.7 and enforce it in code + tests (`test_featurize.py` must
assert wildcard SMILES do not crash and produce the expected length).

### Failure handling
- Invalid SMILES (RDKit returns `None`) are **dropped and counted**, never zero-filled.
- Log the number and fraction of dropped rows; fail the run if the drop rate exceeds a
  configurable threshold (signals a source/format problem).

---

## 3.4 Conditioning variables — scaling

Scale each property column to a bounded range and **persist the fitted scaler** so that
generation and evaluation apply the identical transform (and its inverse).

- **Recommended:** `MinMaxScaler` to $[-1, 1]$ (`scaler: minmax`, `minmax_range: [-1, 1]`).
  This matches the spec's stated range and keeps conditions bounded, which pairs well with the
  generator/critic input scale.
- **Alternative:** `StandardScaler` (z-score). Acceptable, but does not produce a strictly
  bounded range; choose deliberately, not by accident.

**Rules:**
- Fit the scaler on the **training split only**; transform val/test with it.
- Persist to `data/processed/condition_scaler.joblib` (or equivalent) as a versioned artifact.
- Provide `inverse_transform` everywhere a human-readable property value is shown (UI, eval
  reports, oracle comparisons).
- `test_dataset.py` must assert `inverse_transform(transform(x)) ≈ x`.

---

## 3.5 Splits

- Default **80 / 10 / 10** train/val/test, configurable.
- **Stratify by a binned property** (e.g. bin $T_g$ into deciles) so each split covers the
  property range — important in the small-data regime and for a fair downstream test.
- The **test split is real-only and sacred**: it is never augmented and is the sole basis for
  the north-star downstream-utility comparison.
- Fixed seed; splits are reproducible and saved (indices persisted) so the same real test set
  is reused across all experiments.

---

## 3.6 Processed outputs (contract for downstream stages)

`make data` (`scripts/prepare_data.py`) produces, under `data/processed/`:

| Artifact | Contents |
|---|---|
| `X_train.npy` / `X_val.npy` / `X_test.npy` | Fingerprint matrices `[N, 2048]`, float32. |
| `y_train.npy` / `y_val.npy` / `y_test.npy` | **Scaled** conditioning matrices `[N, d_c]`. |
| `y_raw_*.npy` | Unscaled conditioning values (for reporting / inverse checks). |
| `condition_scaler.joblib` | The fitted scaler. |
| `split_indices.json` | Row indices per split (reproducibility). |
| `featurization_manifest.json` | Fingerprint params, attachment-point policy, RDKit version, drop count, source hash. |

The manifest makes every processed dataset self-describing and lets evaluation confirm it is
comparing like with like.

---

## 3.7 Dataset decision record (fill in when a source is chosen)

> Complete this section before implementing `src/cgan_polymer/data/download.py`.

- **Source name / URL:** _TBD_
- **License & permitted use:** _TBD_
- **Property columns & units:** _TBD (e.g. `Tg` in K)_
- **SMILES type:** _monomer / repeat-unit / polymer; attachment points present? Y/N_
- **Attachment-point policy chosen:** _A (as-is) / B (cap with __)_
- **Scaler chosen:** _minmax [-1,1] / standard_
- **Row count after cleaning:** _TBD_
- **Notes / caveats:** _TBD_
