"""Tier-2 validity metrics in fingerprint space: bit statistics and Tanimoto similarity.

Implements the bit-level half of EVALUATION.md Tier 2. Generator output is continuous in
``(0, 1)``; it is binarized at ``eval.binarize_threshold`` here because these metrics are
defined on bits (CLAUDE.md §9). Real fingerprints are already binary, and binarizing them
again is a no-op.

Interpretation (EVALUATION.md): synthetic statistics should resemble the real ones without
collapsing onto them. Very high nearest-neighbour similarity can mean memorization; very low
similarity can mean off-distribution output.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

ArrayLike = np.ndarray | torch.Tensor


def to_numpy(x: ArrayLike) -> np.ndarray:
    """Return ``x`` as a NumPy array (detached and moved to CPU if it is a tensor)."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def binarize(x: ArrayLike, threshold: float) -> np.ndarray:
    """Threshold fingerprints to bits.

    Args:
        x: Fingerprints, shape ``[N, fp_dim]`` (continuous or binary).
        threshold: Values strictly above this become 1.

    Returns:
        Boolean array, shape ``[N, fp_dim]``.
    """
    return to_numpy(x) > threshold


def tanimoto_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto similarity between two sets of binary fingerprints.

    Tanimoto is ``|a AND b| / |a OR b|``. Two empty fingerprints have an empty union; we
    define their similarity as 0 so an all-zero sample never looks like a close match.

    Args:
        a: Bits, shape ``[N, fp_dim]``.
        b: Bits, shape ``[M, fp_dim]``.

    Returns:
        Similarities in ``[0, 1]``, shape ``[N, M]``.
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    intersection = a @ b.T
    union = a.sum(axis=1)[:, None] + b.sum(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def bit_activation_profile(bits: np.ndarray) -> np.ndarray:
    """Fraction of fingerprints with each bit set.

    Args:
        bits: Bits, shape ``[N, fp_dim]``.

    Returns:
        Per-bit "on" frequency, shape ``[fp_dim]``.
    """
    return bits.astype(np.float64).mean(axis=0)


def _profile_correlation(real: np.ndarray, synth: np.ndarray) -> float:
    """Pearson correlation of two bit profiles; NaN if either profile is constant."""
    if real.std() == 0 or synth.std() == 0:
        return float("nan")
    return float(np.corrcoef(real, synth)[0, 1])


def _internal_tanimoto(bits: np.ndarray) -> float:
    """Mean Tanimoto similarity between distinct synthetic samples (diversity check)."""
    n = bits.shape[0]
    if n < 2:
        return float("nan")
    sims = tanimoto_matrix(bits, bits)
    return float((sims.sum() - np.trace(sims)) / (n * (n - 1)))


def validity_metrics(
    real: ArrayLike,
    synthetic: ArrayLike,
    *,
    threshold: float,
    max_all_zero_frac: float,
    min_unique_frac: float,
    max_internal_tanimoto: float,
) -> dict[str, Any]:
    """Compare synthetic and real fingerprints on bit statistics and Tanimoto similarity.

    Args:
        real: Real fingerprints, shape ``[N_real, fp_dim]`` (binary).
        synthetic: Generated fingerprints, shape ``[N_syn, fp_dim]`` (continuous or binary).
        threshold: Binarization threshold.
        max_all_zero_frac: Collapse flag if more synthetic rows than this are all-zero.
        min_unique_frac: Collapse flag if fewer distinct synthetic rows than this.
        max_internal_tanimoto: Collapse flag if mean synthetic-synthetic similarity is higher.

    Returns:
        Scalar metrics: mean bits set (real and synthetic), bit-profile MAE and correlation,
        nearest-neighbour and mean Tanimoto to the real set, exact-copy fraction, all-zero and
        unique fractions, internal similarity, plus ``collapse`` (bool) and
        ``collapse_reasons`` (list of the flags that fired).

    Raises:
        ValueError: The two sets have different fingerprint lengths, or either is empty.
    """
    real_bits = binarize(real, threshold)
    syn_bits = binarize(synthetic, threshold)
    if real_bits.ndim != 2 or syn_bits.ndim != 2 or real_bits.shape[1] != syn_bits.shape[1]:
        raise ValueError(
            f"Fingerprint shapes do not match: real {real_bits.shape}, synthetic {syn_bits.shape}."
        )
    if len(real_bits) == 0 or len(syn_bits) == 0:
        raise ValueError("Both fingerprint sets must be non-empty.")

    real_profile = bit_activation_profile(real_bits)
    syn_profile = bit_activation_profile(syn_bits)
    to_real = tanimoto_matrix(syn_bits, real_bits)  # [N_syn, N_real]
    nn_sim = to_real.max(axis=1)

    bits_per_row = syn_bits.sum(axis=1)
    all_zero_frac = float((bits_per_row == 0).mean())
    unique_frac = len(np.unique(syn_bits, axis=0)) / len(syn_bits)
    internal = _internal_tanimoto(syn_bits)

    reasons = []
    if all_zero_frac > max_all_zero_frac:
        reasons.append("all_zero")
    if unique_frac < min_unique_frac:
        reasons.append("low_unique")
    if internal > max_internal_tanimoto:
        reasons.append("high_internal_similarity")

    return {
        "mean_bits_set_real": float(real_bits.sum(axis=1).mean()),
        "mean_bits_set_synthetic": float(bits_per_row.mean()),
        "bit_profile_mae": float(np.abs(real_profile - syn_profile).mean()),
        "bit_profile_corr": _profile_correlation(real_profile, syn_profile),
        "nn_tanimoto_mean": float(nn_sim.mean()),
        "nn_tanimoto_median": float(np.median(nn_sim)),
        "mean_tanimoto": float(to_real.mean()),
        "exact_copy_frac": float((nn_sim == 1.0).mean()),
        "all_zero_frac": all_zero_frac,
        "unique_frac": float(unique_frac),
        "internal_tanimoto_mean": internal,
        "collapse": bool(reasons),
        "collapse_reasons": reasons,
    }


def validity_from_config(real: ArrayLike, synthetic: ArrayLike, cfg: Any) -> dict[str, Any]:
    """:func:`validity_metrics` with thresholds read from ``cfg.eval``."""
    collapse = cfg.eval.validity.collapse
    return validity_metrics(
        real,
        synthetic,
        threshold=cfg.eval.binarize_threshold,
        max_all_zero_frac=collapse.max_all_zero_frac,
        min_unique_frac=collapse.min_unique_frac,
        max_internal_tanimoto=collapse.max_internal_tanimoto,
    )
