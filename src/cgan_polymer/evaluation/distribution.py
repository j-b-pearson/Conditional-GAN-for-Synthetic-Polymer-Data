"""Tier-2 distributional metrics: kernel MMD and the Fréchet distance in fingerprint space.

Both metrics compare the *sets* of real and synthetic fingerprints (EVALUATION.md Tier 2).
Like the other Tier-2 metrics they work on binarized fingerprints (CLAUDE.md §9): the real
data is binary, and comparing it with soft generator output would mix "values are not 0/1"
with "the distribution is wrong".

Why there is no FCD here: Fréchet ChemNet Distance runs SMILES through a pretrained ChemNet.
Our synthetic samples are fingerprints, which cannot be turned back into SMILES
(ARCHITECTURE.md §8), so FCD cannot be computed and feeding it anything else gives a
meaningless number. :func:`frechet_distance` is the honest analogue: the same formula applied
to fingerprint vectors (EVALUATION.md Tier 2, CLAUDE.md §9). Do not add an FCD metric.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg
from sklearn.decomposition import PCA

from cgan_polymer.evaluation.validity import ArrayLike, binarize, tanimoto_matrix

MMD_KERNELS = ("tanimoto", "rbf")


def _check_pair(real: np.ndarray, synthetic: np.ndarray, min_rows: int) -> None:
    if real.ndim != 2 or synthetic.ndim != 2 or real.shape[1] != synthetic.shape[1]:
        raise ValueError(
            f"Fingerprint shapes do not match: real {real.shape}, synthetic {synthetic.shape}."
        )
    if len(real) < min_rows or len(synthetic) < min_rows:
        raise ValueError(f"Each set needs at least {min_rows} rows.")


def _sq_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, shape ``[N, M]``."""
    sq = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None, :] - 2.0 * a @ b.T
    return np.maximum(sq, 0.0)


def _kernel_fn(kernel: str, real: np.ndarray, synthetic: np.ndarray):
    """Return ``k(a, b) -> [N, M]`` for the named kernel."""
    if kernel == "tanimoto":
        return tanimoto_matrix
    if kernel == "rbf":
        # Median heuristic: bandwidth^2 = median pairwise squared distance of the pooled set.
        pooled = np.concatenate([real, synthetic]).astype(np.float64)
        sq = _sq_distances(pooled, pooled)
        median = float(np.median(sq[np.triu_indices(len(pooled), k=1)]))
        bandwidth_sq = median if median > 0 else 1.0
        return lambda a, b: np.exp(
            -_sq_distances(a.astype(np.float64), b.astype(np.float64)) / bandwidth_sq
        )
    raise ValueError(f"Unknown MMD kernel '{kernel}' (expected one of {MMD_KERNELS}).")


def mmd_squared(real: ArrayLike, synthetic: ArrayLike, *, threshold: float, kernel: str) -> float:
    """Unbiased estimate of the squared maximum mean discrepancy between two sets.

    ``MMD^2 = E[k(x, x')] + E[k(y, y')] - 2 E[k(x, y)]`` with the diagonal terms excluded
    from the within-set means (the unbiased U-statistic). It can be slightly negative when the
    two sets come from the same distribution. Lower is better.

    Args:
        real: Real fingerprints, shape ``[N_real, fp_dim]``.
        synthetic: Generated fingerprints, shape ``[N_syn, fp_dim]``.
        threshold: Binarization threshold.
        kernel: ``"tanimoto"`` (a valid kernel on bit vectors) or ``"rbf"`` (Gaussian with a
            median-heuristic bandwidth).

    Returns:
        The MMD^2 estimate (a float).
    """
    x = binarize(real, threshold)
    y = binarize(synthetic, threshold)
    _check_pair(x, y, min_rows=2)
    k = _kernel_fn(kernel, x, y)
    n, m = len(x), len(y)
    k_xx, k_yy, k_xy = k(x, x), k(y, y), k(x, y)
    within_x = (k_xx.sum() - np.trace(k_xx)) / (n * (n - 1))
    within_y = (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1))
    return float(within_x + within_y - 2.0 * k_xy.mean())


def frechet_distance(
    real: ArrayLike,
    synthetic: ArrayLike,
    *,
    threshold: float,
    pca_dim: int | None,
    eps: float,
) -> float:
    """Fréchet distance between Gaussian fits of the real and synthetic fingerprint sets.

    Computes ``||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^(1/2))``. With ~250 real rows a
    2048-D covariance is rank-deficient, so by default both sets are first projected onto the
    top ``pca_dim`` principal components **fitted on the real set** (a fixed projection, so the
    number is comparable across runs). The value depends on sample size; read it as a trend
    across runs, not an absolute chemical quantity.

    Args:
        real: Real fingerprints, shape ``[N_real, fp_dim]``.
        synthetic: Generated fingerprints, shape ``[N_syn, fp_dim]``.
        threshold: Binarization threshold.
        pca_dim: Projection dimension, or ``None`` to use the full fingerprint space.
        eps: Diagonal offset added to both covariances if the matrix square root is not finite.

    Returns:
        The Fréchet distance (a non-negative float, up to numerical error).
    """
    x = binarize(real, threshold).astype(np.float64)
    y = binarize(synthetic, threshold).astype(np.float64)
    _check_pair(x, y, min_rows=2)
    if pca_dim is not None:
        if pca_dim >= len(x):
            raise ValueError(f"pca_dim={pca_dim} must be smaller than the real set ({len(x)}).")
        pca = PCA(n_components=pca_dim, svd_solver="full").fit(x)
        x, y = pca.transform(x), pca.transform(y)

    mu_x, mu_y = x.mean(axis=0), y.mean(axis=0)
    cov_x = np.atleast_2d(np.cov(x, rowvar=False))
    cov_y = np.atleast_2d(np.cov(y, rowvar=False))

    covmean = linalg.sqrtm(cov_x @ cov_y)
    if not np.isfinite(covmean).all():
        offset = np.eye(cov_x.shape[0]) * eps
        covmean = linalg.sqrtm((cov_x + offset) @ (cov_y + offset))
    covmean = np.real(covmean)  # drop tiny imaginary parts from numerical error

    diff = mu_x - mu_y
    return float(diff @ diff + np.trace(cov_x) + np.trace(cov_y) - 2.0 * np.trace(covmean))


def distribution_from_config(real: ArrayLike, synthetic: ArrayLike, cfg: Any) -> dict[str, float]:
    """MMD^2 and Fréchet-in-fingerprint-space with settings read from ``cfg.eval``."""
    threshold = cfg.eval.binarize_threshold
    dist = cfg.eval.distribution
    return {
        "mmd2": mmd_squared(real, synthetic, threshold=threshold, kernel=dist.mmd_kernel),
        "frechet_fp": frechet_distance(
            real,
            synthetic,
            threshold=threshold,
            pca_dim=dist.frechet_pca_dim,
            eps=dist.frechet_eps,
        ),
    }


def independent_bits_baseline(
    real: ArrayLike, n: int, *, threshold: float, seed: int
) -> np.ndarray:
    """Sample a trivial "generator": every bit drawn independently at its real frequency.

    It reproduces each bit's marginal frequency exactly but none of the correlations between
    bits. A GAN that cannot beat it on MMD / Fréchet distance has not learned fingerprint
    structure beyond bit counts, so it is the Tier-2 reference (EVALUATION.md §6.2).

    Args:
        real: Real fingerprints, shape ``[N, fp_dim]`` (binarized at ``threshold``).
        n: Number of baseline samples.
        threshold: Binarization threshold.
        seed: Random seed.

    Returns:
        Binary samples as float32, shape ``[n, fp_dim]``.
    """
    frequency = binarize(real, threshold).mean(axis=0)
    rng = np.random.default_rng(seed)
    return (rng.random((n, frequency.shape[0])) < frequency).astype(np.float32)


def baseline_distribution_from_config(real: ArrayLike, n: int, cfg: Any) -> dict[str, float]:
    """:func:`distribution_from_config` for an :func:`independent_bits_baseline` sample of size
    ``n``, with keys ``baseline_mmd2`` and ``baseline_frechet_fp``."""
    baseline = independent_bits_baseline(
        real, n, threshold=cfg.eval.binarize_threshold, seed=cfg.eval.seed
    )
    return {f"baseline_{k}": v for k, v in distribution_from_config(real, baseline, cfg).items()}
