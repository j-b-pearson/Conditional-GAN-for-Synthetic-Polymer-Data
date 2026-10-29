"""Tier-3 conditioning fidelity: does the generator respect the requested properties?

Implements the procedure in EVALUATION.md Tier 3:

1. :func:`fit_oracles` fits one frozen :class:`~cgan_polymer.models.oracle.Oracle` per
   conditioning column, on the real train split only.
2. :func:`oracle_noise_floor` reports each oracle's error on the real val split. That is the
   smallest conditioning error the oracle can measure.
3. :func:`conditioning_fidelity` sweeps each property by quantile bin using *real* condition
   pairs from that bin, generates fingerprints, and compares requested vs oracle-recovered
   values in real units. It repeats the run with the condition rows shuffled across samples
   (same noise), which is the unconditional baseline.

The oracles are evaluation instruments only. They never give the generator a training
signal (ARCHITECTURE.md §2.6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure

from cgan_polymer.data.preprocess import Scaler
from cgan_polymer.evaluation.validity import ArrayLike, binarize, to_numpy
from cgan_polymer.models.generator import Generator
from cgan_polymer.models.oracle import Oracle


@torch.no_grad()
def generate(
    generator: Generator,
    cond: ArrayLike,
    *,
    z_dim: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Generate one fingerprint per conditioning row, reproducibly.

    Noise is drawn on the CPU from a generator seeded with ``seed``, so the same ``seed``
    gives the same ``z`` regardless of device. The generator runs in eval mode (BatchNorm
    uses its running statistics) and its previous mode is restored afterwards.

    Args:
        generator: Trained generator.
        cond: Scaled conditions, shape ``[N, d_c]``.
        z_dim: Latent dimension.
        seed: Seed for the noise.
        device: Device to run the generator on.

    Returns:
        Continuous fingerprints in ``(0, 1)``, shape ``[N, fp_dim]``, on the CPU.
    """
    cond_t = torch.as_tensor(to_numpy(cond), dtype=torch.float32)
    noise = torch.randn(len(cond_t), z_dim, generator=torch.Generator().manual_seed(seed))
    was_training = generator.training
    generator.eval()
    try:
        fake = generator(noise.to(device), cond_t.to(device))
    finally:
        generator.train(was_training)
    return fake.cpu()


def fit_oracles(
    x_train: ArrayLike,
    y_train: ArrayLike,
    cfg: Any,
    device: torch.device | str = "cpu",
) -> dict[str, Oracle]:
    """Fit and freeze one oracle per conditioning column on real training data.

    Every oracle uses the shared ``model.oracle`` architecture and ``model.oracle.fit``
    hyperparameters. Call :func:`~cgan_polymer.utils.seed.seed_everything` first for
    reproducible weights.

    Args:
        x_train: Real train fingerprints, shape ``[N, fp_dim]``.
        y_train: Real train conditions in scaled space, shape ``[N, d_c]``.
        cfg: Resolved config (reads ``data.property_columns`` and ``model``).
        device: Device to fit on.

    Returns:
        Frozen oracles keyed by property column, in ``data.property_columns`` order.
    """
    x = torch.as_tensor(to_numpy(x_train), dtype=torch.float32)
    y = torch.as_tensor(to_numpy(y_train), dtype=torch.float32)
    columns = list(cfg.data.property_columns)
    if y.ndim != 2 or y.shape[1] != len(columns):
        raise ValueError(f"y_train has shape {tuple(y.shape)}; expected [N, {len(columns)}].")
    fit_kwargs = cfg.model.oracle.fit.to_dict()
    oracles = {}
    for j, column in enumerate(columns):
        oracle = Oracle.from_config(cfg)
        oracle.fit(x, y[:, j], device=device, **fit_kwargs)
        oracles[column] = oracle.freeze()
    return oracles


def predict_properties(oracles: dict[str, Oracle], x: ArrayLike) -> np.ndarray:
    """Stack every oracle's prediction into one scaled-space condition matrix.

    Args:
        oracles: Oracles keyed by property column, in ``data.property_columns`` order.
        x: Fingerprints, shape ``[N, fp_dim]``.

    Returns:
        Predicted conditions in scaled space, shape ``[N, d_c]``.
    """
    x_t = torch.as_tensor(to_numpy(x), dtype=torch.float32)
    columns = []
    for oracle in oracles.values():
        device = next(oracle.parameters()).device
        columns.append(oracle.predict(x_t.to(device)).cpu().numpy()[:, 0])
    return np.stack(columns, axis=1)


def _to_real_units(scaler: Scaler, y_scaled: np.ndarray) -> np.ndarray:
    """Inverse-transform a full ``[N, d_c]`` matrix (the scaler is joint over all columns)."""
    return scaler.inverse_transform(np.asarray(y_scaled, dtype=np.float64))


def _mae_rmse(requested: np.ndarray, recovered: np.ndarray) -> tuple[float, float]:
    err = recovered - requested
    return float(np.abs(err).mean()), float(np.sqrt((err**2).mean()))


def oracle_noise_floor(
    oracles: dict[str, Oracle], x_val: ArrayLike, y_val: ArrayLike, scaler: Scaler
) -> dict[str, float]:
    """Each oracle's error on real held-out data, in real units.

    Args:
        oracles: Frozen oracles keyed by property column.
        x_val: Real val fingerprints, shape ``[N, fp_dim]``.
        y_val: Real val conditions in scaled space, shape ``[N, d_c]``.
        scaler: The persisted conditioning scaler.

    Returns:
        ``{column}/oracle_mae`` and ``{column}/oracle_rmse`` for every column.
    """
    true = _to_real_units(scaler, to_numpy(y_val))
    pred = _to_real_units(scaler, predict_properties(oracles, x_val))
    metrics = {}
    for j, column in enumerate(oracles):
        mae, rmse = _mae_rmse(true[:, j], pred[:, j])
        metrics[f"{column}/oracle_mae"] = mae
        metrics[f"{column}/oracle_rmse"] = rmse
    return metrics


def sweep_conditions(
    y_pool: np.ndarray,
    column_index: int,
    *,
    n_bins: int,
    samples_per_bin: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample real condition pairs, balanced across quantile bins of one property.

    Rows are sorted by the swept property and split into ``n_bins`` equal-count bins (equal
    counts, so ties in the data never leave a bin empty). Each bin is resampled with
    replacement to ``samples_per_bin`` rows. Whole rows are kept, so the other properties
    stay at values that really occur alongside the swept one.

    Args:
        y_pool: Real conditions in scaled space, shape ``[N, d_c]``.
        column_index: Index of the property to sweep.
        n_bins: Number of quantile bins (10 = deciles).
        samples_per_bin: Rows drawn per bin.
        rng: NumPy random generator.

    Returns:
        ``(conditions [n_bins * samples_per_bin, d_c], bin_ids [n_bins * samples_per_bin])``.

    Raises:
        ValueError: The pool has fewer rows than ``n_bins``.
    """
    if len(y_pool) < n_bins:
        raise ValueError(f"Need at least n_bins={n_bins} condition rows, got {len(y_pool)}.")
    order = np.argsort(y_pool[:, column_index], kind="stable")
    conds, bins = [], []
    for b, members in enumerate(np.array_split(order, n_bins)):
        picked = rng.choice(members, size=samples_per_bin, replace=True)
        conds.append(y_pool[picked])
        bins.append(np.full(samples_per_bin, b))
    return np.concatenate(conds), np.concatenate(bins)


@dataclass
class ConditioningResult:
    """Tier-3 output: scalar metrics plus the points behind the scatter plots.

    ``requested[column]`` and ``recovered[column]`` hold real-unit values from the sweep over
    that column, shape ``[n_bins * samples_per_bin]``.
    """

    metrics: dict[str, Any] = field(default_factory=dict)
    requested: dict[str, np.ndarray] = field(default_factory=dict)
    recovered: dict[str, np.ndarray] = field(default_factory=dict)


def conditioning_fidelity(
    generator: Generator,
    oracles: dict[str, Oracle],
    y_pool: ArrayLike,
    scaler: Scaler,
    *,
    z_dim: int,
    n_bins: int,
    samples_per_bin: int,
    binarize_inputs: bool,
    threshold: float,
    seed: int,
    device: torch.device | str = "cpu",
) -> ConditioningResult:
    """Sweep each property, compare requested vs recovered values, and score a baseline.

    For each column: draw bin-balanced real condition rows (:func:`sweep_conditions`),
    generate one fingerprint per row, recover all properties with the oracles, and convert
    both sides to real units with the persisted scaler. The baseline generates with the
    same noise but the condition rows permuted across samples, and is scored against the
    original requested values. A generator that ignores its conditioning scores the same
    either way.

    Args:
        generator: Trained generator.
        oracles: Frozen oracles keyed by property column, in ``data.property_columns`` order.
        y_pool: Real conditions to sweep over, scaled space, shape ``[N, d_c]``.
        scaler: The persisted conditioning scaler.
        z_dim: Latent dimension.
        n_bins: Quantile bins per sweep.
        samples_per_bin: Generated samples per bin.
        binarize_inputs: Binarize generator output before the oracle (default config: no,
            the oracle sees the continuous output; CLAUDE.md §9).
        threshold: Binarization threshold, used only if ``binarize_inputs``.
        seed: Seed for bin resampling, the shuffle, and the noise.
        device: Device to run the generator on.

    Returns:
        A :class:`ConditioningResult`. ``metrics`` has, per column: ``mae``, ``rmse``,
        ``shuffled_mae``, ``shuffled_rmse``, ``mae_ratio_vs_shuffled``, ``beats_shuffled``,
        and ``bin_XX_mae`` for every bin, all prefixed ``{column}/``.
    """
    pool = to_numpy(y_pool).astype(np.float32)
    rng = np.random.default_rng(seed)
    result = ConditioningResult()

    def recovered_real(cond: np.ndarray, noise_seed: int) -> np.ndarray:
        fake = generate(generator, cond, z_dim=z_dim, seed=noise_seed, device=device)
        x = binarize(fake, threshold).astype(np.float32) if binarize_inputs else fake
        return _to_real_units(scaler, predict_properties(oracles, x))

    for j, column in enumerate(oracles):
        cond, bins = sweep_conditions(
            pool, j, n_bins=n_bins, samples_per_bin=samples_per_bin, rng=rng
        )
        noise_seed = seed + j
        requested = _to_real_units(scaler, cond)[:, j]
        recovered = recovered_real(cond, noise_seed)[:, j]
        shuffled = recovered_real(cond[rng.permutation(len(cond))], noise_seed)[:, j]

        mae, rmse = _mae_rmse(requested, recovered)
        shuffled_mae, shuffled_rmse = _mae_rmse(requested, shuffled)
        metrics = {
            "mae": mae,
            "rmse": rmse,
            "shuffled_mae": shuffled_mae,
            "shuffled_rmse": shuffled_rmse,
            "mae_ratio_vs_shuffled": mae / shuffled_mae if shuffled_mae > 0 else float("nan"),
            "beats_shuffled": mae < shuffled_mae,
        }
        for b in range(n_bins):
            in_bin = bins == b
            metrics[f"bin_{b:02d}_mae"] = _mae_rmse(requested[in_bin], recovered[in_bin])[0]
        result.metrics.update({f"{column}/{key}": value for key, value in metrics.items()})
        result.requested[column] = requested
        result.recovered[column] = recovered
    return result


def conditioning_from_config(
    generator: Generator,
    oracles: dict[str, Oracle],
    y_pool: ArrayLike,
    scaler: Scaler,
    cfg: Any,
    device: torch.device | str = "cpu",
) -> ConditioningResult:
    """:func:`conditioning_fidelity` with settings read from ``cfg.eval`` and ``cfg.model``."""
    cond_cfg = cfg.eval.conditioning
    return conditioning_fidelity(
        generator,
        oracles,
        y_pool,
        scaler,
        z_dim=cfg.model.z_dim,
        n_bins=cond_cfg.n_bins,
        samples_per_bin=cond_cfg.samples_per_bin,
        binarize_inputs=cond_cfg.binarize_inputs,
        threshold=cfg.eval.binarize_threshold,
        seed=cfg.eval.seed,
        device=device,
    )


def scatter_figure(result: ConditioningResult) -> Figure:
    """Requested-vs-recovered scatter, one panel per property, with the identity line.

    Returns a Matplotlib ``Figure`` (built without pyplot, so it needs no display); log it
    with ``wandb.Image(fig)`` or save it with ``fig.savefig(path)``.
    """
    columns = list(result.requested)
    fig = Figure(figsize=(4.5 * len(columns), 4.2), layout="constrained")
    axes = fig.subplots(1, len(columns), squeeze=False)[0]
    for ax, column in zip(axes, columns):
        req, rec = result.requested[column], result.recovered[column]
        ax.scatter(req, rec, s=8, alpha=0.4)
        low, high = min(req.min(), rec.min()), max(req.max(), rec.max())
        ax.plot([low, high], [low, high], color="black", linewidth=1, linestyle="--")
        mae = result.metrics.get(f"{column}/mae")
        ax.set_title(column if mae is None else f"{column} (MAE {mae:.3g})")
        ax.set_xlabel(f"requested {column}")
        ax.set_ylabel(f"oracle-recovered {column}")
    return fig
