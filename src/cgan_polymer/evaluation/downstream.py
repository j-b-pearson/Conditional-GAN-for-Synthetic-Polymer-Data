"""Tier-4 downstream utility, the north star: does synthetic data help a real property model?

Implements EVALUATION.md Tier 4. For each seed:

1. **Baseline:** fit a regressor (fingerprint -> target property) on the real train split.
2. **Augmented:** fit the same regressor, same seed, on real train + synthetic rows. Synthetic
   rows are generated for real train condition rows resampled with replacement (whole rows, so
   only property combinations that really occur are requested), and are labelled with the
   *requested* target value. Rows are drawn either as-is (``train_rows``) or balanced across
   equal-width bins of the target (``target_balanced``), which requests more samples in sparse
   target ranges. See :func:`condition_row_weights`.
3. **TSTR:** fit it on the synthetic rows only (train on synthetic, test on real), a stringent
   sanity check.

Every model is scored on one real held-out split, never augmented: the **test** split for the
reported result, or the val split for checkpoint selection. The test split is sacred: nothing
is tuned or selected on it (DATA.md §3.5). Lift = baseline error - augmented
error, paired per seed, reported as mean ± sample std over seeds. ``downstream_rmse_lift``
(mean RMSE lift, in target units, higher is better) is the selection metric. During training
it is computed on the val split and logged as ``val/downstream_rmse_lift``
(``train.checkpoint.monitor``); the test split is scored once for the report (MLOPS.md §5.4).

Synthetic fingerprints are passed to the regressor continuous by default, per CLAUDE.md §9.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from cgan_polymer.data.preprocess import Scaler
from cgan_polymer.evaluation.conditioning import generate
from cgan_polymer.evaluation.validity import ArrayLike, binarize, to_numpy
from cgan_polymer.models.generator import Generator

SELECTION_METRIC = "downstream_rmse_lift"
REGRESSORS = ("random_forest", "hist_gb", "ridge")
CONDITION_SAMPLING = ("train_rows", "target_balanced")


def condition_row_weights(target: np.ndarray, mode: str, n_bins: int) -> np.ndarray | None:
    """Sampling probabilities over real train rows for the synthetic conditions.

    Args:
        target: Real target values of the train rows, shape ``[N]``.
        mode: ``"train_rows"`` (uniform over rows: the empirical distribution) or
            ``"target_balanced"`` (each of ``n_bins`` equal-width target bins gets equal total
            probability, shared among its rows).
        n_bins: Number of equal-width bins for ``"target_balanced"``.

    Returns:
        Probabilities, shape ``[N]``, or ``None`` for uniform sampling.

    Raises:
        ValueError: Unknown ``mode``.
    """
    if mode == "train_rows":
        return None
    if mode == "target_balanced":
        edges = np.linspace(target.min(), target.max(), n_bins + 1)
        bins = np.clip(np.digitize(target, edges[1:-1]), 0, n_bins - 1)
        weights = 1.0 / np.bincount(bins, minlength=n_bins)[bins]
        return weights / weights.sum()
    raise ValueError(f"Unknown condition_sampling '{mode}' (expected {CONDITION_SAMPLING}).")


def make_regressor(name: str, params: dict[str, Any], seed: int) -> Any:
    """Build an unfitted scikit-learn regressor.

    Args:
        name: ``"random_forest"`` (default; the standard fingerprint QSAR baseline),
            ``"hist_gb"`` (histogram gradient boosting) or ``"ridge"``.
        params: Keyword arguments for the estimator (``eval.downstream.regressor.params``).
        seed: ``random_state`` for the stochastic estimators (Ridge is deterministic).

    Raises:
        ValueError: Unknown ``name``.
    """
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, **params)
    if name == "hist_gb":
        return HistGradientBoostingRegressor(random_state=seed, **params)
    if name == "ridge":
        return Ridge(**params)
    raise ValueError(f"Unknown downstream regressor '{name}' (expected one of {REGRESSORS}).")


def _errors(model: Any, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(RMSE, MAE) of a fitted model on ``(x, y)``."""
    err = model.predict(x) - y
    return float(np.sqrt((err**2).mean())), float(np.abs(err).mean())


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value)."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def downstream_lift(
    generator: Generator,
    x_train: ArrayLike,
    y_train: ArrayLike,
    x_test: ArrayLike,
    y_test: ArrayLike,
    scaler: Scaler,
    *,
    target_index: int,
    z_dim: int,
    n_seeds: int,
    synthetic_ratio: float,
    condition_sampling: str,
    balance_bins: int,
    binarize_synthetic: bool,
    threshold: float,
    regressor_name: str,
    regressor_params: dict[str, Any],
    seed: int,
    include_tstr: bool = True,
    device: str = "cpu",
) -> dict[str, float]:
    """Run the augmentation-lift experiment over several seeds.

    Args:
        generator: Trained generator.
        x_train: Real train fingerprints, shape ``[N_train, fp_dim]``.
        y_train: Real train conditions in scaled space, shape ``[N_train, d_c]``.
        x_test: Real held-out fingerprints to score on (the test split for the report, val
            for checkpoint selection), shape ``[N_test, fp_dim]``. Never augmented.
        y_test: Their conditions in scaled space, shape ``[N_test, d_c]``.
        scaler: The persisted conditioning scaler (targets are scored in real units).
        target_index: Column of the target property in the condition matrix.
        z_dim: Latent dimension.
        n_seeds: Number of repeats; each reseeds the synthetic set and the regressor.
        synthetic_ratio: Synthetic rows per real train row.
        condition_sampling: How train condition rows are drawn; see
            :func:`condition_row_weights`.
        balance_bins: Target bins for ``"target_balanced"`` sampling.
        binarize_synthetic: Binarize synthetic fingerprints before fitting (default config:
            no; CLAUDE.md §9).
        threshold: Binarization threshold, used only if ``binarize_synthetic``.
        regressor_name: See :func:`make_regressor`.
        regressor_params: Estimator keyword arguments.
        seed: Base seed; repeat ``s`` uses ``seed + s``.
        include_tstr: Also fit the synthetic-only (TSTR) model. In-training checkpoint
            selection turns it off to save time.
        device: Device to run the generator on.

    Returns:
        ``downstream_rmse_lift`` (mean RMSE lift, target units) plus ``downstream/*``:
        mean/std of baseline, augmented and (if ``include_tstr``) TSTR RMSE and MAE, RMSE lift std, mean % RMSE lift,
        MAE lift mean/std, the fraction of seeds with positive RMSE lift, and the run sizes.

    Raises:
        ValueError: ``n_seeds < 1`` or ``synthetic_ratio <= 0``.
    """
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}.")
    if synthetic_ratio <= 0:
        raise ValueError(f"synthetic_ratio must be > 0, got {synthetic_ratio}.")
    x_tr = to_numpy(x_train).astype(np.float32)
    y_tr_scaled = to_numpy(y_train).astype(np.float32)
    x_te = to_numpy(x_test).astype(np.float32)
    y_tr = scaler.inverse_transform(y_tr_scaled)[:, target_index]
    y_te = scaler.inverse_transform(to_numpy(y_test))[:, target_index]
    n_synthetic = max(1, round(synthetic_ratio * len(x_tr)))
    row_weights = condition_row_weights(y_tr, condition_sampling, balance_bins)

    runs: dict[str, list[float]] = {
        key: []
        for key in (
            "baseline_rmse",
            "baseline_mae",
            "augmented_rmse",
            "augmented_mae",
            "rmse_lift",
            "rmse_lift_pct",
            "mae_lift",
        )
    }
    if include_tstr:
        runs.update({"tstr_rmse": [], "tstr_mae": []})
    for s in range(n_seeds):
        run_seed = seed + s
        rows = np.random.default_rng(run_seed).choice(
            len(y_tr_scaled), n_synthetic, replace=True, p=row_weights
        )
        cond = y_tr_scaled[rows]
        fake = generate(generator, cond, z_dim=z_dim, seed=run_seed, device=device).numpy()
        x_syn = binarize(fake, threshold).astype(np.float32) if binarize_synthetic else fake
        y_syn = scaler.inverse_transform(cond)[:, target_index]

        def fit(x: np.ndarray, y: np.ndarray, run_seed: int = run_seed) -> Any:
            return make_regressor(regressor_name, regressor_params, run_seed).fit(x, y)

        base_rmse, base_mae = _errors(fit(x_tr, y_tr), x_te, y_te)
        aug = fit(np.concatenate([x_tr, x_syn]), np.concatenate([y_tr, y_syn]))
        aug_rmse, aug_mae = _errors(aug, x_te, y_te)

        runs["baseline_rmse"].append(base_rmse)
        runs["baseline_mae"].append(base_mae)
        runs["augmented_rmse"].append(aug_rmse)
        runs["augmented_mae"].append(aug_mae)
        runs["rmse_lift"].append(base_rmse - aug_rmse)
        runs["rmse_lift_pct"].append(100.0 * (base_rmse - aug_rmse) / base_rmse)
        runs["mae_lift"].append(base_mae - aug_mae)
        if include_tstr:
            tstr_rmse, tstr_mae = _errors(fit(x_syn, y_syn), x_te, y_te)
            runs["tstr_rmse"].append(tstr_rmse)
            runs["tstr_mae"].append(tstr_mae)

    metrics: dict[str, float] = {}
    for key, values in runs.items():
        mean, std = _mean_std(values)
        metrics[f"downstream/{key}_mean"] = mean
        metrics[f"downstream/{key}_std"] = std
    metrics[SELECTION_METRIC] = metrics["downstream/rmse_lift_mean"]
    metrics["downstream/lift_positive_frac"] = float(np.mean(np.array(runs["rmse_lift"]) > 0))
    metrics["downstream/n_seeds"] = float(n_seeds)
    metrics["downstream/n_synthetic"] = float(n_synthetic)
    metrics["downstream/n_test"] = float(len(x_te))
    return metrics


def downstream_from_config(
    generator: Generator,
    x_train: ArrayLike,
    y_train: ArrayLike,
    x_test: ArrayLike,
    y_test: ArrayLike,
    scaler: Scaler,
    cfg: Any,
    device: str = "cpu",
    *,
    section: Any = None,
    include_tstr: bool = True,
) -> dict[str, float]:
    """:func:`downstream_lift` with settings read from ``cfg.eval.downstream``.

    ``section`` replaces ``cfg.eval.downstream`` (the evaluation suite passes a faster variant
    for in-training selection).

    Raises:
        ValueError: ``eval.downstream.target`` is not one of ``data.property_columns``.
    """
    ds = section if section is not None else cfg.eval.downstream
    columns = list(cfg.data.property_columns)
    if ds.target not in columns:
        raise ValueError(f"eval.downstream.target '{ds.target}' is not in {columns}.")
    return downstream_lift(
        generator,
        x_train,
        y_train,
        x_test,
        y_test,
        scaler,
        target_index=columns.index(ds.target),
        z_dim=cfg.model.z_dim,
        n_seeds=ds.n_seeds,
        synthetic_ratio=ds.synthetic_ratio,
        condition_sampling=ds.condition_sampling,
        balance_bins=ds.balance_bins,
        binarize_synthetic=ds.binarize_synthetic,
        threshold=cfg.eval.binarize_threshold,
        regressor_name=ds.regressor.name,
        regressor_params=ds.regressor.params.to_dict(),
        seed=cfg.eval.seed,
        include_tstr=include_tstr,
        device=device,
    )
