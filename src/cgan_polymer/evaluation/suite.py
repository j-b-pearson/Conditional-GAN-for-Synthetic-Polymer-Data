"""The evaluation suite: run Tiers 2-5 for a generator, and the in-training selection hook.

:func:`evaluate_generator` produces the consolidated report used by ``make eval``
(``scripts/evaluate.py``). Tier 1 (training health) comes from the checkpoint, not from here.
Tier 4 is scored on the **test** split: this is the reported result.

:func:`make_selection_eval_fn` builds the Trainer's ``eval_fn``: Tier 4 only, scored on the
**val** split, with faster settings (``eval.selection``), logged as ``val/*``. Checkpoints
are selected on ``val/downstream_rmse_lift`` so that nothing is chosen by test performance
(MLOPS.md §5.4, DATA.md §3.5).

Key prefixes: ``tier2/``, ``tier3/``, ``test/`` (Tier 4), ``summary/`` (simple pass/fail
checks), and ``val/`` for selection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from cgan_polymer.data.dataset import PolymerFPDataset, load_splits
from cgan_polymer.data.preprocess import SCALER_FILENAME, Scaler, load_scaler
from cgan_polymer.evaluation.acceptance import acceptance_checks
from cgan_polymer.evaluation.conditioning import (
    conditioning_from_config,
    fit_oracles,
    generate,
    oracle_noise_floor,
    scatter_figure,
)
from cgan_polymer.evaluation.distribution import (
    baseline_distribution_from_config,
    distribution_from_config,
)
from cgan_polymer.evaluation.downstream import SELECTION_METRIC, downstream_from_config
from cgan_polymer.evaluation.validity import validity_from_config
from cgan_polymer.evaluation.visualize import overlay_from_config
from cgan_polymer.models.generator import Generator
from cgan_polymer.models.oracle import Oracle
from cgan_polymer.utils.config import merge_config

# Policy, not a hyperparameter: checkpoint selection never looks at the test split.
SELECTION_SPLIT = "val"
REPORT_SPLIT = "test"


@dataclass
class EvalData:
    """The real splits and the persisted scaler every tier needs."""

    train: PolymerFPDataset
    val: PolymerFPDataset
    test: PolymerFPDataset
    scaler: Scaler

    @classmethod
    def from_config(cls, cfg: Any) -> EvalData:
        """Load the processed splits (checked against the config) and the training scaler.

        Raises:
            FileNotFoundError: Processed data, manifest, or scaler missing (run ``make data``).
            ValueError: Processed data or scaler does not match the config.
        """
        splits = load_splits(cfg)
        scaler = load_scaler(
            Path(cfg.data.processed_dir) / SCALER_FILENAME, list(cfg.data.property_columns)
        )
        return cls(splits["train"], splits["val"], splits["test"], scaler)


@dataclass
class SuiteResult:
    """Scalar metrics (W&B-loggable) plus the figures of the report."""

    metrics: dict[str, Any] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)


def _prefixed(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}{key}": value for key, value in metrics.items()}


def evaluate_generator(
    generator: Generator,
    data: EvalData,
    cfg: Any,
    *,
    oracles: dict[str, Oracle] | None = None,
    device: str = "cpu",
    with_figures: bool = True,
) -> SuiteResult:
    """Run Tiers 2-5 against a trained generator.

    - Tier 2: one synthetic sample per real train condition, compared with the real train set
      (equal-size sets, so the Fréchet distance is comparable across runs).
    - Tier 3: per-property oracles fit on train (unless ``oracles`` is given), their val noise
      floor, and the conditioning sweep over train conditions.
    - Tier 4: augmentation lift and TSTR scored on the **test** split.
    - Tier 5: UMAP/t-SNE overlay of the Tier-2 sets, coloured by the downstream target.

    Call :func:`~cgan_polymer.utils.seed.seed_everything` first for reproducible oracles.

    Args:
        generator: Trained generator.
        data: Real splits and scaler (:meth:`EvalData.from_config`).
        cfg: Resolved config.
        oracles: Pre-fitted frozen oracles to reuse; fitted on train when omitted.
        device: Device for the generator and oracles.
        with_figures: Build the Tier-3 scatter and Tier-5 overlay.

    Returns:
        A :class:`SuiteResult` with ``tier2/*`` (including the independent-bits
        ``baseline_*`` reference), ``tier3/*``, ``test/*`` and ``summary/*`` (including the
        ``eval.acceptance`` checks, :mod:`cgan_polymer.evaluation.acceptance`) metrics and,
        if requested, ``tier3/conditioning_scatter`` and ``tier5/overlay`` figures.
    """
    columns = list(cfg.data.property_columns)
    train, val, test, scaler = data.train, data.val, data.test, data.scaler
    result = SuiteResult()

    # Tier 2
    synthetic = generate(
        generator, train.y, z_dim=cfg.model.z_dim, seed=cfg.eval.seed, device=device
    )
    validity = validity_from_config(train.X, synthetic, cfg)
    validity["collapse_reasons"] = ",".join(validity["collapse_reasons"])
    result.metrics.update(_prefixed("tier2/", validity))
    result.metrics.update(_prefixed("tier2/", distribution_from_config(train.X, synthetic, cfg)))
    baseline = baseline_distribution_from_config(train.X, len(synthetic), cfg)
    result.metrics.update(_prefixed("tier2/", baseline))

    # Tier 3
    if oracles is None:
        oracles = fit_oracles(train.X, train.y, cfg, device=device)
    result.metrics.update(_prefixed("tier3/", oracle_noise_floor(oracles, val.X, val.y, scaler)))
    conditioning = conditioning_from_config(generator, oracles, train.y, scaler, cfg, device)
    result.metrics.update(_prefixed("tier3/", conditioning.metrics))

    # Tier 4 (the reported north-star result)
    lift = downstream_from_config(
        generator, train.X, train.y, test.X, test.y, scaler, cfg, device=device
    )
    result.metrics.update(_prefixed(f"{REPORT_SPLIT}/", lift))

    result.metrics.update(
        {
            "summary/tier2_no_collapse": not validity["collapse"],
            **{
                f"summary/tier3_{column}_beats_shuffled": conditioning.metrics[
                    f"{column}/beats_shuffled"
                ]
                for column in columns
            },
            "summary/tier4_positive_lift": lift[SELECTION_METRIC] > 0,
        }
    )
    if "acceptance" in cfg.eval:
        result.metrics.update(acceptance_checks(result.metrics, cfg))

    if with_figures:
        result.figures["tier3/conditioning_scatter"] = scatter_figure(conditioning)
        target = cfg.eval.downstream.target
        target_real = scaler.inverse_transform(train.y.numpy())[:, columns.index(target)]
        result.figures["tier5/overlay"] = overlay_from_config(
            train.X,
            synthetic,
            cfg,
            color_values=np.concatenate([target_real, target_real]),
            color_label=target,
        )
    return result


def make_selection_eval_fn(cfg: Any, data: EvalData) -> Callable[[Generator, int], dict]:
    """Build the Trainer ``eval_fn`` that computes the checkpoint selection metric.

    Runs Tier 4 on the **val** split with ``eval.selection.downstream`` merged over
    ``eval.downstream`` (fewer seeds and trees), and without TSTR unless
    ``eval.selection.include_tstr``. Keys are prefixed ``val/``, so the selection metric is
    ``val/downstream_rmse_lift`` (``train.checkpoint.monitor``).
    """
    selection = cfg.eval.selection
    section = merge_config(cfg.eval.downstream, selection.downstream)
    train, val = data.train, data.val

    def eval_fn(generator: Generator, epoch: int) -> dict[str, float]:
        device = str(next(generator.parameters()).device)
        lift = downstream_from_config(
            generator,
            train.X,
            train.y,
            val.X,
            val.y,
            data.scaler,
            cfg,
            device=device,
            section=section,
            include_tstr=selection.include_tstr,
        )
        return _prefixed(f"{SELECTION_SPLIT}/", lift)

    return eval_fn
