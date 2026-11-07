"""Inference: generate fingerprints for a target property from a trained generator.

:class:`ServingModel` is the one object both ``scripts/generate.py`` and the demo app use. It
pairs the generator with the **persisted training scaler** (CLAUDE.md §3: never re-fit) and a
real reference set, and can be built from

- a serving bundle (:mod:`cgan_polymer.registry.bundle`; what the model repo holds), which
  also carries frozen oracles for "recovered property" diagnostics, or
- a local checkpoint plus the processed data it was trained on (no oracles).

Targets are given in real units, keyed by property column. A column left out is set to its
training median, and a value outside the training range is refused unless extrapolation is
explicitly allowed: the generator has never seen such conditions.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure

from cgan_polymer.data.preprocess import SCALER_FILENAME, Scaler, hash_processed_dir, load_scaler
from cgan_polymer.evaluation.conditioning import generate, predict_properties
from cgan_polymer.evaluation.validity import binarize, validity_from_config
from cgan_polymer.evaluation.visualize import embed_2d, overlay_figure
from cgan_polymer.models.generator import Generator
from cgan_polymer.models.oracle import Oracle
from cgan_polymer.registry.bundle import (
    CHECKPOINT_FILENAME,
    ORACLES_FILENAME,
    REFERENCE_FILENAME,
    load_oracles,
)
from cgan_polymer.training.callbacks import load_checkpoint
from cgan_polymer.utils.config import Config

logger = logging.getLogger(__name__)

# Validity metrics shown with a generation (the rest are evaluation-report detail).
SUMMARY_KEYS = (
    "mean_bits_set_real",
    "mean_bits_set_synthetic",
    "bit_profile_corr",
    "nn_tanimoto_mean",
    "exact_copy_frac",
    "unique_frac",
    "internal_tanimoto_mean",
    "collapse",
)


@dataclass
class GenerationResult:
    """One generation request and its diagnostics.

    Attributes:
        columns: Property columns, in conditioning order.
        requested: Requested properties in real units, shape ``[d_c]``.
        fingerprints: Continuous generator output in ``(0, 1)``, shape ``[N, fp_dim]``.
        bits: Fingerprints binarized at ``eval.binarize_threshold``, ``uint8 [N, fp_dim]``.
        recovered: Oracle-recovered properties in real units, ``[N, d_c]`` (None without
            oracles).
        summary: Bit statistics vs the real reference set (see :data:`SUMMARY_KEYS`).
        seed: Noise seed.
    """

    columns: list[str]
    requested: np.ndarray
    fingerprints: np.ndarray
    bits: np.ndarray
    recovered: np.ndarray | None
    summary: dict[str, Any] = field(default_factory=dict)
    seed: int = 0


class ServingModel:
    """A trained generator with its scaler, reference set and optional oracles.

    Args:
        generator: Trained generator (put in eval mode here).
        scaler: The persisted training scaler for the conditioning columns.
        cfg: The training config snapshot (model dims, ``eval`` settings, columns).
        reference_bits: Real train fingerprints, binary, shape ``[N_ref, fp_dim]``.
        reference_properties: Their properties in real units, shape ``[N_ref, d_c]``.
        oracles: Frozen oracles keyed by column, for recovered-property diagnostics.
        device: Device to run the generator and oracles on.
    """

    def __init__(
        self,
        generator: Generator,
        scaler: Scaler,
        cfg: Config,
        *,
        reference_bits: np.ndarray,
        reference_properties: np.ndarray,
        oracles: dict[str, Oracle] | None = None,
        device: str = "cpu",
    ) -> None:
        self.cfg = cfg
        self.columns = list(cfg.data.property_columns)
        if reference_properties.shape[1] != len(self.columns):
            raise ValueError(
                f"Reference properties have {reference_properties.shape[1]} columns, "
                f"expected {self.columns}."
            )
        self.device = device
        self.generator = generator.to(device).eval()
        self.scaler = scaler
        self.reference_bits = np.asarray(reference_bits, dtype=np.uint8)
        self.reference_properties = np.asarray(reference_properties, dtype=np.float64)
        self.oracles = {c: o.to(device) for c, o in oracles.items()} if oracles else None
        self._projector: Any = None

    @classmethod
    def from_bundle(cls, directory: str | Path, device: str = "cpu") -> ServingModel:
        """Load a serving bundle (as staged by ``push_model.py`` or pulled from the Hub)."""
        directory = Path(directory)
        checkpoint = load_checkpoint(directory / CHECKPOINT_FILENAME)
        cfg = Config(checkpoint["config"])
        generator = Generator.from_config(cfg)
        generator.load_state_dict(checkpoint["generator"])
        reference = np.load(directory / REFERENCE_FILENAME, allow_pickle=False)
        if list(reference["columns"]) != list(cfg.data.property_columns):
            raise ValueError("Bundle reference set and checkpoint disagree on property columns.")
        bits = np.unpackbits(reference["bits"], axis=1)[:, : int(reference["fp_dim"])]
        return cls(
            generator,
            load_scaler(directory / SCALER_FILENAME, list(cfg.data.property_columns)),
            cfg,
            reference_bits=bits,
            reference_properties=reference["properties"],
            oracles=load_oracles(directory / ORACLES_FILENAME, cfg),
            device=device,
        )

    @classmethod
    def from_checkpoint(
        cls, cfg: Any, checkpoint_path: str | Path, device: str = "cpu"
    ) -> ServingModel:
        """Load a local checkpoint with the processed data in ``cfg.data.processed_dir``.

        Raises:
            ValueError: The processed data is not the dataset the checkpoint was trained on
                (its scaler would silently mis-condition the generator).
        """
        checkpoint = load_checkpoint(checkpoint_path)
        processed_dir = Path(cfg.data.processed_dir)
        trained_on = checkpoint.get("extra", {}).get("data_manifest_sha256")
        if trained_on is not None and trained_on != hash_processed_dir(processed_dir):
            raise ValueError(
                f"Checkpoint {checkpoint_path} was trained on a different processed dataset "
                f"than {processed_dir}; refusing to pair it with that scaler."
            )
        train_cfg = Config(checkpoint["config"])
        generator = Generator.from_config(train_cfg)
        generator.load_state_dict(checkpoint["generator"])
        x_train = np.load(processed_dir / "X_train.npy")
        return cls(
            generator,
            load_scaler(processed_dir / SCALER_FILENAME, list(train_cfg.data.property_columns)),
            train_cfg,
            reference_bits=binarize(x_train, train_cfg.eval.binarize_threshold),
            reference_properties=np.load(processed_dir / "y_raw_train.npy"),
            device=device,
        )

    def ranges(self) -> dict[str, tuple[float, float]]:
        """Training range ``(min, max)`` of each property, in real units."""
        lows, highs = self.reference_properties.min(0), self.reference_properties.max(0)
        return {c: (float(lo), float(hi)) for c, lo, hi in zip(self.columns, lows, highs)}

    def medians(self) -> dict[str, float]:
        """Training median of each property, the default for an unspecified target."""
        medians = np.median(self.reference_properties, axis=0)
        return {c: float(m) for c, m in zip(self.columns, medians)}

    def resolve_targets(
        self, targets: dict[str, float], *, allow_extrapolation: bool = False
    ) -> np.ndarray:
        """Complete and check a target dict; returns real-unit conditions, shape ``[d_c]``.

        Raises:
            ValueError: An unknown column, a non-finite value, or (unless
                ``allow_extrapolation``) a value outside the training range.
        """
        unknown = set(targets) - set(self.columns)
        if unknown:
            raise ValueError(f"Unknown property {sorted(unknown)}; expected {self.columns}.")
        medians, ranges = self.medians(), self.ranges()
        values = []
        for column in self.columns:
            value = float(targets.get(column, medians[column]))
            low, high = ranges[column]
            if not np.isfinite(value):
                raise ValueError(f"{column} target must be finite, got {value}.")
            if not allow_extrapolation and not low <= value <= high:
                raise ValueError(
                    f"{column}={value:g} is outside the training range [{low:g}, {high:g}]; "
                    "the generator never saw such conditions."
                )
            values.append(value)
        return np.array(values)

    def generate(
        self,
        targets: dict[str, float],
        n: int,
        *,
        seed: int,
        allow_extrapolation: bool = False,
    ) -> GenerationResult:
        """Generate ``n`` fingerprints for one target (real units) and diagnose them.

        Args:
            targets: Requested properties by column; missing columns use the median.
            n: Number of fingerprints (>= 1).
            seed: Noise seed (same seed, same fingerprints).
            allow_extrapolation: Accept targets outside the training range.

        Returns:
            A :class:`GenerationResult` (``fingerprints``: ``[n, fp_dim]``).

        Raises:
            ValueError: ``n < 1`` or an invalid target (see :meth:`resolve_targets`).
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}.")
        requested = self.resolve_targets(targets, allow_extrapolation=allow_extrapolation)
        cond = self.scaler.transform(np.tile(requested, (n, 1))).astype(np.float32)
        fake = generate(
            self.generator, cond, z_dim=self.cfg.model.z_dim, seed=seed, device=self.device
        ).numpy()
        threshold = self.cfg.eval.binarize_threshold
        recovered = None
        if self.oracles is not None:
            inputs = (
                binarize(fake, threshold) if self.cfg.eval.conditioning.binarize_inputs else fake
            )
            recovered = self.scaler.inverse_transform(predict_properties(self.oracles, inputs))
        validity = validity_from_config(self.reference_bits.astype(np.float32), fake, self.cfg)
        return GenerationResult(
            columns=self.columns,
            requested=requested,
            fingerprints=fake,
            bits=binarize(fake, threshold).astype(np.uint8),
            recovered=recovered,
            summary={key: validity[key] for key in SUMMARY_KEYS},
            seed=seed,
        )

    def _project(self, bits: np.ndarray) -> np.ndarray:
        """2-D coordinates of ``[reference; bits]`` with the configured projection.

        UMAP is fitted once on the reference set and new samples are transformed into it, so
        the real cloud stays put between requests. t-SNE cannot transform, so it re-embeds.
        """
        vis = self.cfg.eval.visualize
        params = vis.get(vis.method).to_dict()
        seed = self.cfg.eval.seed
        if vis.method != "umap":
            return embed_2d(
                self.reference_bits, bits, method=vis.method, threshold=0.5, seed=seed,
                params=params,
            )  # fmt: skip
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="gradient function is not yet implemented")
            warnings.filterwarnings("ignore", message="n_jobs value .* overridden")
            if self._projector is None:
                import umap

                self._projector = umap.UMAP(
                    n_components=2, metric="jaccard", random_state=seed, **params
                ).fit(self.reference_bits.astype(bool))
                self._reference_coords = self._projector.embedding_
            synthetic = self._projector.transform(bits.astype(bool))
        return np.concatenate([self._reference_coords, synthetic])

    def overlay(self, result: GenerationResult, color_by: str | None = None) -> Figure:
        """Real reference set vs the generated samples in 2-D, coloured by a property.

        Args:
            result: A :meth:`generate` result.
            color_by: Property column to colour by (default ``eval.downstream.target``).

        Returns:
            A Matplotlib ``Figure``.
        """
        column = color_by or self.cfg.eval.downstream.target
        j = self.columns.index(column)
        coords = self._project(result.bits)
        values = np.concatenate(
            [self.reference_properties[:, j], np.full(len(result.bits), result.requested[j])]
        )
        return overlay_figure(
            coords,
            len(self.reference_bits),
            color_values=values,
            color_label=column,
            title=f"Generated at {column}={result.requested[j]:g} vs real training set",
        )


def resolve_device(device: str) -> str:
    """``auto`` → ``cuda`` when available, else ``cpu``; anything else is returned as is."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
