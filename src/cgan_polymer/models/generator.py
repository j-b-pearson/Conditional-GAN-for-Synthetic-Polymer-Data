"""Conditional generator for the WGAN-GP (ARCHITECTURE.md §2.2).

The generator maps a latent noise vector and a conditioning vector to a
pseudo-continuous fingerprint in ``(0, 1)``. Per ``CLAUDE.md`` §3, BatchNorm is
permitted here (it is forbidden only in the critic), and the sigmoid head bounds every
bit to ``(0, 1)``. All dimensions are read from config, never hardcoded.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import torch
from torch import nn


def _make_norm(norm: str, num_features: int) -> nn.Module:
    """Build the hidden-layer normalization module named by ``norm``.

    Args:
        norm: One of ``"batchnorm"``, ``"layernorm"``, or ``"none"``.
        num_features: Feature dimension the norm operates over.

    Returns:
        The corresponding ``nn.Module`` (``nn.Identity`` for ``"none"``).

    Raises:
        ValueError: ``norm`` is not a recognized option.
    """
    key = norm.lower()
    if key == "batchnorm":
        return nn.BatchNorm1d(num_features)
    if key == "layernorm":
        return nn.LayerNorm(num_features)
    if key == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported generator norm '{norm}' (batchnorm|layernorm|none).")


def _make_output_activation(activation: str) -> nn.Module:
    """Build the output activation named by ``activation`` (``"sigmoid"`` or ``"none"``)."""
    key = activation.lower()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported generator output activation '{activation}' (sigmoid|none).")


class Generator(nn.Module):
    """Conditional generator ``G(z, cond) -> fingerprint``.

    Shapes: ``z: [B, z_dim]``, ``cond: [B, cond_dim]``; returns ``[B, fp_dim]`` with
    every element in ``(0, 1)`` (sigmoid head). Hidden layers are
    ``Linear -> norm -> LeakyReLU`` blocks.

    Args:
        z_dim: Latent noise dimension.
        cond_dim: Conditioning dimension (== number of property columns).
        fp_dim: Fingerprint (output) dimension.
        hidden_dims: Widths of the hidden layers, in order.
        norm: Hidden-layer normalization (``"batchnorm"`` per spec).
        leaky_slope: Negative slope for the LeakyReLU activations.
        output_activation: Output head activation (``"sigmoid"`` per spec).
    """

    def __init__(
        self,
        z_dim: int = 128,
        cond_dim: int = 2,
        fp_dim: int = 2048,
        hidden_dims: tuple[int, ...] = (256, 512, 1024),
        norm: str = "batchnorm",
        leaky_slope: float = 0.2,
        output_activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.cond_dim = cond_dim
        self.fp_dim = fp_dim

        dims = [z_dim + cond_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for in_dim, out_dim in pairwise(dims):
            layers += [
                nn.Linear(in_dim, out_dim),
                _make_norm(norm, out_dim),
                nn.LeakyReLU(leaky_slope, inplace=True),
            ]
        layers += [nn.Linear(dims[-1], fp_dim), _make_output_activation(output_activation)]
        self.net = nn.Sequential(*layers)

    @classmethod
    def from_config(cls, cfg: Any) -> Generator:
        """Construct a Generator from a resolved config object.

        Reads ``model.z_dim``, ``model.cond_dim``, ``model.fingerprint_dim`` and the
        ``model.generator.*`` block, so no dimensions are hardcoded at call sites.
        """
        model = cfg.model
        gen = model.generator
        return cls(
            z_dim=model.z_dim,
            cond_dim=model.cond_dim,
            fp_dim=model.fingerprint_dim,
            hidden_dims=tuple(gen.hidden_dims),
            norm=gen.norm,
            leaky_slope=gen.leaky_slope,
            output_activation=gen.output_activation,
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Generate fingerprints from noise and conditioning.

        Args:
            z: Latent noise, shape ``[B, z_dim]``.
            cond: Conditioning vector, shape ``[B, cond_dim]``.

        Returns:
            Fingerprints, shape ``[B, fp_dim]``, each element in ``(0, 1)``.
        """
        return self.net(torch.cat([z, cond], dim=1))
