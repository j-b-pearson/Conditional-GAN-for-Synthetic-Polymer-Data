"""Conditional critic (discriminator) for the WGAN-GP (ARCHITECTURE.md §2.2).

The critic scores a (fingerprint, conditioning) pair with an unbounded real number.
Three golden rules (``CLAUDE.md`` §3) are enforced here:

* **LayerNorm, never BatchNorm** — the gradient penalty is a per-sample constraint, and
  BatchNorm couples samples within a batch, breaking it. This module refuses to build a
  BatchNorm critic.
* **Linear head** — the output is a raw score, not a probability; no sigmoid/tanh.
* **No weight clipping** — Lipschitz control comes from the gradient penalty, elsewhere.

All dimensions are read from config, never hardcoded.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import torch
from torch import nn


def _make_norm(norm: str, num_features: int) -> nn.Module:
    """Build the critic hidden-layer normalization named by ``norm``.

    Args:
        norm: ``"layernorm"`` or ``"none"``. ``"batchnorm"`` is explicitly rejected.
        num_features: Feature dimension the norm operates over.

    Returns:
        The corresponding ``nn.Module`` (``nn.Identity`` for ``"none"``).

    Raises:
        ValueError: ``norm`` is ``"batchnorm"`` (forbidden in the critic) or unknown.
    """
    key = norm.lower()
    if key == "layernorm":
        return nn.LayerNorm(num_features)
    if key == "none":
        return nn.Identity()
    if key == "batchnorm":
        raise ValueError(
            "BatchNorm is forbidden in the WGAN-GP critic: it couples samples within a "
            "batch and breaks the per-sample gradient penalty. Use 'layernorm' "
            "(CLAUDE.md §3)."
        )
    raise ValueError(f"Unsupported critic norm '{norm}' (layernorm|none).")


class Critic(nn.Module):
    """Conditional critic ``D(x, cond) -> score``.

    Shapes: ``x: [B, fp_dim]``, ``cond: [B, cond_dim]``; returns ``[B, 1]``, an
    unbounded real score (no output activation). Hidden layers are
    ``Linear -> LayerNorm -> LeakyReLU`` blocks.

    Args:
        fp_dim: Fingerprint (input) dimension.
        cond_dim: Conditioning dimension (== number of property columns).
        hidden_dims: Widths of the hidden layers, in order.
        norm: Hidden-layer normalization; must be ``"layernorm"`` (or ``"none"``).
        leaky_slope: Negative slope for the LeakyReLU activations.
        output_activation: Must be ``"none"`` — the critic head is linear.

    Raises:
        ValueError: ``norm`` is BatchNorm, or ``output_activation`` is not ``"none"``.
    """

    def __init__(
        self,
        fp_dim: int = 2048,
        cond_dim: int = 2,
        hidden_dims: tuple[int, ...] = (1024, 512, 256),
        norm: str = "layernorm",
        leaky_slope: float = 0.2,
        output_activation: str = "none",
    ) -> None:
        super().__init__()
        if output_activation.lower() != "none":
            raise ValueError(
                "Critic output must be linear (output_activation='none'); a critic "
                f"produces an unbounded score, not a probability. Got '{output_activation}'."
            )
        self.fp_dim = fp_dim
        self.cond_dim = cond_dim

        dims = [fp_dim + cond_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for in_dim, out_dim in pairwise(dims):
            layers += [
                nn.Linear(in_dim, out_dim),
                _make_norm(norm, out_dim),
                nn.LeakyReLU(leaky_slope, inplace=True),
            ]
        layers += [nn.Linear(dims[-1], 1)]  # linear head, no activation
        self.net = nn.Sequential(*layers)

    @classmethod
    def from_config(cls, cfg: Any) -> Critic:
        """Construct a Critic from a resolved config object.

        Reads ``model.fingerprint_dim``, ``model.cond_dim`` and the
        ``model.discriminator.*`` block, so no dimensions are hardcoded at call sites.
        """
        model = cfg.model
        disc = model.discriminator
        return cls(
            fp_dim=model.fingerprint_dim,
            cond_dim=model.cond_dim,
            hidden_dims=tuple(disc.hidden_dims),
            norm=disc.norm,
            leaky_slope=disc.leaky_slope,
            output_activation=disc.output_activation,
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Score fingerprints conditioned on ``cond``.

        Args:
            x: Fingerprints, shape ``[B, fp_dim]`` (continuous or binarized).
            cond: Conditioning vector, shape ``[B, cond_dim]``.

        Returns:
            Critic scores, shape ``[B, 1]``, unbounded (linear head).
        """
        return self.net(torch.cat([x, cond], dim=1))
