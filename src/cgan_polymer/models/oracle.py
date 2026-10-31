"""Property Oracle: a frozen surrogate used for EVALUATION ONLY (ARCHITECTURE.md §2.6).

The oracle is a small MLP mapping a fingerprint to a physical property. It exists purely
to *evaluate* conditioning fidelity — generated fingerprints are passed through it and the
recovered property is compared to the requested conditioning value (see EVALUATION.md,
Tier 3).

.. warning::
   The oracle must NEVER be used inside the adversarial loop and must NEVER provide a
   training signal to the generator or critic. It is trained once on **real data only**,
   then frozen. Using it as a GAN loss term would leak the evaluation metric into training
   and invalidate every conditioning result. See ``CLAUDE.md`` §9 and ARCHITECTURE.md §2.6.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import torch
from torch import nn


class Oracle(nn.Module):
    """Frozen property surrogate ``Oracle(x) -> property`` (eval-only).

    Shapes: ``x: [B, fp_dim]`` (continuous fingerprints); returns ``[B, 1]`` predicted
    property values (in scaled space, matching the conditioning scaler). Hidden layers
    are ``Linear -> ReLU`` blocks with an optional dropout for regularization in the
    small-data regime.

    Args:
        fp_dim: Fingerprint (input) dimension.
        hidden_dims: Widths of the hidden layers, in order.
        dropout: Dropout probability applied after each hidden activation.
    """

    def __init__(
        self,
        fp_dim: int = 2048,
        hidden_dims: tuple[int, ...] = (512, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.fp_dim = fp_dim

        dims = [fp_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for in_dim, out_dim in pairwise(dims):
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(inplace=True)]
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], 1))  # single-property regression head
        self.net = nn.Sequential(*layers)

    @classmethod
    def from_config(cls, cfg: Any) -> Oracle:
        """Construct an Oracle from a resolved config object.

        Reads ``model.fingerprint_dim`` and the ``model.oracle`` block (``hidden_dims``,
        ``dropout``), so no dimensions are hardcoded at call sites. Training
        hyperparameters live in ``model.oracle.fit`` and are passed to :meth:`fit`.

        Raises:
            AttributeError: The config has no ``model.oracle`` block (no silent defaults).
        """
        model = cfg.model
        oracle_cfg = model.oracle
        return cls(
            fp_dim=model.fingerprint_dim,
            hidden_dims=tuple(oracle_cfg.hidden_dims),
            dropout=oracle_cfg.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the property from a fingerprint.

        Args:
            x: Fingerprints, shape ``[B, fp_dim]`` (continuous).

        Returns:
            Predicted property values, shape ``[B, 1]`` (scaled space).
        """
        return self.net(x)

    def fit(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        epochs: int,
        lr: float,
        weight_decay: float,
        batch_size: int,
        device: torch.device | str = "cpu",
    ) -> list[float]:
        """Train the oracle on real ``(fingerprint, property)`` pairs.

        Trains with Adam and mean-squared error. This is the only place the oracle sees
        data, and that data must be **real** (never synthetic) to keep the evaluation
        honest. After fitting, call :meth:`freeze` before using it for inference.

        The training hyperparameters have no defaults: pass them from config, e.g.
        ``oracle.fit(x, y, **cfg.model.oracle.fit.to_dict())``.

        Args:
            x: Real fingerprints, shape ``[N, fp_dim]``.
            y: Real property targets, shape ``[N, 1]`` or ``[N]`` (scaled space).
            epochs: Number of training epochs.
            lr: Adam learning rate.
            weight_decay: L2 regularization (helps in the small-data regime).
            batch_size: Mini-batch size.
            device: Device to train on.

        Returns:
            The per-epoch mean training loss (length ``epochs``).
        """
        device = torch.device(device)
        self.to(device)
        if y.ndim == 1:
            y = y.unsqueeze(1)
        x = x.to(device)
        y = y.to(device)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()
        n = x.size(0)

        self.train()
        history: list[float] = []
        for _ in range(epochs):
            permutation = torch.randperm(n, device=device)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = permutation[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                preds = self(x[idx])
                loss = loss_fn(preds, y[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                batches += 1
            history.append(epoch_loss / max(batches, 1))
        return history

    def freeze(self) -> Oracle:
        """Freeze the oracle for inference: eval mode and no parameter gradients.

        Returns ``self`` so calls can be chained. After freezing, the oracle produces
        deterministic predictions and cannot be updated — the intended state whenever it
        touches synthetic data.
        """
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)
        return self

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen-inference path: predict properties without tracking gradients.

        Args:
            x: Fingerprints, shape ``[B, fp_dim]`` (typically generated, continuous).

        Returns:
            Predicted property values, shape ``[B, 1]`` (scaled space).
        """
        was_training = self.training
        self.eval()
        preds = self(x)
        if was_training:
            self.train()
        return preds
