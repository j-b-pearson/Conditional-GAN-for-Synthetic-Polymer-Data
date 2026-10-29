"""Tests for the WGAN-GP gradient penalty (T3.1, ARCHITECTURE.md §2.3).

Acceptance (CLAUDE.md §6): the gradient penalty is a non-negative scalar, differentiates
w.r.t. the interpolates, and is ~0 for a critic that is exactly 1-Lipschitz.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from cgan_polymer.models.discriminator import Critic
from cgan_polymer.training.losses import gradient_penalty

FP_DIM = 2048
COND_DIM = 2
BATCH = 16
SEED = 0
DEVICE = torch.device("cpu")  # deterministic, no GPU needed for unit tests


class UnitNormLinearCritic(nn.Module):
    """A critic whose input-gradient L2 norm is exactly 1 everywhere.

    Computes ``f(x, cond) = x @ w`` with a fixed unit vector ``w`` (``||w||_2 == 1``), so
    ``grad_x f == w`` for all ``x`` and ``||grad_x f||_2 == 1`` exactly. ``cond`` is
    accepted (to satisfy the ``critic(interp, cond)`` contract) and ignored.

    Shapes: ``x -> [B, fp_dim]``, ``cond -> [B, cond_dim]``; returns ``[B, 1]``.
    """

    def __init__(self, fp_dim: int = FP_DIM, scale: float = 1.0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(SEED)
        w = torch.randn(fp_dim, 1, generator=generator, dtype=torch.float64)
        w = scale * w / w.norm(p=2)  # ||grad|| == scale
        # A buffer (not a Parameter): moved by .to()/.double(), and create_graph=True in
        # the penalty won't try to build a graph toward it.
        self.register_buffer("w", w)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return x @ self.w  # [B, fp_dim] @ [fp_dim, 1] -> [B, 1]


class HalfSquaredNormCritic(nn.Module):
    """A critic whose input-gradient equals its input: ``f(x) = 0.5 * ||x||_2^2``.

    Because ``grad_x f == x``, the penalty's gradient norm is ``||x||_2`` at whatever point
    the critic is differentiated, which lets a test pin *where* that point is.

    Shapes: ``x -> [B, fp_dim]``, ``cond -> [B, cond_dim]`` (ignored); returns ``[B, 1]``.
    """

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return 0.5 * (x**2).sum(dim=1, keepdim=True)


def test_gradient_penalty_zero_for_one_lipschitz_critic() -> None:
    """A critic with unit input-gradient norm yields GP ~ 0."""
    torch.manual_seed(SEED)
    critic = UnitNormLinearCritic(FP_DIM).to(DEVICE).double()
    real = torch.rand(BATCH, FP_DIM, dtype=torch.float64, device=DEVICE)
    fake = torch.rand(BATCH, FP_DIM, dtype=torch.float64, device=DEVICE)
    cond = torch.rand(BATCH, COND_DIM, dtype=torch.float64, device=DEVICE)

    gp = gradient_penalty(critic, real, fake, cond, DEVICE)

    assert gp.item() >= 0.0  # non-negative (mean of squares)
    assert gp.item() < 1e-10  # exactly 1-Lipschitz -> ~0 in float64


def test_gradient_penalty_positive_for_non_lipschitz_critic() -> None:
    """A steeper-than-1 linear critic yields a strictly positive, known GP."""
    torch.manual_seed(SEED)
    critic = UnitNormLinearCritic(FP_DIM, scale=3.0).to(DEVICE).double()  # ||grad|| == 3
    real = torch.rand(BATCH, FP_DIM, dtype=torch.float64, device=DEVICE)
    fake = torch.rand(BATCH, FP_DIM, dtype=torch.float64, device=DEVICE)
    cond = torch.rand(BATCH, COND_DIM, dtype=torch.float64, device=DEVICE)

    gp = gradient_penalty(critic, real, fake, cond, DEVICE)

    assert abs(gp.item() - 4.0) < 1e-8  # (||grad|| - 1)^2 = (3 - 1)^2 = 4


def test_gradient_penalty_is_scalar() -> None:
    """The gradient penalty reduces to a 0-dim scalar tensor."""
    torch.manual_seed(SEED)
    critic = UnitNormLinearCritic(FP_DIM).to(DEVICE).double()
    real = torch.rand(BATCH, FP_DIM, dtype=torch.float64, device=DEVICE)
    fake = torch.rand(BATCH, FP_DIM, dtype=torch.float64, device=DEVICE)
    cond = torch.rand(BATCH, COND_DIM, dtype=torch.float64, device=DEVICE)

    gp = gradient_penalty(critic, real, fake, cond, DEVICE)

    assert gp.ndim == 0


def test_gradient_penalty_backprops_into_critic() -> None:
    """The penalty is differentiable w.r.t. critic parameters (create_graph path)."""
    torch.manual_seed(SEED)
    # A trainable linear critic so we can check grads flow to its weights.
    critic = nn.Linear(FP_DIM + COND_DIM, 1).double()

    def critic_fn(x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return critic(torch.cat([x, cond], dim=1))

    real = torch.rand(BATCH, FP_DIM, dtype=torch.float64)
    fake = torch.rand(BATCH, FP_DIM, dtype=torch.float64)
    cond = torch.rand(BATCH, COND_DIM, dtype=torch.float64)

    gp = gradient_penalty(critic_fn, real, fake, cond, DEVICE)
    gp.backward()

    assert critic.weight.grad is not None
    assert torch.isfinite(critic.weight.grad).all()


def test_gradient_penalty_is_evaluated_at_the_interpolates() -> None:
    """The gradient is taken at x_hat = eps * real + (1 - eps) * fake, not at an endpoint."""
    critic = HalfSquaredNormCritic()
    real = torch.rand(BATCH, FP_DIM, dtype=torch.float64)
    fake = torch.rand(BATCH, FP_DIM, dtype=torch.float64)
    cond = torch.rand(BATCH, COND_DIM, dtype=torch.float64)

    torch.manual_seed(SEED)
    gp = gradient_penalty(critic, real, fake, cond, DEVICE)

    # Replay the penalty's per-sample eps draw; grad f(x_hat) == x_hat for this critic.
    torch.manual_seed(SEED)
    eps = torch.rand(BATCH, 1, device=DEVICE)
    x_hat = eps * real + (1.0 - eps) * fake
    expected = ((x_hat.norm(2, dim=1) - 1.0) ** 2).mean()
    at_real = ((real.norm(2, dim=1) - 1.0) ** 2).mean()

    assert torch.allclose(gp, expected)
    assert not torch.allclose(gp, at_real)  # the check can tell interpolates from endpoints


def test_gradient_penalty_backprops_through_real_critic() -> None:
    """GP works with the real Critic (LayerNorm + in-place LeakyReLU, double backward)."""
    torch.manual_seed(SEED)
    critic = Critic(fp_dim=FP_DIM, cond_dim=COND_DIM)
    real = (torch.rand(BATCH, FP_DIM) > 0.9).float()  # binary, like real fingerprints
    fake = torch.rand(BATCH, FP_DIM)  # continuous, like generator output
    cond = torch.rand(BATCH, COND_DIM) * 2.0 - 1.0  # minmax-scaled to [-1, 1]

    gp = gradient_penalty(critic, real, fake, cond, DEVICE)
    gp.backward()

    assert gp.ndim == 0
    assert torch.isfinite(gp) and gp.item() >= 0.0
    # The head bias only shifts the score by a constant, so it does not appear in
    # d score / d x and the penalty (correctly) gives it no gradient.
    head_bias = critic.net[-1].bias
    for name, param in critic.named_parameters():
        if param is head_bias:
            assert param.grad is None
            continue
        assert param.grad is not None, f"no gradient reached critic parameter {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient in {name}"


def test_gradient_penalty_can_return_mean_grad_norm() -> None:
    """return_grad_norm adds the detached mean ||grad||: 3 for a 3-Lipschitz linear critic."""
    torch.manual_seed(SEED)
    critic = UnitNormLinearCritic(FP_DIM, scale=3.0).to(DEVICE).double()
    real = torch.rand(BATCH, FP_DIM, dtype=torch.float64)
    fake = torch.rand(BATCH, FP_DIM, dtype=torch.float64)
    cond = torch.rand(BATCH, COND_DIM, dtype=torch.float64)

    gp, grad_norm = gradient_penalty(critic, real, fake, cond, DEVICE, return_grad_norm=True)

    assert abs(gp.item() - 4.0) < 1e-8
    assert abs(grad_norm.item() - 3.0) < 1e-8
    assert not grad_norm.requires_grad
