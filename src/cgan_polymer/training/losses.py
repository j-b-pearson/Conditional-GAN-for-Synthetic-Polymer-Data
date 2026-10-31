"""WGAN-GP losses and the gradient penalty (ARCHITECTURE.md §2.3).

Implements the Wasserstein critic/generator objectives and the two-sided gradient
penalty that enforces the 1-Lipschitz constraint. Per ``CLAUDE.md`` §3 this project uses
the **gradient penalty** for Lipschitz control — never weight clipping.

The loss functions take **already-reduced scalar** critic scores (batch means), matching
the training loop, which computes ``d_real = critic(...).mean()`` and ``d_fake =
critic(...).mean()`` for logging anyway. The gradient penalty returns its own scalar mean.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

# A conditional critic: ``critic(x, cond) -> [B, 1]``.
CriticFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def critic_loss(
    d_real: torch.Tensor,
    d_fake: torch.Tensor,
    gp: torch.Tensor,
    lambda_gp: float,
) -> torch.Tensor:
    """WGAN-GP critic loss (a scalar): ``d_fake - d_real + lambda_gp * gp``.

    The critic minimizes this: it wants a high score on real samples (``d_real``) and a
    low score on generated samples (``d_fake``), with the gradient penalty ``gp`` pulling
    its input-gradient norm toward 1. Reduction is the caller's responsibility — the
    arguments are batch-mean scalars, not per-sample scores.

    Args:
        d_real: Mean critic score on real samples (0-dim tensor).
        d_fake: Mean critic score on generated samples (0-dim tensor).
        gp: Gradient penalty (0-dim tensor, non-negative).
        lambda_gp: Gradient-penalty coefficient (``10`` per spec).

    Returns:
        The scalar critic loss.
    """
    return d_fake - d_real + lambda_gp * gp


def generator_loss(d_fake: torch.Tensor) -> torch.Tensor:
    """WGAN-GP generator loss (a scalar): ``-d_fake``.

    The generator minimizes this, i.e. it pushes the critic's score on generated samples
    up. ``d_fake`` is the batch-mean critic score on generated samples.

    Args:
        d_fake: Mean critic score on generated samples (0-dim tensor).

    Returns:
        The scalar generator loss.
    """
    return -d_fake


def gradient_penalty(
    critic: CriticFn,
    real: torch.Tensor,
    fake: torch.Tensor,
    cond: torch.Tensor,
    device: torch.device | str,
    *,
    return_grad_norm: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Two-sided gradient penalty on interpolates between real and fake samples.

    Draws a per-sample ``eps ~ U(0, 1)``, forms interpolates ``x_hat = eps * real +
    (1 - eps) * fake``, and penalizes the squared deviation of ``||grad_x_hat D(x_hat |
    cond)||_2`` from 1. The gradient is taken with respect to the interpolates only
    (conditioning is held fixed). ``create_graph=True`` keeps the penalty differentiable
    so it can backprop into the critic's parameters.

    Args:
        critic: Conditional critic callable ``critic(x, cond) -> [B, 1]``.
        real: Real samples, shape ``[B, fp_dim]``.
        fake: Generated samples, shape ``[B, fp_dim]`` (same shape as ``real``).
        cond: Conditioning, shape ``[B, cond_dim]``, held fixed through interpolation.
        device: Device on which to sample ``eps``.
        return_grad_norm: Also return the detached mean ``||grad||_2`` over the batch (the
            Tier-1 "critic gradient norm", which should sit near 1).

    Returns:
        A non-negative scalar: ``mean((||grad||_2 - 1) ** 2)``. Exactly 0 when the critic
        is 1-Lipschitz along the interpolation directions. With ``return_grad_norm``, a
        tuple ``(gp, mean_grad_norm)``.
    """
    batch_size = real.size(0)
    eps = torch.rand(batch_size, 1, device=device)
    interpolates = (eps * real + (1.0 - eps) * fake).requires_grad_(True)

    scores = critic(interpolates, cond)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interpolates,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    grads = grads.view(batch_size, -1)
    grad_norm = grads.norm(2, dim=1)
    gp = ((grad_norm - 1.0) ** 2).mean()
    if return_grad_norm:
        return gp, grad_norm.detach().mean()
    return gp
