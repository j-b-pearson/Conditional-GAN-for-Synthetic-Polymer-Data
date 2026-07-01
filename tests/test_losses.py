"""Sign/value tests for the WGAN-GP losses (T3.1, ARCHITECTURE.md §2.3).

Critic loss = ``d_fake - d_real + lambda * gp``; generator loss = ``-d_fake``. These pin
the algebra with known scalars — no training, no tolerance games (values are exactly
representable).
"""

from __future__ import annotations

import torch

from cgan_polymer.training.losses import critic_loss, generator_loss


def _s(value: float) -> torch.Tensor:
    """0-dim float64 scalar (matches the reduced d_real/d_fake/gp the trainer passes)."""
    return torch.tensor(value, dtype=torch.float64)


def test_critic_loss_value_and_sign() -> None:
    """Headline value: -1 - 2 + 10*0.5 = 2.0."""
    loss = critic_loss(_s(2.0), _s(-1.0), _s(0.5), lambda_gp=10.0)

    assert torch.isclose(loss, _s(2.0))


def test_critic_loss_penalty_free_is_wasserstein_gap() -> None:
    """With gp=0, loss = d_fake - d_real; a well-separating critic has negative loss."""
    loss = critic_loss(_s(5.0), _s(-3.0), _s(0.0), lambda_gp=10.0)

    assert torch.isclose(loss, _s(-8.0))  # -3 - 5
    assert loss.item() < 0.0


def test_critic_loss_gp_added_scaled_by_lambda() -> None:
    """The penalty enters with a + sign and is scaled by lambda."""
    base = critic_loss(_s(1.0), _s(1.0), _s(0.0), lambda_gp=10.0)
    with_gp = critic_loss(_s(1.0), _s(1.0), _s(0.5), lambda_gp=10.0)

    assert torch.isclose(base, _s(0.0))
    assert torch.isclose(with_gp, _s(5.0))  # 0 + 10*0.5
    assert (with_gp - base).item() > 0.0


def test_generator_loss_is_negative_d_fake() -> None:
    """generator_loss(d_fake) == -d_fake for both signs."""
    assert torch.isclose(generator_loss(_s(3.0)), _s(-3.0))
    assert torch.isclose(generator_loss(_s(-4.0)), _s(4.0))


def test_generator_and_critic_fake_terms_have_opposite_sign() -> None:
    """Raising d_fake lowers the generator loss but raises the critic's d_fake term."""
    d_fake = _s(2.0)
    g = generator_loss(d_fake)  # -2.0
    c = critic_loss(_s(0.0), d_fake, _s(0.0), lambda_gp=10.0)  # +2.0

    assert torch.isclose(g, _s(-2.0))
    assert torch.isclose(c, _s(2.0))
    assert g.item() < 0.0 and c.item() > 0.0


def test_losses_are_differentiable() -> None:
    """The losses backprop (they are used as training objectives)."""
    d_real = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    d_fake = torch.tensor(-0.5, dtype=torch.float64, requires_grad=True)
    gp = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)

    critic_loss(d_real, d_fake, gp, lambda_gp=10.0).backward()

    assert d_real.grad is not None
    assert d_fake.grad is not None
    assert gp.grad is not None
