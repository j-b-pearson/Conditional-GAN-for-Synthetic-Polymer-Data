"""Shape and structural tests for the generator and critic (T2.3).

Asserts output shapes, the ``(0, 1)`` bound on generator output, correct concatenation
of conditioning at the input, and the golden-rule invariant that the critic contains no
BatchNorm. CPU-only, deterministic.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from cgan_polymer.models.discriminator import Critic
from cgan_polymer.models.generator import Generator

Z_DIM = 128
COND_DIM = 2
FP_DIM = 2048
BATCH = 8


def _generator() -> Generator:
    return Generator(z_dim=Z_DIM, cond_dim=COND_DIM, fp_dim=FP_DIM)


def _critic() -> Critic:
    return Critic(fp_dim=FP_DIM, cond_dim=COND_DIM)


def test_generator_output_shape() -> None:
    """Generator(z, cond) returns [B, fp_dim]."""
    gen = _generator().eval()  # eval so BatchNorm accepts small batches deterministically
    z = torch.randn(BATCH, Z_DIM)
    cond = torch.rand(BATCH, COND_DIM)

    out = gen(z, cond)

    assert out.shape == (BATCH, FP_DIM)


def test_generator_output_in_open_unit_interval() -> None:
    """Every generator output element is strictly in (0, 1) (sigmoid head)."""
    gen = _generator().eval()
    z = torch.randn(BATCH, Z_DIM)
    cond = torch.rand(BATCH, COND_DIM)

    out = gen(z, cond)

    assert torch.all(out > 0.0)
    assert torch.all(out < 1.0)


def test_critic_output_shape() -> None:
    """Critic(x, cond) returns [B, 1]."""
    critic = _critic()
    x = torch.rand(BATCH, FP_DIM)
    cond = torch.rand(BATCH, COND_DIM)

    out = critic(x, cond)

    assert out.shape == (BATCH, 1)


def test_generator_concatenates_conditioning_at_input() -> None:
    """The generator's first Linear consumes z_dim + cond_dim features."""
    gen = _generator()
    first_linear = next(m for m in gen.net if isinstance(m, nn.Linear))

    assert first_linear.in_features == Z_DIM + COND_DIM


def test_critic_concatenates_conditioning_at_input() -> None:
    """The critic's first Linear consumes fp_dim + cond_dim features."""
    critic = _critic()
    first_linear = next(m for m in critic.net if isinstance(m, nn.Linear))

    assert first_linear.in_features == FP_DIM + COND_DIM


def test_conditioning_affects_generator_output() -> None:
    """Different conditioning yields different output for the same noise (cond is used)."""
    gen = _generator().eval()
    z = torch.randn(BATCH, Z_DIM)
    cond_a = torch.zeros(BATCH, COND_DIM)
    cond_b = torch.ones(BATCH, COND_DIM)

    out_a = gen(z, cond_a)
    out_b = gen(z, cond_b)

    assert not torch.allclose(out_a, out_b)


def test_critic_has_no_batchnorm() -> None:
    """Golden rule: the critic must contain no BatchNorm module of any kind."""
    critic = _critic()

    batchnorm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
    assert not any(isinstance(m, batchnorm_types) for m in critic.modules())


def test_critic_head_is_linear() -> None:
    """Golden rule: the critic's final layer is Linear (unbounded score, no activation)."""
    critic = _critic()
    last_layer = list(critic.net.children())[-1]

    assert isinstance(last_layer, nn.Linear)
    assert last_layer.out_features == 1


def test_generator_may_use_batchnorm() -> None:
    """BatchNorm is permitted in the generator (contrast with the critic)."""
    gen = _generator()

    assert any(isinstance(m, nn.BatchNorm1d) for m in gen.modules())
