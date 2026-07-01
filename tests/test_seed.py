"""Tests for the seeding utility (T0.3): determinism across random/numpy/torch."""

from __future__ import annotations

import random

import numpy as np
import torch

from cgan_polymer.utils.seed import DEFAULT_SEED, seed_everything


def test_seed_everything_makes_torch_deterministic() -> None:
    """Same seed -> identical torch draws; the return value echoes the seed."""
    assert seed_everything(123) == 123
    first = torch.randn(4, 8)

    seed_everything(123)
    second = torch.randn(4, 8)

    assert torch.equal(first, second)


def test_seed_everything_covers_numpy_and_random() -> None:
    """Same seed -> identical numpy and stdlib-random draws."""
    seed_everything(7)
    np_first = np.random.rand(5)
    py_first = [random.random() for _ in range(5)]

    seed_everything(7)
    np_second = np.random.rand(5)
    py_second = [random.random() for _ in range(5)]

    assert np.array_equal(np_first, np_second)
    assert py_first == py_second


def test_different_seeds_differ() -> None:
    """Different seeds produce different draws (guards against a no-op seeder)."""
    seed_everything(1)
    a = torch.randn(16)

    seed_everything(2)
    b = torch.randn(16)

    assert not torch.equal(a, b)


def test_default_seed_constant() -> None:
    """The documented default seed is applied when no argument is given."""
    assert seed_everything() == DEFAULT_SEED
