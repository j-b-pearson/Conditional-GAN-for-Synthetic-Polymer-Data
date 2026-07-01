"""Global determinism helper.

A single :func:`seed_everything` call seeds Python's ``random``, NumPy, PyTorch (CPU
and CUDA), and sets the hash seed, so every entrypoint can be made reproducible per
``CLAUDE.md`` §3 ("seed everything ... at the start of every entrypoint").
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED, deterministic: bool = True) -> int:
    """Seed all RNGs used in the project for reproducible runs.

    Seeds ``random``, ``numpy``, and ``torch`` (including all CUDA devices when
    available), and exports ``PYTHONHASHSEED``. When ``deterministic`` is set, also
    flips cuDNN into deterministic mode (at a possible speed cost) so GPU kernels are
    repeatable. CUDA calls are guarded, so this is safe on CPU-only machines.

    Args:
        seed: The integer seed applied to every RNG.
        deterministic: If True, request deterministic cuDNN behavior (``deterministic
            = True``, ``benchmark = False``).

    Returns:
        The ``seed`` that was applied (convenient for logging).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    return seed
