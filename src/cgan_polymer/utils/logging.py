"""Logging setup and secret-scrubbed Weights & Biases initialization.

Provides a configured :func:`get_logger`, a :func:`scrub_secrets` helper that redacts
credentials from any config mapping before it is logged, and :func:`init_wandb`, which
scrubs the resolved config and forwards it to ``wandb.init``. Per ``CLAUDE.md`` §3,
credentials live only in environment variables and must never be written to configs or
logs; this module is the enforcement point for W&B logging.
"""

from __future__ import annotations

import logging
import os
from typing import Any

# Environment variables that carry credentials (CLAUDE.md §3). Never log their values.
SECRET_ENV_VARS: frozenset[str] = frozenset(
    {
        "WANDB_API_KEY",
        "WANDB_ENTITY",
        "HF_TOKEN",
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
    }
)

# Substrings that mark a config key as sensitive regardless of the exact name. The
# scrubber deliberately fails *safe*: over-redacting a logged config value is harmless,
# whereas leaking a credential is not. ``key`` is broad on purpose — it catches
# ``kaggle_key`` / ``api_key`` / ``*_key`` — and no legitimate hyperparameter name in
# this project (epochs, betas, n_bits, hidden_dims, property_columns, ...) contains it.
_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
)

REDACTED = "***REDACTED***"

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str = "cgan_polymer", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger, attaching a stream handler once per logger name.

    Every logger obtained here gets its own handler (added only if it has none), so the
    result does not depend on call order — e.g. a script's logger requested after a
    library logger still emits INFO. ``propagate`` is disabled so a message is never
    printed twice via an ancestor that also has a handler.

    Args:
        name: Logger name (usually the module or package name).
        level: Logging level for the returned logger.

    Returns:
        A :class:`logging.Logger` with a single stream handler and the project format.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def _is_secret_key(key: str) -> bool:
    """True if ``key`` names a credential (by known env var or sensitive substring)."""
    if key in SECRET_ENV_VARS:
        return True
    lowered = key.lower()
    return any(substring in lowered for substring in _SECRET_KEY_SUBSTRINGS)


def scrub_secrets(config: Any) -> Any:
    """Recursively redact credential-bearing keys from a config mapping.

    Returns a deep copy with any secret-looking key's value replaced by
    :data:`REDACTED`. Non-secret values are preserved; nested dicts and lists are
    walked. The input is not mutated.

    Args:
        config: A JSON-like structure (dict/list/scalar), e.g. ``cfg.to_dict()``.

    Returns:
        A scrubbed deep copy of ``config``.
    """
    if isinstance(config, dict):
        return {
            key: REDACTED if _is_secret_key(str(key)) else scrub_secrets(value)
            for key, value in config.items()
        }
    if isinstance(config, list):
        return [scrub_secrets(item) for item in config]
    return config


def init_wandb(
    config: dict[str, Any],
    project: str,
    entity: str | None = None,
    wandb_module: Any = None,
    **kwargs: Any,
) -> Any:
    """Initialize a W&B run, logging the resolved config with secrets scrubbed.

    The ``config`` mapping is passed through :func:`scrub_secrets` before it reaches
    ``wandb.init``, so credentials are never uploaded. The W&B client is injected via
    ``wandb_module`` to keep unit tests offline (pass a mock); when omitted it is
    imported lazily so importing this module never requires ``wandb``.

    Args:
        config: Resolved run config (e.g. ``cfg.to_dict()``); scrubbed before logging.
        project: W&B project name.
        entity: Optional W&B entity/team.
        wandb_module: Injected ``wandb`` module or mock; imported lazily if None.
        **kwargs: Forwarded to ``wandb.init`` (e.g. ``name``, ``tags``).

    Returns:
        Whatever ``wandb.init`` returns (the run handle).
    """
    if wandb_module is None:  # pragma: no cover - exercised via injection in tests
        import wandb as wandb_module  # type: ignore[no-redef]

    safe_config = scrub_secrets(config)
    return wandb_module.init(project=project, entity=entity, config=safe_config, **kwargs)


def scrubbed_env_snapshot() -> dict[str, str]:
    """Return a copy of ``os.environ`` with known secret variables redacted.

    Useful for logging environment provenance without leaking credentials.
    """
    return {key: (REDACTED if _is_secret_key(key) else value) for key, value in os.environ.items()}
