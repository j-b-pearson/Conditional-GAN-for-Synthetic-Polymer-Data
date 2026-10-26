"""Tests for logging + secret-scrubbed W&B init (T0.4).

The W&B client is a mock injected via ``wandb_module`` — no network calls.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

from cgan_polymer.utils.logging import (
    REDACTED,
    get_logger,
    init_wandb,
    scrub_secrets,
    scrubbed_env_snapshot,
)


def test_get_logger_returns_configured_logger() -> None:
    """get_logger yields a Logger with a handler and the requested level."""
    logger = get_logger("cgan_polymer.test", level=logging.DEBUG)

    assert isinstance(logger, logging.Logger)
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 1


def test_get_logger_configures_every_logger_regardless_of_call_order(capsys) -> None:
    """A second, unrelated logger still gets a handler and emits INFO (no call-order bug)."""
    first = get_logger("cgan_polymer.test_order_first")
    second = get_logger("test_order_script")  # outside the package namespace

    second.info("second-logger-info-visible")

    assert len(first.handlers) == 1
    assert len(second.handlers) == 1
    assert "second-logger-info-visible" in capsys.readouterr().err


def test_get_logger_is_idempotent_per_name() -> None:
    """Repeated calls for the same name do not stack duplicate handlers."""
    first = get_logger("cgan_polymer.test_idempotent")
    again = get_logger("cgan_polymer.test_idempotent")

    assert first is again
    assert len(again.handlers) == 1


def test_scrub_secrets_redacts_known_env_var_keys() -> None:
    """Keys matching known credential env vars are redacted."""
    config = {"WANDB_API_KEY": "abc123", "HF_TOKEN": "hf_xyz", "epochs": 50}

    scrubbed = scrub_secrets(config)

    assert scrubbed["WANDB_API_KEY"] == REDACTED
    assert scrubbed["HF_TOKEN"] == REDACTED
    assert scrubbed["epochs"] == 50  # non-secret preserved


def test_scrub_secrets_redacts_by_substring_and_nesting() -> None:
    """Sensitive substrings are caught, including in nested dicts and lists."""
    config = {
        "train": {"optimizer": {"name": "adam", "api_key": "leak"}},
        "services": [{"kaggle_key": "kkk"}, {"public": "ok"}],
        "note": "plain",
    }

    scrubbed = scrub_secrets(config)

    assert scrubbed["train"]["optimizer"]["api_key"] == REDACTED
    assert scrubbed["train"]["optimizer"]["name"] == "adam"
    assert scrubbed["services"][0]["kaggle_key"] == REDACTED
    assert scrubbed["services"][1]["public"] == "ok"
    assert scrubbed["note"] == "plain"


def test_scrub_secrets_does_not_mutate_input() -> None:
    """The original config is left untouched (a copy is returned)."""
    config = {"HF_TOKEN": "secret", "epochs": 10}

    scrub_secrets(config)

    assert config["HF_TOKEN"] == "secret"


def test_init_wandb_scrubs_config_before_logging() -> None:
    """init_wandb passes a scrubbed config to wandb.init and never leaks secrets."""
    fake_wandb = MagicMock()
    fake_wandb.init.return_value = "run-handle"
    config = {"WANDB_API_KEY": "should-not-appear", "model": {"z_dim": 128}}

    result = init_wandb(
        config, project="cgan-polymer", entity="me", wandb_module=fake_wandb, name="r1"
    )

    assert result == "run-handle"
    fake_wandb.init.assert_called_once()
    _, kwargs = fake_wandb.init.call_args
    logged_config = kwargs["config"]
    assert logged_config["WANDB_API_KEY"] == REDACTED
    assert logged_config["model"]["z_dim"] == 128
    assert kwargs["project"] == "cgan-polymer"
    assert kwargs["entity"] == "me"
    assert kwargs["name"] == "r1"
    # Belt-and-suspenders: the raw secret value must not appear anywhere logged.
    assert "should-not-appear" not in str(kwargs)


def test_scrubbed_env_snapshot_redacts_present_secret(monkeypatch) -> None:
    """A secret env var present in os.environ is redacted; a plain var stays visible."""
    monkeypatch.setenv("HF_TOKEN", "hf_realvalue")
    monkeypatch.setenv("CGAN_PLAIN_VAR", "visible")

    snapshot = scrubbed_env_snapshot()

    assert snapshot["HF_TOKEN"] == REDACTED
    # A variable with no credential-like substring is left untouched.
    assert snapshot["CGAN_PLAIN_VAR"] == "visible"
