"""Tests for the Hugging Face Hub registry client (T5.1). The Hub client is always mocked."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml
from huggingface_hub.errors import RemoteEntryNotFoundError, RepositoryNotFoundError

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.registry import hf_hub
from cgan_polymer.registry.hf_hub import (
    DATASET_PATTERNS,
    build_model_card,
    fetch_registry_metrics,
    hf_token,
    pull_dataset,
    push_dataset,
    resolve_repo,
    verify_processed_dir,
)
from conftest import load_script

TOKEN = "hf_test_token_not_real"
hub_data = load_script("hub_data")


@pytest.fixture
def token(monkeypatch) -> str:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    return TOKEN


@pytest.fixture
def processed(make_config):
    cfg = make_config()
    build_processed(cfg)
    return cfg


def _snapshot_from(source: Path) -> MagicMock:
    """A mock HfApi whose snapshot_download copies ``source`` into ``local_dir``."""
    api = MagicMock()

    def snapshot_download(repo_id, *, repo_type, revision, local_dir, token):
        shutil.copytree(source, local_dir, dirs_exist_ok=True)
        return local_dir

    api.snapshot_download.side_effect = snapshot_download
    return api


def test_token_comes_from_the_environment_only(monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert hf_token(required=False) is False  # False, not None: never use a cached login
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        hf_token(required=True)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    assert hf_token(required=True) == TOKEN


def test_resolve_repo_prefers_override_and_rejects_missing_or_malformed(make_config) -> None:
    cfg = make_config({"registry": {"model_repo": "owner/model", "dataset_repo": None}})

    assert resolve_repo(cfg, "model") == "owner/model"
    assert resolve_repo(cfg, "model", "other/name") == "other/name"
    with pytest.raises(ValueError, match="registry.dataset_repo"):
        resolve_repo(cfg, "dataset")
    with pytest.raises(ValueError, match="owner"):
        resolve_repo(cfg, "model", "no-slash")


def test_push_dataset_creates_a_private_repo_and_uploads_the_contract(processed, token) -> None:
    api = MagicMock()
    api.upload_folder.return_value.commit_url = "https://hf.co/datasets/o/d/commit/abc"

    url = push_dataset(processed.data.processed_dir, "o/d", private=True, api=api)

    assert url.endswith("abc")
    api.create_repo.assert_called_once_with(
        "o/d", repo_type="dataset", private=True, exist_ok=True, token=TOKEN
    )
    upload = api.upload_folder.call_args.kwargs
    assert upload["repo_type"] == "dataset"
    assert upload["allow_patterns"] == DATASET_PATTERNS
    assert upload["token"] == TOKEN


def test_push_dataset_requires_a_token_and_refuses_tampered_data(
    processed, monkeypatch, token
) -> None:
    processed_dir = Path(processed.data.processed_dir)
    api = MagicMock()
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        push_dataset(processed_dir, "o/d", private=True, api=api)

    monkeypatch.setenv("HF_TOKEN", TOKEN)
    y = np.load(processed_dir / "y_train.npy")
    np.save(processed_dir / "y_train.npy", y + 1)
    with pytest.raises(ValueError, match="does not match its manifest"):
        push_dataset(processed_dir, "o/d", private=True, api=api)
    api.create_repo.assert_not_called()
    api.upload_folder.assert_not_called()


def test_pull_dataset_verifies_the_snapshot(processed, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    api = _snapshot_from(Path(processed.data.processed_dir))

    manifest = pull_dataset("o/d", tmp_path / "pulled", revision="abc", api=api)

    assert manifest == verify_processed_dir(tmp_path / "pulled")
    call = api.snapshot_download.call_args
    assert call.kwargs["repo_type"] == "dataset"
    assert call.kwargs["revision"] == "abc"
    assert call.kwargs["token"] is False


def test_pull_dataset_rejects_a_corrupted_snapshot(processed, tmp_path) -> None:
    source = tmp_path / "remote"
    shutil.copytree(processed.data.processed_dir, source)
    np.save(source / "X_test.npy", np.zeros_like(np.load(source / "X_test.npy")))

    with pytest.raises(ValueError, match="does not match its manifest"):
        pull_dataset("o/d", tmp_path / "pulled", api=_snapshot_from(source))


@pytest.mark.parametrize("error", [RepositoryNotFoundError, RemoteEntryNotFoundError])
def test_registry_metrics_are_none_until_something_is_promoted(error) -> None:
    api = MagicMock()
    api.hf_hub_download.side_effect = error("missing", response=MagicMock())

    assert fetch_registry_metrics("o/m", api=api) is None


def test_registry_metrics_are_read_from_metrics_json(tmp_path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"selection": {"value": 1.5}}), encoding="utf-8")
    api = MagicMock()
    api.hf_hub_download.return_value = str(path)

    assert fetch_registry_metrics("o/m", revision="r1", api=api) == {"selection": {"value": 1.5}}
    assert api.hf_hub_download.call_args.args == ("o/m", "metrics.json")
    assert api.hf_hub_download.call_args.kwargs["revision"] == "r1"


def _card_inputs(make_config, license_id=None):
    cfg = make_config({"registry": {"card": {"license": license_id}}})
    metrics = {
        "selection": {"metric": "val/downstream_rmse_lift", "mode": "max", "value": 17.1,
                      "split": "val"},
        "checkpoint_epoch": 900,
        "data_manifest_sha256": "a" * 64,
        "raw_data_sha256": "b" * 64,
        "git_commit": "deadbeef",
        "package_version": "0.1.0",
        "wandb_run_url": "https://wandb.ai/x/y/runs/z",
        "report": {
            "test/downstream_rmse_lift": 1.58,
            "summary/tier2_no_collapse": True,
            "tier3/Tg/mae": 28.3,
        },
    }  # fmt: skip
    return metrics, cfg.to_dict(), cfg.registry.card


def test_model_card_records_data_hash_config_wandb_and_headline_metrics(make_config) -> None:
    metrics, config, card_cfg = _card_inputs(make_config)

    card = build_model_card(metrics, config, card_cfg)

    front = yaml.safe_load(card.split("---")[1])
    assert front["library_name"] == "pytorch"
    assert "license" not in front  # no LICENSE chosen yet: say nothing rather than guess
    assert "a" * 64 in card
    assert "https://wandb.ai/x/y/runs/z" in card
    assert "| Tier 4: test RMSE lift (real units) | 1.58 |" in card
    assert "| Tier 2: no mode collapse | pass |" in card
    assert "| Tier 3: Tg conditioning MAE | 28.3 |" in card
    assert "epoch 900" in card
    assert "n_critic" in card  # the training config is embedded


def test_model_card_license_comes_from_config(make_config) -> None:
    card = build_model_card(*_card_inputs(make_config, license_id="mit"))

    assert yaml.safe_load(card.split("---")[1])["license"] == "mit"


def test_model_card_without_a_report_says_so(make_config) -> None:
    metrics, config, card_cfg = _card_inputs(make_config)
    metrics.pop("report")

    assert "_Not evaluated._" in build_model_card(metrics, config, card_cfg)


def test_hub_data_script_pushes_and_pulls(processed, tmp_path, token) -> None:
    config_path = tmp_path / "test_config.yaml"
    api = MagicMock()
    api.upload_folder.return_value.commit_url = "url"

    assert hub_data.main(["push", "--config", str(config_path), "--repo", "o/d"], api=api) == 0
    api.create_repo.assert_called_once()

    pulled = tmp_path / "pulled"
    pull_api = _snapshot_from(Path(processed.data.processed_dir))
    argv = ["pull", "--config", str(config_path), "--repo", "o/d",
            "--set", f"data.processed_dir={pulled.as_posix()}"]  # fmt: skip
    assert hub_data.main(argv, api=pull_api) == 0
    assert (pulled / "featurization_manifest.json").is_file()


def test_hub_data_script_fails_without_a_repo(processed, tmp_path) -> None:
    with pytest.raises(ValueError, match="registry.dataset_repo"):
        hub_data.main(
            [
                "pull",
                "--config",
                str(tmp_path / "test_config.yaml"),
                "--set",
                "registry.dataset_repo=null",
            ],
            api=MagicMock(),
        )


def test_hub_module_never_logs_the_token(processed, token, caplog) -> None:
    api = MagicMock()
    api.upload_folder.return_value.commit_url = "url"
    with caplog.at_level("DEBUG", logger=hf_hub.__name__):
        push_dataset(processed.data.processed_dir, "o/d", private=True, api=api)

    assert TOKEN not in caplog.text
