"""Tests for checkpoint promotion (T5.2): bundle staging and the improve-only rule. Hub mocked."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from huggingface_hub.errors import RepositoryNotFoundError

from cgan_polymer.data.preprocess import hash_processed_dir
from cgan_polymer.evaluation.conditioning import predict_properties
from cgan_polymer.registry.bundle import (
    BUNDLE_FILES,
    ORACLES_FILENAME,
    REFERENCE_FILENAME,
    bundle_metrics,
    is_improvement,
    load_oracles,
    selection_record,
)
from cgan_polymer.training.callbacks import load_checkpoint
from conftest import load_script

push_model = load_script("push_model")
TOKEN = "hf_test_token_not_real"


def _registry(tmp_path: Path, metrics: dict | None) -> MagicMock:
    """Mock HfApi whose model repo currently holds ``metrics`` (None: nothing promoted)."""
    api = MagicMock()
    api.upload_folder.return_value.commit_url = "https://hf.co/o/m/commit/1"
    if metrics is None:
        api.hf_hub_download.side_effect = RepositoryNotFoundError("none", response=MagicMock())
    else:
        path = tmp_path / "registry_metrics.json"
        path.write_text(json.dumps(metrics), encoding="utf-8")
        api.hf_hub_download.return_value = str(path)
    return api


def _args(config: Path, best: Path, *extra: str) -> list[str]:
    bundle = (best.parent / "bundle").as_posix()
    return ["--config", str(config), "--checkpoint", str(best), "--device", "cpu",
            "--repo", "o/m", "--set", f"registry.bundle_dir={bundle}", *extra]  # fmt: skip


def _candidate(best: Path) -> dict:
    return bundle_metrics(load_checkpoint(best))


def test_dry_run_stages_a_complete_bundle_offline(trained_run, monkeypatch) -> None:
    config, best, cfg = trained_run
    monkeypatch.delenv("HF_TOKEN", raising=False)
    api = MagicMock()

    assert push_model.main(_args(config, best, "--dry-run"), api=api) == 0

    bundle = best.parent / "bundle"
    assert {p.name for p in bundle.iterdir()} == set(BUNDLE_FILES)
    assert api.method_calls == []  # no network at all
    metrics = json.loads((bundle / "metrics.json").read_text())
    assert metrics["selection"] == selection_record(load_checkpoint(best))
    assert metrics["selection"]["split"] == "val"
    assert metrics["data_manifest_sha256"] == hash_processed_dir(cfg.data.processed_dir)


def test_bundle_oracles_and_reference_round_trip(trained_run) -> None:
    config, best, cfg = trained_run
    push_model.main(_args(config, best, "--dry-run"))
    bundle = best.parent / "bundle"

    oracles = load_oracles(bundle / ORACLES_FILENAME, cfg)
    reference = np.load(bundle / REFERENCE_FILENAME, allow_pickle=False)
    x_train = np.load(Path(cfg.data.processed_dir) / "X_train.npy")

    assert list(oracles) == list(cfg.data.property_columns)
    assert all(not p.requires_grad for o in oracles.values() for p in o.parameters())
    assert predict_properties(oracles, x_train).shape == (len(x_train), 2)
    bits = np.unpackbits(reference["bits"], axis=1)[:, : int(reference["fp_dim"])]
    np.testing.assert_array_equal(bits, x_train > 0.5)
    assert list(reference["columns"]) == list(cfg.data.property_columns)


def test_first_promotion_creates_a_private_model_repo(trained_run, tmp_path, monkeypatch) -> None:
    config, best, _ = trained_run
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    api = _registry(tmp_path, None)

    assert push_model.main(_args(config, best), api=api) == 0

    api.create_repo.assert_called_once_with(
        "o/m", repo_type="model", private=True, exist_ok=True, token=TOKEN
    )
    upload = api.upload_folder.call_args.kwargs
    assert upload["repo_type"] == "model"
    assert upload["commit_message"].startswith(f"Promote epoch {load_checkpoint(best)['epoch']}")


@pytest.mark.parametrize(("delta", "promoted"), [(-1.0, True), (0.0, False), (1.0, False)])
def test_promotes_only_on_strict_improvement(
    trained_run, tmp_path, monkeypatch, delta, promoted
) -> None:
    config, best, _ = trained_run
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    current = _candidate(best)
    current["selection"]["value"] += delta  # registry best relative to the candidate
    api = _registry(tmp_path, current)

    assert push_model.main(_args(config, best), api=api) == 0

    assert api.upload_folder.called is promoted
    assert (best.parent / "bundle").exists() is promoted


def test_registry_on_another_dataset_is_refused(trained_run, tmp_path, monkeypatch) -> None:
    config, best, _ = trained_run
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    current = _candidate(best)
    current["data_manifest_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="different processed dataset"):
        push_model.main(_args(config, best), api=_registry(tmp_path, current))


def test_a_real_push_needs_hf_token(trained_run, tmp_path, monkeypatch) -> None:
    config, best, _ = trained_run
    monkeypatch.delenv("HF_TOKEN", raising=False)
    api = _registry(tmp_path, None)

    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        push_model.main(_args(config, best), api=api)
    api.upload_folder.assert_not_called()


def test_report_must_belong_to_the_checkpoint(trained_run, tmp_path) -> None:
    config, best, cfg = trained_run
    checkpoint = load_checkpoint(best)
    data_hash = hash_processed_dir(cfg.data.processed_dir)
    report = {"meta": {"checkpoint_epoch": checkpoint["epoch"],
                       "provenance": {"data_manifest_sha256": data_hash}},
              "metrics": {"test/downstream_rmse_lift": 1.5}}  # fmt: skip
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    push_model.main(_args(config, best, "--dry-run", "--report", str(path)))
    card = (best.parent / "bundle" / "README.md").read_text(encoding="utf-8")
    assert "| Tier 4: test RMSE lift (real units) | 1.5 |" in card

    report["meta"]["checkpoint_epoch"] += 1
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="run `make eval` on this checkpoint"):
        push_model.main(_args(config, best, "--dry-run", "--report", str(path)))


def test_checkpoint_without_selection_value_is_refused(trained_run) -> None:
    _, best, _ = trained_run
    checkpoint = load_checkpoint(best)
    checkpoint["metrics"] = {}

    with pytest.raises(ValueError, match="promote best.pt"):
        selection_record(checkpoint)


def test_is_improvement_respects_mode_and_metric() -> None:
    def record(value, mode="max", metric="m"):
        return {"selection": {"metric": metric, "mode": mode, "value": value},
                "data_manifest_sha256": "h"}  # fmt: skip

    assert is_improvement(record(1.0), None)
    assert is_improvement(record(2.0), record(1.0))
    assert not is_improvement(record(1.0), record(1.0))
    assert is_improvement(record(1.0, "min"), record(2.0, "min"))
    with pytest.raises(ValueError, match="Cannot compare"):
        is_improvement(record(1.0, metric="a"), record(1.0, metric="b"))


def test_bundle_checkpoint_is_the_promoted_one(trained_run) -> None:
    config, best, _ = trained_run
    push_model.main(_args(config, best, "--dry-run"))

    staged = torch.load(best.parent / "bundle" / "checkpoint.pt", weights_only=True)
    original = load_checkpoint(best)
    assert staged["epoch"] == original["epoch"]
    for key, value in original["generator"].items():
        assert torch.equal(staged["generator"][key], value)
