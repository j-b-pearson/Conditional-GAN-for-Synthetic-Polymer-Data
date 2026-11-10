"""Tests for the Space deployment (T6.2): staging, the gated workflow, the Dockerfile. Hub mocked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from conftest import load_script

ROOT = Path(__file__).resolve().parent.parent
deploy_space = load_script("deploy_space")
TOKEN = "hf_test_token_not_real"


def test_staging_has_a_docker_space_layout_and_nothing_else(tmp_path) -> None:
    staging = deploy_space.stage_space(tmp_path / "space")

    top = {p.name for p in staging.iterdir()}
    assert top == {"Dockerfile", "README.md", "pyproject.toml", "src", "configs", "app"}
    front = yaml.safe_load((staging / "README.md").read_text(encoding="utf-8").split("---")[1])
    assert front["sdk"] == "docker" and front["app_port"] == 7860
    assert (staging / "app" / "app.py").is_file()
    assert not (staging / "app" / "space").exists()
    files = [p for p in staging.rglob("*") if p.is_file()]
    assert not [p for p in files if p.suffix in {".pt", ".joblib", ".npy", ".npz", ".pyc"}]
    assert not [p for p in files if p.name == ".env"]


def test_staging_refuses_to_clear_an_unrelated_directory(tmp_path) -> None:
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "notes.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not a Space staging dir"):
        deploy_space.stage_space(precious)
    assert (precious / "notes.txt").is_file()

    staging = deploy_space.stage_space(tmp_path / "space")
    assert deploy_space.stage_space(staging) == staging  # a previous staging dir is replaced


def test_dry_run_is_offline(make_config, tmp_path, monkeypatch) -> None:
    make_config()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    api = MagicMock()
    argv = ["--config", str(tmp_path / "test_config.yaml"), "--staging", str(tmp_path / "s"),
            "--dry-run"]  # fmt: skip

    assert deploy_space.main(argv, api=api) == 0
    assert api.method_calls == []


def test_deploy_pushes_a_private_docker_space_points_it_at_the_model_and_restarts(
    make_config, tmp_path, monkeypatch
) -> None:
    make_config()
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    api = MagicMock()
    api.upload_folder.return_value.commit_url = "url"
    argv = ["--config", str(tmp_path / "test_config.yaml"), "--staging", str(tmp_path / "s"),
            "--repo", "o/space", "--model-repo", "o/model"]  # fmt: skip

    assert deploy_space.main(argv, api=api) == 0

    api.create_repo.assert_called_once_with(
        "o/space", repo_type="space", private=True, exist_ok=True, token=TOKEN, space_sdk="docker"
    )
    assert api.upload_folder.call_args.kwargs["repo_type"] == "space"
    api.add_space_variable.assert_called_once_with(
        "o/space", "CGAN_MODEL_REPO", "o/model", token=TOKEN
    )
    api.restart_space.assert_called_once_with("o/space", token=TOKEN)


def test_deploy_without_repos_or_token_fails_before_uploading(make_config, tmp_path, monkeypatch):
    make_config({"registry": {"space_repo": None, "model_repo": None}})
    api = MagicMock()
    argv = ["--config", str(tmp_path / "test_config.yaml"), "--staging", str(tmp_path / "s")]
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        deploy_space.main(argv, api=api)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    with pytest.raises(ValueError, match="registry.space_repo"):
        deploy_space.main(argv, api=api)
    api.upload_folder.assert_not_called()


def test_deploy_workflow_is_gated_by_a_human_approved_environment() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text())
    jobs = workflow["jobs"]

    assert jobs["deploy"]["environment"] == "huggingface-space"
    assert jobs["deploy"]["needs"] == "build"
    assert "environment" not in jobs["build"]  # the build job never sees the secret
    text = (ROOT / ".github" / "workflows" / "deploy.yml").read_text()
    assert "${{ secrets.HF_TOKEN }}" in text
    assert "hf_" not in text.replace("HF_", "").replace("${{ secrets.HF_TOKEN }}", "")
    # PyYAML parses the bare `on:` key as True.
    assert set(workflow[True]) == {"workflow_dispatch", "repository_dispatch"}


def test_dockerfile_runs_the_app_as_a_non_root_user_on_the_space_port() -> None:
    dockerfile = (ROOT / "app" / "Dockerfile").read_text(encoding="utf-8")

    assert "USER user" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert 'CMD ["python", "app/app.py"' in dockerfile
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert {".env", "data/", "artifacts/", "*.pt"} <= set(ignored)
