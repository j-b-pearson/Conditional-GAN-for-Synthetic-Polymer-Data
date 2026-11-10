"""Tests for the Space deployment (T6.2, T6.3): static staging, the gated workflow, the Dockerfile.

The Hub is mocked. The Dockerfile is still the local container for the Gradio app.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from cgan_polymer.web_export import WEB_ASSETS
from conftest import load_script

ROOT = Path(__file__).resolve().parent.parent
deploy_space = load_script("deploy_space")
TOKEN = "hf_test_token_not_real"


def _fake_assets(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in WEB_ASSETS:
        (directory / name).write_bytes(b"asset")
    return directory


def test_staging_has_a_static_space_layout_and_nothing_else(tmp_path) -> None:
    staging = deploy_space.stage_space(tmp_path / "space", _fake_assets(tmp_path / "assets"))

    names = {p.name for p in staging.iterdir()}
    assert names == {"README.md", *deploy_space.PAGE_FILES, *WEB_ASSETS}
    front = yaml.safe_load((staging / "README.md").read_text(encoding="utf-8").split("---")[1])
    assert front["sdk"] == "static" and front["app_file"] == "index.html"
    assert front["license"] == "mit"
    assert not [p for p in staging.rglob("*") if p.suffix in {".pt", ".joblib", ".npy", ".py"}]
    assert not (staging / "tests").exists() and not (staging / ".env").exists()


def test_staging_refuses_missing_assets_and_unrelated_directories(tmp_path) -> None:
    assets = _fake_assets(tmp_path / "assets")
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "notes.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not a Space staging dir"):
        deploy_space.stage_space(precious, assets)
    assert (precious / "notes.txt").is_file()
    (assets / "generator.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="generator.onnx"):
        deploy_space.stage_space(tmp_path / "space", assets)

    _fake_assets(assets)
    staging = deploy_space.stage_space(tmp_path / "space", assets)
    assert (
        deploy_space.stage_space(staging, assets) == staging
    )  # a previous staging dir is replaced


def test_page_loads_every_staged_asset_and_pins_onnxruntime() -> None:
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "web" / "main.js").read_text(encoding="utf-8")

    assert "onnxruntime-web@1.24.3/dist/ort.min.js" in page  # an exact, pinned version
    for name in ("style.css", "main.js"):
        assert name in page
    for name in WEB_ASSETS:
        assert f'"{name}"' in script, name


def _deploy_argv(trained_run, bundle_dir, tmp_path, *extra: str) -> list[str]:
    config_path, _, _ = trained_run
    return [
        "--config", str(config_path), "--source", "local", "--bundle-dir", str(bundle_dir),
        "--staging", str(tmp_path / "s"), "--set", f"web.out_dir={(tmp_path / 'w').as_posix()}",
        *extra,
    ]  # fmt: skip


def test_dry_run_exports_and_stages_offline(trained_run, bundle_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    api = MagicMock()

    assert (
        deploy_space.main(_deploy_argv(trained_run, bundle_dir, tmp_path, "--dry-run"), api=api)
        == 0
    )
    assert api.method_calls == []
    assert (tmp_path / "s" / "generator.onnx").is_file()
    assert (tmp_path / "s" / "index.html").is_file()


def test_deploy_pushes_a_private_static_space_that_mirrors_staging(
    trained_run, bundle_dir, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    api = MagicMock()
    api.upload_folder.return_value.commit_url = "url"
    argv = _deploy_argv(trained_run, bundle_dir, tmp_path, "--repo", "o/space")

    assert deploy_space.main(argv, api=api) == 0

    api.create_repo.assert_called_once_with(
        "o/space", repo_type="space", private=True, exist_ok=True, token=TOKEN, space_sdk="static"
    )
    upload = api.upload_folder.call_args.kwargs
    assert upload["repo_type"] == "space" and upload["delete_patterns"] == ["*"]
    assert Path(upload["folder_path"]) == tmp_path / "s"
    api.add_space_variable.assert_not_called()  # a static page needs no runtime variables


def test_deploy_without_a_space_repo_fails_before_loading_anything(make_config, tmp_path):
    make_config({"registry": {"space_repo": None, "model_repo": None}})
    api = MagicMock()
    argv = ["--config", str(tmp_path / "test_config.yaml"), "--staging", str(tmp_path / "s")]
    with pytest.raises(ValueError, match="registry.space_repo"):
        deploy_space.main(argv, api=api)
    assert api.method_calls == []


def test_deploy_workflow_is_gated_by_a_human_approved_environment() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text())
    jobs = workflow["jobs"]

    assert jobs["deploy"]["environment"] == "huggingface-space"
    assert jobs["deploy"]["needs"] == "check"
    assert "environment" not in jobs["check"]  # the check job never sees the secret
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
