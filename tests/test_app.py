"""Tests for the demo app (T6.1). The Hub is mocked; Gradio tests skip when it is absent (CI)."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from matplotlib.figure import Figure

from cgan_polymer.inference import ServingModel
from cgan_polymer.utils.config import apply_overrides

_APP = Path(__file__).resolve().parent.parent / "app" / "app.py"
TOKEN = "hf_test_token_not_real"


def _load_app():
    spec = importlib.util.spec_from_file_location("demo_app", _APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


app = _load_app()


@pytest.fixture
def model(bundle_dir) -> ServingModel:
    return ServingModel.from_bundle(bundle_dir)


def test_respond_returns_summary_plots_and_download(model, trained_run, tmp_path) -> None:
    _, _, cfg = trained_run
    values = [model.medians()[c] for c in model.columns]

    summary, recovered, overlay, download = app.respond(
        model, values, 10, 2, app_cfg=cfg.app, out_dir=tmp_path
    )

    assert "10 fingerprints, seed 2" in summary
    assert "| Tg |" in summary and "non-invertible" in summary
    assert isinstance(recovered, Figure) and isinstance(overlay, Figure)
    assert isinstance(download, str)  # gradio.File rejects Path objects
    data = np.load(download)
    assert data["fingerprints"].shape == (10, cfg.model.fingerprint_dim)
    assert np.unpackbits(data["bits_packed"], axis=1).shape[0] == 10


def test_respond_enforces_count_and_range(model, trained_run, tmp_path) -> None:
    _, _, cfg = trained_run
    values = [model.medians()[c] for c in model.columns]

    with pytest.raises(ValueError, match="between 1 and"):
        app.respond(model, values, cfg.app.max_n + 1, 0, app_cfg=cfg.app, out_dir=tmp_path)
    with pytest.raises(ValueError, match="training range"):
        app.respond(model, [1e6, values[1]], 4, 0, app_cfg=cfg.app, out_dir=tmp_path)


def test_hub_source_pulls_the_model_repo_from_env(bundle_dir, trained_run, tmp_path, monkeypatch):
    _, _, cfg = trained_run
    monkeypatch.setenv("CGAN_MODEL_REPO", "o/m")
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    api = MagicMock()

    def snapshot_download(repo_id, *, repo_type, revision, local_dir, token):
        shutil.copytree(bundle_dir, local_dir, dirs_exist_ok=True)
        return local_dir

    api.snapshot_download.side_effect = snapshot_download
    model = app.load_model(cfg, source="hub", bundle_dir=tmp_path / "pulled", api=api)

    assert isinstance(model, ServingModel)
    call = api.snapshot_download.call_args
    assert call.args == ("o/m",) and call.kwargs["repo_type"] == "model"
    assert call.kwargs["token"] == TOKEN  # server-side only


def test_unknown_source_and_missing_repo_fail(trained_run, tmp_path, monkeypatch) -> None:
    _, _, cfg = trained_run
    cfg = apply_overrides(cfg, ["registry.model_repo=null"])
    monkeypatch.delenv("CGAN_MODEL_REPO", raising=False)

    with pytest.raises(ValueError, match="app.source"):
        app.load_model(cfg, source="s3", bundle_dir=tmp_path)
    with pytest.raises(ValueError, match="registry.model_repo"):
        app.load_model(cfg, source="hub", bundle_dir=tmp_path, api=MagicMock())


def test_gradio_ui_builds_and_wires_the_handler(model, trained_run, tmp_path) -> None:
    gr = pytest.importorskip("gradio")
    _, _, cfg = trained_run

    demo = app.build_demo(model, cfg.app, tmp_path)

    assert isinstance(demo, gr.Blocks)
    config = demo.get_config_file()
    labels = {c.get("props", {}).get("label") for c in config["components"]}
    assert {"Tg", "density", "Count", "Seed"} <= labels
    assert len(config["dependencies"]) == 1
    assert TOKEN not in str(config)


@pytest.mark.parametrize(
    ("low", "high", "value", "step"),
    [(130.0, 673.0, 362.0, 1.0), (0.8204005, 2.0490007, 1.1177767, 0.01)],
)
def test_slider_bounds_are_rounded_inside_the_range(low, high, value, step) -> None:
    minimum, maximum, rounded, got_step = app.slider_bounds(low, high, value)

    assert got_step == pytest.approx(step)
    assert low <= minimum < maximum <= high
    assert minimum <= rounded <= maximum
    assert len(f"{minimum}") <= 6 and len(f"{maximum}") <= 6
