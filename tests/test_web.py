"""Tests for the static in-browser demo (T6.3): the ONNX/asset export and the page's JS logic.

The export tests run the real exporter on the tiny trained run. The JavaScript tests run
``web/lib.js`` under Node (skipped when Node is not installed) and compare every function with
the Python implementation it mirrors.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from cgan_polymer.evaluation.validity import validity_metrics
from cgan_polymer.inference import ServingModel
from cgan_polymer.web_export import (
    GENERATOR_FILENAME,
    META_FILENAME,
    ORACLES_FILENAME,
    PROJECTION_FILENAME,
    REFERENCE_BITS_FILENAME,
    WEB_ASSETS,
    apply_scaler_params,
    check_onnx_parity,
    export_web,
    fit_projection,
    scaler_params,
)

pytest.importorskip("onnxruntime")
ROOT = Path(__file__).resolve().parent.parent
_APP = ROOT / "app" / "app.py"


@pytest.fixture
def exported(bundle_dir, trained_run, tmp_path) -> tuple[Path, ServingModel]:
    _, _, cfg = trained_run
    model = ServingModel.from_bundle(bundle_dir)
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    out = export_web(
        model, tmp_path / "web", web_cfg=cfg.web, app_cfg=cfg.app, metrics=metrics,
        model_repo="owner/model",
    )  # fmt: skip
    return out, model


def test_export_writes_every_asset_and_onnx_matches_pytorch(exported) -> None:
    import onnxruntime as ort

    out, model = exported
    assert sorted(p.name for p in out.iterdir()) == sorted(WEB_ASSETS)
    cfg = model.cfg
    n, z_dim, d = 5, cfg.model.z_dim, len(model.columns)
    z = np.random.default_rng(0).standard_normal((n, z_dim)).astype(np.float32)
    cond = np.random.default_rng(1).uniform(-1, 1, (n, d)).astype(np.float32)

    generator = ort.InferenceSession(str(out / GENERATOR_FILENAME))
    fingerprint = generator.run(None, {"z": z, "cond": cond})[0]
    with torch.no_grad():
        expected = model.generator.eval()(torch.from_numpy(z), torch.from_numpy(cond)).numpy()
    np.testing.assert_allclose(fingerprint, expected, atol=1e-5)
    assert fingerprint.shape == (n, cfg.model.fingerprint_dim)  # dynamic batch, not the export's 2

    oracles = ort.InferenceSession(str(out / ORACLES_FILENAME))
    properties = oracles.run(None, {"x": fingerprint})[0]
    expected_props = np.stack(
        [
            model.oracles[c].predict(torch.from_numpy(fingerprint))[:, 0].numpy()
            for c in model.columns
        ],
        axis=1,
    )
    np.testing.assert_allclose(properties, expected_props, atol=1e-5)


def test_meta_carries_the_persisted_scaler_reference_set_and_provenance(exported) -> None:
    out, model = exported
    meta = json.loads((out / META_FILENAME).read_text(encoding="utf-8"))
    cfg = model.cfg

    assert meta["columns"] == model.columns
    assert (meta["z_dim"], meta["fp_dim"]) == (cfg.model.z_dim, cfg.model.fingerprint_dim)
    rows = model.reference_properties[:7]
    np.testing.assert_allclose(
        apply_scaler_params(meta["scaler"], rows), model.scaler.transform(rows)
    )
    scaled = model.scaler.transform(rows)
    np.testing.assert_allclose(apply_scaler_params(meta["scaler"], scaled, inverse=True), rows)
    assert meta["ranges"] == {c: list(r) for c, r in model.ranges().items()}
    assert meta["app"] == {"default_n": 64, "max_n": 512, "seed": 0}
    assert meta["oracle_binarize_inputs"] is False

    bits = np.unpackbits(
        np.frombuffer((out / REFERENCE_BITS_FILENAME).read_bytes(), dtype=np.uint8).reshape(
            meta["reference"]["n"], meta["reference"]["bytes_per_row"]
        ),
        axis=1,
    )
    np.testing.assert_array_equal(bits, model.reference_bits)
    np.testing.assert_allclose(meta["reference"]["properties"], model.reference_properties)

    blob = np.frombuffer((out / PROJECTION_FILENAME).read_bytes(), dtype="<f4")
    fp_dim = meta["fp_dim"]
    mean, components = blob[:fp_dim], blob[fp_dim:].reshape(2, fp_dim)
    coords = (bits.astype(np.float64) - mean) @ components.T.astype(np.float64)
    np.testing.assert_allclose(meta["projection"]["coords"], coords, atol=1e-4)

    assert meta["provenance"]["checkpoint_epoch"] is not None
    assert {h["key"] for h in meta["provenance"]["headline"]} <= {
        "test/downstream_rmse_lift",
        "test/downstream/rmse_lift_std",
        "test/downstream/rmse_lift_pct_mean",
        "test/downstream/baseline_rmse_mean",
        "test/downstream/augmented_rmse_mean",
        "test/downstream/tstr_rmse_mean",
        "tier2/mmd2",
        "tier2/frechet_fp",
        "tier2/exact_copy_frac",
        "summary/tier2_no_collapse",
    }
    assert meta["links"]["model"] == "https://huggingface.co/owner/model"
    assert meta["links"]["source"].startswith("https://github.com/")
    assert max(meta["parity"].values()) <= 1e-4  # the shipped web.parity_atol


def test_export_needs_oracles_and_a_known_projection(trained_run, tmp_path) -> None:
    _, best, cfg = trained_run
    no_oracles = ServingModel.from_checkpoint(cfg, best)
    with pytest.raises(ValueError, match="oracles"):
        export_web(no_oracles, tmp_path / "w", web_cfg=cfg.web, app_cfg=cfg.app)


def test_parity_check_fails_loud_on_a_mismatched_export(exported) -> None:
    out, model = exported
    other = torch.nn.Sequential(torch.nn.Linear(model.cfg.model.fingerprint_dim, 2))
    x = np.random.default_rng(0).random((3, model.cfg.model.fingerprint_dim), dtype=np.float32)
    with pytest.raises(ValueError, match="differ"):
        check_onnx_parity(other, out / ORACLES_FILENAME, {"x": x}, atol=1e-4)


def test_scaler_params_reject_unknown_scalers() -> None:
    from sklearn.preprocessing import RobustScaler

    with pytest.raises(TypeError, match="RobustScaler"):
        scaler_params(RobustScaler().fit(np.ones((3, 2))))


# --- web/lib.js against the Python reference -------------------------------------------------

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def _load_app():
    spec = importlib.util.spec_from_file_location("demo_app_for_web", _APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_lib(case: dict, tmp_path: Path) -> dict:
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    done = subprocess.run(
        [NODE, str(ROOT / "web" / "tests" / "parity_cli.mjs"), str(path)],
        capture_output=True, text=True, check=True, timeout=60,
    )  # fmt: skip
    return json.loads(done.stdout)


@needs_node
def test_lib_js_matches_python_metrics_scaler_projection_and_sliders(tmp_path) -> None:
    from sklearn.preprocessing import MinMaxScaler

    rng = np.random.default_rng(3)
    dim, threshold = 64, 0.5
    real = rng.random((30, dim)) < 0.2
    continuous = rng.random((12, dim)).astype(np.float32) ** 2
    continuous[5] = continuous[4]  # a duplicate, so unique_frac < 1
    continuous[7] = real[2].astype(np.float32)  # an exact copy of a real row
    syn = continuous > threshold
    collapse = {"max_all_zero_frac": 0.5, "min_unique_frac": 0.5, "max_internal_tanimoto": 0.9}
    scaler = MinMaxScaler((-1, 1)).fit(rng.uniform([100, 0.8], [700, 2.0], (50, 2)))
    rows = [[130.0, 0.9], [400.0, 1.4], [673.0, 2.0]]
    mean, components, _ = fit_projection(real, seed=0)
    slider_cases = [(130.0, 673.0, 362.0), (0.8204, 2.049, 1.1178), (0.0, 1.0, 0.999)]
    case = {
        "bytes_per_row": dim // 8,
        "real_packed": np.packbits(real, axis=1).tolist(),
        "syn_packed": np.packbits(syn, axis=1).tolist(),
        "continuous": continuous.tolist(),
        "threshold": threshold,
        "collapse": collapse,
        "scaler": scaler_params(scaler),
        "rows": rows,
        "scaled_rows": scaler.transform(rows).tolist(),
        "pca_mean": mean.tolist(),
        "pca_components": components.tolist(),
        "slider_cases": slider_cases,
    }

    out = _run_lib(case, tmp_path)

    expected = validity_metrics(real, continuous, threshold=threshold, **collapse)
    for key, value in out["validity"].items():
        if isinstance(value, float | int) and not isinstance(value, bool):
            assert value == pytest.approx(expected[key], abs=1e-12), key
        else:
            assert value == expected[key], key
    assert expected["exact_copy_frac"] > 0 and expected["unique_frac"] < 1  # the cases bite
    np.testing.assert_array_equal(out["packed"], np.packbits(syn, axis=1).ravel())
    np.testing.assert_allclose(out["scaled"], scaler.transform(rows), atol=1e-12)
    np.testing.assert_allclose(out["unscaled"], rows, atol=1e-9)
    coords = (real.astype(np.float64) - mean) @ components.T.astype(np.float64)
    np.testing.assert_allclose(np.reshape(out["projection"], (-1, 2)), coords, atol=1e-5)
    app = _load_app()
    for js, (low, high, value) in zip(out["slider"], slider_cases):
        assert (js["min"], js["max"], js["value"]) == pytest.approx(
            app.slider_bounds(low, high, value)[:3]
        )
    np.testing.assert_array_equal(
        np.load(io.BytesIO(bytes(out["npy"]))), np.array([[1.5, -2], [0.25, 3]], dtype=np.float32)
    )


@needs_node
def test_lib_js_unit_tests_pass() -> None:
    done = subprocess.run(
        [NODE, "--test", "web/tests/lib.test.mjs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,  # assert below, so a failure shows Node's output
    )
    assert done.returncode == 0, done.stdout + done.stderr
