"""Tests for inference (T6.1): ServingModel from a bundle or a checkpoint, and generate.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.inference import SUMMARY_KEYS, ServingModel
from conftest import load_script

generate_script = load_script("generate")


@pytest.fixture
def model(bundle_dir) -> ServingModel:
    return ServingModel.from_bundle(bundle_dir)


def test_generate_shapes_ranges_and_diagnostics(model, trained_run) -> None:
    _, _, cfg = trained_run
    low, high = model.ranges()["Tg"]

    result = model.generate({"Tg": (low + high) / 2}, 12, seed=3)

    fp_dim = cfg.model.fingerprint_dim
    assert result.fingerprints.shape == (12, fp_dim)
    assert ((result.fingerprints > 0) & (result.fingerprints < 1)).all()
    assert set(np.unique(result.bits)) <= {0, 1}
    assert result.recovered.shape == (12, 2)
    assert result.requested[0] == pytest.approx((low + high) / 2)
    assert result.requested[1] == pytest.approx(model.medians()["density"])  # default
    assert set(result.summary) == set(SUMMARY_KEYS)


def test_generation_is_reproducible_per_seed(model) -> None:
    target = {"Tg": model.medians()["Tg"]}

    a = model.generate(target, 5, seed=1).fingerprints
    b = model.generate(target, 5, seed=1).fingerprints
    c = model.generate(target, 5, seed=2).fingerprints

    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_conditions_go_through_the_persisted_scaler(model) -> None:
    """The requested real-unit target is scaled by the training scaler, not re-fit."""
    low, high = model.ranges()["Tg"]
    scaled = model.scaler.transform([[low, model.medians()["density"]]])[0]

    assert scaled[0] == pytest.approx(-1.0, abs=1e-6)  # min-max [-1, 1] fit on train
    assert model.scaler.transform([[high, 1.0]])[0, 0] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    ("targets", "match"),
    [({"Mw": 1.0}, "Unknown property"), ({"Tg": 1e6}, "outside the training range"),
     ({"Tg": float("nan")}, "finite")],
)  # fmt: skip
def test_invalid_targets_are_refused(model, targets, match) -> None:
    with pytest.raises(ValueError, match=match):
        model.generate(targets, 2, seed=0)


def test_extrapolation_only_when_allowed(model) -> None:
    high = model.ranges()["Tg"][1]

    result = model.generate({"Tg": high + 50}, 2, seed=0, allow_extrapolation=True)

    assert result.requested[0] == pytest.approx(high + 50)
    with pytest.raises(ValueError, match="n must be"):
        model.generate({}, 0, seed=0)


def test_overlay_is_a_figure(model) -> None:
    result = model.generate({}, 8, seed=0)

    assert isinstance(model.overlay(result), Figure)


def test_checkpoint_and_bundle_generate_the_same_fingerprints(model, trained_run) -> None:
    _, best, cfg = trained_run
    local = ServingModel.from_checkpoint(cfg, best)

    a = local.generate({"Tg": 300.0}, 4, seed=5)
    b = model.generate({"Tg": 300.0}, 4, seed=5)

    np.testing.assert_allclose(a.fingerprints, b.fingerprints, rtol=1e-6)
    assert a.recovered is None  # no oracles without a bundle
    np.testing.assert_array_equal(local.reference_bits, model.reference_bits)


def test_checkpoint_with_other_processed_data_is_refused(trained_run, make_config) -> None:
    _, best, _ = trained_run
    other = make_config({"data": {"fingerprint": {"n_bits": 64}, "seed": 7},
                         "model": {"fingerprint_dim": 64}})  # fmt: skip
    build_processed(other)  # different split seed: different arrays and hash

    with pytest.raises(ValueError, match="different processed dataset"):
        ServingModel.from_checkpoint(other, best)


def test_generate_script_writes_npz(trained_run, tmp_path) -> None:
    config, best, cfg = trained_run
    out = tmp_path / "gen"

    argv = ["--config", str(config), "--checkpoint", str(best), "--n", "6", "--seed", "4",
            "--target", "Tg=300", "--device", "cpu", "--out", str(out)]  # fmt: skip
    assert generate_script.main(argv) == 0

    (path,) = out.glob("*.npz")
    data = np.load(path)
    assert data["fingerprints"].shape == (6, cfg.model.fingerprint_dim)
    assert data["requested"][0] == pytest.approx(300.0)
    assert "_n6_s4" in path.name


def test_generate_script_from_bundle_adds_recovered(bundle_dir, trained_run, tmp_path) -> None:
    config, _, _ = trained_run
    argv = ["--config", str(config), "--bundle", str(bundle_dir), "--n", "3", "--device", "cpu",
            "--out", str(tmp_path)]  # fmt: skip

    generate_script.main(argv)

    (path,) = Path(tmp_path).glob("*.npz")
    assert np.load(path)["recovered"].shape == (3, 2)


@pytest.mark.parametrize("bad", [["Tg"], ["Tg=1", "Tg=2"], ["=3"]])
def test_parse_targets_rejects_malformed(bad) -> None:
    with pytest.raises(ValueError):
        generate_script.parse_targets(bad)
