"""Tests for SMILES -> Morgan fingerprint featurization (T1.3, CLAUDE.md §6)."""

from __future__ import annotations

import numpy as np
import pytest

from cgan_polymer.data.featurize import featurize_smiles, smiles_to_fingerprint

RADIUS = 2
N_BITS = 2048


def _fp(smiles: str, policy: str = "as_is", cap_atom: str | None = None) -> np.ndarray | None:
    return smiles_to_fingerprint(
        smiles, RADIUS, N_BITS, attachment_policy=policy, cap_atom=cap_atom
    )


def test_known_smiles_has_configured_length_and_is_binary() -> None:
    """A known SMILES maps to a float32 binary vector of the configured length."""
    fp = _fp("CC(=O)Oc1ccccc1C(=O)O")  # aspirin

    assert fp is not None
    assert fp.shape == (N_BITS,)
    assert fp.dtype == np.float32
    assert set(np.unique(fp)) <= {0.0, 1.0}
    assert fp.sum() > 0


def test_length_follows_n_bits_argument() -> None:
    """The fingerprint length is whatever n_bits says (not hardcoded to 2048)."""
    fp = smiles_to_fingerprint("CCO", RADIUS, 512, attachment_policy="as_is")

    assert fp is not None and fp.shape == (512,)


@pytest.mark.parametrize("smiles", ["*CC(*)c1ccccc1", "[*]CC([*])C(=O)OC", "*O[Si](C)(C)*"])
def test_wildcard_attachment_points_do_not_crash(smiles: str) -> None:
    """Repeat units with '*' / '[*]' dummy atoms featurize under both policies."""
    as_is = _fp(smiles)
    capped = _fp(smiles, policy="cap", cap_atom="C")

    assert as_is is not None and as_is.shape == (N_BITS,)
    assert capped is not None and capped.shape == (N_BITS,)


def test_bare_and_bracketed_wildcards_are_equivalent() -> None:
    """'*' and '[*]' are the same dummy atom, so they yield identical fingerprints."""
    assert np.array_equal(_fp("*CC(*)C"), _fp("[*]CC([*])C"))


def test_cap_policy_equals_the_capped_molecule() -> None:
    """Capping *CC* with carbon gives exactly butane's fingerprint; as_is differs."""
    capped = _fp("*CC*", policy="cap", cap_atom="C")
    butane = _fp("CCCC")

    assert np.array_equal(capped, butane)
    assert not np.array_equal(_fp("*CC*"), butane)


def test_cap_with_hydrogen_removes_attachment_points() -> None:
    """Capping with H strips the dummy atoms: *CC* becomes ethane."""
    assert np.array_equal(_fp("*CC*", policy="cap", cap_atom="H"), _fp("CC"))


@pytest.mark.parametrize("bad", ["C1CC", "not_a_smiles", "c1cccc1", "", "   "])
def test_invalid_smiles_return_none(bad: str) -> None:
    """Unparseable or empty SMILES return None (never a zero-filled vector)."""
    assert _fp(bad) is None


def test_unknown_policy_and_missing_cap_atom_raise() -> None:
    """Policy misconfiguration fails loudly rather than silently featurizing."""
    with pytest.raises(ValueError, match="attachment_policy"):
        _fp("CC", policy="strip")
    with pytest.raises(ValueError, match="cap_atom"):
        _fp("*CC*", policy="cap", cap_atom=None)
    with pytest.raises(ValueError, match="cap_atom"):
        _fp("*CC*", policy="cap", cap_atom="Xx")


def test_featurize_smiles_drops_invalid_and_reports_mask(make_config) -> None:
    """Batch featurization keeps valid rows in order and masks out invalid ones."""
    fp_cfg = make_config().data.fingerprint
    smiles = ["*CC*", "C1CC", "*CC(*)C", ""]

    X, valid = featurize_smiles(smiles, fp_cfg)

    assert valid.tolist() == [True, False, True, False]
    assert X.shape == (2, fp_cfg.n_bits)
    assert X.dtype == np.float32
    assert np.array_equal(X[1], _fp("*CC(*)C"))


def test_featurize_smiles_rejects_non_morgan(make_config) -> None:
    """Only the Morgan fingerprint type is supported."""
    fp_cfg = make_config({"data": {"fingerprint": {"type": "maccs"}}}).data.fingerprint

    with pytest.raises(ValueError, match="morgan"):
        featurize_smiles(["CC"], fp_cfg)
