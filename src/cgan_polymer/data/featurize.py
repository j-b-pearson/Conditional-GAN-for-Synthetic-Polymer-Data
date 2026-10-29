"""SMILES -> Morgan fingerprint featurization with RDKit (DATA.md §3.3).

Uses RDKit's ``rdFingerprintGenerator`` Morgan generator (the forward-looking API; one
generator for all data, never mixed). Polymer repeat units carry ``*`` attachment points,
handled by the configured ``attachment_policy`` (DATA.md §3.7):

* ``as_is`` (policy A): keep the dummy atoms; they contribute their own bits.
* ``cap`` (policy B): replace every dummy atom with ``cap_atom`` before fingerprinting
  (``"H"`` removes them).

Invalid SMILES return ``None``. They are **dropped and counted** by the caller, never
zero-filled; an empty molecule is treated as invalid for the same reason.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.rdBase import BlockLogs

ATTACHMENT_POLICIES: tuple[str, ...] = ("as_is", "cap")


@functools.lru_cache(maxsize=8)
def _morgan_generator(radius: int, n_bits: int) -> Any:
    """Return a cached Morgan fingerprint generator for ``(radius, n_bits)``."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def _cap_attachment_points(mol: Chem.Mol, cap_atom: str) -> Chem.Mol | None:
    """Replace every dummy atom (atomic number 0) with ``cap_atom``; None if unsanitizable."""
    try:
        cap_number = Chem.GetPeriodicTable().GetAtomicNumber(cap_atom)
    except RuntimeError as err:
        raise ValueError(f"Unknown cap_atom '{cap_atom}'.") from err

    editable = Chem.RWMol(mol)
    for atom in editable.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(cap_number)
            atom.SetIsotope(0)
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
    capped = editable.GetMol()
    try:
        Chem.SanitizeMol(capped)
    except (ValueError, RuntimeError):
        return None
    if cap_number == 1:
        capped = Chem.RemoveHs(capped)
    return capped


def smiles_to_fingerprint(
    smiles: str,
    radius: int,
    n_bits: int,
    *,
    attachment_policy: str,
    cap_atom: str | None = None,
) -> np.ndarray | None:
    """Featurize one SMILES into a Morgan bit vector, or None if it is invalid.

    Args:
        smiles: (Repeat-unit) SMILES; ``*`` / ``[*]`` attachment points are allowed.
        radius: Morgan radius (2 ~ ECFP4).
        n_bits: Fingerprint length.
        attachment_policy: ``"as_is"`` or ``"cap"`` (see module docstring).
        cap_atom: Element symbol used when ``attachment_policy == "cap"``.

    Returns:
        A float32 array of shape ``[n_bits]`` with values in ``{0, 1}``, or ``None`` when
        the SMILES does not parse, yields an empty molecule, or cannot be capped.

    Raises:
        ValueError: Unknown policy, or ``cap`` without a valid ``cap_atom``.
    """
    if attachment_policy not in ATTACHMENT_POLICIES:
        raise ValueError(
            f"Unknown attachment_policy '{attachment_policy}' ({'|'.join(ATTACHMENT_POLICIES)})."
        )
    if attachment_policy == "cap" and not cap_atom:
        raise ValueError("attachment_policy 'cap' requires a cap_atom.")
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    with BlockLogs():  # silence RDKit parse warnings; failures are counted by the caller
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        if attachment_policy == "cap":
            mol = _cap_attachment_points(mol, cap_atom)  # type: ignore[arg-type]
            if mol is None or mol.GetNumAtoms() == 0:
                return None

    bits = _morgan_generator(radius, n_bits).GetFingerprintAsNumPy(mol)
    return bits.astype(np.float32)


def featurize_smiles(smiles: Sequence[str], fp_cfg: Any) -> tuple[np.ndarray, np.ndarray]:
    """Featurize a sequence of SMILES with the ``data.fingerprint`` config block.

    Args:
        smiles: SMILES strings, length ``N``.
        fp_cfg: The ``data.fingerprint`` config (``type``, ``radius``, ``n_bits``,
            ``attachment_policy``, ``cap_atom``).

    Returns:
        ``(X, valid)``: ``X`` is float32 ``[N_valid, n_bits]`` for the parseable SMILES in
        input order; ``valid`` is a bool mask of shape ``[N]`` marking which inputs they are.

    Raises:
        ValueError: ``fp_cfg.type`` is not ``"morgan"``, or a policy error (see above).
    """
    if fp_cfg.type != "morgan":
        raise ValueError(f"Unsupported fingerprint type '{fp_cfg.type}' (morgan).")

    fingerprints = [
        smiles_to_fingerprint(
            smi,
            fp_cfg.radius,
            fp_cfg.n_bits,
            attachment_policy=fp_cfg.attachment_policy,
            cap_atom=fp_cfg.get("cap_atom"),
        )
        for smi in smiles
    ]
    valid = np.array([fp is not None for fp in fingerprints], dtype=bool)
    kept = [fp for fp in fingerprints if fp is not None]
    X = np.stack(kept) if kept else np.zeros((0, fp_cfg.n_bits), dtype=np.float32)
    return X, valid
