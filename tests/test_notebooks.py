"""Static checks on the committed notebooks (T5.3, T7.3). Nothing is executed."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
KAGGLE = NOTEBOOKS / "kaggle_train.ipynb"

# Token shapes for HF, W&B (40 hex) and Kaggle (32 hex) keys.
_SECRET_PATTERN = re.compile(r"hf_[A-Za-z0-9]{20,}|\b[0-9a-f]{40}\b|\b[0-9a-f]{32}\b")
# Public hex ids committed in the configs (e.g. the pinned HF dataset revision) are not secrets.
_CONFIG_TEXT = "".join(p.read_text() for p in (NOTEBOOKS.parent / "configs").glob("*.yaml"))
_PUBLIC_IDS = set(re.findall(r"[0-9a-f]{32,40}", _CONFIG_TEXT))


def _cells(path: Path, cell_type: str) -> list[str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == cell_type]


def _logic_lines(source: str) -> list[str]:
    """Python lines of a cell, minus comments, blanks and shell/magic lines."""
    lines = (line.strip() for line in source.splitlines())
    return [line for line in lines if line and not line.startswith(("#", "!", "%"))]


def test_kaggle_notebook_is_committed_without_outputs() -> None:
    notebook = json.loads(KAGGLE.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_kaggle_notebook_has_no_business_logic() -> None:
    """Cells only set parameters, load secrets and call scripts (MLOPS.md §5.3)."""
    allowed = re.compile(
        r"^([A-Z_]+ = .+"  # parameters
        r"|import os|from kaggle_secrets import UserSecretsClient"
        r"|secrets = UserSecretsClient\(\)"
        r'|for name in \("WANDB_API_KEY", "HF_TOKEN"\):'
        r"|os\.environ\[name\] = secrets\.get_secret\(name\))$"
    )
    for source in _cells(KAGGLE, "code"):
        for line in _logic_lines(source):
            assert allowed.match(line), f"unexpected logic in the Kaggle notebook: {line!r}"


def test_kaggle_notebook_runs_the_pipeline_in_order() -> None:
    shell = [
        line.strip()
        for source in _cells(KAGGLE, "code")
        for line in source.splitlines()
        if line.strip().startswith("!python scripts/")
    ]
    steps = [line.split()[1] for line in shell]

    assert steps == [
        "scripts/hub_data.py",
        "scripts/train.py",
        "scripts/evaluate.py",
        "scripts/push_model.py",
    ]
    assert "pull" in shell[0]


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("*.ipynb")), ids=lambda p: p.name)
def test_notebooks_contain_no_secrets(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    # Images in executed EDA outputs are base64, so look at sources and text outputs only.
    notebook = json.loads(text)
    for cell in notebook["cells"]:
        chunks = ["".join(cell["source"])]
        for output in cell.get("outputs", []):
            chunks.append("".join(output.get("text", [])))
            chunks.append("".join(output.get("data", {}).get("text/plain", [])))
        found = set(_SECRET_PATTERN.findall("\n".join(chunks))) - _PUBLIC_IDS
        assert not found, f"secret-like string in {path.name}: {sorted(found)}"
