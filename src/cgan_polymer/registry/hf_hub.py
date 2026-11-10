"""Hugging Face Hub registry: versioned push/pull of the dataset and model repos (MLOPS.md §5.4).

Two repos, both named in ``configs/registry.yaml``:

- **dataset repo** (``repo_type="dataset"``): the processed-data contract from
  ``data.processed_dir`` (fingerprints, scaled and raw conditions, scaler, split indices,
  manifest). A pull re-hashes the arrays and refuses a copy that does not match its manifest.
- **model repo**: a promoted serving bundle (checkpoint, scaler, oracles, reference set,
  ``metrics.json``) with a model card as ``README.md``. ``.pt`` / ``.joblib`` / ``.npz`` files
  are stored by the Hub's large-file backend (Git-LFS / Xet), never in the GitHub repo.

Authentication comes from the ``HF_TOKEN`` environment variable only: a cached
``huggingface-cli login`` token is deliberately ignored (``token=False``), so a run never
depends on, or leaks, machine-local credentials. Every function takes an injectable ``api``
(an :class:`huggingface_hub.HfApi`-like object) so unit tests stay offline.

New repos are created **private** by default (``registry.private``). Making a repo public is
a publish action and stays a human step (MLOPS.md §5.5).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

from cgan_polymer.data.preprocess import MANIFEST_FILENAME, hash_processed_dir

logger = logging.getLogger(__name__)

TOKEN_ENV_VAR = "HF_TOKEN"
METRICS_FILENAME = "metrics.json"
CARD_FILENAME = "README.md"

# The processed-data contract (DATA.md §3.6); nothing else in processed_dir is uploaded.
DATASET_PATTERNS = ["*.npy", "*.joblib", "*.json"]


def hf_token(required: bool) -> str | bool:
    """Return the token from ``HF_TOKEN``, or ``False`` (anonymous) when unset and optional.

    ``False`` rather than ``None`` stops ``huggingface_hub`` from falling back to a cached
    login token, so ``HF_TOKEN`` is the only credential source.

    Raises:
        RuntimeError: ``required`` and ``HF_TOKEN`` is unset or empty.
    """
    token = os.environ.get(TOKEN_ENV_VAR, "").strip()
    if token:
        return token
    if required:
        raise RuntimeError(
            f"{TOKEN_ENV_VAR} is not set. Export a Hugging Face write token (see .env.example); "
            "it is never read from configs or a cached login."
        )
    return False


def hub_api(api: Any = None) -> Any:
    """``api`` if given (tests inject a mock), else a real :class:`huggingface_hub.HfApi`."""
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi()


def resolve_repo(cfg: Any, kind: str, override: str | None = None) -> str:
    """Repo id for ``kind`` (``dataset``/``model``/``space``): ``override`` or the config value.

    Raises:
        ValueError: Neither is set, or the id is not ``"<owner>/<name>"``.
    """
    repo_id = override or cfg.registry.get(f"{kind}_repo")
    if not repo_id:
        raise ValueError(
            f"No {kind} repo configured: set registry.{kind}_repo in configs/registry.yaml "
            "or pass --repo."
        )
    if repo_id.count("/") != 1 or not all(repo_id.split("/")):
        raise ValueError(f"Hub repo id must look like '<owner>/<name>', got '{repo_id}'.")
    return repo_id


def push_folder(
    folder: str | Path,
    repo_id: str,
    *,
    repo_type: str,
    private: bool,
    commit_message: str,
    allow_patterns: list[str] | None = None,
    delete_patterns: list[str] | None = None,
    space_sdk: str | None = None,
    api: Any = None,
) -> str:
    """Create ``repo_id`` if needed (private by default) and upload ``folder`` in one commit.

    Args:
        folder: Local directory to upload.
        repo_id: Target repo, ``"<owner>/<name>"``.
        repo_type: ``"dataset"``, ``"model"`` or ``"space"``.
        private: Visibility for a *newly created* repo (an existing repo keeps its own).
        commit_message: Hub commit message.
        allow_patterns: Optional glob filter on the uploaded files.
        delete_patterns: Remote files matching these globs are deleted in the same commit
            (``["*"]`` makes the repo mirror ``folder``; the Hub keeps ``.gitattributes``).
        space_sdk: SDK for a newly created Space (e.g. ``"static"``); Spaces only.
        api: Injected ``HfApi``-like client (tests); a real ``HfApi`` when omitted.

    Returns:
        The commit URL (or the client's string form of the commit info).

    Raises:
        RuntimeError: ``HF_TOKEN`` is not set.
        FileNotFoundError: ``folder`` does not exist.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Nothing to upload: {folder} is not a directory.")
    token = hf_token(required=True)
    client = hub_api(api)
    extra = {"space_sdk": space_sdk} if space_sdk else {}
    upload_extra = {"delete_patterns": delete_patterns} if delete_patterns else {}
    client.create_repo(
        repo_id, repo_type=repo_type, private=private, exist_ok=True, token=token, **extra
    )
    info = client.upload_folder(
        repo_id=repo_id,
        repo_type=repo_type,
        folder_path=str(folder),
        commit_message=commit_message,
        allow_patterns=allow_patterns,
        token=token,
        **upload_extra,
    )
    url = getattr(info, "commit_url", None) or str(info)
    logger.info("Pushed %s to %s (%s): %s", folder, repo_id, repo_type, url)
    return url


def pull_folder(
    repo_id: str,
    local_dir: str | Path,
    *,
    repo_type: str,
    revision: str | None = None,
    api: Any = None,
) -> Path:
    """Download a snapshot of ``repo_id`` into ``local_dir`` (anonymous if no ``HF_TOKEN``)."""
    client = hub_api(api)
    path = client.snapshot_download(
        repo_id,
        repo_type=repo_type,
        revision=revision,
        local_dir=str(local_dir),
        token=hf_token(required=False),
    )
    logger.info("Pulled %s (%s, revision %s) to %s", repo_id, repo_type, revision, path)
    return Path(path)


def push_dataset(
    processed_dir: str | Path,
    repo_id: str,
    *,
    private: bool,
    api: Any = None,
) -> str:
    """Upload the processed-data contract to the dataset repo, after checking its manifest.

    Raises:
        FileNotFoundError: No manifest in ``processed_dir`` (run ``make data``).
        ValueError: The arrays do not match the manifest hash.
    """
    manifest = verify_processed_dir(processed_dir)
    message = f"Processed data {manifest['processed_sha256'][:12]}"
    return push_folder(
        processed_dir,
        repo_id,
        repo_type="dataset",
        private=private,
        commit_message=message,
        allow_patterns=DATASET_PATTERNS,
        api=api,
    )


def pull_dataset(
    repo_id: str,
    processed_dir: str | Path,
    *,
    revision: str | None = None,
    api: Any = None,
) -> dict[str, Any]:
    """Download the processed data into ``processed_dir`` and verify it against its manifest.

    Returns:
        The verified manifest.

    Raises:
        FileNotFoundError: The snapshot has no manifest.
        ValueError: The downloaded arrays do not match the manifest hash.
    """
    pull_folder(repo_id, processed_dir, repo_type="dataset", revision=revision, api=api)
    return verify_processed_dir(processed_dir)


def verify_processed_dir(processed_dir: str | Path) -> dict[str, Any]:
    """Load the manifest in ``processed_dir`` and check the arrays still hash to it.

    Raises:
        FileNotFoundError: No manifest (or an expected array) in ``processed_dir``.
        ValueError: ``processed_sha256`` does not match the arrays on disk.
    """
    manifest_path = Path(processed_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; run `make data` or pull the data.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = hash_processed_dir(processed_dir)
    if actual != manifest["processed_sha256"]:
        raise ValueError(
            f"Processed data in {processed_dir} does not match its manifest "
            f"(arrays {actual[:12]}..., manifest {manifest['processed_sha256'][:12]}...)."
        )
    return manifest


def fetch_registry_metrics(
    repo_id: str, *, revision: str | None = None, api: Any = None
) -> dict[str, Any] | None:
    """Read ``metrics.json`` of the model repo's current version, or None if there is none yet.

    A missing repo or a repo without ``metrics.json`` both mean "nothing promoted yet".
    """
    from huggingface_hub.errors import (
        EntryNotFoundError,
        RemoteEntryNotFoundError,
        RepositoryNotFoundError,
    )

    client = hub_api(api)
    try:
        path = client.hf_hub_download(
            repo_id, METRICS_FILENAME, revision=revision, token=hf_token(required=False)
        )
    except (RepositoryNotFoundError, RemoteEntryNotFoundError, EntryNotFoundError):
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "pass" if value else "fail"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


# Headline rows of the card's evaluation table: (report metric key, label).
HEADLINE_METRICS: tuple[tuple[str, str], ...] = (
    ("test/downstream_rmse_lift", "Tier 4: test RMSE lift (real units)"),
    ("test/downstream/rmse_lift_std", "Tier 4: lift std over regressor seeds"),
    ("test/downstream/rmse_lift_pct_mean", "Tier 4: test RMSE lift (%)"),
    ("test/downstream/baseline_rmse_mean", "Tier 4: real-only baseline RMSE"),
    ("test/downstream/augmented_rmse_mean", "Tier 4: real + synthetic RMSE"),
    ("test/downstream/tstr_rmse_mean", "Tier 4: synthetic-only (TSTR) RMSE"),
    ("tier2/mmd2", "Tier 2: MMD² (Tanimoto kernel)"),
    ("tier2/frechet_fp", "Tier 2: Fréchet distance (fingerprint PCA)"),
    ("tier2/exact_copy_frac", "Tier 2: exact copies of training rows"),
    ("summary/tier2_no_collapse", "Tier 2: no mode collapse"),
)


def build_model_card(metrics: dict[str, Any], config: dict[str, Any], card_cfg: Any) -> str:
    """Render the model card (``README.md`` with Hub YAML front matter).

    Args:
        metrics: The bundle's ``metrics.json`` content: ``selection``, provenance fields,
            ``checkpoint_epoch`` and, when an evaluation report was given, ``report``.
        config: The checkpoint's resolved config snapshot (secrets already scrubbed).
        card_cfg: ``registry.card`` (``license``, ``tags``).

    Returns:
        Markdown text.
    """
    data_cfg = config["data"]
    front: dict[str, Any] = {"library_name": "pytorch", "tags": list(card_cfg.tags)}
    if card_cfg.get("license"):
        front["license"] = card_cfg.license
    if data_cfg.get("raw_source") == "huggingface":
        front["datasets"] = [data_cfg["hf_dataset_repo"]]

    selection = metrics["selection"]
    report = metrics.get("report") or {}
    columns = data_cfg["property_columns"]
    rows = [
        f"| {label} | {_fmt(report[key])} |" for key, label in HEADLINE_METRICS if key in report
    ]
    for column in columns:
        for key, label in (
            (f"tier3/{column}/mae", f"Tier 3: {column} conditioning MAE"),
            (f"tier3/{column}/shuffled_mae", f"Tier 3: {column} MAE, shuffled conditions"),
            (f"tier3/{column}/oracle_mae", f"Tier 3: {column} oracle noise floor (val MAE)"),
        ):
            if key in report:
                rows.append(f"| {label} | {_fmt(report[key])} |")
    table = "\n".join(["| Metric | Value |", "|---|---|", *rows]) if rows else "_Not evaluated._"
    wandb_url = metrics.get("wandb_run_url") or "not recorded"
    source = (
        f"`{data_cfg['hf_dataset_repo']}` (`{data_cfg['hf_filename']}`, revision "
        f"`{data_cfg['hf_revision']}`)"
        if data_cfg.get("raw_source") == "huggingface"
        else f"`{data_cfg.get('raw_source')}` source"
    )
    fp = data_cfg["fingerprint"]
    config_yaml = yaml.safe_dump(
        {key: config[key] for key in ("data", "model", "train") if key in config},
        sort_keys=False,
    )
    return f"""---
{yaml.safe_dump(front, sort_keys=False).strip()}
---

# Conditional WGAN-GP for polymer Morgan fingerprints

A conditional Wasserstein GAN with gradient penalty that generates {fp['n_bits']}-bit Morgan
fingerprints (radius {fp['radius']}) of polymer repeat units, conditioned on
{", ".join(f"`{c}`" for c in columns)}. Synthetic fingerprints are meant to **augment** a small
real training set for property regression.

## Intended use and limits

- Output is a **fingerprint**, not a molecule. Morgan fingerprints are hashed and
  non-invertible: no SMILES or structure can be recovered from a generated sample.
- Trained on a few hundred polymers, so requests outside the training range of each property
  are extrapolation. The demo refuses them.
- Conditioning on `density` is only loosely verifiable: the frozen property oracle used to
  check it is weak on this dataset.
- The generator emits values in (0, 1). Binarize at 0.5 only for fingerprint-space
  statistics; downstream models were evaluated on the continuous output.

## Training data

- Source: {source}.
- Processed-data manifest hash: `{metrics['data_manifest_sha256']}`.
- Raw-data hash: `{metrics.get('raw_data_sha256', 'not recorded')}`.

## Selection and evaluation

- Checkpoint: epoch {metrics.get('checkpoint_epoch')}, selected on the **{selection['split']}**
  split by `{selection['metric']}` = {_fmt(selection['value'])} ({selection['mode']}).
  The selected value is the best of many noisy readings and overstates the effect; quote the
  test-split result below instead.
- Test-split results (the reported numbers; the test split was not used for selection):

{table}

## Provenance

- W&B run: {wandb_url}
- Git commit: `{metrics.get('git_commit') or 'not recorded'}`
- Package version: `{metrics.get('package_version', 'not recorded')}`

## Files

| File | Contents |
|---|---|
| `checkpoint.pt` | Generator, critic, optimizer states and the config snapshot |
| `condition_scaler.joblib` | The exact conditioning scaler used in training (never re-fit) |
| `featurization_manifest.json` | Fingerprint settings, data hashes and counts |
| `oracles.pt` | Frozen per-property oracles used for diagnostics |
| `reference.npz` | Bit-packed training fingerprints and their properties |
| `metrics.json` | Selection metric, provenance and headline metrics |

<details><summary>Training config</summary>

```yaml
{config_yaml.strip()}
```

</details>
"""
