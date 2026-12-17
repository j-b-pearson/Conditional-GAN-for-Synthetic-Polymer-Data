# 5 · MLOps & CI/CD Pipeline

A polished project needs reproducible, automated workflows. This document defines the
lifecycle from a code push to a redeployed demo. Tooling and quotas are in
`docs/INFRASTRUCTURE.md`.

---

## 5.1 Lifecycle overview

```
   ┌─────────────┐   push/PR   ┌──────────────┐   pass    ┌────────────────────┐
   │  Developer  │ ──────────▶ │ GitHub Actions│ ────────▶ │ Mergeable / green   │
   │  / Agent    │             │ lint + test   │           │ main branch         │
   └─────────────┘             └──────────────┘           └─────────┬──────────┘
                                                                     │ (manual/API)
                                                                     ▼
   ┌───────────────────┐  pull processed data  ┌───────────────────────────────┐
   │ Hugging Face Hub  │ ◀──────────────────── │ Kaggle Notebook (T4 GPU)       │
   │ dataset repo      │                       │ runs scripts/train.py          │
   └───────────────────┘                       │ metrics ─▶ Weights & Biases     │
             ▲                                  └───────────────┬───────────────┘
             │ push best checkpoint + model card                │ beats baseline?
   ┌───────────────────┐ ◀────────────────────────────────────┘
   │ Hugging Face Hub  │  webhook on new model version
   │ model repo        │ ──────────────────────────────┐
   └───────────────────┘                                ▼
                                              ┌───────────────────────┐
                                              │ Hugging Face Spaces    │
                                              │ export ONNX → static   │
                                              │ page (runs in browser) │
                                              └───────────────────────┘
```

---

## 5.2 Continuous Integration (GitHub Actions)

**Trigger:** push to `main` and all pull requests.

**Steps (single lean job, CPU only):**
1. Checkout, set up Python 3.11.
2. `pip install -e ".[dev]"`.
3. **Lint & format check:** `ruff check src tests scripts` and `black --check src tests scripts`.
4. **Unit tests:** `pytest -q` — including the shape, gradient-penalty, loss-sign, and
   featurization tests (`docs/EVALUATION.md` and `CLAUDE.md §6`).

**Constraints:** no training, no GPU, no network calls in tests (mock external clients). Keep
the job fast to respect the Actions minute budget. See `.github/workflows/ci.yml` in
`docs/REPO_STRUCTURE.md`.

---

## 5.3 Training orchestration (Kaggle)

The Kaggle notebook (`notebooks/kaggle_train.ipynb`) is a **thin entrypoint**:

1. Install the package from the repo (or a pinned commit).
2. Authenticate to W&B and HF via Kaggle Secrets (`WANDB_API_KEY`, `HF_TOKEN`).
3. Pull the processed dataset (fingerprints, scaled conditions, scaler, manifest) from the HF
   **dataset repo**.
4. Run `scripts/train.py --config configs/default.yaml`, overriding any run-specific values
   with `--set KEY=VALUE` (e.g. `--set train.seed=3`).
5. Stream metrics live to W&B: Wasserstein loss $(D_{real} - D_{fake})$, critic loss,
   generator loss, gradient-penalty magnitude, per-epoch sample statistics, and periodic
   diagnostics.
6. On completion, if the run **beats the baseline** on the selection metric, push the best
   checkpoint to the HF **model repo** with an updated model card.

**Reproducibility:** the notebook logs the resolved config and the dataset manifest hash to
W&B so a run can be traced to exact data + code + hyperparameters.

Kicking off runs can be manual (open notebook, run all) or automated via the Kaggle API
(`KAGGLE_USERNAME` / `KAGGLE_KEY`) from a local command or a scheduled workflow.

---

## 5.4 Model versioning & registry (Hugging Face Hub)

- **When:** a training run's best checkpoint is promoted only if it improves the **selection
  metric** (default: downstream augmentation lift; fall back to conditioning-fidelity error if
  the downstream experiment is not yet wired). The promotion rule lives in the trainer's
  checkpoint callback (`monitor` / `mode` in `configs/train.yaml`).
- **Which split:** the selection metric is computed on the **val** split
  (`val/downstream_rmse_lift`). The test split is used once, by `make eval`, to report the
  chosen checkpoint's result. Choosing checkpoints by test lift would tune on the test set and
  bias the reported lift upward (decided 2026-10-30). The val split is small (32 rows), so the
  selection signal is noisy; that is the accepted cost.
- **What is pushed:** a **serving bundle** (`registry/bundle.py`): the `.pt` checkpoint
  (generator + critic + optimizer state + config snapshot), the persisted conditioning scaler,
  the featurization manifest, frozen per-property oracles, a bit-packed real reference set,
  `metrics.json` (selection record, provenance, headline test metrics), and a **model card**
  stating: dataset + manifest hash, config, W&B run URL, and the headline evaluation metrics.
  One commit per promotion (`scripts/push_model.py`; `--dry-run` stages it offline).
- **Promotion rule (implemented):** promote only if the checkpoint's stored
  `val/downstream_rmse_lift` strictly beats the model repo's current `metrics.json`, on the
  same processed dataset. A different dataset hash is refused rather than compared.
- **How:** via `src/cgan_polymer/registry/hf_hub.py` using the `huggingface_hub` client. Model
  weights are Git-LFS backed; never commit weights to the GitHub repo. Auth is `HF_TOKEN`
  only (a cached CLI login is ignored), and new repos are created **private**
  (`registry.private`). The processed dataset goes to its repo with
  `scripts/hub_data.py push`; `pull` re-hashes the arrays against the manifest.

---

## 5.5 Continuous Deployment (Hugging Face Spaces)

- A new model version in the HF **model repo** fires a **webhook** that triggers the Space to
  rebuild.
- The Space runs a Docker container serving the demo app (`app/app.py`) — Gradio for a UI, or
  FastAPI for a JSON endpoint (see `docs/REPO_STRUCTURE.md` for `app/Dockerfile`).
- The app loads the latest generator checkpoint **and the persisted scaler** from the model
  repo, then exposes: choose a target property → sample $N$ synthetic fingerprints → show
  diagnostics (bit-activation summary, oracle-recovered property, UMAP overlay).

**As built (T6.2, changed by T6.3):** the plan above assumed a free Docker Space. On
2026-11-10 creating one failed with HTTP 402: Hugging Face now needs a PRO subscription for
Docker and Gradio Spaces on the free `cpu-basic` hardware, and only **static** Spaces are
free. The maintainer chose a static Space that runs the model in the visitor's browser:

- `cgan_polymer.web_export` exports the promoted bundle: the generator and the stacked
  oracles to ONNX (each checked against PyTorch, `web.parity_atol`), the persisted scaler's
  parameters, the reference set's bits and properties, and a PCA projection, plus
  `meta.json`.
- `web/` is the page. ONNX Runtime Web (pinned CDN version) runs the models; `web/lib.js`
  reimplements the scaler, the Tier-2 bit statistics and the projection, and
  `tests/test_web.py` checks each against the Python code.
- Differences from the Gradio app: the overlay is a PCA, not UMAP (UMAP cannot place new
  points in a browser), and seeds use a JavaScript RNG, so they do not reproduce Python
  seeds. The Gradio app (`make app`) and its Docker image still run locally.

`.github/workflows/deploy.yml` runs the page's Node tests, then a `deploy` job, which runs
only after approval in the `huggingface-space` GitHub environment (required reviewers), runs
`scripts/deploy_space.py`. That script pulls the model repo, exports it, stages the page
with the assets and uploads them as one commit that mirrors the staging folder. A static
Space needs no restart. The workflow is triggered by hand or by a `model-promoted`
`repository_dispatch`. A Hugging Face webhook cannot send GitHub's auth header itself, so a
webhook needs a small relay. The first deploy (2026-11-10) was run by hand with
`scripts/deploy_space.py`.

Required reviewers on an environment are not available for a **private** repo on GitHub's
free plan: on 2026-11-07 the API refused the rule with HTTP 422 ("billing plan"), even
though it still created the environment. Create the environment only once the repo is
public, or on a paid plan, and check that the rule is really set. An environment without
the rule does not gate anything.

> ⚠️ **Deployment is a gated action.** Publishing a new public model version or a new public
> Space build is a publish operation — a human confirms the promotion; agents propose it and
> prepare the artifacts but do not auto-publish.

---

## 5.6 What runs where (summary)

| Stage | Runs on | Entrypoint |
|---|---|---|
| Lint + unit tests | GitHub Actions | `.github/workflows/ci.yml` |
| Data featurization | Local or Kaggle | `scripts/prepare_data.py` |
| Training | Kaggle (T4 GPU) | `notebooks/kaggle_train.ipynb` → `scripts/train.py` |
| Evaluation | Kaggle or local | `scripts/evaluate.py` |
| Dataset to/from the Hub | Local → Hub → Kaggle | `scripts/hub_data.py push` / `pull` |
| Model promotion | Kaggle (end of run) | `scripts/push_model.py` / registry client |
| Robustness reports | Local or Kaggle | `scripts/robustness.py seeds` / `ratios` |
| Space deploy (human-approved) | GitHub Actions | `.github/workflows/deploy.yml` → `scripts/deploy_space.py` |
| Demo serving | Visitor's browser (static HF Space) | `web/` + exported ONNX (`scripts/export_web.py`) |
| Local demo | Local / Docker | `app/app.py` (`make app`) |

---

## 5.7 Reproducibility checklist (per run)

- [ ] Config resolved and logged to W&B (secrets scrubbed).
- [ ] Dataset manifest hash logged and matches the processed data used.
- [ ] All RNGs seeded (`python`, `numpy`, `torch`, CUDA).
- [ ] Package version / git commit recorded.
- [ ] Best checkpoint + model card pushed only if the selection metric improved.
- [ ] W&B run URL referenced in the model card.
