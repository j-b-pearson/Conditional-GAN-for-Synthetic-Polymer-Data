# 4 · DevOps & Free-Tier Infrastructure

The project targets **production-level polish without a production-level cloud bill** by
stitching together free developer tiers. This document lists the chosen tools, their limits,
the rationale, and how secrets are managed. The pipeline that *uses* these tools is described
in `docs/MLOPS.md`.

> ⚠️ **Free-tier quotas drift.** The limits below reflect the project's design assumptions.
> Confirm current quotas on each provider before relying on them, and do not hardcode any
> limit into logic.

---

## 4.1 Stack overview

| Capability | Tool | Design-time free-tier assumption | Why this tool |
|---|---|---|---|
| **Compute / training** | Kaggle Notebooks | ~30 GPU-hours/week, dual **T4** GPUs | More robust than Colab for longer background jobs; integrates with dataset hosting. |
| **Experiment tracking** | Weights & Biases | ~100 GB storage, unlimited tracking (personal) | Industry standard for visualizing GAN loss curves, gradient norms, and latent-space distributions over epochs. |
| **Data & model registry** | Hugging Face Hub | Generous for public/standard artifacts; Git-LFS backed | Versioning for preprocessed datasets and PyTorch `.pt` checkpoints. |
| **CI/CD** | GitHub Actions | ~2,000 minutes/month | Runs linting (Ruff/Black), unit tests (pytest), and deployment triggers. |
| **API / deployment** | Hugging Face Spaces | ~2 vCPU, ~16 GB RAM (CPU tier) | Seamless Gradio integration for a user-facing dashboard, or a FastAPI endpoint. |

---

## 4.2 Service roles & responsibilities

- **Kaggle** — heavy lifting only: full training runs. The notebook is a thin entrypoint that
  installs the package, pulls processed data from the HF Hub, runs `scripts/train.py`, and
  pushes the best checkpoint back to the Hub. No business logic lives in the notebook.
- **Weights & Biases** — the single source of truth for run metrics, config snapshots, and
  diagnostic media (loss curves, W-distance, gradient norms, UMAP plots, sample stats).
- **Hugging Face Hub** — two repos: a **dataset repo** (processed fingerprints + scaler +
  manifest) and a **model repo** (versioned checkpoints + a model card describing metrics and
  the exact data/config used).
- **GitHub + Actions** — source of truth for code; gate for quality (lint + test on every
  push/PR); trigger for deployment.
- **Hugging Face Spaces** — hosts the interactive demo; rebuilt via webhook when a new model
  version is published.

---

## 4.3 Secrets & credentials

**All credentials are environment variables. None are committed.** `.env` is git-ignored;
`.env.example` documents the required keys with empty values.

| Variable | Used by | Where it lives |
|---|---|---|
| `WANDB_API_KEY` | training, eval | local `.env`; GitHub Actions secret; Kaggle secret |
| `WANDB_ENTITY` | training, eval | config or `.env` |
| `HF_TOKEN` | registry push/pull, Spaces deploy | local `.env`; GitHub Actions secret; Kaggle secret |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | kicking off Kaggle runs via API | local `.env`; GitHub Actions secret |

**Rules:**
- Never print a secret to logs or W&B config. Scrub environment before logging the resolved
  config.
- In CI, provide secrets via the repository's encrypted **Actions secrets**, referenced as
  `${{ secrets.NAME }}` — never inline.
- On Kaggle, use the notebook **Secrets** add-on; do not paste tokens into cells.
- Rotate any credential that is ever exposed.

---

## 4.4 Cost guardrails

- Keep training runs within the weekly Kaggle GPU budget; prefer shorter epochs + more
  frequent checkpoints over marathon runs.
- Store only what you need in W&B and HF; large media (e.g. giant embedding dumps) should be
  down-sampled before logging.
- Keep the Spaces app on the CPU tier — inference is a forward pass through a small MLP and
  does not require a GPU.
- Watch the GitHub Actions minute budget: keep the CI job lean (lint + fast CPU tests only;
  no training in CI).

---

## 4.5 Portability note

Nothing in the *library* code (`src/`) may depend on a specific provider. Provider-specific
glue is confined to `src/cgan_polymer/registry/` (Hugging Face), the Kaggle notebook, and the
GitHub workflow files. This keeps the core reusable if a provider's free tier changes and a
component must be swapped.
