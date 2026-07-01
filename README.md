# CGAN Polymer — Synthetic Polymer Data Generation

> A **Conditional Wasserstein GAN with Gradient Penalty (WGAN-GP)** that synthesizes
> polymer molecular fingerprints conditioned on target physical properties (e.g. glass
> transition temperature $T_g$, molecular weight $M_w$). The synthetic samples are used to
> **augment limited experimental data for downstream property-regression models**. Built in
> PyTorch on a fully free-tier MLOps stack.

---

## What this project is (and is not)

**Is:** an end-to-end, reproducible pipeline that (1) featurizes real polymer data into
2048-bit Morgan fingerprints, (2) trains a conditional WGAN-GP over those fingerprints,
(3) generates synthetic fingerprints on demand for any target property, and (4) proves the
synthetic data actually helps a downstream regressor via a *Train-on-Synthetic-Test-on-Real*
augmentation experiment.

**Is not:** a molecular *structure* generator. Morgan fingerprints are a hashed, lossy,
non-invertible representation — you cannot recover a SMILES string or a drawable molecule
from a generated fingerprint. That is an intentional design choice, and it is exactly the
right one for the stated goal, because downstream property models consume fingerprints, not
structures. See [`docs/ARCHITECTURE.md` → Design Rationale & Known Limitations](docs/ARCHITECTURE.md#8-design-rationale--known-limitations)
before writing any code that assumes otherwise.

---

## Documentation index (read in this order)

| # | Doc | Purpose |
|---|-----|---------|
| — | [`CLAUDE.md`](CLAUDE.md) | **Agent operating manual.** Guardrails, commands, coding standards, definition of done. Read first. |
| 1 | [`docs/PROJECT_SCOPE.md`](docs/PROJECT_SCOPE.md) | Objectives, non-goals, success criteria, stakeholders. |
| 2 | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | ML design: representation, generator/critic topology, WGAN-GP math, reference skeletons, limitations. |
| 3 | [`docs/DATA.md`](docs/DATA.md) | Data sources, schema, RDKit featurization, scaling, splits. |
| 4 | [`docs/INFRASTRUCTURE.md`](docs/INFRASTRUCTURE.md) | Free-tier stack, service limits, secrets management. |
| 5 | [`docs/MLOPS.md`](docs/MLOPS.md) | CI/CD, Kaggle training orchestration, HF registry, deployment. |
| 6 | [`docs/EVALUATION.md`](docs/EVALUATION.md) | The five-tier evaluation hierarchy, north-star metric. |
| 7 | [`docs/REPO_STRUCTURE.md`](docs/REPO_STRUCTURE.md) | Target file tree, module responsibilities, all scaffolding files. |
| 8 | [`docs/ROADMAP.md`](docs/ROADMAP.md) | Phased milestones with per-phase "definition of done". |
| 9 | [`docs/TASKS.md`](docs/TASKS.md) | Granular, dependency-ordered task cards agents execute one at a time. |

---

## Repository layout (target)

```
cgan-polymer/
├── README.md
├── CLAUDE.md                     # agent operating manual
├── pyproject.toml
├── Makefile
├── .gitignore
├── .env.example
├── docs/                         # this documentation set
├── configs/                      # YAML configs (data / model / train)
├── src/cgan_polymer/             # library code
│   ├── data/                     # download, featurize, preprocess, dataset
│   ├── models/                   # generator, critic, property oracle
│   ├── training/                 # losses (WGAN-GP), trainer, callbacks
│   ├── evaluation/               # validity, conditioning, distribution, downstream, viz
│   ├── registry/                 # Hugging Face Hub push/pull
│   └── utils/                    # config, seeding, logging
├── scripts/                      # CLI entrypoints (prepare/train/eval/generate/push)
├── notebooks/                    # EDA + Kaggle training entrypoint
├── app/                          # Gradio/FastAPI serving + Dockerfile
├── tests/                        # pytest (shape, loss, gradient-penalty, featurize)
└── .github/workflows/            # CI (lint+test) and deploy (webhook)
```

Full tree with module responsibilities and copy-pasteable scaffolding files lives in
[`docs/REPO_STRUCTURE.md`](docs/REPO_STRUCTURE.md).

---

## Quickstart (once code is built)

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"
cp .env.example .env          # then fill in WANDB / HF / KAGGLE credentials

# 2. Build the dataset (SMILES -> Morgan fingerprints + scaled conditions)
make data

# 3. Train the conditional WGAN-GP (metrics stream to Weights & Biases)
make train

# 4. Evaluate (validity, conditioning fidelity, downstream augmentation lift)
make eval

# 5. Generate 1,000 synthetic fingerprints for Tg = 400 K
python scripts/generate.py --checkpoint artifacts/checkpoints/best.pt --n 1000 --tg 400

# 6. Launch the interactive demo locally
make app
```

---

## Tech stack at a glance

PyTorch · RDKit · scikit-learn · Weights & Biases · Hugging Face Hub + Spaces ·
Kaggle Notebooks (T4 GPU) · GitHub Actions · Ruff + Black + pytest · Gradio/FastAPI.

All chosen to fit within free tiers. See [`docs/INFRASTRUCTURE.md`](docs/INFRASTRUCTURE.md).

---

## Project status

Documentation phase complete; implementation not started. Begin at
[`docs/ROADMAP.md`](docs/ROADMAP.md) Phase 0, then work
[`docs/TASKS.md`](docs/TASKS.md) top-to-bottom.
