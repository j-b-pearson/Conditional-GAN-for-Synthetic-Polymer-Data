# 7 · Repository Structure & Scaffolding

The target directory layout, what each module is responsible for, and copy-pasteable
scaffolding files (build config, Makefile, configs, CI, Dockerfile). Agents may lift these
directly; adjust names to the chosen dataset/registry.

---

## 7.1 Full tree

```
cgan-polymer/
├── README.md
├── CLAUDE.md
├── pyproject.toml
├── Makefile
├── .gitignore
├── .env.example
├── docs/
│   ├── PROJECT_SCOPE.md
│   ├── ARCHITECTURE.md
│   ├── DATA.md
│   ├── INFRASTRUCTURE.md
│   ├── MLOPS.md
│   ├── EVALUATION.md
│   ├── REPO_STRUCTURE.md
│   ├── ROADMAP.md
│   └── TASKS.md
├── configs/
│   ├── default.yaml           # composes data + model + train + eval
│   ├── data.yaml
│   ├── model.yaml
│   ├── train.yaml
│   └── eval.yaml              # evaluation settings (Tiers 2–5)
├── src/
│   └── cgan_polymer/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py     # fetch raw data (HF / URL / local)
│       │   ├── featurize.py    # SMILES -> Morgan fingerprint (RDKit)
│       │   ├── preprocess.py   # scaling (persist scaler), stratified splits
│       │   └── dataset.py      # torch Dataset / DataLoader
│       ├── models/
│       │   ├── __init__.py
│       │   ├── generator.py    # Generator (see ARCHITECTURE §2.5)
│       │   ├── discriminator.py# Critic (LayerNorm, linear head)
│       │   └── oracle.py       # Property Oracle MLP (eval only)
│       ├── training/
│       │   ├── __init__.py
│       │   ├── losses.py       # WGAN-GP loss + gradient_penalty
│       │   ├── trainer.py      # loop, n_critic, AMP, W&B logging
│       │   └── callbacks.py    # checkpointing, selection-metric promotion
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── validity.py     # bit stats, Tanimoto
│       │   ├── conditioning.py # oracle-based property alignment
│       │   ├── distribution.py # MMD, Fréchet-in-fingerprint-space
│       │   ├── downstream.py   # augmentation lift / TSTR
│       │   ├── visualize.py    # UMAP / t-SNE overlays
│       │   └── suite.py        # runs all tiers; val-split selection hook
│       ├── registry/
│       │   ├── __init__.py
│       │   └── hf_hub.py       # push/pull datasets + checkpoints + model card
│       └── utils/
│           ├── __init__.py
│           ├── config.py       # load/merge YAML -> typed config
│           ├── seed.py         # seed python/numpy/torch/CUDA
│           ├── logging.py      # logging + W&B init (secret-scrubbed)
│           └── provenance.py   # manifest hash + git commit + version for runs
├── scripts/
│   ├── prepare_data.py         # -> data/processed/*
│   ├── train.py                # train the WGAN-GP
│   ├── evaluate.py             # run the five-tier suite against a checkpoint
│   ├── generate.py             # sample fingerprints for a target property
│   └── push_model.py           # promote checkpoint to HF model repo
├── notebooks/
│   ├── 01_eda.ipynb            # EDA on the real dataset
│   └── kaggle_train.ipynb      # thin Kaggle training entrypoint
├── app/
│   ├── app.py                  # Gradio/FastAPI demo
│   ├── requirements.txt
│   └── Dockerfile
├── tests/
│   ├── test_shapes.py
│   ├── test_featurize.py
│   ├── test_losses.py
│   ├── test_gradient_penalty.py
│   └── test_dataset.py
└── .github/
    └── workflows/
        ├── ci.yml              # lint + test
        └── deploy.yml          # (optional) model-version webhook / Spaces trigger
```

---

## 7.2 Module responsibilities (contracts)

| Module | Responsibility | Key public API (shapes) |
|---|---|---|
| `data/download.py` | Fetch raw records from the configured source. | `load_raw(cfg) -> DataFrame` |
| `data/featurize.py` | SMILES → fingerprint; enforce attachment-point policy; drop invalid. | `smiles_to_fingerprint(smiles, radius, n_bits) -> np.ndarray\|None` |
| `data/preprocess.py` | Fit+persist scaler (train only), stratified split, write manifest. | `build_processed(cfg) -> None` |
| `data/dataset.py` | Torch dataset yielding `(fingerprint[2048], condition[d_c])`. | `PolymerFPDataset`, `make_loaders(cfg)` |
| `models/generator.py` | Conditional generator. | `Generator(z, cond) -> [B, 2048] in (0,1)` |
| `models/discriminator.py` | Conditional critic (LayerNorm, linear head). | `Critic(x, cond) -> [B, 1]` |
| `models/oracle.py` | Frozen property surrogate for eval. | `Oracle(x) -> [B, 1]` |
| `training/losses.py` | WGAN-GP losses + gradient penalty. | `gradient_penalty(...) -> scalar` |
| `training/trainer.py` | Full loop: `n_critic`, optimizers, AMP, logging, checkpoint. | `Trainer(cfg).fit()` |
| `training/callbacks.py` | Checkpoint + promotion on selection metric. | `CheckpointCallback` |
| `evaluation/*` | Tiers 2–5 metrics + plots. | pure functions returning metric dicts |
| `evaluation/suite.py` | Run Tiers 2–5 (test split for Tier 4); val-split selection hook. | `evaluate_generator(...) -> SuiteResult`, `make_selection_eval_fn(cfg, data)` |
| `registry/hf_hub.py` | Versioned push/pull to HF Hub; write model card. | `push_checkpoint(...)`, `pull_dataset(...)` |
| `utils/config.py` | Merge YAML into a typed config object. | `load_config(path) -> Config` |
| `utils/seed.py` | Global determinism. | `seed_everything(seed)` |

---

## 7.3 Scaffolding files

### `pyproject.toml`

```toml
[project]
name = "cgan-polymer"
version = "0.1.0"
description = "Conditional WGAN-GP for synthetic polymer fingerprint generation"
requires-python = ">=3.10"
dependencies = [
  "torch>=2.1",
  "numpy",
  "pandas",
  "scikit-learn",
  "rdkit",            # older envs: rdkit-pypi
  "wandb",
  "huggingface_hub",
  "datasets",
  "pyyaml",
  "joblib",
  "umap-learn",
  "matplotlib",
  "tqdm",
]

[project.optional-dependencies]
dev = ["pytest", "ruff", "black", "mypy", "pre-commit"]
app = ["gradio", "fastapi", "uvicorn"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.black]
line-length = 100

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

### `Makefile`

```makefile
.PHONY: setup lint format test data train eval generate app clean

setup:
	pip install -e ".[dev,app]"
	pre-commit install

lint:
	ruff check src tests scripts
	black --check src tests scripts

format:
	ruff check --fix src tests scripts
	black src tests scripts

test:
	pytest -q

data:
	python scripts/prepare_data.py --config configs/default.yaml

train:
	python scripts/train.py --config configs/default.yaml

eval:
	python scripts/evaluate.py --config configs/default.yaml --checkpoint artifacts/checkpoints/best.pt

generate:
	python scripts/generate.py --checkpoint artifacts/checkpoints/best.pt --n 1000 --tg 400

app:
	python app/app.py

clean:
	rm -rf .pytest_cache **/__pycache__
```

### `.gitignore`

```gitignore
__pycache__/
*.py[cod]
.venv/
.env
data/
artifacts/
wandb/
*.pt
*.ckpt
*.joblib
.DS_Store
.ipynb_checkpoints/
```

### `.env.example`

```dotenv
# Weights & Biases
WANDB_API_KEY=
WANDB_ENTITY=

# Hugging Face Hub
HF_TOKEN=

# Kaggle API
KAGGLE_USERNAME=
KAGGLE_KEY=
```

---

## 7.4 Config schemas

### `configs/data.yaml`

```yaml
data:
  # Source: see DATA.md §3.7 (decision record). MIT per the HF dataset card.
  raw_source: "huggingface"          # huggingface | url | local
  hf_dataset_repo: "AdrianM0/bicerano_polymers"
  hf_filename: "HT_MD_polymer_properties.csv"
  hf_revision: "10338f3f6e933a5cd1105c4a8571a873aecb4f12"  # pinned for reproducibility
  raw_url: null                      # used only if raw_source == url
  raw_path: null                     # used only if raw_source == local
  column_map:                        # raw column name -> canonical name
    "SMILES (Atoms Ce and Th are placeholders for head and tail information, respectively)": "smiles"
    "Experiment Tg (K)": "Tg"                          # K
    "Calculated density at 300K (g/cc)": "density"     # g/cm^3 (MD, 300 K)
  attachment_tokens: ["[Ce]", "[Th]"]  # source head/tail placeholders -> normalized to "*"
  smiles_column: "smiles"
  property_columns: ["Tg", "density"]  # conditioning targets; d_c = len(...)
  fingerprint:
    type: "morgan"
    radius: 2
    n_bits: 2048
    attachment_policy: "as_is"       # as_is | cap
    cap_atom: "C"                     # used only if attachment_policy == cap
  scaler: "minmax"                    # minmax | standard
  minmax_range: [-1.0, 1.0]
  splits:
    train: 0.8
    val: 0.1
    test: 0.1
    stratify_by: "Tg"
    stratify_bins: 10
  max_invalid_frac: 0.05             # abort if more SMILES fail than this
  processed_dir: "data/processed"
  seed: 42
```

### `configs/model.yaml`

```yaml
model:
  z_dim: 128
  cond_dim: 2                        # must equal len(data.property_columns)
  fingerprint_dim: 2048
  generator:
    hidden_dims: [256, 512, 1024]
    norm: "batchnorm"
    leaky_slope: 0.2
    output_activation: "sigmoid"
  discriminator:
    hidden_dims: [1024, 512, 256]
    norm: "layernorm"                # NOT batchnorm
    leaky_slope: 0.2
    output_activation: "none"
  oracle:                            # eval-only property surrogate; never in the GAN loop
    hidden_dims: [512, 128]
    dropout: 0.1
    fit:                             # passed as Oracle.fit(x, y, **oracle.fit)
      epochs: 100
      lr: 1.0e-3
      weight_decay: 1.0e-5
      batch_size: 256
```

### `configs/train.yaml`

```yaml
train:
  epochs: 1000                       # conditioning still improving after W plateaus (ARCHITECTURE §2.4)
  batch_size: 64                     # 256 default; reduced for ~250 training rows (DATA.md §3.7)
  n_critic: 5
  lambda_gp: 10.0
  amp: true
  optimizer:
    name: "adam"
    generator_lr: 1.0e-4
    discriminator_lr: 1.0e-4
    betas: [0.0, 0.9]
  seed: 42
  log:
    wandb_project: "cgan-polymer"
    wandb_entity: null                 # null -> WANDB_ENTITY env var / your W&B default
    wandb_mode: "online"               # online | offline | disabled (no network)
    log_every_steps: 50
    sample_every_epochs: 5
    eval_every_epochs: 50              # val selection eval (~8 s each, EVALUATION Tier 4)
  checkpoint:
    dir: "artifacts/checkpoints"
    save_every_epochs: 10
    keep_last: 3
    monitor: "val/downstream_rmse_lift"  # selection metric, computed on val (MLOPS §5.4)
    mode: "max"
```

### `configs/eval.yaml`

The loader requires only `data`, `model`, `train`, but the Trainer reads
`eval.binarize_threshold` and `train.py` reads `eval.selection`; the evaluation code reads the
rest.

```yaml
eval:
  seed: 42                           # sampling noise, sweep resampling, projections
  binarize_threshold: 0.5            # CLAUDE.md §9: binarize only for fingerprint-space metrics
  validity:
    collapse:                        # degenerate-collapse flags (EVALUATION.md Tier 2)
      max_all_zero_frac: 0.5         # flag if more synthetic fingerprints than this have no bits set
      min_unique_frac: 0.5           # flag if fewer distinct binarized fingerprints than this
      max_internal_tanimoto: 0.9     # flag if synthetic samples are this similar to each other
  distribution:
    mmd_kernel: "tanimoto"           # tanimoto | rbf (median-heuristic bandwidth); on binarized FPs
    frechet_pca_dim: 32              # project onto top-k PCs fitted on the real set; null = full space
    frechet_eps: 1.0e-6              # covariance offset if the matrix square root is not finite
  conditioning:                      # Tier 3; oracles use model.oracle (EVALUATION.md Tier 3)
    n_bins: 10                       # quantile bins per property sweep (deciles)
    samples_per_bin: 64              # real condition rows resampled per bin
    binarize_inputs: false           # oracle sees continuous generator output (CLAUDE.md §9)
  visualize:                         # Tier 5; binarized FPs, Jaccard (1 - Tanimoto) distance
    method: "umap"                   # umap | tsne
    umap:                            # passed to umap.UMAP(**...)
      n_neighbors: 15
      min_dist: 0.1
    tsne:                            # passed to sklearn TSNE(**...)
      perplexity: 30
  downstream:                        # Tier 4 north star; scored on the real test split only
    target: "Tg"                     # must be one of data.property_columns
    n_seeds: 5                       # repeats; lift reported as mean +/- std
    synthetic_ratio: 2.0             # synthetic rows per real train row (val sweep, TASKS.md)
    condition_sampling: "target_balanced"  # train_rows | target_balanced (equal mass per target bin)
    balance_bins: 10                 # equal-width target bins for target_balanced
    binarize_synthetic: false        # regressor sees continuous generator output (CLAUDE.md §9)
    regressor:
      name: "random_forest"          # random_forest | hist_gb | ridge
      params:                        # passed to the scikit-learn estimator
        n_estimators: 300
        n_jobs: -1
  selection:                         # in-training checkpoint selection, on the val split (MLOPS §5.4)
    include_tstr: false              # skip the synthetic-only fit to save time
    downstream:                      # merged over eval.downstream to keep each eval fast
      n_seeds: 2
      regressor:
        params:
          n_estimators: 100
  report_dir: "artifacts/eval"       # make eval writes report.json + figures here (git-ignored)
```

### `configs/default.yaml`

```yaml
# Top-level config: include the four below (via your loader's merge logic)
defaults:
  - data
  - model
  - train
  - eval
# Loader responsibility: assert model.cond_dim == len(data.property_columns).
```

---

## 7.5 CI workflow — `.github/workflows/ci.yml`

```yaml
name: CI
on:
  push:
    branches: [main]
  pull_request:

jobs:
  lint-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install
        run: |
          python -m pip install --upgrade pip
          pip install -e ".[dev]"
      - name: Lint
        run: |
          ruff check src tests scripts
          black --check src tests scripts
      - name: Test
        run: pytest -q
```

---

## 7.6 App Dockerfile — `app/Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
RUN pip install --no-cache-dir -e .

EXPOSE 7860
CMD ["python", "app/app.py"]
```

`app/requirements.txt` should pin the minimal serving set: `torch`, `rdkit`, `scikit-learn`,
`joblib`, `huggingface_hub`, `numpy`, and `gradio` (or `fastapi` + `uvicorn`).
