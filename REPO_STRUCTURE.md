# 7 · Repository Structure & Scaffolding

The target directory layout, what each module is responsible for, and copy-pasteable
scaffolding files (build config, Makefile, configs, CI, Dockerfile). Agents may lift these
directly; adjust names to the chosen dataset/registry.

---

## 7.1 Full tree

```
cgan-polymer/
├── README.md
├── LICENSE                     # MIT
├── CLAUDE.md
├── pyproject.toml
├── Makefile
├── .gitignore
├── .dockerignore              # keeps data, weights and .env out of the image context
├── .env.example
├── .pre-commit-config.yaml
├── docs/                      # (these docs live at the repo root in this checkout)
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
│   ├── default.yaml           # composes the sections below
│   ├── data.yaml
│   ├── model.yaml
│   ├── train.yaml
│   ├── eval.yaml              # evaluation settings (Tiers 2–5) + acceptance bars (§6.2)
│   ├── registry.yaml          # Hugging Face repo ids, visibility, model-card settings
│   └── app.yaml               # demo app, generate.py and web (static demo) settings
├── src/
│   └── cgan_polymer/
│       ├── __init__.py
│       ├── inference.py        # ServingModel: generator + persisted scaler + reference set
│       ├── web_export.py       # ONNX + asset export for the static in-browser demo
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py     # fetch raw data (HF / URL / local)
│       │   ├── featurize.py    # SMILES -> Morgan fingerprint (RDKit)
│       │   ├── preprocess.py   # scaling (persist scaler), stratified splits, data hash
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
│       │   ├── distribution.py # MMD, Fréchet-in-fingerprint-space, independent-bits baseline
│       │   ├── downstream.py   # augmentation lift / TSTR
│       │   ├── visualize.py    # UMAP / t-SNE overlays
│       │   ├── suite.py        # runs all tiers; val-split selection hook
│       │   ├── acceptance.py   # EVALUATION §6.2 pass/fail checks
│       │   └── robustness.py   # lift across generator seeds; synthetic:real ratio curve
│       ├── registry/
│       │   ├── __init__.py
│       │   ├── hf_hub.py       # push/pull datasets + model bundles + model card
│       │   └── bundle.py       # the serving bundle + promote-only-if-better rule
│       └── utils/
│           ├── __init__.py
│           ├── config.py       # load/merge YAML -> typed config; --set overrides
│           ├── seed.py         # seed python/numpy/torch/CUDA
│           ├── logging.py      # logging + W&B init (secret-scrubbed)
│           └── provenance.py   # manifest hash + git commit + version for runs
├── scripts/
│   ├── prepare_data.py         # -> data/processed/*
│   ├── train.py                # train the WGAN-GP
│   ├── evaluate.py             # run the five-tier suite against a checkpoint
│   ├── generate.py             # sample fingerprints for a target property
│   ├── hub_data.py             # push/pull the processed dataset repo
│   ├── push_model.py           # promote checkpoint to HF model repo (only if better)
│   ├── robustness.py           # generator-seed summary + ratio curve (T7.2)
│   ├── export_web.py           # serving bundle -> ONNX + web assets (T6.3)
│   └── deploy_space.py         # export, stage and push the static demo Space (human-approved in CI)
├── notebooks/
│   ├── 01_eda.ipynb            # EDA on the real dataset
│   └── kaggle_train.ipynb      # thin Kaggle training entrypoint
├── app/                        # local Gradio demo (`make app`) and its container
│   ├── app.py                  # Gradio demo
│   ├── requirements.txt        # pinned serving set
│   └── Dockerfile
├── web/                        # the hosted demo: a static page running ONNX in the browser
│   ├── index.html
│   ├── main.js                 # loads the assets, runs ONNX Runtime Web, renders
│   ├── lib.js                  # pure logic mirrored from Python (scaler, bit stats, PCA)
│   ├── style.css
│   ├── space/README.md         # Space card (front matter for a static Space)
│   └── tests/                  # node --test unit tests + a CLI the Python tests call
├── tests/                      # pytest: one file per module/script, all offline
└── .github/
    └── workflows/
        ├── ci.yml              # lint + test
        └── deploy.yml          # test the page, then human-approved Space deploy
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
| `registry/hf_hub.py` | Versioned push/pull to HF Hub (HF_TOKEN only; new repos private); model card. | `push_dataset`, `pull_dataset`, `push_folder`, `pull_folder`, `fetch_registry_metrics`, `build_model_card` |
| `registry/bundle.py` | Serving bundle (checkpoint, scaler, oracles, reference set, metrics, card); promote-only-if-better. | `write_bundle(...)`, `bundle_metrics(ckpt, report)`, `is_improvement(new, current) -> bool` |
| `inference.py` | Generate for a target in real units through the persisted scaler; diagnostics. | `ServingModel.from_bundle(dir)`, `.from_checkpoint(cfg, path)`, `.generate(targets, n, seed) -> GenerationResult` (`fingerprints: [n, 2048]`) |
| `web_export.py` | Export a serving bundle for the browser: ONNX generator and stacked oracles (checked against PyTorch), scaler parameters, reference bits, PCA projection, `meta.json`. | `export_web(model, out_dir, web_cfg=, app_cfg=) -> Path`, `load_bundle(cfg, source=, bundle_dir=)`; ONNX `generator(z [B, z_dim], cond [B, d_c]) -> [B, 2048]`, `oracles(x [B, 2048]) -> [B, d_c]` |
| `evaluation/acceptance.py` | EVALUATION §6.2 bars as booleans. | `acceptance_checks(metrics, cfg)`, `generator_seed_check(lifts, acceptance)` |
| `evaluation/robustness.py` | Tier-4 lift across generator seeds; ratio curve. | `seed_summary(reports, acceptance)`, `ratio_curve(generator, data, cfg, ratios)` |
| `utils/config.py` | Merge YAML into a typed config object; CLI overrides. | `load_config(path) -> Config`, `apply_overrides(cfg, ["k=v"])` |
| `utils/seed.py` | Global determinism. | `seed_everything(seed)` |

---

## 7.3 Scaffolding files

### `pyproject.toml`

```toml
[project]
name = "cgan-polymer"
version = "0.1.0"
description = "Conditional WGAN-GP for synthetic polymer fingerprint generation"
license = {text = "MIT"}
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
# ruff/black are pinned: CI installs fresh, and new releases add lint rules (ruff 0.17 did).
dev = ["pytest", "ruff==0.17.3", "black==26.10.1", "mypy", "pre-commit", "cgan-polymer[web]"]
app = ["gradio", "fastapi", "uvicorn"]
# ONNX export for the static in-browser demo (T6.3); onnxruntime checks it against PyTorch.
web = ["onnx", "onnxscript", "onnxruntime"]

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 100
target-version = "py310"
src = ["src", "tests"]          # tests/conftest.py is first-party for import sorting

[tool.black]
line-length = 100
target-version = ["py310"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

### `Makefile`

```makefile
.PHONY: setup lint format test data train eval generate app web serve-web deploy-space push-data pull-data push-model clean

setup:
	pip install -e ".[dev,app]"
	pre-commit install

lint:
	ruff check src tests scripts app
	black --check src tests scripts app

format:
	ruff check --fix src tests scripts app
	black src tests scripts app

test:
	pytest -q
	node --test web/tests/lib.test.mjs

data:
	python scripts/prepare_data.py --config configs/default.yaml

train:
	python scripts/train.py --config configs/default.yaml

eval:
	python scripts/evaluate.py --config configs/default.yaml --checkpoint artifacts/checkpoints/best.pt

generate:
	python scripts/generate.py --config configs/default.yaml --n 1000 --target Tg=400

app:
	python app/app.py

web:
	python scripts/deploy_space.py --config configs/default.yaml --dry-run

serve-web:
	python -m http.server 8765 --bind 127.0.0.1 -d artifacts/space

deploy-space:
	python scripts/deploy_space.py --config configs/default.yaml

push-data:
	python scripts/hub_data.py push --config configs/default.yaml

pull-data:
	python scripts/hub_data.py pull --config configs/default.yaml

push-model:
	python scripts/push_model.py --config configs/default.yaml --report artifacts/eval/report.json

clean:
	rm -rf .pytest_cache **/__pycache__
```

### `.gitignore`

```gitignore
__pycache__/
*.py[cod]
.venv/
.env
# Anchored to repo root so the source package src/cgan_polymer/data/ is NOT ignored.
/data/
/artifacts/
/wandb/
*.pt
*.ckpt
*.joblib
*.onnx
.DS_Store
.ipynb_checkpoints/

# Python build / packaging
*.egg-info/
build/
dist/
.pytest_cache/
.ruff_cache/
.mypy_cache/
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
  acceptance:                        # EVALUATION.md §6.2: fixed 2026-11-07 from stated reasons; do not tune
    tier2_max_ratio_vs_baseline: 1.0 # MMD^2 and Frechet-FP must be below the independent-bits baseline
    tier3:
      columns: ["Tg"]                # held to the MAE bars; density's oracle is too weak to judge it
      max_mae_ratio_vs_shuffled: 0.5 # conditioning removes at least half the error of ignoring it
      max_mae_over_oracle_floor: 2.0 # recovered error at most twice the oracle's own error on real data
    tier4:
      min_lift_pct: 1.0              # mean test RMSE improvement of at least 1% of the baseline RMSE
      min_positive_frac: 0.6         # and positive for at least 3 of 5 regressor seeds
      min_generator_seeds: 3         # across generator seeds (scripts/robustness.py seeds) ...
      confidence: 0.95               # ... the mean lift's confidence interval must exclude 0
  report_dir: "artifacts/eval"       # make eval writes report.json + figures here (git-ignored)
```

### `configs/registry.yaml`

```yaml
registry:
  # Hugging Face Hub repos (MLOPS.md §5.4), "<hf-user-or-org>/<name>". Chosen 2026-11-07
  # (TASKS.md); all created private. Every script also takes --repo to override.
  dataset_repo: "jopearso/cgan-polymer-fingerprints"  # processed fingerprints + scaler + manifest
  model_repo: "jopearso/cgan-polymer-wgan-gp"  # promoted checkpoint + serving bundle + model card
  space_repo: "jopearso/cgan-polymer-demo"  # demo Space (T6.2)
  private: true                      # new repos are created private; making one public is a human step
  revision: null                     # pull a pinned revision (commit sha / tag); null = latest
  bundle_dir: "artifacts/bundle"     # local staging dir for a model promotion (T5.2)
  card:                              # model card front matter
    license: "mit"                   # SPDX id (lower-case, as the Hub expects); matches LICENSE
    tags: ["pytorch", "gan", "wgan-gp", "polymers", "cheminformatics", "morgan-fingerprints"]
```

### `configs/app.yaml`

```yaml
app:                                 # demo app (app/app.py, T6.1)
  source: "hub"                      # hub: pull registry.model_repo | local: use bundle_dir as is
  bundle_dir: "artifacts/bundle"     # local serving bundle, or where a hub pull lands
  default_n: 64                      # fingerprints per request
  max_n: 512
  seed: 0                            # default sampling seed (the user can change it)
  allow_extrapolation: false         # refuse targets outside each property's training range
  host: "0.0.0.0"
  port: 7860                         # Hugging Face Spaces' default app port

generate:                            # scripts/generate.py (`make generate`)
  default_n: 1000
  seed: 0
  out_dir: "artifacts/generated"

web:                                 # static in-browser demo (web/, T6.3; MLOPS.md §5.5)
  out_dir: "artifacts/web"           # exported model assets: ONNX, meta.json, bits (git-ignored)
  staging_dir: "artifacts/space"     # assembled static Space that deploy_space.py uploads
  onnx_opset: 18                     # supported by the onnxruntime-web version web/index.html pins
  parity_batch: 64                   # export check: ONNX vs PyTorch on this many random inputs
  parity_atol: 1.0e-4                # ... and they may differ by at most this much
  projection: "pca"                  # linear, so the browser can place new samples (UMAP cannot)
  source_url: "https://github.com/j-b-pearson/Conditional-GAN-for-Synthetic-Polymer-Data"
  units:                             # display labels only (DATA.md §3.7)
    Tg: "K"
    density: "g/cm³"
```

### `configs/default.yaml`

```yaml
# Top-level config: compose the sections below (via your loader's merge logic)
defaults:
  - data
  - model
  - train
  - eval
  - registry
  - app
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
          ruff check src tests scripts app
          black --check src tests scripts app
      - name: Test
        run: pytest -q
```

---

## 7.6 App Dockerfile — `app/Dockerfile`

```dockerfile
# Demo container (T6.2). Build from the repo root:
#   docker build -f app/Dockerfile -t cgan-polymer-demo .
# Run against a local serving bundle (offline):
#   docker run --rm -p 7860:7860 -v "$PWD/artifacts/bundle:/home/user/app/artifacts/bundle:ro" \
#     cgan-polymer-demo python app/app.py --source local
# On a Hugging Face Space it pulls the model repo named by the CGAN_MODEL_REPO variable.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

# Spaces run the container as uid 1000; everything the app writes lives under its home.
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# The package itself, without its training-only dependencies (wandb, datasets, tqdm).
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-deps .

COPY --chown=user configs/ configs/
COPY --chown=user app/ app/
RUN mkdir -p artifacts && chown user artifacts

USER user
EXPOSE 7860
CMD ["python", "app/app.py", "--config", "configs/default.yaml"]
```

`app/requirements.txt` pins the serving set (CPU `torch`, `rdkit`, `scikit-learn`, `joblib`,
`numpy`, `pandas`, `scipy`, `matplotlib`, `umap-learn`, `huggingface_hub`, `pyyaml`, `gradio`)
to the versions the model was trained and tested with. `scikit-learn` must match the version
that pickled the persisted scaler. The package is then installed with `--no-deps`, so the
training-only dependencies (`wandb`, `datasets`, `tqdm`) stay out of the image.

The container runs the Gradio app locally. It is no longer what the hosted demo uses:
Hugging Face needs a PRO subscription for Docker and Gradio Spaces on free hardware (HTTP 402,
2026-11-10), so the hosted demo is a **static Space** (T6.3). `scripts/deploy_space.py`
exports the promoted bundle with `cgan_polymer.web_export`, then stages `web/index.html`,
`main.js`, `lib.js`, `style.css`, the card `web/space/README.md` (`sdk: static`) and the
exported `generator.onnx`, `oracles.onnx`, `meta.json`, `reference_bits.bin` and
`projection.bin`. The page loads ONNX Runtime Web from a pinned CDN URL.
