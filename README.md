# CGAN Polymer: synthetic polymer fingerprints with a conditional WGAN-GP

[![CI](https://github.com/j-b-pearson/Conditional-GAN-for-Synthetic-Polymer-Data/actions/workflows/ci.yml/badge.svg)](https://github.com/j-b-pearson/Conditional-GAN-for-Synthetic-Polymer-Data/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-WGAN--GP-ee4c2c)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A **conditional Wasserstein GAN with gradient penalty** that generates 2048-bit Morgan
fingerprints of polymer repeat units for a requested glass-transition temperature
(**Tg**) and density. The synthetic fingerprints **augment** a small real training set,
and the project measures whether that actually helps a downstream Tg regressor. Built in
PyTorch with a free-tier MLOps stack: Weights & Biases, Hugging Face Hub + Spaces, Kaggle
GPUs and GitHub Actions.

**Demo:** [huggingface.co/spaces/jopearso/cgan-polymer-demo](https://huggingface.co/spaces/jopearso/cgan-polymer-demo).
The model runs in your browser: it is exported to ONNX and executed with ONNX Runtime Web, so
the static page needs no server.

**Headline result.** Adding synthetic fingerprints to the 249 real training polymers lowers
a random-forest Tg regressor's error on the held-out real test split by **+1.24 K RMSE
(≈ 3 %), 95 % CI [+0.33, +2.15] K**. That is the mean over 4 independently trained
generators, all 4 positive. The protocol was written down and committed before those runs.
The effect is real but small, and this README says so rather than quoting the much larger
validation numbers.

---

## What this is (and is not)

**Is:** an end-to-end, reproducible pipeline:

1. Featurize real polymer data (the Bicerano / HT-MD set, 313 polymers) into Morgan
   fingerprints.
2. Train a conditional WGAN-GP on them.
3. Generate fingerprints on demand for any target in the training range.
4. Evaluate across five tiers, ending with the **augmentation lift** on a real test split.
5. Promote, version and serve the model.

**Is not:** a molecule generator. Morgan fingerprints are hashed and non-invertible, so no
SMILES or structure can be recovered from a generated sample. That is deliberate: the
downstream property models consume fingerprints. See
[ARCHITECTURE.md §8](ARCHITECTURE.md).

---

## Results

All numbers are on the **test** split (32 real polymers, never used for any choice).
Checkpoints were selected on the val split. The full record, including what was tried and
what did not work, is in [TASKS.md](TASKS.md) (Tier 4 record) and
[EVALUATION.md](EVALUATION.md).

| Tier | What it asks | Result (production generator) | Bar (§6.2) |
|---|---|---|---|
| 1 Training health | Does the critic converge without NaNs? | Wasserstein estimate stable; GP ≈ 0.03 at the end | — |
| 2 Sample validity | Do binarized samples look like real fingerprints? | No collapse; 0.8 % exact copies; Fréchet-FP **1.46** vs 5.49 for an independent-bits baseline; but MMD² **0.011 vs 0.007** for that baseline | **fails** on MMD² (3 of 4 generators) |
| 3 Conditioning | Does a frozen oracle recover the requested Tg? | Tg MAE **28.3 K** vs 131.8 K with shuffled conditions (oracle's own error 21.2 K) | passes |
| 4 Downstream (north star) | Does real + synthetic beat real-only? | RMSE 38.1 → 36.5 K (**+1.58 K, +4.2 %**), 4 of 5 regressor seeds positive | passes |
| 4 Across generators | Does it hold for other training seeds? | **+1.24 K, 95 % CI [+0.33, +2.15]**, 4 of 4 positive | passes |

<p align="center">
  <img src="assets/conditioning_scatter.png" width="49%"
       alt="Requested vs oracle-recovered Tg and density for generated fingerprints">
  <img src="assets/umap_overlay.png" width="49%"
       alt="UMAP of real and generated fingerprints, coloured by source and by Tg">
</p>

*Left: the property a frozen oracle recovers from each generated fingerprint against the
property requested. Tg tracks the diagonal; density only loosely. Right: generated samples
(×) overlap the real training set in a UMAP of binarized fingerprints (Jaccard distance).*

**Reading it honestly.**
- **Tier 4: small but real.** Val-split readings during training were about ten times
  larger than the test lift (a 32-row val split is noisy, and the selected checkpoint is
  the best of many readings).
- **A control rules out reweighting.** Appending duplicated *real* rows instead of
  synthetic ones makes the regressor worse, so the gain comes from the generated samples.
- **Tier 2 fails one of its two distance bars.** The generator's binarized samples set
  about 19 bits against 26 for real polymers. The Tanimoto-kernel MMD is sensitive to that
  sparsity, while the baseline matches bit counts by construction. On Fréchet distance,
  which looks at the correlation structure, the generator is far better than the baseline.
  The bars were fixed before this was measured, and they stay where they are.
- **Density conditioning is only loosely verifiable.** It beats shuffled conditions, but
  the density oracle is weak (val Spearman 0.47, vs 0.98 for Tg).

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"
cp .env.example .env              # WANDB_API_KEY / HF_TOKEN / KAGGLE_*; never committed

make data      # download the pinned HF dataset revision -> fingerprints + persisted scaler
make train     # ~7 min on an RTX-class GPU; best.pt selected on the val split
make eval      # five-tier report -> artifacts/eval/report.json (+ W&B)
make generate  # 1,000 fingerprints for Tg = 400 K -> artifacts/generated/*.npz

python scripts/push_model.py --config configs/default.yaml --dry-run   # stage the bundle
python app/app.py --source local --bundle-dir artifacts/bundle          # Gradio demo at :7860
python scripts/deploy_space.py --config configs/default.yaml --source local --dry-run
make serve-web                                                          # static demo at :8765
```

Every entrypoint takes `--set KEY=VALUE` to override a config value for one run, e.g.
`--set train.seed=3`. `make test` runs the offline test suite (no network: the Hub, W&B and
Kaggle clients are mocked). `make lint` runs Ruff and Black.

---

## How it works

```
SMILES ──RDKit──▶ Morgan FP [2048]          (Tg, density) ──MinMax [-1,1]──▶ c [2]
                                                         (scaler persisted, never re-fit)
z ~ N(0, I) [128] ⊕ c ──▶ Generator (MLP + BatchNorm, sigmoid) ──▶ x̃ ∈ (0,1)^2048
                       x or x̃ ⊕ c ──▶ Critic (MLP + LayerNorm, linear head) ──▶ score
loss: E[D(x̃)] − E[D(x)] + 10·GP   (5 critic steps per generator step, no weight clipping)
```

- **Generator:** a 3-layer MLP (BatchNorm, LeakyReLU) with a sigmoid head.
- **Critic:** a 3-layer MLP with **LayerNorm**. BatchNorm would break the per-sample
  gradient penalty. Its head is linear.
- **Training:** Adam (lr 1e-4, betas (0, 0.9)), AMP, 1000 epochs. The checkpoint with the
  best val augmentation lift is kept.
- **Evaluation** (EVALUATION.md):
  - Tier 2: bit statistics, Tanimoto, an unbiased Tanimoto MMD², and Fréchet distance on
    a PCA of the binarized fingerprints. There is no FCD, because it needs SMILES.
  - Tier 3: frozen per-property oracles, against a shuffled-condition baseline.
  - Tier 4: a random forest trained on real only, real + synthetic, and synthetic only,
    paired over seeds.
  - Tier 5: UMAP overlays.
- **MLOps** (MLOPS.md):
  - Kaggle notebook: pulls the processed data → trains → evaluates → promotes. It holds
    no logic.
  - Promotion: a new model is promoted to the Hugging Face model repo only if it beats the
    registry best on the same dataset.
  - Demo Space: a static page. The generator and the property oracles are exported to
    ONNX (checked against PyTorch to within 1e-4) and run in the browser with ONNX Runtime
    Web. Hugging Face only hosts Docker/Gradio Spaces on free hardware for PRO accounts.
    Deploys go through a GitHub Actions job that waits for human approval.

---

## Repository layout

```
configs/        data / model / train / eval (+ acceptance bars) / registry / app YAML
src/cgan_polymer/
  data/         download, featurize (RDKit), preprocess (scaler, splits, hashes), dataset
  models/       generator, critic, property oracle
  training/     WGAN-GP losses, trainer, checkpoint callback
  evaluation/   validity, distribution, conditioning, downstream, visualize, suite,
                acceptance, robustness
  registry/     Hugging Face Hub client, serving bundle + promotion rule
  inference.py  ServingModel used by generate.py and the app
  web_export.py ONNX + asset export for the in-browser demo
scripts/        prepare_data, train, evaluate, generate, hub_data, push_model,
                robustness, export_web, deploy_space
notebooks/      01_eda (executed), kaggle_train (thin entrypoint)
app/            local Gradio app, pinned requirements, Dockerfile
web/            the hosted static demo (ONNX Runtime Web), its Space card and Node tests
tests/          270+ offline pytest tests
```

Full tree and module contracts: [REPO_STRUCTURE.md](REPO_STRUCTURE.md).

---

## Documentation

| Doc | Purpose |
|---|---|
| [CLAUDE.md](CLAUDE.md) | Operating manual for agents: guardrails, commands, definition of done |
| [PROJECT_SCOPE.md](PROJECT_SCOPE.md) | Objectives, non-goals, success criteria |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Representation, generator/critic, WGAN-GP math, limitations |
| [DATA.md](DATA.md) | Dataset decision record, featurization, scaling, splits |
| [INFRASTRUCTURE.md](INFRASTRUCTURE.md) | Free-tier stack and secrets handling |
| [MLOPS.md](MLOPS.md) | CI, Kaggle training, Hub registry, gated deployment |
| [EVALUATION.md](EVALUATION.md) | The five tiers and the fixed acceptance bars |
| [REPO_STRUCTURE.md](REPO_STRUCTURE.md) | File tree, module contracts, scaffolding files |
| [ROADMAP.md](ROADMAP.md) / [TASKS.md](TASKS.md) | Phases and task cards, with the experiment record |

---

## Project status

**Built:** all task cards, Phases 0–7 (TASKS.md).

**Hosted (2026-11-10), all private for now:** the dataset
(`jopearso/cgan-polymer-fingerprints`), the model (`jopearso/cgan-polymer-wgan-gp`) and the
static demo Space (`jopearso/cgan-polymer-demo`).

**Still needs a human:**
1. Check the private Space, then make the Space, the model and the GitHub repo public.
2. Once the repo is public, configure the `huggingface-space` GitHub environment with a
   required reviewer, the `HF_TOKEN` secret and the `HF_SPACE_REPO` / `HF_MODEL_REPO`
   variables, so later deploys run from Actions.
3. Optionally run the Kaggle notebook. The promoted model came from the local training run.

**Data:** Bicerano / HT-MD via Hugging Face (`AdrianM0/bicerano_polymers`). The license
was confirmed with the dataset maintainer; see DATA.md §3.7.

**License:** MIT ([LICENSE](LICENSE)), the same as the dataset.
