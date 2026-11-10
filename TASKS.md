# 9 · Task Backlog

Granular, dependency-ordered task cards. **Agents: pick the first unchecked task whose
dependencies are all met, do only that task, satisfy its acceptance criteria, then tick the
box.** Every task inherits the global Definition of Done in `CLAUDE.md §8`. Task IDs are stable
references (`T0.1`, `T3.2`, …).

Legend — each card lists: **Files**, **Depends on**, **Acceptance**.

---

## Phase 0 — Scaffold

- [x] **T0.1 — Create repo skeleton & build config**
  Files: `pyproject.toml`, `Makefile`, `.gitignore`, `.env.example`, empty package tree with `__init__.py` files.
  Depends on: —
  Acceptance: `pip install -e ".[dev]"` succeeds; `make lint` and `make test` run (a trivial passing test is fine).

- [x] **T0.2 — Config loader**
  Files: `src/cgan_polymer/utils/config.py`, `configs/*.yaml` (from `docs/REPO_STRUCTURE.md §7.4`).
  Depends on: T0.1
  Acceptance: loads + merges data/model/train YAML into a typed object; **asserts `model.cond_dim == len(data.property_columns)`**; unit test covers the assertion.

- [x] **T0.3 — Seeding utility**
  Files: `src/cgan_polymer/utils/seed.py`.
  Depends on: T0.1
  Acceptance: `seed_everything(seed)` seeds `random`, `numpy`, `torch`, and CUDA; deterministic tensor test passes.

- [x] **T0.4 — Logging + W&B init (secret-scrubbed)**
  Files: `src/cgan_polymer/utils/logging.py`.
  Depends on: T0.1
  Acceptance: returns a configured logger; W&B init helper strips secret env vars from any logged config; no network call in tests (mock W&B).

- [x] **T0.5 — CI workflow**
  Files: `.github/workflows/ci.yml`.
  Depends on: T0.1
  Acceptance: workflow runs lint + `pytest` on push/PR; green on `main`.

---

## Phase 1 — Data

- [x] **T1.1 — Select dataset & complete decision record**
  Files: `docs/DATA.md §3.7`.
  Depends on: T0.1
  Acceptance: source, license, property units, SMILES type, attachment-point policy, and scaler choice recorded. If no public dataset is chosen, a labeled synthetic placeholder is specified instead.

- [x] **T1.2 — Raw data loader**
  Files: `src/cgan_polymer/data/download.py`.
  Depends on: T0.2, T1.1
  Acceptance: `load_raw(cfg)` returns a DataFrame with the configured SMILES + property columns from the configured source (HF/URL/local); network mocked in tests.

- [x] **T1.3 — Featurizer (SMILES → Morgan fingerprint)**
  Files: `src/cgan_polymer/data/featurize.py`, `tests/test_featurize.py`.
  Depends on: T0.2, T1.1
  Acceptance: produces a fingerprint of the configured length; applies the recorded attachment-point policy; **drops (does not zero-fill) invalid SMILES** and returns `None` for them; test asserts wildcard `[*]` SMILES do not crash and length is correct.

- [x] **T1.4 — Preprocess: scale + split + manifest**
  Files: `src/cgan_polymer/data/preprocess.py`.
  Depends on: T1.3
  Acceptance: fits the scaler on **train only**, persists it (`condition_scaler.json`; a `.joblib` pickle until 2026-11-10), writes stratified split indices and `featurization_manifest.json`; logs and thresholds the invalid-SMILES fraction.

- [x] **T1.5 — Torch dataset & loaders**
  Files: `src/cgan_polymer/data/dataset.py`, `tests/test_dataset.py`.
  Depends on: T1.4
  Acceptance: dataset yields `(fingerprint[2048], condition[d_c])` with correct dtype; `make_loaders(cfg)` returns train/val/test loaders; test asserts scaler round-trip `inverse_transform(transform(x)) ≈ x`.

- [x] **T1.6 — `prepare_data.py` entrypoint**
  Files: `scripts/prepare_data.py`.
  Depends on: T1.4
  Acceptance: `make data` writes the full `data/processed/` contract (`docs/DATA.md §3.6`); reruns are deterministic given the seed.

---

## Phase 2 — Models

- [x] **T2.1 — Generator**
  Files: `src/cgan_polymer/models/generator.py`.
  Depends on: T0.2
  Acceptance: matches `docs/ARCHITECTURE.md §2.2/§2.5` (BatchNorm hidden layers, sigmoid head); `Generator(z, cond)` → `[B, 2048]` strictly in `(0,1)`.

- [x] **T2.2 — Critic**
  Files: `src/cgan_polymer/models/discriminator.py`.
  Depends on: T0.2
  Acceptance: **LayerNorm** hidden layers, **linear** head; `Critic(x, cond)` → `[B, 1]`; a check/test confirms no `BatchNorm` module is present.

- [x] **T2.3 — Shape tests**
  Files: `tests/test_shapes.py`.
  Depends on: T2.1, T2.2
  Acceptance: asserts both output shapes, the `(0,1)` bound on generator output, and correct concatenation of conditioning at the input.

- [x] **T2.4 — Property Oracle (eval-only)**
  Files: `src/cgan_polymer/models/oracle.py`.
  Depends on: T0.2
  Acceptance: MLP `Oracle(x[2048]) -> [B,1]`; includes a `fit`/train routine on real data and a frozen-inference path; documented as never used in the adversarial loop.

---

## Phase 3 — Training

- [x] **T3.1 — WGAN-GP losses + gradient penalty**
  Files: `src/cgan_polymer/training/losses.py`, `tests/test_losses.py`, `tests/test_gradient_penalty.py`.
  Depends on: T2.1, T2.2
  Acceptance: `gradient_penalty(...)` returns a **non-negative scalar**, differentiates w.r.t. the interpolates, and is ≈0 for a constructed 1-Lipschitz critic; critic loss = `d_fake - d_real + λ·gp`, generator loss = `-d_fake` (sign tests pass).

- [x] **T3.2 — Trainer**
  Files: `src/cgan_polymer/training/trainer.py`.
  Depends on: T1.5, T3.1
  Acceptance: implements the `n_critic` loop, Adam with configured betas/LRs, optional AMP (GP grads in float32), Tier-1 logging to W&B, and NaN/Inf abort; runs a tiny CPU smoke run without error.

- [x] **T3.3 — Checkpoint & promotion callback**
  Files: `src/cgan_polymer/training/callbacks.py`.
  Depends on: T3.2
  Acceptance: saves checkpoints (G+D+opt+config), keeps last N, tracks `monitor`/`mode`, and marks a `best.pt` by the selection metric.

- [x] **T3.4 — `train.py` entrypoint**
  Files: `scripts/train.py`.
  Depends on: T3.2, T3.3
  Acceptance: `make train` runs from config; logs resolved config (secrets scrubbed) + dataset manifest hash to W&B; a short run completes and writes a checkpoint.

---

## Phase 4 — Evaluation

- [x] **T4.1 — Validity metrics**
  Files: `src/cgan_polymer/evaluation/validity.py`.
  Depends on: T2.1
  Acceptance: binarizes generator output at 0.5; reports per-bit activation profile, mean bits-set, and nearest-neighbor + mean Tanimoto vs the real set; flags degenerate collapse.

- [x] **T4.2 — Distributional metrics (MMD + Fréchet-in-FP)**
  Files: `src/cgan_polymer/evaluation/distribution.py`.
  Depends on: T2.1
  Acceptance: computes kernel MMD and the FID-formula distance on fingerprint vectors between real and synthetic sets; **no FCD implemented** (documented why in code comment referencing `docs/EVALUATION.md`).

- [x] **T4.3 — Conditioning fidelity (oracle)**
  Files: `src/cgan_polymer/evaluation/conditioning.py`.
  Depends on: T2.1, T2.4
  Acceptance: one frozen oracle per `data.property_columns` entry, fit on train only (shared `model.oracle` hyperparameters, no new config); reports each oracle's real-val MAE/RMSE as the noise floor; sweeps each property by decile using real condition pairs from that bin (no synthetic grid); reports requested-vs-recovered MAE/RMSE per property and per bin in real units (via the persisted scaler) + scatter; beats a shuffled-condition baseline. Procedure: `docs/EVALUATION.md` Tier 3.

- [x] **T4.4 — Downstream augmentation lift (north star)**
  Files: `src/cgan_polymer/evaluation/downstream.py`.
  Depends on: T2.1, T1.5
  Acceptance: trains a downstream regressor on real-only vs real+synthetic, evaluates on the **sacred real test split**, reports lift as mean ± std over ≥ N seeds; also computes the TSTR sanity variant.

- [x] **T4.5 — Visualization**
  Files: `src/cgan_polymer/evaluation/visualize.py`.
  Depends on: T2.1
  Acceptance: UMAP/t-SNE overlay of real vs synthetic (colored by source, and optionally by property) logged to W&B.

- [x] **T4.6 — `evaluate.py` entrypoint & report**
  Files: `scripts/evaluate.py`.
  Depends on: T4.1–T4.5
  Acceptance: `make eval` runs all five tiers against a checkpoint and emits a consolidated report to W&B; the Tier-4 selection metric feeds `callbacks.py` promotion.

---

## Phase 5 — Registry & orchestration

- [x] **T5.1 — Hugging Face Hub client**
  Files: `src/cgan_polymer/registry/hf_hub.py`.
  Depends on: T3.3
  Acceptance: push/pull for the dataset repo and model repo; writes a model card with dataset+manifest hash, config, W&B run URL, and headline metrics; weights via Git-LFS; auth from `HF_TOKEN` env only.
  — Done 2026-11-07: `configs/registry.yaml` (repo ids null until chosen; new repos private),
  `scripts/hub_data.py push|pull` for the dataset repo (a pull re-hashes the arrays against
  the manifest), and a `--set KEY=VALUE` override helper (`apply_overrides`). A cached
  `huggingface-cli login` is ignored on purpose (`token=False`). Nothing has been pushed to a
  real Hub repo yet: tests mock the client.

- [x] **T5.2 — `push_model.py` promotion**
  Files: `scripts/push_model.py`.
  Depends on: T5.1, T4.6
  Acceptance: promotes a checkpoint **only** when the selection metric improves over the current registry best.
  — Done 2026-11-07: compares the checkpoint's stored `val/downstream_rmse_lift` with the
  model repo's `metrics.json`; promotes only on a strict improvement on the same processed
  dataset (different dataset hash → refuse). A promotion uploads a serving bundle
  (`registry/bundle.py`: checkpoint, scaler, manifest, frozen oracles, bit-packed reference
  set, metrics, model card) as one commit. `--report` adds the `make eval` test metrics and
  must match the checkpoint epoch. `--dry-run` stages offline; a dry run of the production
  best.pt gives a 75 MB bundle. No real upload has been made.

- [x] **T5.3 — Kaggle training notebook**
  Files: `notebooks/kaggle_train.ipynb`.
  Depends on: T3.4, T5.1
  Acceptance: thin entrypoint — installs package, authenticates via Kaggle Secrets, pulls processed data from HF, runs `train.py`, promotes best; no business logic in cells.
  — Done 2026-11-07: clone at `REF` → `pip install -e .` → secrets → `hub_data.py pull` →
  `train.py` → `evaluate.py` → `push_model.py`, with run-specific values passed as
  `--set KEY=VALUE` (now on train.py and evaluate.py too). `tests/test_notebooks.py` checks
  that cells hold no logic, outputs or secrets. **Not run on Kaggle yet**: it needs the HF
  repos chosen and the Kaggle secrets added (a human step).

---

## Phase 6 — Deployment

- [x] **T6.1 — Demo app**
  Files: `app/app.py`, `app/requirements.txt`.
  Depends on: T5.1
  Acceptance: loads latest checkpoint **and persisted scaler**; user picks a target property → generates N fingerprints → shows bit summary, oracle-recovered property, and UMAP overlay; no `<form>` misuse; no secrets in client.
  — Done 2026-11-07: Gradio app over a serving bundle (pulled from `registry.model_repo`, or
  `CGAN_MODEL_REPO` on a Space, or a local bundle with `--source local`). Shared logic is in
  `src/cgan_polymer/inference.py` (`ServingModel`), also used by the new `scripts/generate.py`
  (`make generate` was pointing at a script that did not exist). Sliders are limited to each
  property's training range, and extrapolation is refused. UMAP is fit once on the reference
  set and new samples are transformed into it. Checked by hand in a browser on the production
  bundle: Tg 362 requested → oracle recovers 370.6 ± 28 K. The first request takes ~25 s
  (UMAP compiling); later ones are fast. Settings are in `configs/app.yaml`.

- [x] **T6.2 — Container & Space deploy**
  Files: `app/Dockerfile`, `.github/workflows/deploy.yml` (optional webhook).
  Depends on: T6.1
  Acceptance: image builds; Space rebuilds on new model version via webhook. **Publishing the public model/Space is human-confirmed** — the workflow prepares artifacts, a human approves the publish.
  — Done 2026-11-07 (deploy not run): `app/Dockerfile` (python:3.11-slim, pinned
  `app/requirements.txt` with CPU torch, non-root uid 1000, port 7860) builds locally
  (2.6 GB). The container served the production bundle and gave the same result as the
  local app. `scripts/deploy_space.py` stages a Docker Space (Dockerfile + Space card + src,
  configs, app; no data or secrets) and, outside `--dry-run`, uploads it private, sets
  `CGAN_MODEL_REPO` and restarts it so it serves the latest model.
  `.github/workflows/deploy.yml` builds and smoke-tests the image, then deploys only behind
  the `huggingface-space` environment. **Human setup still needed:** configure that
  environment with required reviewers, add the `HF_TOKEN` secret and the
  `HF_SPACE_REPO`/`HF_MODEL_REPO` variables, choose repo names, and make the Space public.
  HF webhooks cannot call GitHub's API directly, so "rebuild on new model version" is a
  `model-promoted` repository_dispatch (sent by hand or by a small relay), still approval-gated.

- [x] **T6.3 — Static in-browser demo** *(added 2026-11-10)*
  Files: `src/cgan_polymer/web_export.py`, `scripts/export_web.py`, `web/`,
  `scripts/deploy_space.py`, `.github/workflows/deploy.yml`, `configs/app.yaml` (`web:`).
  Depends on: T6.2
  Why: creating the Docker Space failed with HTTP 402. Hugging Face now needs PRO for
  Docker/Gradio Spaces on free hardware, and only static Spaces are free. The maintainer
  chose a static page that runs the model in the browser over paying for PRO.
  Acceptance: the generator and oracles run in the browser and match PyTorch; the page uses
  the persisted training scaler's parameters, never a re-fit; it shows requested vs recovered
  properties, the bit statistics and a projection over the real set, and offers downloads;
  the deploy stays approval-gated; nothing secret or private reaches the page.
  — Done 2026-11-10: `web_export` exports the generator and the stacked oracles to ONNX
  (opset 18, dynamic batch) and refuses an export whose output differs from PyTorch by more
  than `web.parity_atol` (measured: 8.6e-7 and 2.4e-7). It also writes the scaler
  parameters, packed reference bits and a 2-D PCA. `web/lib.js` reimplements the scaler,
  the Tier-2 summary statistics, the projection and the slider bounds. `tests/test_web.py`
  runs it under Node and compares each with the Python version. In the browser, fixed inputs
  gave fingerprints within 4.8e-7 of PyTorch. Tg 362 requested → 367.9 ± 27 recovered;
  512 samples take about 0.3 s.
  **Differences from the Gradio app:** the projection is PCA, not UMAP (UMAP cannot place
  new points in a browser), and seeds use a JS RNG, so they do not reproduce Python seeds.
  The Gradio app and Dockerfile stay for local use; the Docker Space card was removed.
  **Deployed (by hand, private):** `jopearso/cgan-polymer-demo`. Its served files are
  byte-identical to the locally tested staging, apart from a variables script Hugging Face
  injects into `index.html`.

---

## Phase 7 — Hardening

- [x] **T7.1 — Set acceptance thresholds**
  Files: `docs/EVALUATION.md §6.2`.
  Depends on: T4.6
  Acceptance: Tier-3 MAE and Tier-4 lift thresholds filled from the first real baseline and frozen.
  — Done 2026-11-07. Bars and reasons are in `EVALUATION.md §6.2` and
  `configs/eval.yaml → eval.acceptance`, written before the re-evaluation:
  - **Tier 2:** MMD² and Fréchet-FP must be no worse than a new **independent-bits
    baseline**, with no collapse.
  - **Tier 3:** Tg MAE ≤ 0.5× shuffled and ≤ 2× the oracle floor. Density only has to
    beat shuffled.
  - **Tier 4:** lift ≥ 1% with ≥ 60% of seeds positive, and a cross-generator 95% CI above 0.

  `make eval` now reports `summary/accept_*` and `summary/acceptance_pass`.

  **Result on the 4 generators (seeds 42, 3, 4, 5):**
  - **Tier 3:** all pass (Tg MAE 28–30 K vs 129–133 K shuffled, floor 21 K).
  - **Tier 4:** all pass per run, and across seeds (+1.24 K, CI [+0.33, +2.15]).
  - **Tier 2:** fails for 3 of 4. Fréchet-FP is far below the baseline (1.28–1.46 vs 5.49),
    but MMD² sits at the baseline: 0.0111 / 0.0070 / 0.0079 / 0.0076 vs 0.0070. Seed 3
    passes only marginally (0.00696). So `acceptance_pass` is true only for seed 3.
  - **Likely cause:** binarized samples set about 19–20 bits vs 25.8 for real polymers,
    and the Tanimoto kernel is sensitive to bit count, which the baseline matches by
    construction.

  **The bars were not moved.** Possible follow-ups (not done): a bit-count-aware generator
  objective, or reporting MMD on count-matched samples, as a new decision.

- [x] **T7.2 — Robustness sweeps**
  Files: `scripts/evaluate.py` (seed loop), optional ratio sweep.
  Depends on: T4.4
  Acceptance: Tier-4 lift reported over multiple seeds; optional synthetic:real ratio curve produced.
  — Done 2026-11-07 as `scripts/robustness.py` + `evaluation/robustness.py`, rather than a
  loop inside `evaluate.py`: generator seeds need separate training runs, which `--set
  train.seed=N` now provides.
  - **`seeds`** aggregates the `make eval` reports. It refuses reports on mixed datasets or
    the same checkpoint twice. On seeds 42/3/4/5 it reproduces +1.24 K, CI [+0.33, +2.15].
  - **`ratios`** re-scores one generator at several synthetic:real ratios, on val by
    default. For the production best.pt on val: +3.9 / +6.1 / +10.4 / +14.5 / +11.9 K at
    0.25 / 0.5 / 1 / 2 / 4.
  - **Bias:** that checkpoint was selected on val at ratio 2, so this val curve is biased
    upward. Its shape is informative, its level is not.

- [x] **T7.3 — EDA notebook**
  Files: `notebooks/01_eda.ipynb`.
  Depends on: T1.6
  Acceptance: property distributions, fingerprint density, and split coverage visualized on the real dataset.
  — Done 2026-11-07: executed on the processed data and committed with outputs. Findings:
  313 polymers (249 train); Tg 130–685 K, density right-skewed, Spearman ρ ≈ 0.53 between
  them; about 26 of 2048 bits set per polymer, with only 47 bits set in more than 10% of
  polymers; 13% of train polymers have a near-duplicate (Tanimoto ≥ 0.9); the splits match
  (Tg KS p ≈ 0.98). One test row (Tg 685 K) lies above the train maximum.

- [x] **T7.4 — Final polish**
  Files: README badges, model card, docstrings/type hints.
  Depends on: all above
  Acceptance: all `docs/PROJECT_SCOPE.md §1.5` success criteria demonstrated; fresh clone reproduces data → train → eval from configs alone.
  — Done 2026-11-07, except the live Space (see below).
  - **README:** rewritten with the confirmed result, an honest reading of each tier,
    figures, badges and links that resolve.
  - **Model card:** generated by `registry/hf_hub.build_model_card`.
  - **Docs:** REPO_STRUCTURE and MLOPS synced.
  - **Fresh clone:** `git clone` of this branch, then `prepare_data.py` → `train.py` →
    `evaluate.py` with the committed configs only (W&B disabled). It reproduced the
    original run **exactly**: identical processed-data hash, the same best epoch (900),
    and the same test lift (+1.5763 K), Tg MAE and MMD². That was on the same machine and
    GPU; other hardware may differ slightly through GPU non-determinism.
  - **PROJECT_SCOPE §1.5 success criteria:** training stability ✓, conditioning fidelity ✓
    (Tg), downstream utility ✓, reproducibility ✓. Sample validity is partial: no collapse
    and good bit statistics, but the Tier-2 MMD bar fails (T7.1). Deployment ✗: the demo is
    built and verified in Docker, but going live on a public Space is the maintainer's
    approval step.

---

## Progress tracking

Keep this file authoritative: tick boxes as tasks land, and if a task is partially done, note
the remainder inline (e.g. `— T4.4: baseline done, seed sweep deferred to T7.2`). The next
agent should be able to resume from this file alone.

### Session status (updated 2026-11-10: all cards built; data, model and demo hosted privately)

**2026-11-07, Phases 5–7 (branch `claude/phase5-7`, stacked on `claude/phase1-data-pipeline`):**

**Built:** every remaining card, T5.1–T7.4.
- **Registry:** HF registry client with dataset push/pull, a serving bundle with
  promote-only-if-better, the Kaggle notebook, and `--set` overrides.
- **Demo:** the Gradio demo, `inference.ServingModel`, and the `generate.py` script that
  `make generate` was missing.
- **Deployment:** the Docker image (built and served locally) and an approval-gated Space
  deploy.
- **Hardening:** fixed acceptance bars, robustness reports, the executed EDA notebook, and
  README / docs polish.
- **Checks:** `ruff` + `black` clean; 263 tests pass locally (Gradio UI test skips on CI,
  which installs only `.[dev]`).

**Result against the fixed bars (T7.1):**
- **Tiers 3 and 4:** pass for all 4 generators.
- **Across seeds:** the lift is confirmed (+1.24 K, CI [+0.33, +2.15]).
- **Tier 2:** fails on MMD² for 3 of 4 generators (sparser samples; see T7.1). Recorded,
  not tuned away.

**Not done, needs the maintainer:**
- **Choices:** made 2026-11-07. License MIT (matches the dataset). HF repo names
  `<hf-user>/cgan-polymer-fingerprints` (dataset), `<hf-user>/cgan-polymer-wgan-gp`
  (model) and `<hf-user>/cgan-polymer-demo` (Space), all created private. The maintainer
  checks the private Space before making anything public. The HF user is `jopearso`; the ids
  are in `configs/registry.yaml`.
- **Hub uploads (2026-11-10):** the dataset is pushed to the private
  `jopearso/cgan-polymer-fingerprints`; a pull into a clean folder reproduced hash
  `34c749532497`. The local production checkpoint (epoch 900, with its test-split report) is
  promoted to the private `jopearso/cgan-polymer-wgan-gp`; the app loaded it from the Hub and
  generated. The model came from the local training run, not from Kaggle: the Kaggle notebook
  has not been run.
- **Space (2026-11-10):** the Docker Space was refused with HTTP 402 (PRO needed). The
  maintainer chose a static in-browser demo instead (T6.3). It is deployed, private, at
  `jopearso/cgan-polymer-demo`.
- **Data and training:** the dataset is pushed. Running `notebooks/kaggle_train.ipynb` on
  Kaggle is optional: the promoted model came from the local run.
- **Deployment setup:** create the `huggingface-space` GitHub environment with a required
  reviewer. GitHub refused the reviewer rule on 2026-11-07 while the repo was private on a
  free plan (HTTP 422, "billing plan"), so do this after the repo is public. Do not keep
  the environment without the rule: an ungated environment lets deploys run without
  approval. Then add the `HF_TOKEN` secret and the `HF_SPACE_REPO` / `HF_MODEL_REPO`
  variables. Until then, the first deploy is a manual `scripts/deploy_space.py` run.
- **Publishing:** check the private Space while signed in to Hugging Face, then make the
  Space (and, if wanted, the model and dataset) public, and make the GitHub repo public. The
  static page needs no `HF_TOKEN`: it carries its own model files. Until the Space is public
  the PROJECT_SCOPE "Deployment: live on HF Spaces" criterion is met only privately.

**Earlier status (2026-10-31: Phase 4 complete, Tier 4 lift confirmed over seeds)**

**Done:** Phase 0 (T0.1–T0.5), Phase 1 (T1.1–T1.6), Phase 2 (T2.1–T2.4), Phase 3
(T3.1–T3.4), and Phase 4 (T4.1–T4.6). `make data` builds the processed Bicerano /
HT-MD dataset (315 raw → 313 clean → 249 / 32 / 32; see `DATA.md §3.7`), and `make train`
trains end to end, streaming Tier-1 metrics to W&B, selecting `best.pt` on the val split, and
writing checkpoints. `make eval` runs all five tiers on a checkpoint and writes the report to
W&B and `artifacts/eval/`. Evaluation settings live in `configs/eval.yaml` (composed by
`default.yaml`; the loader treats it as optional, but the Trainer reads
`eval.binarize_threshold`, and `train.py` reads `eval.selection`).
`ruff check` + `black --check` + `pytest -q` are green locally (181 tests; the CUDA AMP test is
skipped on CPU-only CI).

**Audit follow-ups (landed on the ticked cards):** T0.1 added `.pre-commit-config.yaml`
(`make setup` previously broke every commit); T0.4 fixed `get_logger` so every logger gets a
handler (previously only the first did); T2.4 moved oracle hyperparameters into
`configs/model.yaml` (`model.oracle`, incl. `fit`) with no hardcoded fallback; T3.1 added GP
tests against the real `Critic` and pinning evaluation at the interpolates.

**Training observations (real data, RTX 5070, AMP on):** 50 epochs ≈ 14 s, finite throughout.
A 1000-epoch probe (3,000 generator steps) stayed stable: GP ≈ 0.03, critic grad norm ≈ 1.14,
and the Wasserstein estimate plateaus at ≈ 3.2–3.4 from roughly epoch 100–200 on. Generated
fingerprints keep ~19–22 bits set vs ~25 real, with no all-zero collapse. With only 3 train
batches per epoch, the old default `train.epochs: 50` stopped before that plateau, so the
default is now 300 (ARCHITECTURE §2.4); confirm with Phase 4 metrics. Real fingerprints
are very sparse (only 843 of 2048 bit positions ever active in train).

**Selection metric (decided 2026-10-30 by the maintainer):** checkpoints are selected on
`val/downstream_rmse_lift`: Tier 4 scored on the val split, with the faster
`eval.selection` settings (2 seeds, 100 trees, no TSTR), every `eval_every_epochs`. The test
split is scored once, by `make eval`, for the reported result. Choosing by test lift would
tune on the test set (MLOPS §5.4, DATA §3.5). Cost: a 300-epoch run takes ~290 s with
selection vs ~80 s without; raise `train.log.eval_every_epochs` to trade selection
granularity for time.

**Phase 4 first results (real data, one local 300-epoch run, eval seed 42; single run, not
yet averaged over seeds):**
- *Real-vs-real reference (val vs train):* nearest-neighbour Tanimoto 0.66, 6% exact
  fingerprint collisions between distinct SMILES, MMD² ≈ 0, Fréchet-FP 3.5. Density-matched
  random bits score MMD² 0.13, Fréchet-FP 14.3, so both metrics separate real from noise.
- *Tier 2 (synthetic, one per train condition, vs train):* no collapse flags; 20.7 vs 25.8
  mean bits set; bit-profile correlation 0.99; nearest-neighbour Tanimoto 0.59; 0.4% exact
  copies; MMD² 0.007; Fréchet-FP 1.4. Fréchet-FP depends on sample size (val's 3.5 is from
  only 32 rows), so compare it only between sets of equal size. T4.6 should fix that size.
- *Tier 3 oracle noise floor (val MAE):* Tg 20.6 K (vs 90 K for predicting the train mean;
  Spearman 0.98). Density 0.122 g/cm³ (vs 0.153 for the mean; Spearman 0.47). Density errors are bimodal:
  most val polymers are within 0.06, about six miss by ~0.3 (the high-density tail). More
  epochs or smaller batches do not help (probe: 0.115–0.122). This looks like a fingerprint
  limitation, so density conditioning can only be checked loosely.
- *Tier 3 sweep:* Tg MAE 49.8 K vs 127 K shuffled (ratio 0.39), worst in the extreme
  deciles. Density MAE 0.143 vs 0.186 shuffled (ratio 0.77); its top decile (0.40) is the
  tail the oracle cannot resolve.
- *Tier 5:* the UMAP overlay shows synthetic points spread across the real clusters (no
  piling onto a few) and a smooth Tg gradient.
- *Tier 4 (shipped settings: random forest, 5 seeds, ratio 1.0, continuous synthetic input,
  real test split):* **no lift yet.** RMSE 38.1 ± 0.8 K real-only vs 39.3 ± 1.2 K augmented,
  so lift −1.3 ± 1.2 K (−3.4%); MAE lift +0.1 ± 1.0 K; 1 of 5 seeds positive. TSTR RMSE
  85 ± 13 K (test std is 125 K, so synthetic rows carry some signal). Binarized synthetic
  input was worse in a pre-implementation probe. This generator fails the north star as it
  stands. Likely levers, to try on val rather than test: the synthetic ratio sweep, targeting
  sparse Tg regions, and generator quality (Tier 3 Tg error is 50 K vs a 21 K oracle floor).
  One run takes ~100 s on CPU (random forest, 3 fits × 5 seeds), too slow for every
  `eval_every_epochs` during training; T4.6 therefore uses fewer seeds and trees there.

**First `make eval` (T4.6, real data, 300 epochs, `best.pt` = epoch 280 chosen on val):**
val lift at selection +6.3 K, but **test lift −0.5 ± 1.3 K** (RMSE 38.1 → 38.5 K; MAE lift
+0.2 K; 2 of 5 seeds positive; TSTR 81.7 K). The val peak was the best of 30 noisy readings
on 32 rows and did not carry over to test. This is the optimism that selecting on val instead
of test keeps out of the reported number. Tiers 2-3 matched the earlier run (no collapse;
MMD² 0.009; Fréchet-FP 1.3; Tg MAE 50 K vs 128 K shuffled vs 21 K oracle floor; density 0.140
vs 0.186 vs 0.120). Summary checks: Tier 2 pass, Tier 3 pass (both properties), **Tier 4
fail**. `make eval` takes ~2 min on CPU.

**T4.6 decisions:** the Tier-2 synthetic set is one sample per real train condition (equal-size
sets, so Fréchet-FP is comparable); the Tier-3 condition pool is the train conditions;
`Trainer.sample_stats` now reads `eval.binarize_threshold` (was a literal 0.5);
`evaluate.py` refuses a checkpoint whose training data manifest hash differs from the
current one, and writes the local report before logging to W&B.

**Tier 4 improvement (2026-10-30), chosen on val only:**
- *Protocol, fixed before running:* test untouched until one final check; synthetic
  conditions drawn from train rows only; every candidate scored on val with 3 independently
  trained generators × 10 paired seeds (random forest, 100 trees); adopt a change only if its
  mean val lift is positive with a 95% interval excluding 0. Scripts were throwaway (not
  committed); the procedure is reproducible from this description.
- *300-epoch generators:* no reliable lift. Train-row sampling was ≈ 0 at every ratio
  (0.25–4). Target-balanced sampling at ratio 0.25 / 0.5 gave +1.3 / +2.0 K, but one of the
  three generators was flat and 10 configs were tried, so this is weak evidence.
- *1000-epoch generators:* Tier-3 Tg error 47 → 28 K (oracle floor 21 K), density 0.143 →
  0.111. Val lift rose steadily with the ratio for both samplers: target-balanced +1.7 / +4.5
  / +6.9 / **+9.4 [8.1, 10.7]** / +8.7 K at ratio 0.25 / 0.5 / 1 / 2 / 4 (97–100% of seeds
  positive at ratio ≥ 1, all three generators agree); train rows reach +9.1 K at ratio 4.
- *Control:* appending duplicated **real** train rows (same samplers and ratios) instead of
  synthetic ones *hurts*, by −1.4 to −7.0 K. So the gain comes from the generated samples,
  not from reweighting the training set.
- *Adopted:* `train.epochs` 1000, `eval.downstream.condition_sampling: target_balanced`,
  `synthetic_ratio: 2.0` (highest mean; ratio 4 is tied and costs twice as much), and
  `train.log.eval_every_epochs` 50 to bound selection cost. Committed (8fed1f5) before the
  test check.
- *Final test check (`make train` → `make eval`, best.pt = epoch 900 chosen on val at
  +17.1 K):* **test RMSE lift +1.6 ± 1.2 K (+4.2%)**, 38.1 → 36.5 K; MAE lift +1.5 ± 0.7 K; 4
  of 5 seeds positive. All four summary checks pass. TSTR got worse (103 K vs 85 K before),
  as expected when the synthetic set is deliberately Tg-balanced rather than test-like.
  Tier 2: no collapse, 0.8% exact copies, MMD² 0.011, Fréchet-FP 1.46. Tier 3: Tg 28.3 K vs
  132 K shuffled; density 0.130 vs 0.201.
- *Reading it honestly:* the test lift is real in sign but small. It comes from one generator
  training run, and its ± covers only regressor/synthetic-draw seeds, not generator seeds.
  It is far below the val estimates: +9.4 K averaged over generators at a fixed epoch, and
  +17.1 K at the selected checkpoint, which is the maximum of 20 noisy readings and so
  optimistic by construction. A 32-row val split cannot pin the effect size down. Expect
  roughly a few percent RMSE improvement, not 20%.
- *Earlier test looks:* the T4.4 and T4.6 runs scored the old settings on test (−1.3 and
  −0.5 K) before this tuning. No tuning decision used them.

**Generator-seed confirmation (protocol fixed and committed 2026-10-31, before any run):**
- *Runs:* `train.seed` 3, 4 and 5. Seeds 0–2 trained the val-tuning generators and 42 is the
  production run, so these three were never looked at. Everything else is the committed
  config (8fed1f5); only `train.seed` and `train.checkpoint.dir` change. Each seed runs the
  production pipeline once: `scripts/train.py` (best.pt chosen on val) then
  `scripts/evaluate.py` on that best.pt (test scored once). W&B disabled.
- *Primary result:* the mean over the 4 generators (seeds 42, 3, 4, 5) of each generator's
  test RMSE lift (each already a mean over the 5 regressor seeds), with a 95% t-interval
  across generators (df = 3).
- *Decision rule:* the lift is "confirmed" only if that interval's lower bound is above 0.
  Otherwise it is reported as "not confirmed". The per-generator values are reported either
  way. No setting is changed in response to these numbers.
- *Result (2026-10-31): **confirmed.** Test RMSE lift over 4 generators **+1.24 K, 95% CI
  [+0.33, +2.15]** (between-generator sd 0.57).* Per generator (best.pt epoch, val lift at
  selection → test lift ± regressor-seed sd): seed 42 ep 900, +17.1 → **+1.58 ± 1.21**
  (+4.2%); seed 3 ep 850, +17.4 → **+1.87 ± 2.13** (+4.8%); seed 4 ep 950, +10.3 → **+0.86 ±
  2.56** (+2.2%); seed 5 ep 800, +16.6 → **+0.66 ± 0.74** (+1.7%). All four are positive,
  4 of 5 regressor seeds are positive for every generator, and MAE lift is +0.9 to +1.5 K.
  Baseline test RMSE is 38.1 K, so the lift is about **3% (1.7–4.8%)**. Tier-3 Tg error is
  28–30 K for all four. The val readings at selection (+10 to +17 K) overstate test by about
  10×, so val lift should not be quoted as the effect size.

**Next:** (1) Done 2026-10-31: the lift is confirmed over generator seeds (above).
(2) Fill in the `EVALUATION.md §6.2` thresholds from a stated rationale, not from these
numbers. (3) Phase 5: T5.1 (HF registry) is unblocked. The dataset license was
confirmed by the maintainer on 2026-10-28 (`DATA.md §3.7`).
