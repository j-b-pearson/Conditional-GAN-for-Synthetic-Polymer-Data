# 8 · Implementation Roadmap

Phased plan. Each phase has a goal, the docs it draws on, and a **Definition of Done (DoD)**
gate that must be green before moving on. Work the granular cards in `docs/TASKS.md` within
each phase. Ship in thin vertical slices — prefer a working end-to-end skeleton early over a
perfect single component.

---

## Phase 0 · Repository scaffold
**Goal:** an installable, lint-clean, testable empty skeleton.

- Create the tree and all scaffolding files (`docs/REPO_STRUCTURE.md §7.3–7.6`).
- Package installs editable; `make lint` and `make test` run (even with only trivial tests).
- CI workflow present and green on first push.
- `utils/`: config loader, `seed_everything`, logging with secret scrubbing.

**DoD:** `pip install -e ".[dev]"` succeeds; `make lint && make test` pass; CI green on `main`.

---

## Phase 1 · Data pipeline
**Goal:** raw polymer records → processed fingerprints + scaled conditions + persisted scaler.
Draws on `docs/DATA.md`.

- Select and record the dataset in `docs/DATA.md §3.7` (or ship the labeled placeholder).
- Implement `download`, `featurize` (with attachment-point policy), `preprocess`
  (fit+persist scaler on train, stratified split, manifest).
- `scripts/prepare_data.py` writes the `data/processed/` contract (`docs/DATA.md §3.6`).
- Tests: `test_featurize.py`, `test_dataset.py` (incl. scaler round-trip, wildcard SMILES).

**DoD:** `make data` produces all processed artifacts + manifest; invalid-SMILES drop rate is
logged and under threshold; featurization/dataset tests pass.

---

## Phase 2 · Models
**Goal:** generator, critic, and property oracle with correct shapes and constraints.
Draws on `docs/ARCHITECTURE.md`.

- Implement `Generator` (BatchNorm, sigmoid head) and `Critic` (LayerNorm, linear head).
- Implement the `Oracle` MLP (eval-only).
- Tests: `test_shapes.py` — generator → `[B,2048]` in `(0,1)`; critic → `[B,1]`.

**DoD:** shape tests pass; a code check (or test) confirms **no BatchNorm in the critic** and a
**linear critic head**.

---

## Phase 3 · Training (WGAN-GP)
**Goal:** a stable training loop that runs end-to-end and logs to W&B.
Draws on `docs/ARCHITECTURE.md §2.3–2.5`, `docs/MLOPS.md`.

- Implement `losses.py` (WGAN-GP + `gradient_penalty`), `trainer.py` (`n_critic`, Adam betas,
  optional AMP, logging, checkpointing), `callbacks.py` (checkpoint + selection metric).
- `scripts/train.py` runs a short smoke run locally on CPU with a tiny subset.
- Tests: `test_losses.py` (loss signs), `test_gradient_penalty.py` (non-negative scalar,
  grad w.r.t. interpolates, ≈0 for a 1-Lipschitz critic).

**DoD:** a smoke run completes without NaNs; Tier-1 metrics (W-distance, GP magnitude,
gradient norm ≈ 1) stream to W&B; loss-sign and GP tests pass.

---

## Phase 4 · Evaluation suite
**Goal:** the five-tier hierarchy, culminating in the downstream augmentation experiment.
Draws on `docs/EVALUATION.md`.

- Implement Tier 2 (`validity`, `distribution`: Tanimoto, bit stats, MMD, Fréchet-in-FP),
  Tier 3 (`conditioning` via the oracle), Tier 4 (`downstream` augmentation lift / TSTR),
  Tier 5 (`visualize` UMAP/t-SNE).
- `scripts/evaluate.py` runs the full suite against a checkpoint and emits a report to W&B.
- Explicitly **do not** implement FCD (`docs/EVALUATION.md`).

**DoD:** `make eval` produces a report with all five tiers; a baseline-vs-augmented RMSE
result exists with mean ± std over seeds; the selection metric is wired to promotion.

---

## Phase 5 · Registry & orchestration
**Goal:** reproducible remote training + versioned artifacts.
Draws on `docs/MLOPS.md`, `docs/INFRASTRUCTURE.md`.

- Implement `registry/hf_hub.py` (push/pull dataset + checkpoints, write model card).
- `notebooks/kaggle_train.ipynb` thin entrypoint: pull data, run `train.py`, promote best.
- `scripts/push_model.py` promotes only when the selection metric improves.

**DoD:** a Kaggle run trains from HF-hosted data, logs to W&B, and pushes a checkpoint + model
card to the HF model repo with the run URL and headline metrics.

---

## Phase 6 · Deployment (demo)
**Goal:** a live, free-tier interactive demo.
Draws on `docs/MLOPS.md §5.5`, `docs/REPO_STRUCTURE.md §7.6`.

- Implement `app/app.py` (Gradio UI or FastAPI endpoint) that loads the latest checkpoint +
  persisted scaler, generates $N$ fingerprints for a chosen target property, and shows
  diagnostics (bit summary, oracle-recovered property, UMAP overlay).
- Dockerfile + Space; webhook on new model version rebuilds the Space.
- *As built (T6.3):* the hosted Space is static. The model is exported to ONNX and runs in
  the browser, because Docker/Gradio Spaces on free hardware now need PRO (MLOPS.md §5.5).
  The Gradio app and its Dockerfile remain for local use.

**DoD:** the Space is live and generates fingerprints for a user-chosen $T_g$; **a human
confirms** the public model/Space publish (agents prepare, humans publish).

---

## Phase 7 · Hardening & polish
**Goal:** portfolio-grade finish.

- Fill acceptance thresholds (`docs/EVALUATION.md §6.2`) from the first real baseline.
- Seed sweeps for Tier-4 robustness; optional synthetic:real ratio sweep.
- README badges (CI status), model card completeness, EDA notebook tidy.
- Final pass on docstrings, type hints, and reproducibility checklist.

**DoD:** all `docs/PROJECT_SCOPE.md §1.5` success criteria demonstrated and documented; a
fresh clone reproduces data → train → eval from configs alone.

---

## Dependency summary

```
Phase 0 ─▶ Phase 1 ─▶ Phase 2 ─▶ Phase 3 ─▶ Phase 4 ─▶ Phase 5 ─▶ Phase 6 ─▶ Phase 7
              │                        ▲
              └──── (oracle needs data + model shapes) ┘
```

Phases 1–3 are strictly sequential for a first working slice. Phase 4's oracle depends on
Phase 1 (data) and Phase 2 (model shapes). Phases 5–7 layer on a working evaluated model.
