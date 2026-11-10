# CLAUDE.md — Agent Operating Manual

This file orients any AI coding agent (Claude Code or otherwise) working in this repository.
**Read this before touching code.** It defines how to work, what is non-negotiable, and how to
know when a task is done.

---

## 1. One-line project brief

Build a conditional **WGAN-GP** in PyTorch that generates 2048-bit polymer Morgan
fingerprints conditioned on physical properties, then prove the synthetic data improves a
downstream property regressor. Free-tier MLOps throughout.

---

## 2. How to work in this repo (the loop)

1. **Read the spec.** `docs/PROJECT_SCOPE.md` → `docs/ARCHITECTURE.md` → the doc relevant to your task.
2. **Pick the next task** from `docs/TASKS.md`. Respect the `Depends on` field — do not start a task whose dependencies are unmet.
3. **Implement in a small, single-purpose change.** One task ≈ one PR. Do not bundle unrelated work.
4. **Write/extend tests** for what you built (see §6). Shape tests are mandatory for any tensor-producing code.
5. **Run the gate locally:** `make lint && make test`. Both must pass before you consider the task done.
6. **Update task status** in `docs/TASKS.md` (mark the checkbox) and note anything you deferred.
7. **Never invent facts.** If a dataset URL, license, or free-tier limit is uncertain, flag it in the PR description rather than guessing.

---

## 3. Golden rules (non-negotiable)

These correspond to correctness or safety failures that are easy to make and expensive to catch.

- 🔴 **No BatchNorm in the critic.** WGAN-GP penalizes *per-sample* gradients; BatchNorm couples samples within a batch and breaks the penalty. Use **LayerNorm** in the critic. (BatchNorm is fine in the generator.)
- 🔴 **No weight clipping.** That is original WGAN. This project uses the **gradient penalty** instead. Clipping + GP together is a bug.
- 🔴 **Critic output is linear.** No sigmoid/tanh on the critic head — it produces an unbounded score, not a probability.
- 🔴 **Persist the conditioning scaler as an artifact.** Generation and evaluation must load the *exact same* fitted scaler used in training. A re-fit or mismatched scaler silently corrupts conditioning.
- 🔴 **Never commit data, model weights, or secrets.** `data/`, `artifacts/`, `wandb/`, `*.pt`, and `.env` are git-ignored. Keep it that way.
- 🔴 **No secrets in code, configs, notebooks, or logs.** Credentials come from environment variables only (`WANDB_API_KEY`, `HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`).
- 🔴 **Everything is config-driven.** No hardcoded hyperparameters, paths, column names, or fingerprint sizes in module code. Read them from `configs/*.yaml`.
- 🔴 **Seed everything** (`python`, `numpy`, `torch`, CUDA) at the start of every entrypoint, and log the resolved config to W&B so every run is reproducible.

---

## 4. Environment & setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,app]"
pre-commit install
cp .env.example .env    # fill in credentials; never commit this file
```

Python **3.10+**. GPU optional locally (CPU is fine for unit tests and small smoke runs);
full training runs on Kaggle T4 GPUs — see `docs/MLOPS.md`.

> **RDKit install note:** modern pip installs it as `pip install rdkit`. On older
> environments the package is `rdkit-pypi`. If import fails, try the other name before
> assuming a deeper problem.

---

## 5. Common commands (Makefile targets)

| Command | Does |
|---|---|
| `make setup` | Editable install + pre-commit hooks |
| `make lint` | `ruff check` + `black --check` on `src tests scripts` |
| `make format` | Auto-fix with `ruff --fix` + `black` |
| `make test` | Run `pytest -q` and the page's `node --test` unit tests |
| `make data` | Featurize raw data → processed tensors + persisted scaler |
| `make train` | Train the WGAN-GP (streams to W&B) |
| `make eval` | Run the full evaluation suite against a checkpoint |
| `make generate` | Sample synthetic fingerprints for a target property |
| `make app` | Launch the Gradio demo locally (pulls `registry.model_repo`; `--source local` for a staged bundle) |
| `make web` / `make serve-web` | Export the model to ONNX and stage the static demo in `artifacts/space` / serve it at `localhost:8765` |
| `make deploy-space` | Push the staged static demo to the HF Space (a publish step: human-approved in CI) |
| `make push-data` / `make pull-data` | Push / pull the processed dataset to / from the HF dataset repo |
| `make push-model` | Promote `best.pt` to the HF model repo, only if it beats the registry best |

---

## 6. Testing requirements

`pytest` must stay green. Minimum coverage the CI gate expects:

- **`test_shapes.py`** — `Generator(z, cond)` returns `[B, 2048]`; `Critic(x, cond)` returns `[B, 1]`; generator output is strictly in `(0, 1)`.
- **`test_gradient_penalty.py`** — GP is a non-negative scalar; gradient is taken w.r.t. the interpolates; a critic that is exactly 1-Lipschitz yields GP ≈ 0.
- **`test_losses.py`** — critic loss and generator loss have the correct signs (`d_fake - d_real + λ·gp` and `-d_fake` respectively).
- **`test_featurize.py`** — a known SMILES maps to a fingerprint of the configured length; wildcard/attachment-point atoms (`[*]`, `*`) are handled without crashing; invalid SMILES are dropped, not silently zero-filled.
- **`test_dataset.py`** — `DataLoader` yields `(fingerprint, condition)` tuples of the right dtype/shape; the persisted scaler round-trips (`inverse_transform(transform(x)) ≈ x`).

Prefer fast, deterministic, CPU-only tests. No network calls in unit tests — mock the HF/W&B/Kaggle clients.

---

## 7. Coding standards

- **Formatting/linting:** Ruff + Black, line length **100**. CI runs `--check`; do not push unformatted code.
- **Types:** type-hint all public functions. `mypy` is advisory, not blocking.
- **Docstrings:** every public function/class gets a one-paragraph docstring stating tensor shapes for tensor I/O (e.g. `z: [B, z_dim]`, returns `[B, fp_dim]`).
- **No notebooks as source of truth.** Notebooks are for EDA and the Kaggle entrypoint only; all reusable logic lives in `src/cgan_polymer/` and is imported.
- **Logging over printing** in library code (`logging`), progress bars (`tqdm`) only in scripts.
- **Fail loud on silent-corruption risks:** raise on featurization failures, scaler mismatches, NaN losses, and shape mismatches rather than continuing.

---

## 8. Definition of Done (applies to every task)

A task is done only when **all** of the following hold:

- [ ] Code implements exactly what the task card specifies (no scope creep, no missing scope).
- [ ] New/changed behavior is covered by tests, and `make test` passes.
- [ ] `make lint` passes.
- [ ] All configuration is read from `configs/`, not hardcoded.
- [ ] No secrets, data, or weights are committed.
- [ ] Public functions are typed and docstringed with tensor shapes.
- [ ] The task checkbox in `docs/TASKS.md` is ticked, and any deferred work is noted.

---

## 9. Things that will bite you (project-specific gotchas)

- **Continuous relaxation of binary vectors.** The generator emits values in `(0,1)` via sigmoid; real fingerprints are binary `{0,1}`. Binarize (threshold 0.5) **only** for fingerprint-space metrics (Tanimoto, bit stats). Feed the *continuous* generator output to the critic and to downstream models unless a metric explicitly requires the binary form.
- **Fingerprints are non-invertible.** Do not attempt to reconstruct SMILES from a generated fingerprint. See `docs/ARCHITECTURE.md §8`.
- **FCD needs SMILES.** Fréchet ChemNet Distance operates on SMILES via a pretrained ChemNet and therefore **cannot** be computed on our fingerprint outputs. Use the fingerprint-space distribution metrics in `docs/EVALUATION.md` instead. Do not add an FCD metric that silently feeds it garbage.
- **Polymer SMILES have attachment points.** Repeat-unit SMILES frequently contain `*` / `[*]` dummy atoms. The featurizer must decide and document how these are treated (e.g. cap with a placeholder atom or featurize as-is) and apply it consistently to real and any comparison data.
- **Scaler semantics.** The source spec says "scale conditions to `[-1, 1]`." That describes **min-max**, not z-score standardization. Pick one in `configs/data.yaml` (`scaler: minmax` recommended for bounded conditioning), persist it, and never re-fit at generation time.
- **`n_critic` matters.** Train the critic `n_critic` (default 5) steps per generator step. Getting this ratio wrong is a common cause of non-convergence.

---

## 10. Where uncertainty should surface

If you hit any of these, stop and flag rather than guessing:
- Real dataset choice, download URL, or license terms (`docs/DATA.md` lists candidates — the human selects).
- Current free-tier quotas for Kaggle / W&B / HF / GitHub Actions (these change; verify before relying).
- Any deviation from the architecture in `docs/ARCHITECTURE.md`.
