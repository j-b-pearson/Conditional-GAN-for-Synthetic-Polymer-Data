# 1 · Project Scope

## 1.1 Executive summary

Build an end-to-end MLOps pipeline that trains and deploys a **Conditional Generative
Adversarial Network (CGAN)** to synthesize valid polymer data conditioned on target physical
properties (glass transition temperature $T_g$, molecular weight $M_w$, and optionally
others). The generated data augments a limited experimental dataset so that **downstream
property-regression models train on more, and more diverse, examples**.

The core modeling strategy avoids the well-known failure modes of discrete chemical
generation. Rather than forcing the network to emit discrete SMILES strings — which produces
high invalidity rates and mode collapse — the model operates on **continuous structural
embeddings**: 2048-bit Morgan fingerprints treated as pseudo-continuous vectors. Training uses
a **Wasserstein GAN with Gradient Penalty (WGAN-GP)** for stable adversarial optimization.

## 1.2 Problem statement

Experimental polymer property datasets are small and expensive to produce. Downstream
property-prediction models (e.g. an MLP or gradient-boosted regressor mapping fingerprint →
$T_g$) are therefore data-starved and generalize poorly, especially in under-sampled regions
of property space. A conditional generator that can produce realistic, property-targeted
synthetic fingerprints offers a cheap way to expand and rebalance the training set.

## 1.3 Objectives

1. **Featurization pipeline** — deterministically convert raw polymer records (SMILES +
   properties) into 2048-bit Morgan fingerprints and scaled conditioning vectors, with a
   persisted, inverse-transformable scaler.
2. **Conditional WGAN-GP** — a PyTorch generator/critic pair that produces fingerprints
   conditioned on target properties, trained with the Wasserstein + gradient-penalty
   objective.
3. **Reproducible training** — config-driven, seeded, with live metric streaming to Weights
   & Biases and checkpointing to the Hugging Face Hub.
4. **Rigorous evaluation** — a five-tier evaluation hierarchy (§ `docs/EVALUATION.md`)
   culminating in a downstream augmentation experiment that measures real utility.
5. **Free-tier deployment** — an interactive demo on Hugging Face Spaces that generates synthetic
   fingerprints for a user-specified target property. (As built: a static Space that runs
   the model in the browser, because Docker/Gradio Spaces now need PRO; MLOPS.md §5.5.)
6. **Full MLOps loop** — CI (lint + test), training orchestration on Kaggle, a model
   registry, and CD via webhook to the demo app.

## 1.4 Non-goals (explicitly out of scope)

- **Molecular structure generation.** The system does not produce SMILES, monomer structures,
  or drawable molecules. Fingerprints are non-invertible; see `docs/ARCHITECTURE.md §8`.
- **Novel-material discovery / synthesizability.** Generated fingerprints are not validated
  for chemical realizability or synthesizability. This is an augmentation tool, not a
  discovery engine.
- **Paid infrastructure.** No component may require a paid cloud tier. If a task appears to
  need one, flag it rather than provisioning it.
- **Multi-property joint optimization beyond conditioning.** Conditioning on multiple
  properties is in scope; active/inverse design (searching for structures optimizing an
  objective) is not.
- **Reinforcement-learning or diffusion approaches.** The chosen architecture is WGAN-GP;
  alternatives are noted for context only.

## 1.5 Success criteria

The project is successful when all of the following are demonstrated and documented:

| Criterion | Target |
|---|---|
| **Training stability** | Critic (Wasserstein) loss converges without divergence or NaNs; loss curves logged to W&B for the full run. |
| **Sample validity** | Binarized synthetic fingerprints have bit-activation statistics and pairwise Tanimoto distributions consistent with the real training set (no degenerate all-zero / all-one collapse). |
| **Conditioning fidelity** | The Property Oracle recovers requested target properties from generated fingerprints with low error (see `docs/EVALUATION.md` for the acceptance threshold). |
| **Downstream utility (north star)** | A property regressor trained on *real + synthetic* data beats the *real-only* baseline on a held-out **real** test set (lower RMSE/MAE). |
| **Reproducibility** | A fresh clone can reproduce data prep, a training run, and evaluation from configs alone. |
| **Deployment** | The demo app is live on Hugging Face Spaces and generates fingerprints for a chosen $T_g$. |

## 1.6 Stakeholders & personas

- **Maintainer / ML engineer** — owns the pipeline; runs training on Kaggle; curates the model
  registry.
- **Downstream modeler** — consumes generated fingerprints to augment a property-regression
  training set; cares only about the north-star utility metric.
- **Reviewer / evaluator** — inspects the repo as a portfolio-grade artifact; cares about code
  quality, reproducibility, MLOps rigor, and honest evaluation.
- **Demo user** — interacts with the Hugging Face Space; requests synthetic samples for a
  target property and inspects diagnostics.

## 1.7 Constraints & assumptions

- **Free-tier only** across compute, tracking, registry, CI, and hosting.
- **Small real dataset assumed** (hundreds to low thousands of records); the pipeline must
  behave sensibly at that scale (careful splits, regularization, no reliance on huge batches).
- **Fingerprint size fixed at 2048 bits, Morgan radius 2** by default, both configurable.
- **Conditioning is concatenation-based** (properties concatenated to noise for the generator
  and to the fingerprint for the critic).
