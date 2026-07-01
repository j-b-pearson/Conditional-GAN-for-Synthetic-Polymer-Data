# 6 · Evaluation Strategy

Standard GAN metrics (Inception Score, and even FCD) are designed for images or SMILES and
**do not transfer** to our continuous-fingerprint outputs. This document defines a
domain-appropriate, five-tier evaluation hierarchy. Tiers are ordered from "is training even
healthy?" up to "does this actually help?" — and **Tier 4 is the north star**: a generator
that fails Tier 4 has failed the project regardless of how good its loss curves look.

---

## Tier 1 · Training-health metrics

Logged live to W&B during training. These tell you whether adversarial optimization is
behaving, not whether samples are good.

- **Wasserstein estimate** $\; \hat{W} = \mathbb{E}[D(x)] - \mathbb{E}[D(\tilde{x})]$ — should
  stabilize (not diverge, not collapse to 0 immediately).
- **Critic loss** $L_D$ and **generator loss** $L_G$ curves.
- **Gradient-penalty magnitude** — should hover near a small stable value; a GP that explodes
  or vanishes signals a Lipschitz problem.
- **Critic gradient norm** on interpolates — should sit near 1 (the GP target).
- **NaN/Inf guards** — any NaN loss aborts the run loudly.

**Pass condition:** stable curves over the full run, no divergence, no NaNs.

---

## Tier 2 · Sample-quality metrics (fingerprint space)

Computed on generated samples vs the real training distribution. Binarize generator output
(threshold 0.5) **only** for the bit-level metrics.

- **Bit-activation distribution.** Compare per-bit "on" frequency between real and synthetic
  fingerprints. A healthy generator matches the marginal activation profile; degenerate modes
  show up as all-zero, all-one, or a handful of always-on bits.
- **Fingerprint density.** Mean number of set bits per fingerprint — real vs synthetic should
  agree.
- **Tanimoto similarity.** For each synthetic fingerprint, compute Tanimoto similarity to the
  real set (nearest-neighbor and mean). Report the distribution. Interpret carefully: very
  high similarity can mean *memorization*, very low can mean *off-distribution garbage* — the
  synthetic distribution should resemble the real one without collapsing onto it.
- **Maximum Mean Discrepancy (MMD).** A kernel two-sample statistic between the real and
  synthetic fingerprint sets — a single scalar summarizing distributional match. Lower is
  better.
- **Fréchet-in-fingerprint-space.** The FID formula
  $\lVert \mu_r - \mu_g \rVert_2^2 + \mathrm{Tr}\!\big(\Sigma_r + \Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2}\big)$
  computed on fingerprint vectors (or on a fixed low-dim projection) rather than on ChemNet
  activations. Reported as a relative trend across runs, not an absolute chemical quantity.

> ⚠️ **Do not implement FCD (Fréchet ChemNet Distance).** It requires SMILES via a pretrained
> ChemNet; our synthetic samples are fingerprints only. Feeding it anything else produces a
> meaningless number. The Fréchet-in-fingerprint-space metric above is the honest analogue.

**Pass condition:** synthetic bit statistics and similarity distributions are consistent with
real data; no degenerate collapse; MMD and Fréchet-in-FP-space improve over training.

---

## Tier 3 · Conditioning-fidelity metrics (the Property Oracle)

Does the generator actually respect the requested property? Uses the **Property Oracle** — a
small MLP trained once on real data mapping fingerprint → property, then frozen
(`docs/ARCHITECTURE.md §2.6`).

**Procedure:**
1. Choose a grid of target property values spanning the real range (e.g. $T_g$ deciles).
2. For each target $y$, generate a batch of synthetic fingerprints conditioned on $y$.
3. Pass them through the oracle to get $\hat{y}$.
4. Report **conditioning error** = MAE / RMSE between requested $y$ (inverse-scaled to real
   units) and oracle-recovered $\hat{y}$, plus a scatter of requested vs recovered.

**Interpretation & caveats:**
- The oracle is itself imperfect, so residual error is expected; the signal is *trend* — error
  should be small and roughly uniform across the property range, and a conditioned generator
  should clearly beat an unconditional baseline.
- The oracle is **never** used as a training signal for $G$ (that would invite the generator to
  fool the oracle rather than model chemistry).

**Pass condition:** conditioning error is low and uniform across the property range; a
requested-vs-recovered scatter tracks the diagonal.

---

## Tier 4 · Downstream-utility metric — **NORTH STAR**

The whole point of the project: does synthetic data make a downstream property model better on
**real** data?

**Experiment (augmentation lift):**
1. Fix the real, held-out **test split** (never augmented — see `docs/DATA.md §3.5`).
2. Train a downstream regressor (e.g. an MLP or gradient-boosted model, fingerprint → property)
   on **real training data only** → record test RMSE/MAE. This is the **baseline**.
3. Generate synthetic samples (optionally targeting under-represented property regions) and
   train the *same* regressor on **real + synthetic** → record test RMSE/MAE.
4. Report **lift** = baseline error − augmented error (and % improvement), with the real test
   set as the sole judge.

**Robustness:**
- Repeat across several seeds and report mean ± std; a single lucky seed is not evidence.
- Optionally sweep the synthetic-to-real ratio to find where augmentation helps vs hurts.
- Also report a **TSTR** variant (train regressor on synthetic only, test on real) as a
  stringent sanity check — useful diagnostically even if augmentation is the headline.

**Pass condition:** real+synthetic beats real-only on the held-out real test set, consistently
across seeds. This is the criterion the model-registry promotion rule keys on
(`docs/MLOPS.md §5.4`).

---

## Tier 5 · Diagnostics & visualization

For interpretation and the demo; not pass/fail gates.

- **UMAP / t-SNE overlay.** Project real and synthetic fingerprints (2048-D) into 2-D, colored
  by source. A healthy generator's synthetic cloud overlaps the real cloud without perfectly
  duplicating it. Log to W&B.
- **Property-gradient view.** Color the projection by conditioning value to visually confirm a
  smooth property gradient in the generated set.
- **Per-run sample sheets.** Periodically log summary stats and example fingerprints during
  training to watch qualitative progress.

---

## 6.1 Reporting

Every training run produces an evaluation report (logged to W&B and summarized in the model
card) containing at least: Tier 1 final curves, Tier 2 MMD + Fréchet-in-FP + bit-stats, Tier 3
conditioning MAE + scatter, Tier 4 baseline vs augmented RMSE (mean ± std over seeds), and a
Tier 5 UMAP overlay. **A run without a Tier 4 result is not promotable.**

## 6.2 Acceptance thresholds (set once, then hold fixed)

Fill these in after an initial baseline so they are grounded in the data, then treat them as
the bar for "success" per `docs/PROJECT_SCOPE.md §1.5`:

- Tier 3 conditioning MAE ≤ _TBD_ (in property units).
- Tier 4 augmentation lift ≥ _TBD_ % RMSE improvement, positive across ≥ _N_ seeds.
- Tier 2 MMD / Fréchet-in-FP below the baseline generator by _TBD_.
