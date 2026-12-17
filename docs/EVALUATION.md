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

**Oracle setup (decided 2026-10-28):** one single-output oracle **per conditioning column**
(`data.property_columns`, currently `Tg` and `density`), each `Oracle(x) -> [B, 1]` with the
shared `model.oracle` hyperparameters.
- *Why not `Tg` only:* $G$ is conditioned on both properties. With only a $T_g$ oracle,
  nothing checks the density condition. $G$ could ignore it and Tier 3 would still pass.
- *Why not one multi-output oracle:* it would change the `Oracle(x) -> [B, 1]` contract in
  `ARCHITECTURE.md §2.6` for no gain. Separate oracles give the per-property error breakdown
  directly, and each trains in seconds on ~250 rows.
- $T_g$ is the headline number, because $T_g$ is also the Tier-4 downstream target. Density
  is reported alongside it.

**Procedure:**
1. Fit each oracle on the **train split only** (real data), then freeze it.
2. **Oracle noise floor:** report each oracle's MAE / RMSE on the real **val** split (real
   units). This is the best conditioning error the oracle can measure. Read the generator's
   error against it, not against zero. Use val, not test, so the test split stays untouched
   for Tier 4.
3. **Property sweep using real condition pairs:** bin the swept property into deciles. For
   each bin, take the real `(Tg, density)` pairs that fall in it (resampled to a fixed batch
   size) as the conditions. Do not use a synthetic grid that holds the other property fixed:
   the properties are correlated (train split: Pearson $r \approx 0.34$, Spearman
   $\rho \approx 0.50$), so a grid asks for combinations that do not occur in real polymers.
4. Generate a batch per bin, pass it through each oracle to get $\hat{y}$, and inverse-scale
   both requested $y$ and $\hat{y}$ to real units **with the persisted scaler** (the scaler is
   joint over all columns, so inverse-transform the full `[N, d_c]` array).
5. Report **conditioning error** = MAE / RMSE between requested $y$ and recovered $\hat{y}$,
   per property and per bin, plus a requested-vs-recovered scatter per property.
6. **Shuffled-condition baseline:** repeat steps 4–5 with the condition rows permuted across
   samples (each fingerprint is generated for a random other real condition), and score it
   against the original requested $y$. This is the unconditional baseline: a generator that
   ignores its conditioning scores the same with and without the shuffle.

**Interpretation & caveats:**
- The oracle is itself imperfect, so residual error is expected; the signal is *trend* — error
  should be small and roughly uniform across the property range, and a conditioned generator
  should clearly beat an unconditional baseline.
- The oracle is **never** used as a training signal for $G$ (that would invite the generator to
  fool the oracle rather than model chemistry).

**Pass condition:** for each property, conditioning error is clearly below the
shuffled-condition baseline, near the oracle noise floor, and roughly uniform across bins; the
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

**Implementation choices (T4.4, `eval.downstream`):**
- *Target:* $T_g$ (the experimental property; `eval.downstream.target`).
- *Regressor:* random forest (300 trees) by default, chosen up front as the standard
  fingerprint-QSAR baseline, not by comparing test scores (which would tune on the sacred
  split). `hist_gb` and `ridge` are available for comparison.
- *Synthetic rows:* generated for real train condition rows resampled with replacement (whole
  rows, so only property combinations that really occur are requested), `synthetic_ratio`
  per real row (default 2.0), and labelled with the **requested** $T_g$. Rows are drawn
  `target_balanced` by default: each of 10 equal-width $T_g$ bins gets equal sampling mass,
  so sparse $T_g$ ranges get more synthetic samples. Fed to the regressor continuous
  (CLAUDE.md §9). Ratio and sampling were chosen on the val split (2026-10-30, TASKS.md).
- *Seeds:* each seed redraws the synthetic set and reseeds the regressor. Baseline and
  augmented models share the seed, so lift is paired per seed. Reported as mean ± sample std.
- *Selection metric:* mean RMSE lift in K (higher is better). For checkpoint selection during
  training it is computed on the **val** split and logged as `val/downstream_rmse_lift`; the
  final `make eval` report scores the chosen checkpoint once on the test split
  (`test/downstream_rmse_lift`). Selecting checkpoints by test lift would tune on the test set
  and inflate the reported result (decided 2026-10-30; `docs/MLOPS.md §5.4`).

**Robustness:**
- Repeat across several seeds and report mean ± std; a single lucky seed is not evidence.
- Optionally sweep the synthetic-to-real ratio to find where augmentation helps vs hurts.
- Also report a **TSTR** variant (train regressor on synthetic only, test on real) as a
  stringent sanity check — useful diagnostically even if augmentation is the headline.

**Pass condition:** real+synthetic beats real-only on the held-out real test set, consistently
across seeds. Checkpoint selection and registry promotion key on the same lift computed on the
val split; the test-split number is the reported result (`docs/MLOPS.md §5.4`).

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

Fixed on 2026-11-07 (T7.1) in `configs/eval.yaml → eval.acceptance`. Each bar is derived
from a stated reason, not from the numbers it judges. They are the bar for "success" per
`docs/PROJECT_SCOPE.md §1.5`. `make eval` reports each check as `summary/accept_*`, plus
`summary/acceptance_pass`.

| Tier | Bar | Reason |
|---|---|---|
| 2 | MMD² **and** Fréchet-FP ≤ 1.0 × the **independent-bits baseline**, and no collapse flag | The baseline samples every bit independently at its real frequency (`distribution.independent_bits_baseline`). It matches every bit marginal but no structure, so a generator that cannot beat it has learned nothing beyond bit counts. |
| 3 | For **Tg**: conditioning MAE ≤ 0.5 × the shuffled-condition MAE **and** ≤ 2 × the oracle's own val MAE | Conditioning must remove at least half the error of ignoring the condition. The recovered error may be at most twice the error the oracle makes on real data, its noise floor. |
| 3 | For **density**: beats shuffled only (existing `summary/tier3_density_beats_shuffled`) | The density oracle is too weak (val Spearman 0.47 vs 0.98 for Tg) to support an MAE bar. A bar it cannot measure would be noise. |
| 4 | Per run: mean test RMSE lift ≥ **1 %** of the baseline RMSE, positive for ≥ **60 %** of regressor seeds (3 of 5) | Below 1 % the gain is not worth the generator. Requiring a majority of seeds stops one lucky seed from carrying the mean. |
| 4 | Across generator seeds: ≥ **3** independently trained generators, and the 95 % t-interval of their mean test lift excludes 0 (`scripts/robustness.py seeds`) | One training run's ± only covers regressor seeds. The 2026-10-31 check showed that the spread between generators is the larger source of noise. |

The single-run Tier-4 bar is deliberately modest. The test split has 32 rows, and the val
estimates overstated the test lift about tenfold (TASKS.md, Tier 4 record), so a large bar
would mostly measure luck. Results against these bars are recorded in TASKS.md (T7.1).
