# Conditional GAN for Synthetic Polymer Data

Status: Work in progress

A conditional Wasserstein GAN with gradient penalty (WGAN-GP), in PyTorch, that generates 2048-bit RDKit Morgan fingerprints (radius 2) of polymer repeat units for a requested glass transition temperature (Tg) and density. The test that matters is whether adding the generated fingerprints to a small real training set makes a downstream Tg regressor more accurate.

## Why it matters for chemistry

Polymer property datasets are small. This one has 313 polymers with measured Tg. Models trained on a few hundred rows overfit, and new measurements are slow and expensive. If a generator can produce extra training examples that carry real structure-property signal, property models get better without new lab work. If it can't, that is worth knowing too, so the project scores the generator by downstream lift on real held-out polymers rather than by how realistic the samples look.

## Data

Real public data, not synthetic: the Bicerano / HT-MD polymer set on Hugging Face (`AdrianM0/bicerano_polymers`, file `HT_MD_polymer_properties.csv`, revision pinned in `configs/data.yaml`, MIT license). 313 polymers with experimental Tg (K) and MD-calculated density. Splits are 249 train, 32 val, 32 test, fixed by seed and saved with hashes.

The dataset choice is still open. A larger or more varied set may replace it.

## How to run

Python 3.10+, a CUDA GPU recommended (CPU works, slower).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt && pip install -e .
export PYTHONPATH=src WANDB_MODE=disabled

python scripts/prepare_data.py --config configs/default.yaml
python scripts/train.py --config configs/default.yaml --device cuda --wandb-mode disabled
python scripts/evaluate.py --config configs/default.yaml --checkpoint artifacts/checkpoints/best.pt --device cuda --wandb-mode disabled
pytest -q
```

Other generator seeds: add `--set train.seed=3 --set train.checkpoint.dir=artifacts/seeds/s3/checkpoints` to `train.py`, evaluate into `--out artifacts/seeds/s3/eval`, then summarize with `python scripts/robustness.py --config configs/default.yaml seeds <report.json files>`. W&B and the Hugging Face Hub are optional; everything above runs offline after the data download.

## Method choices

- **Fingerprints, not molecules.** The generator outputs Morgan fingerprints because the downstream property models consume fingerprints. Fingerprints are hashed, so no SMILES can be recovered from a generated sample. This is a data augmentation tool, not a molecule designer.
- **WGAN-GP.** Wasserstein loss with gradient penalty (weight 10, 5 critic steps per generator step) trains more stably on small data than a standard GAN. The critic uses LayerNorm instead of BatchNorm, because BatchNorm breaks the per-sample gradient penalty.
- **Conditioning.** Tg and density are scaled to [-1, 1] with a scaler fit on train only and saved, then concatenated to the noise vector and to the critic input.
- **Checkpoint chosen on val, scored on test.** The kept checkpoint is the one with the best augmentation lift on the 32-polymer val split. The test split is only used for the final report.
- **Five evaluation tiers**, with acceptance bars written down before the runs (`configs/eval.yaml`, `docs/EVALUATION.md`):
  1. Training health (losses, gradient penalty).
  2. Sample validity: bit statistics, Tanimoto similarity, MMD² and Fréchet distance against an independent-bits baseline.
  3. Conditioning: frozen property oracles check that a sample's predicted Tg matches the requested Tg, compared with shuffled conditions.
  4. Downstream lift: a random forest Tg regressor trained on real only vs. real plus synthetic, scored on the real test split, over 5 regressor seeds.
  5. UMAP overlays of real and generated fingerprints.
- **Robustness over generator seeds.** The full train and evaluate run is repeated for generator seeds 42, 3, 4 and 5, and the mean lift gets a 95% t-interval.

## Results

All from runs in this repo, on the real Bicerano / HT-MD data, test split of 32 polymers. Tier 4 compares a random forest trained on the 249 real training polymers with the same model trained on those plus 498 generated fingerprints.

| Generator seed | Test RMSE, real only (K) | Test RMSE, real + synthetic (K) | Lift (K) | Tier 2 MMD² (baseline 0.007) | Tier 3 Tg MAE (shuffled) |
|---|---|---|---|---|---|
| 42 | 38.07 | 36.50 | +1.58 (4.2%) | 0.011 | 28.3 K (131.8 K) |
| 3 | 38.07 | 36.21 | +1.87 (4.8%) | 0.007 | 30.2 K (129.3 K) |
| 4 | 38.07 | 37.21 | +0.86 (2.2%) | 0.008 | 28.8 K (133.1 K) |
| 5 | 38.07 | 37.41 | +0.66 (1.7%) | 0.008 | 30.1 K (130.5 K) |

Across the four generator seeds the mean test lift is +1.24 K, 95% CI [+0.33, +2.15] K, and all four are positive. Each seed's lift is the mean over 5 random forest seeds; 4 of 5 were positive for every generator.

What this shows and does not show:

- The lift is small: about 1 K of RMSE on a 38 K baseline. The val-split lift that picked each checkpoint was much larger (about 17 K for seed 42), because a 32-row val split is noisy and the chosen checkpoint is the best of many readings. The test number is the one to trust.
- Conditioning works for Tg. A frozen oracle recovers the requested Tg with about 28 to 30 K MAE, against about 130 K when the conditions are shuffled. The oracle's own error on real polymers is 21 K. Density conditioning beats shuffled too, but the density oracle is weak, so it can't be judged well.
- Tier 2 is mixed. Generated samples set about 19 bits against about 26 for real polymers. On Fréchet distance the generator is far closer to real data than the independent-bits baseline (1.3 to 1.5 vs. 5.5). On MMD² it is no better than that baseline: 3 of the 4 generators miss the bar (MMD² below the baseline's), and the fourth passes by a hair.
- One small public dataset, one regressor type. No claim that this carries over to other polymer families or other models.

## Status

Done:

- Data pipeline with pinned dataset revision, saved scaler and hashed splits.
- Generator, critic, WGAN-GP training with AMP and checkpointing.
- Five-tier evaluation, acceptance bars, seed robustness.
- Model bundle, ONNX export and a static in-browser demo page (`web/`). The demo and model are not hosted publicly yet.
- Offline test suite (network clients mocked).

Not done:

- Choose the final dataset.
- Make the Tier 2 MMD² result pass consistently (the bit-count gap is the likely cause).
- Compare with simpler augmentation (noise, SMOTE-style interpolation) at equal sample counts.
- Public demo.

## Next steps

1. Decide on the dataset and rerun the seed protocol on it.
2. Add simpler augmentation baselines to Tier 4.
3. Try other downstream regressors (gradient boosting, MLP) to see whether the lift is specific to random forests.

Design and evaluation specs are in [docs/](docs/). [CLAUDE.md](CLAUDE.md) holds the rules the coding agents follow in this repo.
