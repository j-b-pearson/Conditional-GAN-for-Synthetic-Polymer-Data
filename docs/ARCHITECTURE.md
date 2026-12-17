# 2 · ML Architecture & Mathematical Formulation

This document is the authoritative technical specification for the model. Deviations require
updating this file first. Reference code skeletons are provided so tensor shapes and the
gradient penalty are unambiguous — agents should complete and test them, not treat them as
final.

---

## 2.1 Representation choices

### Molecular representation — Morgan fingerprints
Each polymer repeat unit is encoded as a **2048-bit Morgan (circular) fingerprint**
(radius 2 by default, i.e. ECFP4-like), generated with RDKit. Fingerprints are binary
vectors $x \in \{0,1\}^{2048}$ but are treated as **pseudo-continuous** during adversarial
training. Rationale: circular fingerprints are dense, fixed-length, and empirically a good
feature space for polymer property models, sidestepping the discreteness that makes direct
SMILES generation unstable.

### Conditioning variables $y$
Target physical properties — $T_g$, $M_w$, and optionally others — assembled into a vector
$y \in \mathbb{R}^{d_c}$ (default $d_c = 2$). Values are **scaled to a bounded range** and the
fitted scaler is persisted (see `docs/DATA.md`). Conditioning is injected by concatenation.

### Latent noise $z$
Gaussian noise $z \sim \mathcal{N}(0, I)$, dimension $d_z = 128$ (configurable).

---

## 2.2 Network topologies

Both networks are MLPs. Conditioning is concatenated at the input.

### Generator $G(z, y)$

| Property | Value |
|---|---|
| Input | $z \oplus y \in \mathbb{R}^{d_z + d_c}$ (concatenated) |
| Hidden layers | $256 \rightarrow 512 \rightarrow 1024$ |
| Normalization | **BatchNorm1d** on each hidden layer |
| Activation | LeakyReLU (slope 0.2) |
| Output layer | Linear $\rightarrow$ 2048 |
| Output activation | **Sigmoid** (bounds each bit to $(0,1)$) |
| Output | Fake fingerprint $\tilde{x} \in (0,1)^{2048}$ |

### Critic (Discriminator) $D(x, y)$

| Property | Value |
|---|---|
| Input | $x \oplus y \in \mathbb{R}^{2048 + d_c}$ (concatenated) |
| Hidden layers | $1024 \rightarrow 512 \rightarrow 256$ |
| Normalization | **LayerNorm** on each hidden layer |
| Activation | LeakyReLU (slope 0.2) |
| Output layer | Linear $\rightarrow$ 1 |
| Output activation | **None** (linear critic score) |
| Output | Scalar critic score $\in \mathbb{R}$ |

> ⚠️ **Engineering note (critical).** Do **not** use BatchNorm in the critic under WGAN-GP.
> The gradient penalty constrains *per-sample* gradient norms, and BatchNorm introduces
> dependencies across samples in a batch, invalidating the penalty. Use **LayerNorm** (or
> no norm) in the critic. BatchNorm in the generator is fine and beneficial.

---

## 2.3 Loss functions — WGAN-GP

The Wasserstein objective with a gradient penalty mitigates mode collapse, a common failure
when synthesizing chemical data.

**Critic loss:**

$$
L_{D} = \underset{\tilde{x} \sim \mathbb{P}_g}{\mathbb{E}}\big[D(\tilde{x} \mid y)\big]
      - \underset{x \sim \mathbb{P}_r}{\mathbb{E}}\big[D(x \mid y)\big]
      + \lambda \, \underset{\hat{x} \sim \mathbb{P}_{\hat{x}}}{\mathbb{E}}
        \Big[\big(\lVert \nabla_{\hat{x}} D(\hat{x} \mid y) \rVert_2 - 1\big)^2\Big]
$$

**Generator loss:**

$$
L_{G} = - \underset{\tilde{x} \sim \mathbb{P}_g}{\mathbb{E}}\big[D(\tilde{x} \mid y)\big]
$$

where $\lambda$ is the gradient-penalty coefficient (default **10**), and $\hat{x}$ is a
random interpolation between a real and a fake sample:

$$
\hat{x} = \epsilon\, x + (1 - \epsilon)\, \tilde{x}, \qquad \epsilon \sim \mathcal{U}(0,1)
$$

sampled independently per example. The conditioning $y$ is held fixed through the
interpolation and the gradient is taken with respect to $\hat{x}$ only.

> ⚠️ **No weight clipping.** The gradient penalty replaces the weight-clipping constraint of
> the original WGAN. Do not combine them.

---

## 2.4 Training procedure

- **Critic-to-generator ratio:** train the critic `n_critic` steps (default **5**) for each
  generator step.
- **Optimizer:** Adam. WGAN-GP is sensitive to momentum — use $\beta_1 = 0.0$, $\beta_2 = 0.9$
  (a common alternative is $\beta_1 = 0.5$; both are acceptable, `0.0` follows the WGAN-GP
  paper). Default learning rates: generator `1e-4`, critic `1e-4` (both surfaced in the UI).
- **Batch size:** 256 default (tune down for very small datasets).
- **Mixed precision:** optional AMP; if enabled, keep the gradient-penalty computation in a
  regime that does not underflow (compute GP grads in float32).
- **Epochs:** default 1000 (surfaced in the UI as *Max Epochs*). Raised from 50 on
  2026-10-28: with the chosen dataset (`docs/DATA.md §3.7`, ~250 training rows at batch
  size 64) an epoch is only 3 generator steps, so 50 epochs is 150 steps. A 1000-epoch
  probe on the real data showed the Wasserstein estimate still falling at epoch 50 and
  plateauing at ≈ 3.2–3.4 from roughly epoch 100–200 on, with GP ≈ 0.03, critic gradient
  norm ≈ 1.14, and no divergence or collapse through epoch 1000. 300 epochs reaches that
  plateau with margin; revisit if the dataset or batch size changes.
  **Raised to 1000 on 2026-10-30:** the Wasserstein plateau turned out not to mean the
  generator had stopped improving. Over three training seeds, 1000 epochs cut the Tier-3
  $T_g$ conditioning error from 47 to 28 K (oracle floor ≈ 21 K) and density from 0.143 to
  0.111 g/cm³, with Tier-2 statistics slightly better and still no collapse. Val-split
  augmentation lift rose from ≈ 0 to ≈ +9 K RMSE (TASKS.md session status). A run takes ≈ 4.5
  min on an RTX 5070.

### Training loop (reference skeleton)

```python
for epoch in range(cfg.train.epochs):
    for real_fp, cond in loader:                      # real_fp: [B, 2048], cond: [B, d_c]
        real_fp, cond = real_fp.to(device), cond.to(device)
        bs = real_fp.size(0)

        # ---- Critic: n_critic updates ----
        for _ in range(cfg.train.n_critic):
            z = torch.randn(bs, cfg.model.z_dim, device=device)
            fake_fp = generator(z, cond).detach()     # [B, 2048], no G grads here
            d_real = critic(real_fp, cond).mean()
            d_fake = critic(fake_fp, cond).mean()
            gp = gradient_penalty(critic, real_fp, fake_fp, cond, device)
            d_loss = d_fake - d_real + cfg.train.lambda_gp * gp
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

        # ---- Generator: 1 update ----
        z = torch.randn(bs, cfg.model.z_dim, device=device)
        fake_fp = generator(z, cond)
        g_loss = -critic(fake_fp, cond).mean()
        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

    log_metrics(epoch, d_loss, g_loss, wasserstein=(d_real - d_fake))
```

---

## 2.5 Reference model skeletons

> Complete, verify, and test these. Shapes are load-bearing; do not change them without
> updating §2.2.

```python
import torch
import torch.nn as nn


class Generator(nn.Module):
    """Conditional generator. z:[B,z_dim], cond:[B,cond_dim] -> fingerprint:[B,fp_dim] in (0,1)."""

    def __init__(self, z_dim=128, cond_dim=2, fp_dim=2048,
                 hidden_dims=(256, 512, 1024), leaky_slope=0.2):
        super().__init__()
        dims = [z_dim + cond_dim, *hidden_dims]
        layers = []
        for i in range(len(dims) - 1):
            layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.BatchNorm1d(dims[i + 1]),          # BN OK in generator
                nn.LeakyReLU(leaky_slope, inplace=True),
            ]
        layers += [nn.Linear(dims[-1], fp_dim), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, z, cond):
        return self.net(torch.cat([z, cond], dim=1))


class Critic(nn.Module):
    """Conditional critic. x:[B,fp_dim], cond:[B,cond_dim] -> score:[B,1] (linear, unbounded)."""

    def __init__(self, fp_dim=2048, cond_dim=2,
                 hidden_dims=(1024, 512, 256), leaky_slope=0.2):
        super().__init__()
        dims = [fp_dim + cond_dim, *hidden_dims]
        layers = []
        for i in range(len(dims) - 1):
            layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.LayerNorm(dims[i + 1]),            # LayerNorm, NOT BatchNorm
                nn.LeakyReLU(leaky_slope, inplace=True),
            ]
        layers += [nn.Linear(dims[-1], 1)]           # linear head, no activation
        self.net = nn.Sequential(*layers)

    def forward(self, x, cond):
        return self.net(torch.cat([x, cond], dim=1))
```

### Gradient penalty (reference skeleton)

```python
def gradient_penalty(critic, real, fake, cond, device):
    """Two-sided GP on interpolates between real and fake, conditioned on `cond`."""
    bs = real.size(0)
    eps = torch.rand(bs, 1, device=device)                       # per-sample epsilon
    interp = (eps * real + (1 - eps) * fake).requires_grad_(True)
    score = critic(interp, cond)
    grads = torch.autograd.grad(
        outputs=score,
        inputs=interp,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]                                                          # d score / d interp
    grads = grads.view(bs, -1)
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()
```

---

## 2.6 The Property Oracle (evaluation model, not part of the GAN)

A separate, lightweight surrogate used **only for evaluation** — never inside the adversarial
loop. It is a small MLP mapping fingerprint → property, trained on the real dataset:

- Input: fingerprint $x \in \mathbb{R}^{2048}$ (continuous for training convenience).
- Output: one predicted property (e.g. $\hat{T_g}$), shape `[B, 1]`. With $d_c > 1$
  conditioning columns, train **one oracle per column** rather than one multi-output model
  (rationale in `docs/EVALUATION.md` Tier 3).
- Use: pass generated fingerprints through the oracle and compare the recovered property to
  the requested conditioning value $y$. Small error ⇒ the conditioning mechanism works. See
  `docs/EVALUATION.md`.

Keep the oracle honest: it is trained once on real data and frozen; it must not see synthetic
data during its own training, and it must not be used as a training signal for $G$.

---

## 2.7 Configuration surface

All architecture and training parameters are read from YAML (see `docs/REPO_STRUCTURE.md`).
The parameters the interactive simulator exposes map directly to config keys:

| UI control | Config key |
|---|---|
| Max Epochs | `train.epochs` |
| Generator LR | `train.optimizer.generator_lr` |
| Discriminator LR | `train.optimizer.discriminator_lr` |
| Target Parameter | conditioning column selected from `data.property_columns` |

---

## 2.8 Design rationale & known limitations

Read this before making assumptions the architecture does not support.

1. **Fingerprints are non-invertible.** Morgan fingerprints are hashed and lossy; there is no
   general map from a fingerprint back to a SMILES string or molecule. **Synthetic samples
   therefore live in feature space, not structure space.** This is acceptable — and correct —
   for the stated goal, because downstream property models consume fingerprints. If structure
   recovery ever becomes a requirement, that is a *different* project (e.g. a VAE/autoregressive
   model over SMILES or SELFIES, or a fingerprint→structure decoder), not a tweak to this one.

2. **Continuous relaxation of binary data.** The generator emits values in $(0,1)$ via
   sigmoid; real fingerprints are binary. Binarize (threshold 0.5) **only** for fingerprint
   metrics (Tanimoto, bit-activation stats). Feed the continuous output to the critic and to
   downstream models. This relaxation is the pragmatic compromise that makes gradient-based
   adversarial training viable on chemical data.

3. **FCD is not directly computable here.** Fréchet ChemNet Distance operates on SMILES via a
   pretrained ChemNet; with no SMILES for synthetic samples, FCD cannot be applied. Use the
   fingerprint-space distributional metrics (MMD, Fréchet-in-fingerprint-space, per-bit
   activation divergence) in `docs/EVALUATION.md` instead.

4. **Polymer SMILES contain attachment points.** Repeat-unit SMILES commonly use `*` / `[*]`
   dummy atoms. The featurizer must define and consistently apply a handling policy (see
   `docs/DATA.md`).

5. **Concatenation conditioning is the simplest choice.** It works and matches the spec.
   Projection-based conditioning (projection discriminator) is a documented alternative that
   can improve conditional fidelity, but is out of scope for the baseline.

6. **Small-data regime.** With only hundreds–thousands of real samples, the critic can
   memorize. Mitigations: strong regularization from the GP, conservative capacity, careful
   train/val/test splitting, and treating the downstream utility metric — not loss aesthetics —
   as the arbiter of success.
