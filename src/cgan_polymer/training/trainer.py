"""WGAN-GP training loop (ARCHITECTURE.md §2.3-2.4, EVALUATION.md Tier 1).

:class:`Trainer` runs the reference loop: for every real batch, ``n_critic`` critic updates
(fresh noise each time) followed by one generator update, with Adam using the configured
betas and learning rates. Lipschitz control is the gradient penalty only; there is no
weight clipping (CLAUDE.md §3).

* **AMP** (``train.amp``) applies only on CUDA: forward passes run under float16 autocast
  with a ``GradScaler`` per optimizer, while the gradient penalty is always computed in
  float32 with autocast off, so its input-gradients cannot underflow. On CPU the flag is
  ignored with a warning.
* **Tier-1 logging**: critic/generator loss, the Wasserstein estimate ``E[D(x)] -
  E[D(G(z))]``, GP magnitude, and the mean critic gradient norm on interpolates are logged
  every ``train.log.log_every_steps`` generator steps and as per-epoch means.
* **Fail loud**: any non-finite loss aborts the run with :class:`FloatingPointError`.

Hooks: ``callbacks`` (e.g. :class:`~cgan_polymer.training.callbacks.CheckpointCallback`)
run at each epoch end, and an optional ``eval_fn(generator, epoch) -> metrics`` runs every
``train.log.eval_every_epochs`` epochs (and on the last) so evaluation can feed the
selection metric.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import torch
from torch.utils.data import DataLoader

from cgan_polymer.models.discriminator import Critic
from cgan_polymer.models.generator import Generator
from cgan_polymer.training.losses import critic_loss, generator_loss, gradient_penalty

logger = logging.getLogger(__name__)

Metrics = dict[str, float]
EvalFn = Callable[[Generator, int], Metrics]


class Callback(Protocol):
    """Called at the end of every epoch with that epoch's metrics."""

    def on_epoch_end(self, trainer: Trainer, epoch: int, metrics: Metrics, is_last: bool) -> None:
        """Handle the end of ``epoch`` (1-based)."""


class WandbRun(Protocol):
    """The subset of a W&B run the trainer uses (``wandb.init(...)`` return value)."""

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        """Log a metrics dict at ``step``."""


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(flag)


def _check_finite(name: str, value: torch.Tensor, epoch: int, step: int) -> None:
    """Abort loudly on a NaN/Inf loss (EVALUATION.md Tier 1 guard)."""
    if not torch.isfinite(value).all():
        raise FloatingPointError(
            f"Non-finite {name} ({value.item()}) at epoch {epoch}, generator step {step}; "
            "aborting the run."
        )


class Trainer:
    """Conditional WGAN-GP trainer.

    Args:
        cfg: Resolved config (reads ``model``, ``train``, and ``eval.binarize_threshold``).
        loaders: ``(train, val, test)`` loaders yielding ``(fingerprint [B, fp_dim],
            condition [B, d_c])``. Built with ``make_loaders(cfg)`` when omitted.
        device: ``"auto"`` (default: CUDA if available), ``"cpu"``, ``"cuda"``, ...
        run: W&B run (or any object with ``log(dict, step=)``); None disables W&B logging.
        callbacks: Objects with ``on_epoch_end(trainer, epoch, metrics, is_last)``.
        eval_fn: Optional ``eval_fn(generator, epoch) -> metrics`` merged into epoch metrics.

    Raises:
        ValueError: ``train.optimizer.name`` is not ``"adam"``.
    """

    def __init__(
        self,
        cfg: Any,
        loaders: tuple[DataLoader, DataLoader, DataLoader] | None = None,
        *,
        device: str | torch.device | None = "auto",
        run: WandbRun | None = None,
        callbacks: Sequence[Callback] = (),
        eval_fn: EvalFn | None = None,
    ) -> None:
        if loaders is None:
            from cgan_polymer.data.dataset import make_loaders

            loaders = make_loaders(cfg)
        self.cfg = cfg
        self.train_loader, self.val_loader, self.test_loader = loaders
        self.device = _resolve_device(device)
        self.run = run
        self.callbacks = list(callbacks)
        self.eval_fn = eval_fn

        train_cfg = cfg.train
        self.epochs: int = train_cfg.epochs
        self.n_critic: int = train_cfg.n_critic
        self.lambda_gp: float = train_cfg.lambda_gp
        self.z_dim: int = cfg.model.z_dim
        self.log_every_steps: int = train_cfg.log.log_every_steps
        self.sample_every_epochs: int = train_cfg.log.sample_every_epochs
        self.eval_every_epochs: int = train_cfg.log.eval_every_epochs
        self.binarize_threshold: float = cfg.eval.binarize_threshold

        self.generator = Generator.from_config(cfg).to(self.device)
        self.critic = Critic.from_config(cfg).to(self.device)

        opt_cfg = train_cfg.optimizer
        if opt_cfg.name.lower() != "adam":
            raise ValueError(f"Unsupported optimizer '{opt_cfg.name}' (adam).")
        betas = tuple(float(b) for b in opt_cfg.betas)
        self.opt_g = torch.optim.Adam(
            self.generator.parameters(), lr=opt_cfg.generator_lr, betas=betas
        )
        self.opt_d = torch.optim.Adam(
            self.critic.parameters(), lr=opt_cfg.discriminator_lr, betas=betas
        )

        self.amp = bool(train_cfg.amp) and self.device.type == "cuda"
        if train_cfg.amp and not self.amp:
            logger.warning("train.amp is set but device is %s; running in float32.", self.device)
        self.scaler_g = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.scaler_d = torch.amp.GradScaler("cuda", enabled=self.amp)

        self.epoch = 0
        self.global_step = 0  # generator updates
        self.history: list[Metrics] = []

    def _autocast(self) -> torch.autocast:
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp)

    def _noise(self, batch_size: int) -> torch.Tensor:
        return torch.randn(batch_size, self.z_dim, device=self.device)

    def _critic_step(self, real: torch.Tensor, cond: torch.Tensor) -> Metrics:
        """One critic update. ``real: [B, fp_dim]``, ``cond: [B, d_c]``."""
        with torch.no_grad(), self._autocast():
            fake = self.generator(self._noise(real.size(0)), cond)
        with self._autocast():
            d_real = self.critic(real, cond).float().mean()
            d_fake = self.critic(fake, cond).float().mean()
        with torch.autocast(device_type=self.device.type, enabled=False):
            gp, grad_norm = gradient_penalty(
                self.critic,
                real.float(),
                fake.float(),
                cond.float(),
                self.device,
                return_grad_norm=True,
            )
        loss = critic_loss(d_real, d_fake, gp, self.lambda_gp)
        _check_finite("critic loss", loss, self.epoch, self.global_step)

        self.opt_d.zero_grad(set_to_none=True)
        self.scaler_d.scale(loss).backward()
        self.scaler_d.step(self.opt_d)
        self.scaler_d.update()
        return {
            "critic_loss": loss.item(),
            "wasserstein": (d_real - d_fake).item(),
            "gp": gp.item(),
            "critic_grad_norm": grad_norm.item(),
        }

    def _generator_step(self, cond: torch.Tensor) -> Metrics:
        """One generator update; critic weights are frozen. ``cond: [B, d_c]``."""
        _set_requires_grad(self.critic, False)
        try:
            with self._autocast():
                fake = self.generator(self._noise(cond.size(0)), cond)
                loss = generator_loss(self.critic(fake, cond).float().mean())
            _check_finite("generator loss", loss, self.epoch, self.global_step)
            self.opt_g.zero_grad(set_to_none=True)
            self.scaler_g.scale(loss).backward()
            self.scaler_g.step(self.opt_g)
            self.scaler_g.update()
        finally:
            _set_requires_grad(self.critic, True)
        return {"generator_loss": loss.item()}

    @torch.no_grad()
    def sample_stats(self, loader: DataLoader | None = None) -> Metrics:
        """Per-epoch sample statistics on ``loader`` (default: val) conditions.

        Generates one fingerprint per real row, binarizes at ``eval.binarize_threshold``
        (CLAUDE.md §9), and compares
        the mean number of set bits with the real fingerprints. Returns ``sample/*`` metrics.
        """
        loader = loader or self.val_loader
        was_training = self.generator.training
        self.generator.eval()
        fake_bits, real_bits = [], []
        for real, cond in loader:
            real, cond = real.to(self.device), cond.to(self.device)
            fake = self.generator(self._noise(real.size(0)), cond)
            fake_bits.append((fake > self.binarize_threshold).float().sum(dim=1))
            real_bits.append(real.sum(dim=1))
        if was_training:
            self.generator.train()
        fake_all, real_all = torch.cat(fake_bits), torch.cat(real_bits)
        return {
            "sample/mean_bits_set": fake_all.mean().item(),
            "sample/real_mean_bits_set": real_all.mean().item(),
            "sample/all_zero_frac": (fake_all == 0).float().mean().item(),
        }

    def state_dict(self) -> dict[str, Any]:
        """Generator, critic, optimizer, and AMP-scaler states plus progress counters."""
        return {
            "generator": self.generator.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "scaler_g": self.scaler_g.state_dict(),
            "scaler_d": self.scaler_d.state_dict(),
            "epoch": self.epoch,
            "global_step": self.global_step,
        }

    def _log(self, metrics: Metrics) -> None:
        if self.run is not None:
            self.run.log(metrics, step=self.global_step)

    def fit(self) -> list[Metrics]:
        """Train for ``train.epochs`` epochs.

        Returns:
            One metrics dict per epoch (means of the per-step Tier-1 metrics under
            ``train/*``, plus ``sample/*`` and any ``eval_fn`` metrics on those epochs).

        Raises:
            FloatingPointError: A critic or generator loss became NaN/Inf.
        """
        self.generator.train()
        self.critic.train()
        logger.info(
            "Training %d epochs on %s (amp=%s, n_critic=%d, %d batches/epoch)",
            self.epochs,
            self.device,
            self.amp,
            self.n_critic,
            len(self.train_loader),
        )
        for epoch in range(1, self.epochs + 1):
            self.epoch = epoch
            sums: defaultdict[str, float] = defaultdict(float)
            counts: defaultdict[str, int] = defaultdict(int)
            for real, cond in self.train_loader:
                real, cond = real.to(self.device), cond.to(self.device)
                step_metrics: list[Metrics] = [
                    self._critic_step(real, cond) for _ in range(self.n_critic)
                ]
                step_metrics.append(self._generator_step(cond))
                self.global_step += 1

                merged: defaultdict[str, list[float]] = defaultdict(list)
                for metrics in step_metrics:
                    for key, value in metrics.items():
                        merged[key].append(value)
                step_means = {f"train/{k}": sum(v) / len(v) for k, v in merged.items()}
                for key, value in step_means.items():
                    sums[key] += value
                    counts[key] += 1
                if self.global_step % self.log_every_steps == 0:
                    self._log(step_means)

            is_last = epoch == self.epochs
            epoch_metrics: Metrics = {f"{k}_epoch": sums[k] / counts[k] for k in sums}
            epoch_metrics["epoch"] = epoch
            if epoch % self.sample_every_epochs == 0 or is_last:
                epoch_metrics.update(self.sample_stats())
            if self.eval_fn is not None and (epoch % self.eval_every_epochs == 0 or is_last):
                epoch_metrics.update(self.eval_fn(self.generator, epoch))
            self._log(epoch_metrics)
            self.history.append(epoch_metrics)
            logger.info(
                "epoch %d/%d | W %.4f | D %.4f | G %.4f | GP %.4f | |grad| %.3f",
                epoch,
                self.epochs,
                epoch_metrics["train/wasserstein_epoch"],
                epoch_metrics["train/critic_loss_epoch"],
                epoch_metrics["train/generator_loss_epoch"],
                epoch_metrics["train/gp_epoch"],
                epoch_metrics["train/critic_grad_norm_epoch"],
            )
            for callback in self.callbacks:
                callback.on_epoch_end(self, epoch, epoch_metrics, is_last)
        return self.history
