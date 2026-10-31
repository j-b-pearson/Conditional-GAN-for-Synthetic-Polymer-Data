"""Tests for the WGAN-GP trainer (T3.2). Tiny models, CPU, mocked W&B run."""

from __future__ import annotations

import copy
import logging
import math
from unittest.mock import MagicMock

import pytest
import torch

from cgan_polymer.data.preprocess import build_processed
from cgan_polymer.training.trainer import Trainer
from cgan_polymer.utils.seed import seed_everything
from conftest import TINY_TRAINING

TIER1_KEYS = {
    "train/critic_loss",
    "train/generator_loss",
    "train/wasserstein",
    "train/gp",
    "train/critic_grad_norm",
}


@pytest.fixture
def tiny_cfg(make_config):
    """Tiny-model config whose processed data (64-bit fingerprints) is already built."""
    cfg = make_config(copy.deepcopy(TINY_TRAINING))
    build_processed(cfg)
    return cfg


def _trainer(cfg, **kwargs) -> Trainer:
    return Trainer(cfg, device="cpu", **kwargs)


def test_smoke_fit_runs_and_logs_tier1_metrics(tiny_cfg) -> None:
    """A tiny CPU run completes, every metric is finite, and Tier-1 metrics reach W&B."""
    run = MagicMock()
    trainer = _trainer(tiny_cfg, run=run)

    history = trainer.fit()

    n_batches = len(trainer.train_loader)
    assert len(history) == tiny_cfg.train.epochs
    assert trainer.global_step == tiny_cfg.train.epochs * n_batches
    for epoch_metrics in history:
        assert all(math.isfinite(v) for v in epoch_metrics.values())
        assert {f"{k}_epoch" for k in TIER1_KEYS} <= epoch_metrics.keys()
        assert "sample/mean_bits_set" in epoch_metrics
    step_logs = [c for c in run.log.call_args_list if TIER1_KEYS <= c.args[0].keys()]
    assert len(step_logs) == trainer.global_step  # log_every_steps == 1
    assert all("step" in c.kwargs for c in run.log.call_args_list)


def test_critic_updates_n_critic_times_per_generator_update(tiny_cfg) -> None:
    """The optimizer step counts follow the n_critic ratio exactly."""
    trainer = _trainer(tiny_cfg)
    counts = {"d": 0, "g": 0}
    step_d, step_g = trainer.opt_d.step, trainer.opt_g.step

    def count_d(*args, **kwargs):
        counts["d"] += 1
        return step_d(*args, **kwargs)

    def count_g(*args, **kwargs):
        counts["g"] += 1
        return step_g(*args, **kwargs)

    trainer.opt_d.step, trainer.opt_g.step = count_d, count_g
    trainer.fit()

    assert counts["g"] == trainer.global_step
    assert counts["d"] == tiny_cfg.train.n_critic * trainer.global_step


def test_adam_uses_configured_betas_and_learning_rates(tiny_cfg) -> None:
    """Both optimizers are Adam with the betas/LRs from train.optimizer."""
    trainer = _trainer(tiny_cfg)
    opt_cfg = tiny_cfg.train.optimizer

    for optimizer, lr in (
        (trainer.opt_g, opt_cfg.generator_lr),
        (trainer.opt_d, opt_cfg.discriminator_lr),
    ):
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.param_groups[0]["betas"] == tuple(opt_cfg.betas)
        assert optimizer.param_groups[0]["lr"] == lr


def test_amp_is_disabled_with_a_warning_on_cpu(tiny_cfg, caplog) -> None:
    """train.amp only applies on CUDA; on CPU it is ignored loudly, not silently."""
    assert tiny_cfg.train.amp
    with caplog.at_level(logging.WARNING, logger="cgan_polymer.training.trainer"):
        trainer = _trainer(tiny_cfg)

    assert trainer.amp is False
    assert "train.amp" in caplog.text


def test_non_finite_loss_aborts(tiny_cfg) -> None:
    """A NaN critic score aborts the run with FloatingPointError."""
    trainer = _trainer(tiny_cfg)
    trainer.critic.forward = lambda x, cond: x.sum(dim=1, keepdim=True) * float("nan")

    with pytest.raises(FloatingPointError, match="Non-finite critic loss"):
        trainer.fit()


def test_generator_step_restores_critic_grad_flags(tiny_cfg) -> None:
    """Critic weights are frozen only during the generator update."""
    trainer = _trainer(tiny_cfg)
    _real, cond = next(iter(trainer.train_loader))

    trainer._generator_step(cond)

    assert all(p.requires_grad for p in trainer.critic.parameters())
    assert all(p.grad is None for p in trainer.critic.parameters())  # no wasted critic grads
    assert any(p.grad is not None for p in trainer.generator.parameters())


def test_callbacks_and_eval_fn_run_on_schedule(tiny_cfg) -> None:
    """Callbacks fire every epoch (is_last on the final one); eval metrics are merged."""
    callback = MagicMock()
    eval_calls = []

    def eval_fn(generator, epoch):
        eval_calls.append(epoch)
        return {"eval/metric": float(epoch)}

    trainer = _trainer(tiny_cfg, callbacks=[callback], eval_fn=eval_fn)
    history = trainer.fit()

    epochs = tiny_cfg.train.epochs
    assert eval_calls == list(range(1, epochs + 1))
    assert history[-1]["eval/metric"] == float(epochs)
    assert callback.on_epoch_end.call_count == epochs
    assert [c.args[3] for c in callback.on_epoch_end.call_args_list] == [False] * (epochs - 1) + [
        True
    ]


def test_same_seed_gives_identical_runs(tiny_cfg) -> None:
    """Seeded CPU runs are reproducible end to end."""
    seed_everything(tiny_cfg.train.seed)
    first = _trainer(tiny_cfg).fit()
    seed_everything(tiny_cfg.train.seed)
    second = _trainer(tiny_cfg).fit()

    assert first == second


def test_state_dict_has_everything_needed_to_resume(tiny_cfg) -> None:
    """state_dict carries both networks, both optimizers, AMP scalers, and counters."""
    state = _trainer(tiny_cfg).state_dict()

    assert {"generator", "critic", "opt_g", "opt_d", "scaler_g", "scaler_d"} <= state.keys()
    assert state["epoch"] == 0 and state["global_step"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="AMP path needs CUDA")
def test_amp_fit_on_cuda_is_finite(tiny_cfg) -> None:
    """On CUDA, AMP is active and training stays finite (GP computed in float32)."""
    trainer = Trainer(tiny_cfg, device="cuda")

    history = trainer.fit()

    assert trainer.amp is True
    assert all(math.isfinite(v) for m in history for v in m.values())


def test_sample_stats_binarize_at_the_configured_threshold(make_config) -> None:
    """eval.binarize_threshold drives sample_stats: above every sigmoid output, all rows are empty."""
    overrides = copy.deepcopy(TINY_TRAINING)
    overrides["eval"]["binarize_threshold"] = 1.0  # sigmoid output is always < 1
    cfg = make_config(overrides)
    build_processed(cfg)

    stats = _trainer(cfg).sample_stats()

    assert stats["sample/mean_bits_set"] == 0.0
    assert stats["sample/all_zero_frac"] == 1.0
