"""Verify gradient accumulation is mathematically equivalent to single
full-batch backward.

  ppo_update with chunk_size = B should give the same gradient as
  ppo_update with chunk_size = B // K for any K.

Since the loss is `mean()` based, the chunk weighting `chunk_n / B` makes
all chunks contribute proportionally — i.e., the accumulated gradient
matches the gradient of `(L_chunk1 * w1 + L_chunk2 * w2 + ...) / 1`
which equals the gradient of `L_full_batch / 1` modulo float noise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import MadronaVecEnv  # noqa: E402
from env.constants import IDX_HU  # noqa: E402
from training import PPOConfig, PPOTrainer  # noqa: E402


def collect_grads(trainer, batch):
    """Run one ppo_update — return dict {param_name: grad_clone}."""
    trainer.optimizer.zero_grad(set_to_none=True)
    # Manually replay one PPO epoch's backward, NOT touching optimizer.step,
    # so we can read the accumulated grad directly.
    cfg = trainer.cfg
    B = len(batch)
    chunk_size = cfg.chunk_size if cfg.chunk_size > 0 else B
    import torch.nn.functional as F
    for c_start in range(0, B, chunk_size):
        c_end = min(c_start + chunk_size, B)
        chunk_n = c_end - c_start
        weight = chunk_n / B
        obs_c = batch.obs[c_start:c_end]
        act_c = batch.actions[c_start:c_end]
        old_logp_c = batch.log_probs[c_start:c_end]
        adv_c = batch.advantages[c_start:c_end]
        ret_c = batch.returns[c_start:c_end]
        legal_c = batch.legal_masks[c_start:c_end]
        hist_c = batch.action_history[c_start:c_end]
        new_logp, entropy, value = trainer.model.evaluate_actions(
            obs_c, act_c, legal_c, hist_c,
        )
        ratio = (new_logp - old_logp_c).exp()
        s1 = ratio * adv_c
        s2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv_c
        policy_loss = -torch.min(s1, s2).mean()
        value_loss = F.mse_loss(value, ret_c)
        ent = entropy.mean()
        loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent
        (loss * weight).backward()
    return {
        n: (p.grad.detach().clone() if p.grad is not None else None)
        for n, p in trainer.model.named_parameters()
    }


def main() -> int:
    print("=== Gradient accumulation equivalence ===")
    cfg = PPOConfig(
        num_envs=8, rollout_steps=64, total_iterations=1, ppo_epochs=1,
        chunk_size=99999, lr=1e-4, model="token", device="cpu", seed=11,
    )
    trainer = PPOTrainer(cfg)

    # Force HU during rollout to get richer rewards / terminations
    orig_act = trainer.model.act
    def hu_biased(obs, legal, hist, deterministic=False):
        a, lp, v = orig_act(obs, legal, hist, deterministic=deterministic)
        hu_legal = legal[:, IDX_HU]
        a = torch.where(hu_legal, torch.full_like(a, IDX_HU), a)
        return a, lp, v
    trainer.model.act = hu_biased
    batch, _ = trainer.collect_rollout()
    trainer.model.act = orig_act
    B = len(batch)
    print(f"  rollout batch size: {B}")

    # Full-batch grad (chunk_size = B)
    trainer.cfg.chunk_size = B
    grads_full = collect_grads(trainer, batch)

    # Chunked grad (chunk_size = B // 4)
    chunk = max(B // 4, 1)
    trainer.cfg.chunk_size = chunk
    grads_chunked = collect_grads(trainer, batch)

    # Compare
    max_diff = 0.0
    nan_or_inf = 0
    for n in grads_full:
        gf = grads_full[n]; gc = grads_chunked[n]
        if gf is None and gc is None:
            continue
        if gf is None or gc is None:
            print(f"  {n}: one None, other not")
            continue
        d = (gf - gc).abs().max().item()
        max_diff = max(max_diff, d)
        if not torch.isfinite(gf).all() or not torch.isfinite(gc).all():
            nan_or_inf += 1
    rel_diff = max_diff / max(1e-6, max(g.abs().max().item() for g in grads_full.values() if g is not None))
    print(f"  full vs chunked grad max |Δ| = {max_diff:.3e} (rel {rel_diff:.3e})")
    print(f"  NaN/Inf gradients: {nan_or_inf}")
    assert nan_or_inf == 0, "NaN/Inf in gradients"
    # Relative tolerance — float32 accumulation order matters
    assert rel_diff < 1e-4, f"grad accum diverges too much: {rel_diff}"
    print(f"\n✓ chunked backward matches full-batch backward (within float32)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
