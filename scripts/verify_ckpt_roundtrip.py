"""Verify checkpoint save/load round-trip preserves model behavior.

  1. Train trainer A for 1 iter, save checkpoint.
  2. Create trainer B, load checkpoint.
  3. Both should produce IDENTICAL outputs on the same obs.
  4. Also test loading a bare state_dict (no PPO state).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import MadronaVecEnv  # noqa: E402
from model import MODEL_REGISTRY  # noqa: E402
from training import PPOConfig, PPOTrainer  # noqa: E402


def main() -> int:
    print("=== Checkpoint round-trip ===")
    cfg = PPOConfig(
        num_envs=4, rollout_steps=16, total_iterations=1, ppo_epochs=2,
        chunk_size=64, lr=1e-3, model="token", device="cpu", seed=42,
    )
    trainer_a = PPOTrainer(cfg)
    # one tiny "train" step to perturb weights from init
    batch, _ = trainer_a.collect_rollout()
    trainer_a.ppo_update(batch)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_full = Path(tmp) / "full.pt"
        ckpt_bare = Path(tmp) / "bare.pt"
        torch.save(
            {
                "iteration": 1,
                "model_state": trainer_a.model.state_dict(),
                "optim_state": trainer_a.optimizer.state_dict(),
                "cfg": cfg.__dict__,
            }, ckpt_full,
        )
        torch.save(trainer_a.model.state_dict(), ckpt_bare)

        # --- Load via PPOTrainer ---
        trainer_b = PPOTrainer(cfg)
        it = trainer_b.load_checkpoint(str(ckpt_full), restore_optim=True)
        print(f"  full ckpt loaded; iteration={it}")
        assert it == 1

        # Confirm model identical
        max_diff = 0.0
        for (n, p_a), p_b in zip(
            trainer_a.model.named_parameters(),
            trainer_b.model.parameters(),
        ):
            d = (p_a - p_b).abs().max().item()
            max_diff = max(max_diff, d)
        print(f"  model param max |Δ|={max_diff:.3e}  (must be 0)")
        assert max_diff == 0.0

        # Confirm matching outputs on same obs
        env = MadronaVecEnv(num_envs=4, device="cpu", seed=99)
        snap = env.reset()
        for _ in range(10):
            snap = env.step(snap["legal_mask"].float().argmax(dim=1))
        with torch.no_grad():
            la, va = trainer_a.model(snap["observation"], snap["action_history"])
            lb, vb = trainer_b.model(snap["observation"], snap["action_history"])
        d_l = (la - lb).abs().max().item()
        d_v = (va - vb).abs().max().item()
        print(f"  output  max |Δlogits|={d_l:.3e}  max |Δvalue|={d_v:.3e}  (must be 0)")
        assert d_l == 0.0 and d_v == 0.0

        # --- Load bare state_dict ---
        trainer_c = PPOTrainer(cfg)
        it_c = trainer_c.load_checkpoint(str(ckpt_bare), restore_optim=True)
        print(f"  bare ckpt loaded; iteration={it_c}  (expected 0)")
        assert it_c == 0
        max_diff = 0.0
        for (n, p_a), p_c in zip(
            trainer_a.model.named_parameters(),
            trainer_c.model.parameters(),
        ):
            d = (p_a - p_c).abs().max().item()
            max_diff = max(max_diff, d)
        print(f"  bare-loaded params max |Δ|={max_diff:.3e}")
        assert max_diff == 0.0

    print("\n✓ checkpoint save/load preserves model exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
