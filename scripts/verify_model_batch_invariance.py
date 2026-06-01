"""Verify model output is batch-size-invariant.

Take a single (obs, history) sample. Stack it into a batch of size B. Compare:
  - Single-sample logits vs first-of-batch logits  → must match exactly
  - Single value vs first-of-batch value          → must match exactly

If they diverge, the model has some bug where a sample's processing depends
on its neighbors (e.g., bad reduction over batch dim, missing attention mask).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import MadronaVecEnv  # noqa: E402
from model import MODEL_REGISTRY  # noqa: E402


def main() -> int:
    print("=== Model batch-size invariance ===")
    torch.manual_seed(7)
    model = MODEL_REGISTRY["token"]()
    model.eval()

    # Generate a snap from a single env
    env = MadronaVecEnv(num_envs=1, device="cpu", seed=11)
    snap = env.reset()
    for _ in range(15):
        snap = env.step(snap["legal_mask"].float().argmax(dim=1))

    obs1 = snap["observation"]                # [1, OBS_LEN]
    legal1 = snap["legal_mask"]               # [1, A]
    hist1 = snap["action_history"]            # [1, MAX_HISTORY, 3]

    with torch.no_grad():
        logits1, value1 = model(obs1, hist1)
        a1, lp1, v1 = model.act(obs1, legal1, hist1, deterministic=True)

    # Now replicate to batch size 64 and check first-of-batch matches single
    for B in (4, 16, 64, 256):
        obs_b = obs1.expand(B, -1).contiguous()
        legal_b = legal1.expand(B, -1).contiguous()
        hist_b = hist1.expand(B, -1, -1).contiguous()

        with torch.no_grad():
            logits_b, value_b = model(obs_b, hist_b)
            a_b, lp_b, v_b = model.act(obs_b, legal_b, hist_b, deterministic=True)

        d_logits = (logits1[0] - logits_b[0]).abs().max().item()
        d_value = (value1[0] - value_b[0]).abs().max().item()
        d_lp = (lp1[0] - lp_b[0]).abs().max().item()
        actions_eq = bool((a1[0] == a_b[0]).all())

        print(f"  B={B:>4}  max |Δlogits|={d_logits:.3e}  "
              f"max |Δvalue|={d_value:.3e}  max |Δlp|={d_lp:.3e}  "
              f"action_eq={actions_eq}")
        assert d_logits < 1e-5
        assert d_value < 1e-5
        assert actions_eq

    print("\n✓ model output is invariant to batch size")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
