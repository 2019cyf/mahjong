"""Verify env determinism: 1-env vs 1000-env should match step-by-step for env 0.

Same seed, same action sequence on env 0 — the env 0 state in the batched
run must match the standalone env exactly across 100 steps.

Mismatches would indicate cross-env state leaks in the simulator (shared RNG,
shared buffers, etc.).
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


def first_legal(legal_mask: torch.Tensor) -> torch.Tensor:
    """Deterministically pick the first legal action per env."""
    return legal_mask.float().argmax(dim=1)


def random_legal_actions(
    legal_mask: torch.Tensor, gen: torch.Generator, hu_bias: bool = True,
) -> torch.Tensor:
    """Random legal action, optionally HU-forced when HU is legal."""
    rand = torch.rand(legal_mask.shape, generator=gen)
    rand = torch.where(legal_mask, rand, torch.full_like(rand, -1.0))
    if hu_bias:
        hu_legal = legal_mask[:, IDX_HU]
        rand[:, IDX_HU] = torch.where(
            hu_legal, torch.full((legal_mask.shape[0],), 2.0), rand[:, IDX_HU],
        )
    return rand.argmax(dim=1)


def main() -> int:
    SEED = 12345
    NUM_STEPS = 100
    BIG_N = 1000
    TARGET_ENV = 0  # the index we compare against the standalone run

    print(f"=== Determinism test: env(num_envs=1) vs env(num_envs={BIG_N})[{TARGET_ENV}] ===")
    print(f"    seed={SEED}, num_steps={NUM_STEPS}")

    env1 = MadronaVecEnv(num_envs=1, device="cpu", seed=SEED)
    env_big = MadronaVecEnv(num_envs=BIG_N, device="cpu", seed=SEED)

    snap1 = env1.reset()
    snap_big = env_big.reset()

    def env0_view(snap, key):
        v = snap[key]
        if v.dim() == 0:
            return v
        return v[TARGET_ENV : TARGET_ENV + 1]

    def check_match(t: int, label: str) -> dict:
        """Returns dict of {field: bool ok}."""
        results = {}
        for k in ("observation", "legal_mask", "actor", "action_history"):
            v1 = snap1[k][0:1] if snap1[k].dim() >= 1 else snap1[k]
            vb = env0_view(snap_big, k)
            ok = bool(torch.equal(v1.contiguous(), vb.contiguous()))
            results[k] = ok
        # Step return: done / win_reward / score_reward
        if "done" in snap1:
            for k in ("done", "win_reward", "score_reward"):
                ok = bool(torch.equal(snap1[k][0:1].contiguous(), env0_view(snap_big, k).contiguous()))
                results[k] = ok
        return results

    # ----- Step 0 check (post-reset, pre-step-1) -----
    r0 = check_match(0, "initial")
    print(f"  t=0 (initial): " + " ".join(f"{k}={'✓' if v else '✗'}" for k, v in r0.items()))
    if not all(r0.values()):
        print("  ⚠ initial state diverges — abort.")
        return 1

    # ----- Loop steps -----
    gen_big = torch.Generator().manual_seed(7)
    all_ok = True
    div_step = None
    for t in range(1, NUM_STEPS + 1):
        # Use a deterministic action for env 0 (and the matching slot in env_big).
        a0 = first_legal(snap1["legal_mask"])               # [1]

        # For env_big, env 0 gets a0; the other 999 get random legal actions.
        a_big = random_legal_actions(snap_big["legal_mask"], gen_big, hu_bias=True)
        a_big[TARGET_ENV] = int(a0[0].item())

        snap1 = env1.step(a0)
        snap_big = env_big.step(a_big)

        r = check_match(t, f"step {t}")
        if not all(r.values()):
            all_ok = False
            div_step = t
            failed = [k for k, v in r.items() if not v]
            print(f"  ✗ t={t} diverged: {failed}")
            # Dump first divergence details
            for k in failed:
                v1 = snap1[k][0:1].contiguous()
                vb = env0_view(snap_big, k).contiguous()
                if k == "observation":
                    diff_idx = (v1 != vb).nonzero(as_tuple=False)
                    print(f"    {k}: first divergent indices (up to 8): {diff_idx[:8].tolist()}")
                    print(f"    v1[diff[0]]={v1.flatten()[diff_idx[0]].item() if len(diff_idx) else '?'}")
                    print(f"    vb[diff[0]]={vb.flatten()[diff_idx[0]].item() if len(diff_idx) else '?'}")
                else:
                    print(f"    {k}: v1={v1.tolist()}, vb={vb.tolist()}")
            break

    if all_ok:
        print(f"\n✓ All {NUM_STEPS} steps: env(num_envs=1) and env(num_envs={BIG_N})[0] produce IDENTICAL state.")
        # Show some quick stats from the standalone env's progress.
        print(f"  env1 final state: actor={snap1['actor'].tolist()}  "
              f"history_filled={(snap1['action_history'][0, :, 0] >= 0).sum().item()}  "
              f"done_so_far(env1 has only 1 env, count of step1's done)?")
        return 0
    else:
        print(f"\n✗ Divergence detected at step {div_step}.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
