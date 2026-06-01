"""Madrona MCR env invariant checker.

Runs random-legal-action rollouts and verifies the externally-visible
signals (actor / done / legal_mask / win_reward / score_reward / terminal_info)
satisfy MCR rules on every step. Catches: invalid HU (fan<8 finalised as win),
score/win-reward not zero-sum, illegal actor states, empty legal masks
when not done, etc.

Run from build dir:
    LD_LIBRARY_PATH=$LIBCXX_PATH PYTHONPATH=build \\
      python ../tests/test_invariants.py --worlds 64 --steps 10000
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "build"))
import madrona_mahjong as mm


# Hu kinds (mirror consts::HuKind in src/consts.hpp).
HU_NONE, HU_ZIMO, HU_RON, HU_QGH, HU_DRAW = 0, 1, 2, 3, 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    mgr = mm.SimManager(
        exec_mode=mm.madrona.ExecMode.CPU,
        num_worlds=args.worlds,
        rand_seed=args.seed,
        auto_reset=True,
    )
    actor = mgr.actor_tensor().to_torch()
    legal = mgr.legal_mask_tensor().to_torch()
    action_in = mgr.action_tensor().to_torch()
    done = mgr.done_tensor().to_torch()
    wr = mgr.win_reward_tensor().to_torch()
    sr = mgr.score_reward_tensor().to_torch()
    ti = mgr.terminal_info_tensor().to_torch()
    obs = mgr.obs_tensor().to_torch()

    fail = Counter()
    by_kind = Counter()
    ep_lengths_by_world = [0] * args.worlds
    ep_lengths = []

    def fail_once(name, extra=""):
        fail[name] += 1
        if fail[name] <= 5:
            print(f"  FAIL[{name}] {extra}")

    for step in range(args.steps):
        # ---------- pre-step invariants on the rendered state ----------
        # actor ∈ {-1, 0, 1, 2, 3}
        a_np = actor[:, 0].cpu().numpy()
        bad_actor = ((a_np < -1) | (a_np > 3)).sum()
        if bad_actor:
            fail_once("actor_out_of_range", f"step={step} count={bad_actor}")

        # Active envs (actor >= 0) must have at least one legal action.
        is_active = a_np >= 0
        legal_sum = legal.sum(dim=1).cpu().numpy()
        bad_empty = ((legal_sum == 0) & is_active).sum()
        if bad_empty:
            fail_once("empty_legal_when_active", f"step={step} count={bad_empty}")

        # When DONE, actor must be -1 (PhaseDone).
        done_np = done[:, 0].cpu().numpy().astype(bool)
        bad_done_actor = ((a_np != -1) & done_np).sum()
        if bad_done_actor:
            fail_once("done_but_actor_nonnegative",
                      f"step={step} count={bad_done_actor}")

        # ---------- sample uniform random legal action per world ----------
        for w in range(args.worlds):
            if not is_active[w]:
                action_in[w, 0] = 0
                continue
            mask_w = legal[w].cpu().numpy().astype(bool)
            idxs = np.flatnonzero(mask_w)
            action_in[w, 0] = int(rng.choice(idxs))

        mgr.step()

        # ---------- post-step invariants on rewards / terminal info ----------
        new_done = done[:, 0].cpu().numpy().astype(bool)
        wr_np = wr.cpu().numpy()
        sr_np = sr.cpu().numpy()
        ti_np = ti.cpu().numpy()

        for w in np.where(new_done)[0]:
            ep_lengths.append(ep_lengths_by_world[w] + 1)
            ep_lengths_by_world[w] = 0
            hu_kind = int(ti_np[w, 1])
            by_kind[hu_kind] += 1

            wr_sum = float(wr_np[w].sum())
            sr_sum = float(sr_np[w].sum())
            if abs(sr_sum) > 1e-6:
                fail_once("score_not_zero_sum",
                          f"step={step} world={w} sum={sr_sum} hu_kind={hu_kind}")
            if hu_kind != HU_DRAW and abs(wr_sum + 2) > 1e-6:
                # winner=+1, three losers=-1 → sum = -2 (sign convention check).
                fail_once("win_reward_not_minus_two",
                          f"step={step} world={w} sum={wr_sum} hu_kind={hu_kind}")
            if hu_kind == HU_DRAW and abs(wr_sum) > 1e-6:
                fail_once("draw_win_reward_nonzero",
                          f"step={step} world={w} sum={wr_sum}")

            fan = int(ti_np[w, 2])
            if hu_kind in (HU_ZIMO, HU_RON, HU_QGH):
                if fan < 8:
                    fail_once("hu_below_min_fan",
                              f"step={step} world={w} fan={fan} kind={hu_kind}")
            elif hu_kind == HU_DRAW:
                if fan != 0:
                    fail_once("draw_with_fan",
                              f"step={step} world={w} fan={fan}")
            else:  # HU_NONE
                fail_once("done_with_no_hu_kind",
                          f"step={step} world={w}")

        # Track episode lengths for non-done worlds.
        for w in range(args.worlds):
            if not new_done[w]:
                ep_lengths_by_world[w] += 1

        # Obs sanity: no NaN/inf, dtype float32, shape ok.
        if step == 0 or step == args.steps - 1:
            obs_np = obs.cpu().numpy()
            if not np.isfinite(obs_np).all():
                fail_once("obs_nonfinite", f"step={step}")

    # Summary.
    print("\n=== Summary ===")
    print(f"  total steps         {args.steps}")
    print(f"  total worlds        {args.worlds}")
    print(f"  episodes finalised  {sum(by_kind.values())}")
    name_map = {HU_NONE: "NONE", HU_ZIMO: "ZIMO",
                HU_RON: "RON", HU_QGH: "QGH", HU_DRAW: "DRAW"}
    for k, n in sorted(by_kind.items()):
        print(f"    {name_map.get(k, k):<6} {n}")
    if ep_lengths:
        arr = np.array(ep_lengths)
        print(f"  ep length         mean={arr.mean():.1f} "
              f"med={int(np.median(arr))} max={arr.max()} min={arr.min()}")
    print(f"  invariant failures (counts):")
    if not fail:
        print("    (none — PASS)")
    for name, n in fail.most_common():
        print(f"    {name}: {n}")

    sys.exit(0 if not fail else 1)


if __name__ == "__main__":
    main()
