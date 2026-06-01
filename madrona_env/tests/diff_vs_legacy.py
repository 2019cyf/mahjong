"""Statistical diff: Madrona env vs legacy TensorMahjongEngine.

Both engines run K episodes of uniform-random-legal-action self-play. We
compare aggregate behaviour:
  - HU rate / draw rate
  - Episode length distribution (mean, median, percentiles)
  - Fan distribution conditional on HU
  - HU kind breakdown (zimo / ron / qgh)

The fan calculator itself has already been proven byte-equal across 1M
random hands (tests/fan_diff.py), so any divergence here points at the
state machine, claim resolution, kong handling, or legal-mask logic.

Run from build dir:
    LD_LIBRARY_PATH=$LIBCXX_PATH PYTHONPATH=build \\
      python ../tests/diff_vs_legacy.py --episodes 2000
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "madrona_env"
sys.path.insert(0, str(HERE / "build"))
sys.path.insert(0, str(REPO))  # so we can import env.vec_env from legacy

import madrona_mahjong as mm


HU_NONE, HU_ZIMO, HU_RON, HU_QGH, HU_DRAW = 0, 1, 2, 3, 4
KIND_NAME = {HU_NONE: "NONE", HU_ZIMO: "ZIMO",
             HU_RON: "RON", HU_QGH: "QGH", HU_DRAW: "DRAW"}


# ---------------------------------------------------------------------------
# Madrona-side rollout
# ---------------------------------------------------------------------------

def collect_madrona(num_worlds: int, target_episodes: int, seed: int,
                    prefer_hu: bool = False):
    args = type("X", (), {"prefer_hu": prefer_hu})()
    mgr = mm.SimManager(
        exec_mode=mm.madrona.ExecMode.CPU,
        num_worlds=num_worlds,
        rand_seed=seed,
        auto_reset=True,
    )
    actor = mgr.actor_tensor().to_torch()
    legal = mgr.legal_mask_tensor().to_torch()
    action_in = mgr.action_tensor().to_torch()
    done = mgr.done_tensor().to_torch()
    ti = mgr.terminal_info_tensor().to_torch()

    rng = np.random.default_rng(seed ^ 0xABCD)
    ep_len_buf = [0] * num_worlds

    ep_lengths = []
    kinds = []
    fans = []
    t0 = time.time()
    steps = 0
    while len(kinds) < target_episodes:
        a_np = actor[:, 0].cpu().numpy()
        legal_np = legal.cpu().numpy().astype(bool)
        actions_np = _sample_legal_vectorized(legal_np, a_np, rng,
                                              prefer_hu=args.prefer_hu)
        action_in[:, 0] = torch.from_numpy(actions_np)
        mgr.step()
        steps += 1
        done_np = done[:, 0].cpu().numpy().astype(bool)
        ti_np = ti.cpu().numpy()
        for w in np.where(done_np)[0]:
            ep_lengths.append(ep_len_buf[w] + 1)
            kinds.append(int(ti_np[w, 1]))
            fans.append(int(ti_np[w, 2]))
            ep_len_buf[w] = 0
        for w in range(num_worlds):
            if not done_np[w]:
                ep_len_buf[w] += 1
    elapsed = time.time() - t0
    return {
        "lengths": np.array(ep_lengths[:target_episodes]),
        "kinds": np.array(kinds[:target_episodes]),
        "fans": np.array(fans[:target_episodes]),
        "elapsed_s": elapsed,
        "steps_total": steps,
        "throughput": steps * num_worlds / elapsed,
    }


# ---------------------------------------------------------------------------
# Legacy-side rollout
# ---------------------------------------------------------------------------

IDX_HU = 1  # consts.idxHu — declare HU whenever legal


def _sample_legal_vectorized(legal_np: np.ndarray, actor_np: np.ndarray,
                             rng: np.random.Generator,
                             *, prefer_hu: bool = False) -> np.ndarray:
    """Per-row, pick a uniform random column whose value is True. Inactive
    rows (actor<0) get action=0 (will be ignored by the engine).

    prefer_hu=True biases the policy to always declare HU when legal —
    useful for stress-testing the win-finalisation path (fan calculator,
    score payouts, terminal cleanup)."""
    num_worlds = legal_np.shape[0]
    out = np.zeros(num_worlds, dtype=np.int64)
    rand_keys = rng.random(legal_np.shape)
    rand_keys[~legal_np] = -1.0
    if prefer_hu:
        # Bump HU column above all others so argmax picks it whenever legal.
        rand_keys[legal_np[:, IDX_HU], IDX_HU] = 2.0
    picks = rand_keys.argmax(axis=1)
    out[:] = picks
    out[actor_np < 0] = 0
    return out


def collect_legacy(num_worlds: int, target_episodes: int, seed: int,
                   prefer_hu: bool = False):
    args = type("X", (), {"prefer_hu": prefer_hu})()
    from env.vec_env import VecMahjongEnv  # legacy
    env = VecMahjongEnv(num_envs=num_worlds, device="cpu", seed=seed)
    snap = env.reset()
    rng = np.random.default_rng(seed ^ 0xABCD)

    ep_len_buf = [0] * num_worlds
    ep_lengths = []
    kinds = []
    fans = []
    t0 = time.time()
    steps = 0
    # hu_kind reset_terminal happens INSIDE engine.step() before we can read
    # state.hu_kind in Python, so we recover the kind from the step-return
    # signals: any non-zero win_reward → HU (winner=+1, losers=-1); all zero
    # win_reward → DRAW.
    while len(kinds) < target_episodes:
        actor = snap["actor"].cpu().numpy()
        legal = snap["legal_mask"].cpu().numpy().astype(bool)
        actions_np = _sample_legal_vectorized(legal, actor, rng)
        actions = torch.from_numpy(actions_np)
        # Capture hu_kind / fan BEFORE step (which auto-resets terminal envs)
        # — at this moment any env in PHASE_DONE still carries its terminal
        # state from the previous step. But we'll actually capture them by
        # reading hu_kind / fan IMMEDIATELY after step and before next.
        pre_hu_kind = env.engine.state.hu_kind.clone()
        pre_fan = env.engine.state.fan_total.clone()
        snap = env.step(actions)
        steps += 1
        done_np = snap["done"].cpu().numpy().astype(bool)
        # After step(), state.hu_kind has been reset to 0 for envs that just
        # ended. Use the win_reward signal to distinguish HU vs DRAW.
        wr_np = snap["win_reward"].cpu().numpy()
        for w in np.where(done_np)[0]:
            ep_lengths.append(ep_len_buf[w] + 1)
            # If any seat has nonzero win_reward, it was HU; else DRAW.
            if np.any(wr_np[w] != 0):
                # Engine's fan_total was also reset, but the magnitude is in
                # score_reward: |score_reward[winner]| - 24 = 3*fan (zimo) OR
                # |score_reward[dianpao]| - 8 = fan (ron).
                sr_w = snap["score_reward"].cpu().numpy()[w]
                winner = int(np.argmax(sr_w))
                losers = [p for p in range(4) if p != winner]
                # Detect zimo (all 3 losers pay equal amount) vs ron
                loser_pay = sorted([-int(sr_w[p]) for p in losers])
                if loser_pay[0] == loser_pay[1] == loser_pay[2]:
                    kinds.append(HU_ZIMO)
                    fans.append(int(loser_pay[0] - 8))
                else:
                    kinds.append(HU_RON)
                    # The big payment is (8 + fan); two smaller are 8 each.
                    fans.append(int(loser_pay[2] - 8))
            else:
                kinds.append(HU_DRAW)
                fans.append(0)
            ep_len_buf[w] = 0
        for w in range(num_worlds):
            if not done_np[w]:
                ep_len_buf[w] += 1
        del pre_hu_kind, pre_fan
    elapsed = time.time() - t0
    return {
        "lengths": np.array(ep_lengths[:target_episodes]),
        "kinds": np.array(kinds[:target_episodes]),
        "fans": np.array(fans[:target_episodes]),
        "elapsed_s": elapsed,
        "steps_total": steps,
        "throughput": steps * num_worlds / elapsed,
    }


# ---------------------------------------------------------------------------
# Comparison + reporting
# ---------------------------------------------------------------------------

def summarize(label, d):
    lens = d["lengths"]
    kinds = d["kinds"]
    fans = d["fans"]
    n = len(kinds)
    by_kind = Counter(kinds.tolist())
    hu_mask = (kinds != HU_DRAW) & (kinds != HU_NONE)
    print(f"\n[{label}]  N={n}  throughput={d['throughput']:,.0f} env-step/s  "
          f"elapsed={d['elapsed_s']:.1f}s")
    print(f"  ep len: mean={lens.mean():.1f} "
          f"med={int(np.median(lens))} p95={int(np.percentile(lens, 95))} "
          f"max={lens.max()}")
    for k in (HU_ZIMO, HU_RON, HU_QGH, HU_DRAW, HU_NONE):
        c = by_kind.get(k, 0)
        if c:
            print(f"  {KIND_NAME[k]:<5} {c:6}  ({100*c/n:.2f}%)")
    if hu_mask.any():
        f = fans[hu_mask]
        print(f"  fan (when HU): mean={f.mean():.1f} med={int(np.median(f))} "
              f"min={f.min()} max={f.max()}")


def rate_ci(success, total, z=1.96):
    """Wilson 95% CI for a proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = success / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compare(mad, leg):
    print("\n=== Statistical comparison (Madrona vs Legacy) ===")
    for label, key in [("HU rate", lambda d: ((d["kinds"] != HU_DRAW)
                                              & (d["kinds"] != HU_NONE)).sum()),
                       ("DRAW rate", lambda d: (d["kinds"] == HU_DRAW).sum()),
                       ("ZIMO rate", lambda d: (d["kinds"] == HU_ZIMO).sum())]:
        nm = len(mad["kinds"])
        nl = len(leg["kinds"])
        sm = int(key(mad)); sl = int(key(leg))
        rm = sm / nm; rl = sl / nl
        mlo, mhi = rate_ci(sm, nm)
        llo, lhi = rate_ci(sl, nl)
        ok = (mlo <= rl <= mhi) or (llo <= rm <= lhi)
        flag = "OK " if ok else "!!!"
        print(f"  {flag} {label:<10} mad={rm:.4f} (CI {mlo:.4f}-{mhi:.4f})  "
              f"leg={rl:.4f} (CI {llo:.4f}-{lhi:.4f})")

    # Episode length means — t-test would be more proper but eyeball is fine.
    ml = mad["lengths"].mean()
    ll = leg["lengths"].mean()
    diff = abs(ml - ll)
    rel = diff / max(ll, 1e-9)
    flag = "OK " if rel < 0.10 else "!!!"
    print(f"  {flag} ep len mean diff: mad={ml:.1f} leg={ll:.1f}  "
          f"rel={rel:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--skip-legacy", action="store_true")
    ap.add_argument("--prefer-hu", action="store_true",
                    help="bias policy to always declare HU when legal — "
                         "stress-tests win finalisation")
    args = ap.parse_args()

    print(f"Collecting {args.episodes} episodes per engine "
          f"with {args.worlds} parallel worlds, seed={args.seed}...")
    mad = collect_madrona(args.worlds, args.episodes, args.seed,
                          prefer_hu=args.prefer_hu)
    summarize("Madrona", mad)
    if args.skip_legacy:
        return
    leg = collect_legacy(args.worlds, args.episodes, args.seed,
                         prefer_hu=args.prefer_hu)
    summarize("Legacy", leg)
    compare(mad, leg)


if __name__ == "__main__":
    main()
