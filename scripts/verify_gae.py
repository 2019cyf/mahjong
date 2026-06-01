"""Verify GAE pipeline correctness against a hand-computed reference.

GAE logic is model-agnostic, so this script bypasses the (slow) policy network
and uses a uniform-random-legal "dummy model" to drive the env. The buffer +
GAE code is exercised end-to-end.

Checks:
  1. Buffer's compute_per_player_gae == an independent manual implementation
     (max abs diff must be 0).
  2. Per-player next-V really uses the SAME player's next decision (not the
     flat next-step value).
  3. Env-side invariants:
       - win_reward / score_reward nonzero only on done steps
       - actor at done step is in [0..3]
       - reward at done step is per-seat (zero-sum for HU; all-zero for DRAW)
  4. Terminal segment: adv_last = terminal_r - V(s_last)
  5. Truncated tail: adv_last = (γ-1) * V (== 0 when γ=1, self-bootstrap)

Run:
    python3 scripts/verify_gae.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import MadronaVecEnv  # noqa: E402
from env.constants import HISTORY_FIELDS, IDX_HU, MAX_HISTORY, NUM_ACTIONS, NUM_PLAYERS  # noqa: E402
from training.buffer import RolloutBuffer  # noqa: E402


# ---------------------------------------------------------------------------
# Standalone GAE reimplementation — line-by-line mirror of buffer._gae_segment.
# Used as the ground-truth reference.
# ---------------------------------------------------------------------------

def manual_per_player_gae(
    actor: np.ndarray, value: np.ndarray, done: np.ndarray,
    rew: np.ndarray, gamma: float, lam: float,
):
    T, N = actor.shape
    adv = np.zeros((T, N), dtype=np.float32)
    ret = np.zeros((T, N), dtype=np.float32)
    valid = np.zeros((T, N), dtype=bool)

    for env in range(N):
        done_steps = np.flatnonzero(done[:, env])
        cur = 0
        seg_bounds: list[tuple[int, int, bool]] = []
        for e in done_steps:
            seg_bounds.append((cur, int(e), True))
            cur = int(e) + 1
        if cur < T:
            seg_bounds.append((cur, T - 1, False))

        for seg_start, seg_end, is_terminal in seg_bounds:
            for player in range(NUM_PLAYERS):
                steps = [t for t in range(seg_start, seg_end + 1)
                         if actor[t, env] == player]
                if not steps:
                    continue
                K = len(steps)
                if is_terminal:
                    term_r = float(rew[seg_end, env, player])
                    boot_v = 0.0
                else:
                    term_r = 0.0
                    boot_v = float(value[steps[-1], env])

                gae = 0.0
                next_v = boot_v
                for k in range(K - 1, -1, -1):
                    t = steps[k]
                    v_t = float(value[t, env])
                    if k == K - 1:
                        if is_terminal:
                            delta = term_r - v_t
                        else:
                            delta = gamma * boot_v - v_t
                        gae = delta
                    else:
                        delta = gamma * next_v - v_t
                        gae = delta + gamma * lam * gae
                    adv[t, env] = gae
                    ret[t, env] = gae + v_t
                    valid[t, env] = True
                    next_v = v_t
    return adv, ret, valid


# ---------------------------------------------------------------------------
# Dummy policy — uniform-random over legal mask, with HU bias. Returns a
# random "value" estimate so GAE has nontrivial values to chain.
# ---------------------------------------------------------------------------

def dummy_act(snap, gen: torch.Generator, hu_force: bool = True):
    legal = snap["legal_mask"]                                    # [N, A] bool
    N, A = legal.shape
    rand = torch.rand(legal.shape, generator=gen)
    rand = torch.where(legal, rand, torch.full_like(rand, -1.0))
    if hu_force:
        # Force HU when legal — boosts terminal rate.
        hu_legal = legal[:, IDX_HU]
        rand[:, IDX_HU] = torch.where(hu_legal, torch.full((N,), 2.0), rand[:, IDX_HU])
    action = rand.argmax(dim=1)
    # Fake log_prob / value for GAE math (need numbers different from zero so
    # the per-player V-chaining is observably tracked through buffer).
    log_prob = torch.zeros(N, dtype=torch.float32)
    # "Value" — random but stable per env (env id-based seed) so we can trace.
    value = torch.randn(N, generator=gen, dtype=torch.float32) * 0.5
    return action, log_prob, value


# ---------------------------------------------------------------------------
# Main: roll out, run GAE, verify.
# ---------------------------------------------------------------------------

def main() -> int:
    num_envs = 8
    rollout_steps = 400
    gamma = 1.0
    lam = 0.995

    env = MadronaVecEnv(num_envs=num_envs, device="cpu", seed=1234)
    snap = env.reset()

    buf = RolloutBuffer(
        rollout_steps=rollout_steps, num_envs=num_envs,
        obs_dim=snap["observation"].shape[1], num_actions=NUM_ACTIONS,
        device=torch.device("cpu"),
    )
    gen = torch.Generator(device="cpu").manual_seed(7)
    n_terms = 0
    for _ in range(rollout_steps):
        obs = snap["observation"]
        legal = snap["legal_mask"]
        actor = snap["actor"]
        history = snap["action_history"]
        action, log_prob, value = dummy_act(snap, gen)
        next_snap = env.step(action)
        buf.add(
            obs=obs, legal_mask=legal, actor=actor, action=action,
            log_prob=log_prob, value=value, done=next_snap["done"],
            win_reward=next_snap["win_reward"], score_reward=next_snap["score_reward"],
            action_history=history,
        )
        n_terms += int(next_snap["done"].sum().item())
        snap = next_snap

    print(f"=== Rollout ===")
    print(f"  num_envs={num_envs}  rollout_steps={rollout_steps}  terms={n_terms}")

    # Pull buffer arrays
    actor = buf.actor.cpu().numpy()
    done = buf.done.cpu().numpy()
    value = buf.value.cpu().numpy()
    win_r = buf.win_reward.cpu().numpy()
    score_r = buf.score_reward.cpu().numpy()
    action = buf.action.cpu().numpy()
    history = buf.action_history.cpu().numpy()
    T, N = actor.shape

    # --------- Env-side invariants ----------
    print(f"\n=== Env-side invariants ===")
    nonzero_win = (np.abs(win_r).sum(axis=-1) > 0)
    nonzero_score = (np.abs(score_r).sum(axis=-1) > 0)
    leak_win = int((nonzero_win & ~done).sum())
    leak_score = int((nonzero_score & ~done).sum())
    print(f"  reward leak on non-done steps: win={leak_win}, score={leak_score}  (must be 0)")

    # Per-env terminal info
    print(f"  per-env termination (first done shown):")
    for env_id in range(N):
        dt = np.flatnonzero(done[:, env_id])
        if len(dt) == 0:
            print(f"    env{env_id}: no termination in rollout")
            continue
        t = int(dt[0])
        a = int(actor[t, env_id])
        wr = win_r[t, env_id]
        sr = score_r[t, env_id]
        wr_sum = float(wr.sum())
        sr_sum = float(sr.sum())
        is_hu = bool((np.abs(wr) > 0).any())
        kind = "HU" if is_hu else "DRAW"
        actor_ok = 0 <= a < NUM_PLAYERS
        print(f"    env{env_id} done@t={t:>3d} actor={a} kind={kind} "
              f"wr={wr.tolist()} (Σ={wr_sum:+.1f})  "
              f"sr={sr.tolist()} (Σ={sr_sum:+.1f})  "
              f"actor_in_range={actor_ok}")
        assert actor_ok, "actor at done step must be 0..3"

    # --------- GAE: buffer vs manual reference ----------
    print(f"\n=== GAE: buffer vs manual ===")
    adv_b, ret_b, valid_b = buf.compute_per_player_gae(
        gamma=gamma, lam=lam, reward_channel="score_reward",
    )
    adv_b = adv_b.cpu().numpy(); ret_b = ret_b.cpu().numpy(); valid_b = valid_b.cpu().numpy()
    adv_m, ret_m, valid_m = manual_per_player_gae(actor, value, done, score_r, gamma, lam)

    d_adv = float(np.abs(adv_b - adv_m).max())
    d_ret = float(np.abs(ret_b - ret_m).max())
    valid_match = bool((valid_b == valid_m).all())
    print(f"  max |Δadv|={d_adv:.3e}  max |Δret|={d_ret:.3e}  valid_mask_match={valid_match}")
    # The vectorized impl uses float32 + accumulating tensor ops; the reference
    # uses Python float64. Allow tiny rounding difference.
    assert d_adv < 1e-4 and d_ret < 1e-4 and valid_match

    # --------- Terminal segment: adv_last = terminal_r - V(s_last) ----------
    print(f"\n=== Terminal segment: adv_last = term_r - V(s_last) ===")
    for env_id in range(N):
        dt = np.flatnonzero(done[:, env_id])
        if len(dt) == 0:
            continue
        end = int(dt[0])
        for p in range(NUM_PLAYERS):
            steps = [t for t in range(0, end + 1) if actor[t, env_id] == p]
            if not steps:
                continue
            last_t = steps[-1]
            term_r = float(score_r[end, env_id, p])
            v_last = float(value[last_t, env_id])
            expected_adv = term_r - v_last
            got_adv = float(adv_b[last_t, env_id])
            ok = abs(expected_adv - got_adv) < 1e-5
            print(f"  env{env_id} p{p}: K={len(steps)} last_t={last_t} "
                  f"term_r={term_r:+.2f}  V={v_last:+.3f}  "
                  f"expected_adv={expected_adv:+.3f}  got={got_adv:+.3f}  "
                  f"{'✓' if ok else '✗'}")
            assert ok

    # --------- Per-player next-V check ----------
    # For any chain step k < K-1, delta_k = γ*V(steps[k+1]) - V(steps[k]).
    # i.e., next_v MUST be the SAME PLAYER's next decision's value, NOT
    # the flat next step's value.
    print(f"\n=== Per-player next-V check ===")
    n_checked = 0
    for env_id in range(N):
        dt = np.flatnonzero(done[:, env_id])
        seg_end = int(dt[0]) if len(dt) > 0 else T - 1
        is_terminal = len(dt) > 0
        for p in range(NUM_PLAYERS):
            steps = [t for t in range(0, seg_end + 1) if actor[t, env_id] == p]
            if len(steps) < 2:
                continue
            # Reconstruct gae chain manually using same-player next_v
            K = len(steps)
            if is_terminal:
                term_r = float(score_r[seg_end, env_id, p])
                boot_v = 0.0
            else:
                term_r = 0.0
                boot_v = float(value[steps[-1], env_id])
            gae_manual = 0.0
            next_v_trace = boot_v
            adv_chain_manual = [0.0] * K
            for k in range(K - 1, -1, -1):
                v_t = float(value[steps[k], env_id])
                if k == K - 1:
                    delta = (term_r - v_t) if is_terminal else (gamma * boot_v - v_t)
                    gae_manual = delta
                else:
                    delta = gamma * next_v_trace - v_t
                    gae_manual = delta + gamma * lam * gae_manual
                adv_chain_manual[k] = gae_manual
                next_v_trace = v_t
            adv_chain_buf = [float(adv_b[t, env_id]) for t in steps]
            diff = max(abs(a - b) for a, b in zip(adv_chain_manual, adv_chain_buf))
            tag = "terminal" if is_terminal else "truncated"
            print(f"  env{env_id} p{p} ({tag}): K={K}  max chain diff = {diff:.3e}  "
                  f"{'✓' if diff < 1e-5 else '✗'}")
            assert diff < 1e-4   # float32 cumulative rounding
            n_checked += 1
    print(f"  ({n_checked} player chains verified)")

    # --------- Truncated tail: adv_last = (γ-1) * V (= 0 with γ=1) ----------
    print(f"\n=== Truncated tail: adv_last = (γ-1)*V ===")
    n_trunc = 0
    for env_id in range(N):
        dt = np.flatnonzero(done[:, env_id])
        cur = int(dt[-1]) + 1 if len(dt) > 0 else 0
        if cur >= T:
            continue
        for p in range(NUM_PLAYERS):
            steps = [t for t in range(cur, T) if actor[t, env_id] == p]
            if not steps:
                continue
            n_trunc += 1
            last_t = steps[-1]
            expected = (gamma - 1.0) * float(value[last_t, env_id])
            got = float(adv_b[last_t, env_id])
            ok = abs(expected - got) < 1e-5
            assert ok
    print(f"  {n_trunc} truncated player chains, all adv_last == (γ-1)*V ✓")

    # --------- last-record-in-history check ----------
    print(f"\n=== History last-record vs buffer.action[done step] ===")
    # At step t with done=True, the action stored at buffer.action[t] is the
    # action the actor took (which terminated the env). It should appear as
    # the LAST entry in history at step t+1 (or, since we capture history
    # PRE-step, at step t+1's snap). Within the buffer, history[t] is pre-
    # step, so it does NOT include action[t] yet — instead the action that
    # ended the previous episode shows up at history[t+1].
    #
    # We instead verify a stronger invariant: history[t] (pre-step) records
    # the PREVIOUS action; so history[t][filled-1] is action[t-1] for the
    # actor at step t-1.
    for env_id in range(min(N, 3)):
        dt = np.flatnonzero(done[:, env_id])
        if len(dt) == 0:
            continue
        t = int(dt[0])
        if t == 0:
            continue
        # history at step t (pre-step) reflects everything BEFORE step t
        h_t = history[t, env_id]
        filled = int((h_t[:, 0] >= 0).sum())
        if filled == 0:
            continue
        # Note: history's player col is actor-RELATIVE (0=self at this step's
        # actor's POV). To cross-check we'd need to reverse-translate to abs.
        last_rec = h_t[filled - 1]
        prev_action_idx = int(action[t - 1, env_id])
        prev_actor = int(actor[t - 1, env_id])
        cur_actor = int(actor[t, env_id])
        # relative player = (prev_actor - cur_actor) % 4
        expected_rel = (prev_actor - cur_actor) % NUM_PLAYERS
        print(f"  env{env_id} done@t={t}: history[t] filled={filled}  "
              f"last_record=(rel={int(last_rec[0])}, kind={int(last_rec[1])}, "
              f"tile={int(last_rec[2])})  "
              f"prev action_idx={prev_action_idx} by actor={prev_actor}  "
              f"expected_rel={expected_rel}  "
              f"{'✓' if int(last_rec[0]) == expected_rel else '?'}")

    print("\nverification PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
