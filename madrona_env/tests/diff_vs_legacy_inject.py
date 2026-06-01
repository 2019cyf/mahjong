"""Bit-level diff: Madrona vs legacy with INJECTED identical deals.

Eliminates RNG variance as a confound — both engines start each episode
with the same per-player wall layout. Then we play identical action
sequences (sampled from Madrona's legal mask, verified against legacy's
legal mask) and compare:

  * actor
  * legal_mask
  * done / terminal_info
  * win_reward / score_reward

Any divergence is a real semantic gap, not RNG variance.

Run from build dir:
    LD_LIBRARY_PATH=$LIBCXX_PATH PYTHONPATH=build \\
      python ../tests/diff_vs_legacy_inject.py --episodes 200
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
sys.path.insert(0, str(REPO / "madrona_env" / "build"))
sys.path.insert(0, str(REPO))

import madrona_mahjong as mm

NUM_TILE_TYPES = 34
NUM_PLAYERS = 4
WALL_PER_PLAYER = 34
NUM_ACTIONS = 109

HU_NONE, HU_ZIMO, HU_RON, HU_QGH, HU_DRAW = 0, 1, 2, 3, 4
KIND_NAME = {HU_NONE: "NONE", HU_ZIMO: "ZIMO",
             HU_RON: "RON", HU_QGH: "QGH", HU_DRAW: "DRAW"}


def make_deck(rng: np.random.Generator) -> np.ndarray:
    """Returns [4, 34] int32 — per-player wall layout."""
    deck = np.repeat(np.arange(NUM_TILE_TYPES, dtype=np.int32), 4)  # 136 tiles
    rng.shuffle(deck)
    return deck.reshape(NUM_PLAYERS, WALL_PER_PLAYER)


def inject_legacy(env, wall_tiles: np.ndarray, dealer: int = 0):
    """Overwrite legacy engine's freshly-reset state to use `wall_tiles`.

    Mirrors Madrona's dealNewGame deterministic derivation: hand = back-13 of
    each wall, dealer draws position 20, wall_size goes 21→20 for dealer.
    """
    state = env.engine.state
    device = state.device
    N = state.num_envs
    # Same deck for all worlds in this batch (the test runs world 0).
    wt = torch.from_numpy(wall_tiles).to(device).to(torch.int32)
    state.wall_tiles[:] = wt.unsqueeze(0).expand(N, -1, -1)

    # Re-derive hand_counts.
    state.hand_counts[:] = 0
    for p in range(NUM_PLAYERS):
        deal_slice = wt[p, 21:34]  # 13 tiles
        for t in deal_slice.tolist():
            state.hand_counts[:, p, t] += 1
    state.wall_size[:] = WALL_PER_PLAYER - 13  # 21

    # Dealer's first draw.
    first_tile = int(wt[dealer, 20].item())
    state.hand_counts[:, dealer, first_tile] += 1
    state.wall_size[:, dealer] = WALL_PER_PLAYER - 13 - 1  # 20
    state.last_drawn_tile[:] = first_tile

    # Reset other derived state.
    state.melds_kind[:] = -1
    state.melds_tile[:] = -1
    state.melds_offer[:] = 0
    state.melds_concealed[:] = False
    state.meld_count[:] = 0
    state.discards[:] = 0
    state.shown_tile_counts[:] = 0
    state.last_discard[:] = -1
    state.last_discarder[:] = -1
    state.current_player[:] = dealer
    state.last_action_was_kong[:] = False
    state.pending_bu_gang_tile[:] = -1
    state.pending_bu_gang_player[:] = -1
    state.phase[:] = 0  # PHASE_DRAW
    state.dealer[:] = dealer
    state.prevalent_wind[:] = 0
    state.claim_queue[:] = -1
    state.claim_pos[:] = 0
    state.claims_kind[:] = 0
    state.claims_tile[:] = -1
    state.claims_chi_mid[:] = -1
    state.terminal[:] = False
    state.winner[:] = -1
    state.fan_total[:] = 0
    state.score_delta[:] = 0
    state.win_reward[:] = 0
    state.hu_kind[:] = 0
    state.turn_count[:] = 0


def inject_madrona(mgr, deck_override_t: torch.Tensor, wall_tiles: np.ndarray):
    """Write `wall_tiles` into Madrona's DeckOverride tensor and trigger
    reset. After the next step() the env will be in a fresh state with the
    supplied deck."""
    # Layout: [N, 1 + 4*34]. Index 0 = use flag, indices 1..136 = flat tiles.
    deck_override_t[:, 0] = 1
    flat = torch.from_numpy(wall_tiles.flatten()).to(torch.int32)
    deck_override_t[:, 1:] = flat.unsqueeze(0).expand(deck_override_t.shape[0], -1)
    # Trigger reset on all worlds.
    for w in range(deck_override_t.shape[0]):
        mgr.trigger_reset(w)


def step_legacy(env, action: int):
    """Step legacy single-world (world 0) with the given action."""
    actions = torch.zeros(env.num_envs, dtype=torch.int64)
    actions[0] = action
    return env.step(actions)


IDX_HU = 1


def _sample_action(legal_np: np.ndarray, rng: np.random.Generator,
                   prefer_hu: bool) -> int:
    """Pick a uniform-random legal action; bias to declare HU when legal
    if prefer_hu=True (drives the win-finalisation path under test)."""
    if prefer_hu and legal_np[IDX_HU]:
        return IDX_HU
    idxs = np.flatnonzero(legal_np)
    return int(rng.choice(idxs))


def diff_episode(mgr, legacy_env, deck_override_t, wall_tiles, rng,
                 max_steps=1000, prefer_hu=False, verbose=False):
    """Play one episode in lockstep on both engines starting from the same
    injected deck. Returns dict of {first_divergence_step, terminal_match,
    madrona_terminal, legacy_terminal}."""
    # Inject deck into Madrona. Madrona's task graph is step → obs → legal
    # → final → reset, so a SINGLE step() leaves the export tensors lagging
    # the post-reset state. Two steps are needed:
    #   step 1: step phase runs on old (potentially terminal) state,
    #           obs/legal/final write old-state values, reset fires using
    #           DeckOverride and rebuilds MahjongState with our deck.
    #   step 2: step phase runs no-op (PASS in PhaseDraw is silently
    #           ignored), obs/legal/final write the FRESH post-reset state.
    action_t = mgr.action_tensor().to_torch()
    inject_madrona(mgr, deck_override_t, wall_tiles)
    action_t[0, 0] = 0  # PASS — no-op in PhaseDraw
    mgr.step()
    # After step 1, reset has fired. Clear DeckOverride.use so any
    # auto-reset later doesn't reuse this deck (we'd want fresh shuffle).
    deck_override_t[:, 0] = 0
    action_t[0, 0] = 0
    mgr.step()

    legacy_env.reset()
    inject_legacy(legacy_env, wall_tiles)
    # Force legacy obs/legal recomputation: easiest way is to call _snapshot.
    leg_snap = legacy_env._snapshot()

    actor_t = mgr.actor_tensor().to_torch()
    legal_t = mgr.legal_mask_tensor().to_torch()
    action_t = mgr.action_tensor().to_torch()
    done_t = mgr.done_tensor().to_torch()
    ti_t = mgr.terminal_info_tensor().to_torch()
    wr_t = mgr.win_reward_tensor().to_torch()
    sr_t = mgr.score_reward_tensor().to_torch()
    obs_t = mgr.obs_tensor().to_torch()

    div_step = -1
    div_reason = None
    madrona_term = None
    legacy_term = None

    for step in range(max_steps):
        # Pull state from both at the start of this step.
        m_actor = int(actor_t[0, 0].item())
        m_legal = legal_t[0].cpu().numpy().astype(bool)
        l_actor = int(leg_snap["actor"][0].item())
        l_legal = leg_snap["legal_mask"][0].cpu().numpy().astype(bool)

        if m_actor != l_actor:
            div_step = step
            div_reason = f"actor diff: madrona={m_actor} legacy={l_actor}"
            break
        if not np.array_equal(m_legal, l_legal):
            div_step = step
            diff_idx = np.where(m_legal != l_legal)[0].tolist()
            div_reason = f"legal_mask diff at indices {diff_idx[:10]}"
            break
        # Compare 1256-d observation. Float32 reproducibility is fine here
        # — both engines compute the same closed-form encoding, so an exact
        # match is reasonable. Use a tiny atol just for floating-noise
        # margin (which shouldn't actually arise).
        m_obs = obs_t[0].cpu().numpy()
        l_obs = leg_snap["observation"][0].cpu().numpy().astype(np.float32)
        if not np.allclose(m_obs, l_obs, atol=1e-5):
            div_step = step
            mismatch = np.where(np.abs(m_obs - l_obs) > 1e-5)[0]
            div_reason = (f"obs diff at {len(mismatch)} indices, first 10: "
                          f"{mismatch[:10].tolist()}")
            if verbose:
                for idx in mismatch[:5]:
                    div_reason += (f"\n      obs[{idx}]: mad={m_obs[idx]} "
                                   f"leg={l_obs[idx]}")
            break

        # Both engines should be done at the same time. If Madrona is done,
        # we've already verified actor==-1 matches legacy.
        if m_actor < 0:
            break

        # Sample action from the shared (verified-equal) legal mask.
        action = _sample_action(m_legal, rng, prefer_hu)

        # Apply to Madrona.
        action_t[0, 0] = action
        # Set DeckOverride.use=0 so subsequent auto-resets won't reuse the
        # injected deck (it's a per-episode injection).
        deck_override_t[:, 0] = 0
        mgr.step()

        # Apply to legacy.
        leg_snap = step_legacy(legacy_env, action)

        # Compare done flags and rewards.
        m_done = bool(done_t[0, 0].item())
        l_done = bool(leg_snap["done"][0].item())
        if m_done != l_done:
            div_step = step
            div_reason = f"done diff: madrona={m_done} legacy={l_done}"
            break
        if m_done:
            m_hu = int(ti_t[0, 1].item())
            m_fan = int(ti_t[0, 2].item())
            m_winner = int(ti_t[0, 0].item())
            m_wr = wr_t[0].cpu().numpy().tolist()
            m_sr = sr_t[0].cpu().numpy().tolist()
            l_wr = leg_snap["win_reward"][0].cpu().numpy().tolist()
            l_sr = leg_snap["score_reward"][0].cpu().numpy().tolist()
            madrona_term = dict(hu_kind=m_hu, fan=m_fan, winner=m_winner,
                                wr=m_wr, sr=m_sr)
            legacy_term = dict(wr=l_wr, sr=l_sr,
                               # Reconstruct hu_kind & fan from rewards same
                               # way diff_vs_legacy.py does.
                               hu_kind=_recover_kind(l_wr, l_sr),
                               fan=_recover_fan(l_wr, l_sr))
            if not np.allclose(m_wr, l_wr, atol=1e-5):
                div_reason = f"win_reward diff: mad={m_wr} leg={l_wr}"
                div_step = step
            elif not np.allclose(m_sr, l_sr, atol=1e-5):
                div_reason = f"score_reward diff: mad={m_sr} leg={l_sr}"
                div_step = step
            break

    return {
        "first_divergence_step": div_step,
        "divergence_reason": div_reason,
        "madrona_term": madrona_term,
        "legacy_term": legacy_term,
        "steps_played": step,
    }


def _recover_kind(wr, sr):
    if all(v == 0 for v in wr):
        return HU_DRAW
    winner = int(np.argmax(sr))
    losers = [p for p in range(NUM_PLAYERS) if p != winner]
    loser_pay = sorted([-int(sr[p]) for p in losers])
    if loser_pay[0] == loser_pay[1] == loser_pay[2]:
        return HU_ZIMO
    return HU_RON


def _recover_fan(wr, sr):
    if all(v == 0 for v in wr):
        return 0
    winner = int(np.argmax(sr))
    losers = [p for p in range(NUM_PLAYERS) if p != winner]
    loser_pay = sorted([-int(sr[p]) for p in losers])
    return int(loser_pay[2] - 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--prefer-hu", action="store_true",
                    help="bias policy to always declare HU when legal — "
                         "stress-tests win finalisation under deck injection")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # Set up Madrona with 1 world, auto_reset=False so deck injection works
    # without auto-resets interfering.
    mgr = mm.SimManager(
        exec_mode=mm.madrona.ExecMode.CPU,
        num_worlds=1,
        rand_seed=args.seed,
        auto_reset=False,
    )
    deck_override_t = mgr.deck_override_tensor().to_torch()

    # Set up legacy with 1 world.
    from env.vec_env import VecMahjongEnv
    legacy_env = VecMahjongEnv(num_envs=1, device="cpu", seed=args.seed)

    total = 0
    diverged = 0
    match_term = 0
    div_reasons = Counter()
    first_diff_examples = []

    for ep in range(args.episodes):
        deck = make_deck(rng)
        res = diff_episode(mgr, legacy_env, deck_override_t, deck, rng,
                           max_steps=args.max_steps,
                           prefer_hu=args.prefer_hu, verbose=args.verbose)
        total += 1
        if res["first_divergence_step"] >= 0:
            diverged += 1
            div_reasons[res["divergence_reason"].split(":")[0]] += 1
            if len(first_diff_examples) < 10:
                first_diff_examples.append((ep, res))
        else:
            match_term += 1

    print(f"\n=== Bit-level diff (injected decks) ===")
    print(f"  episodes      {total}")
    print(f"  matched       {match_term}")
    print(f"  diverged      {diverged}")
    if div_reasons:
        print(f"  divergence reasons:")
        for r, n in div_reasons.most_common():
            print(f"    {r}: {n}")
    if first_diff_examples:
        print(f"\nFirst few divergence examples:")
        for ep, res in first_diff_examples[:3]:
            print(f"  ep={ep} step={res['first_divergence_step']} "
                  f"reason={res['divergence_reason']}")

    sys.exit(0 if diverged == 0 else 1)


if __name__ == "__main__":
    main()
