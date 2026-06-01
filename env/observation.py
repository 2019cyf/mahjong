"""CPU-side observation encoder for SingleEnv (debug / play.py).

Mirrors `env.gpu_observation` byte-for-byte: 36 channels × 34 tiles + 32
scalars, total 1256 dims. Used by SingleEnv for human play and tests; not
used in any high-throughput training path.
"""
from __future__ import annotations

import torch

from game import MahjongEngine, NUM_PLAYERS, NUM_TILE_TYPES, Phase
from game.actions import MeldKind

NUM_CHANNELS = 36
SCALAR_LEN = 32
OBS_LEN = NUM_CHANNELS * NUM_TILE_TYPES + SCALAR_LEN


def _is_terminal_or_honor(t: int) -> bool:
    return t in (0, 8, 9, 17, 18, 26) or t >= 27


def _set_chi_includes(out: torch.Tensor, mid: int) -> None:
    for delta in (-1, 0, 1):
        idx = max(0, min(NUM_TILE_TYPES - 1, mid + delta))
        out[idx] = 1.0


def encode_observation(
    engine: MahjongEngine,
    actor: int,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    s = engine.state
    me = s.players[actor]
    obs = torch.zeros(NUM_CHANNELS, NUM_TILE_TYPES, dtype=torch.float32)

    # ---- Own hand counts (channels 0..3) -----------------------------
    for t, c in enumerate(me.hand_counts):
        if c >= 1: obs[0, t] = 1.0
        if c >= 2: obs[1, t] = 1.0
        if c >= 3: obs[2, t] = 1.0
        if c == 4: obs[3, t] = 1.0

    # ---- Own meld bookkeeping (channels 4..8) ------------------------
    for m in me.melds:
        if m.kind == MeldKind.GANG and m.concealed:
            obs[4, m.tile] = 1.0
        if m.kind == MeldKind.PENG:
            obs[5, m.tile] = 1.0
            obs[6, m.tile] = 1.0
        elif m.kind == MeldKind.GANG:
            obs[5, m.tile] = 1.0
            if not m.concealed:
                obs[8, m.tile] = 1.0
        elif m.kind == MeldKind.CHI:
            _set_chi_includes(obs[5], m.tile)
            _set_chi_includes(obs[7], m.tile)

    # ---- Per-opponent (channels 9..23) -------------------------------
    for offset in range(1, NUM_PLAYERS):
        opp = (actor + offset) % NUM_PLAYERS
        base = {1: 9, 2: 14, 3: 19}[offset]
        opp_disc_count = [0] * NUM_TILE_TYPES
        for t in s.players[opp].discards:
            opp_disc_count[t] += 1
        for t, c in enumerate(opp_disc_count):
            if c >= 1: obs[base + 0, t] = 1.0
            if c >= 2: obs[base + 1, t] = 1.0
        for m in s.players[opp].melds:
            if m.kind == MeldKind.PENG:
                obs[base + 2, m.tile] = 1.0
            elif m.kind == MeldKind.CHI:
                _set_chi_includes(obs[base + 3], m.tile)
            elif m.kind == MeldKind.GANG and not m.concealed:
                obs[base + 4, m.tile] = 1.0

    # ---- Last action one-hots (channels 24..26) ----------------------
    # Phase-aware to match Botzone inference (no hidden-info leak):
    #   - DRAW: channel 25 = actor's own just-drawn tile (real info)
    #   - MELD_DISCARD: clear ch24/25 (just-claimed tile is captured in
    #     the new meld in ch5/7; no fresh draw)
    #   - CLAIM: ch24 = opp's discard; ch25 cleared (opp's drawn tile is
    #     hidden — previously leaked here)
    #   - QGH_POLL: ch24/25 cleared; ch26 = pending_bu_gang_tile
    phase = engine.phase
    if phase == Phase.DRAW:
        if s.last_discard >= 0:
            obs[24, s.last_discard] = 1.0
        if s.last_drawn_tile >= 0:
            obs[25, s.last_drawn_tile] = 1.0
    elif phase == Phase.CLAIM:
        if s.last_discard >= 0:
            obs[24, s.last_discard] = 1.0
        # ch25 left as 0: actor cannot see opp's drawn tile
    # MELD_DISCARD / QGH_POLL: ch24 and ch25 both left as 0
    if s.pending_bu_gang_tile >= 0:
        obs[26, s.pending_bu_gang_tile] = 1.0

    # ---- Shown-tile counts (channels 27..29) -------------------------
    for t, c in enumerate(s.shown_tile_counts):
        if c == 1: obs[27, t] = 1.0
        elif c == 2: obs[28, t] = 1.0
        elif c == 3: obs[29, t] = 1.0

    # ---- Static suit/honor (channels 30..35) -------------------------
    for t in range(NUM_TILE_TYPES):
        if t < 9:    obs[30, t] = 1.0
        elif t < 18: obs[31, t] = 1.0
        elif t < 27: obs[32, t] = 1.0
        if _is_terminal_or_honor(t): obs[33, t] = 1.0
        if 27 <= t < 31: obs[34, t] = 1.0
        if 31 <= t < 34: obs[35, t] = 1.0

    flat = obs.reshape(-1)

    # ---- Scalars -----------------------------------------------------
    scalars = torch.zeros(SCALAR_LEN, dtype=torch.float32)
    phase_idx = {
        Phase.DRAW: 0, Phase.MELD_DISCARD: 1, Phase.CLAIM: 2, Phase.QGH_POLL: 3,
    }.get(engine.phase, None)
    if phase_idx is not None:
        scalars[phase_idx] = 1.0

    seat_wind = (actor - s.dealer) % NUM_PLAYERS
    scalars[4 + seat_wind] = 1.0
    scalars[8 + s.prevalent_wind] = 1.0

    scalars[12] = 1.0 if s.last_action_was_kong else 0.0
    scalars[13] = len(me.melds) / 4.0
    own_an_gang_n = sum(1 for m in me.melds if m.kind == MeldKind.GANG and m.concealed)
    scalars[14] = own_an_gang_n / 4.0
    scalars[15] = 1.0 if any(not m.concealed for m in me.melds) else 0.0
    scalars[16] = s.wall_size(actor) / 21.0
    scalars[17] = me.hand_size() / 14.0
    scalars[18] = s.total_wall_remaining() / 84.0

    for offset in range(1, NUM_PLAYERS):
        opp = (actor + offset) % NUM_PLAYERS
        base = {1: 19, 2: 23, 3: 27}[offset]
        opp_p = s.players[opp]
        scalars[base + 0] = len(opp_p.melds) / 4.0
        scalars[base + 1] = 1.0 if any(not m.concealed for m in opp_p.melds) else 0.0
        scalars[base + 2] = len(opp_p.discards) / 21.0
        scalars[base + 3] = 1.0 if any(
            m.kind == MeldKind.GANG and m.concealed for m in opp_p.melds
        ) else 0.0

    # scalar[31] = "who was last discarder (relative to me)". Only active
    # in DRAW/CLAIM (matching the gating of ch24). After MELD_DISCARD or
    # QGH_POLL, the stored last_discarder is stale info that inference
    # clears.
    if (engine.phase in (Phase.DRAW, Phase.CLAIM)
            and s.last_discard >= 0 and s.last_discarder >= 0):
        last_offset = (s.last_discarder - actor) % NUM_PLAYERS
        scalars[31] = last_offset / 3.0

    return torch.cat([flat, scalars]).to(device)
