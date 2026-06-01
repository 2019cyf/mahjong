"""V3 obs encoder — mirrors madrona sim.cpp:obsSystem byte-for-byte.

Output: 47 channels × 34 tiles + 40 scalars = 1638 floats per actor.
Also exposes `encode_v3_action_history(engine, actor)` returning the
[128, 3] int64 history tensor with player remapped to actor-relative seat,
matching `env/madrona_vec_env.py:_snapshot`.
"""
from __future__ import annotations

import torch

from MahjongGB import MahjongFanCalculator, RegularShanten

from env.constants import (
    CH_LAST_DISCARD,
    CH_OWN_LAST_DRAWN,
    CH_PENDING_BU_GANG,
    CH_SHOWN_EQ1,
    CH_SHOWN_EQ2,
    CH_SHOWN_EQ3,
    CH_STATIC_BASE,
    CH_WINNING_TILE_MAX_FAN,
    HISTORY_FIELDS,
    MAX_HISTORY,
    NUM_CHANNELS,
    NUM_PLAYERS,
    NUM_TILE_TYPES,
    OBS_LEN,
    SCALAR_IS_TENPAI,
    SCALAR_LEN,
    SCALAR_LOCKED_FAN,
    SCALAR_MAX_WINNING_FAN,
    SCALAR_SHANTEN,
    SCALAR_UNSEEN_HONOR,
    SCALAR_UNSEEN_MAN,
    SCALAR_UNSEEN_PIN,
    SCALAR_UNSEEN_SOU,
    opp_base,
    opp_disc_high_base,
)
from game.actions import MeldKind
from game.engine import MahjongEngine, Phase
from game.tiles import to_code, to_codes


# Static suit/honor table (6 × 34): mirrors sim.cpp:TileStaticTable.
# v[0]=man (W1..W9), v[1]=sou (T1..T9), v[2]=pin (B1..B9),
# v[3]=terminal-or-honor (1/9 of suits + all honors),
# v[4]=wind (F1..F4 = 27..30), v[5]=dragon (J1..J3 = 31..33).
def _build_static_table() -> torch.Tensor:
    t = torch.zeros(6, NUM_TILE_TYPES, dtype=torch.float32)
    for i in range(0, 9):
        t[0, i] = 1.0
    for i in range(9, 18):
        t[1, i] = 1.0
    for i in range(18, 27):
        t[2, i] = 1.0
    for i in (0, 8, 9, 17, 18, 26):
        t[3, i] = 1.0
    for i in range(27, 34):
        t[3, i] = 1.0
    for i in range(27, 31):
        t[4, i] = 1.0
    for i in range(31, 34):
        t[5, i] = 1.0
    return t


_STATIC_TABLE = _build_static_table()


def _meld_to_pack_tuple(meld) -> tuple:
    """Build a PyMahjongGB pack tuple from a Meld. Format:
        ("PENG", tile_code, offer)
        ("CHI",  mid_code,  offer)  — offer is which tile was claimed (1=low,2=mid,3=high)
        ("GANG", tile_code, offer)  — offer 0 for concealed (an_gang), else 1..3
    """
    if meld.kind == MeldKind.PENG:
        kind_str = "PENG"
    elif meld.kind == MeldKind.CHI:
        kind_str = "CHI"
    else:
        kind_str = "GANG"
    return (kind_str, to_code(meld.tile), int(meld.from_player))


def _compute_tenpai_features(state, seat: int, tile_block: torch.Tensor,
                              scalars: torch.Tensor) -> None:
    """Mirrors sim.cpp:computeTenpaiFeatures. Writes:
        tile_block[CH_WINNING_TILE_MAX_FAN, t] = fan/24 for each winning tile
        scalars[SCALAR_IS_TENPAI]              = 1.0 if tenpai
        scalars[SCALAR_MAX_WINNING_FAN]        = max fan / 24
        scalars[SCALAR_SHANTEN]                = shanten / 8 (0..1)

    Only writes when total tiles == 13 (basic-form-shanten-meaningful).
    Initialised values: ch46 zeros, is_tenpai 0, max_fan 0, shanten 1.0.
    """
    # Initial: shanten_out = 1.0 (8/8 = max), is_tenpai/max_fan = 0.
    scalars[SCALAR_IS_TENPAI] = 0.0
    scalars[SCALAR_MAX_WINNING_FAN] = 0.0
    scalars[SCALAR_SHANTEN] = 1.0

    ps = state.players[seat]
    standing_ids = ps.hand_tiles()
    n = len(standing_ids)
    pack_n = len(ps.melds)

    # Only meaningful at 13-tile state.
    if n + 3 * pack_n != 13:
        return

    standing_codes = to_codes(standing_ids)
    sh, useful = RegularShanten(standing_codes)
    sh = max(0, min(int(sh), 8))
    scalars[SCALAR_SHANTEN] = sh / 8.0
    if sh > 0:
        return

    scalars[SCALAR_IS_TENPAI] = 1.0

    # For each candidate winning tile (in `useful`), compute hypothetical fan.
    packs = tuple(_meld_to_pack_tuple(m) for m in ps.melds)
    flower_count = ps.flower_count
    seat_wind = (seat - state.dealer) % NUM_PLAYERS
    prevalent_wind = state.prevalent_wind

    useful_set = set(useful)
    max_fan = 0
    for t in range(NUM_TILE_TYPES):
        code = to_code(t)
        if code not in useful_set:
            continue
        try:
            bd = MahjongFanCalculator(
                packs,
                standing_codes,
                code,
                int(flower_count),
                False,   # is_self_drawn — ron (conservative)
                False,   # is_4th_tile
                False,   # is_about_kong
                False,   # is_wall_last
                int(seat_wind),
                int(prevalent_wind),
            )
        except Exception:
            continue
        fan = sum(int(cnt) for cnt, _ in bd)
        if fan < 8:
            continue
        tile_block[CH_WINNING_TILE_MAX_FAN, t] = fan / 24.0
        if fan > max_fan:
            max_fan = fan
    scalars[SCALAR_MAX_WINNING_FAN] = max_fan / 24.0


@torch.no_grad()
def encode_v3_obs(engine: MahjongEngine, actor: int) -> torch.Tensor:
    """Returns a [OBS_LEN] float32 tensor matching madrona's v3 obs layout.

    Phase.DONE or actor < 0 returns all zeros (sim.cpp obsSystem early-return).
    """
    obs = torch.zeros(OBS_LEN, dtype=torch.float32)
    tile_block = obs[: NUM_CHANNELS * NUM_TILE_TYPES].view(NUM_CHANNELS, NUM_TILE_TYPES)
    scalars = obs[NUM_CHANNELS * NUM_TILE_TYPES :]

    if actor is None or actor < 0 or engine.phase == Phase.DONE:
        return obs

    s = engine.state
    ps = s.players[actor]

    # ---- ch 0..3: own hand counts thermometer (>=1, >=2, >=3, ==4) ----
    for t in range(NUM_TILE_TYPES):
        c = ps.hand_counts[t]
        if c >= 1:
            tile_block[0, t] = 1.0
        if c >= 2:
            tile_block[1, t] = 1.0
        if c >= 3:
            tile_block[2, t] = 1.0
        if c == 4:
            tile_block[3, t] = 1.0

    # ---- ch 4..8: own meld bookkeeping ----
    # 4: an_gang_done (concealed kong tile)
    # 5: any-meld union
    # 6: peng tile
    # 7: chi mid±1 occupancy
    # 8: ming/bu gang tile (open gang)
    for m in ps.melds:
        if m.kind == MeldKind.GANG:
            if m.concealed:
                tile_block[4, m.tile] = 1.0
            else:
                tile_block[8, m.tile] = 1.0
            tile_block[5, m.tile] = 1.0
        elif m.kind == MeldKind.PENG:
            tile_block[6, m.tile] = 1.0
            tile_block[5, m.tile] = 1.0
        elif m.kind == MeldKind.CHI:
            for d in (-1, 0, 1):
                tt = m.tile + d
                if 0 <= tt < NUM_TILE_TYPES:
                    tile_block[7, tt] = 1.0
                    tile_block[5, tt] = 1.0

    # ---- ch 9..23 (per-opp 5-channel block) + ch 40..45 (per-opp high disc) ----
    # Per opp offset off ∈ {1,2,3}:
    #   base = 9 + (off-1)*5, high_base = 40 + (off-1)*2
    #     base+0 disc≥1, +1 disc≥2, +2 peng, +3 chi mid±1, +4 open gang
    #     high+0 disc≥3, high+1 disc==4
    for off in range(1, NUM_PLAYERS):
        opp = (actor + off) % NUM_PLAYERS
        base = opp_base(off)
        high = opp_disc_high_base(off)
        opp_ps = s.players[opp]
        disc_counts = [0] * NUM_TILE_TYPES
        for t in opp_ps.discards:
            disc_counts[t] += 1
        for t in range(NUM_TILE_TYPES):
            dc = disc_counts[t]
            if dc >= 1:
                tile_block[base + 0, t] = 1.0
            if dc >= 2:
                tile_block[base + 1, t] = 1.0
            if dc >= 3:
                tile_block[high + 0, t] = 1.0
            if dc == 4:
                tile_block[high + 1, t] = 1.0
        for m in opp_ps.melds:
            if m.kind == MeldKind.PENG:
                tile_block[base + 2, m.tile] = 1.0
            elif m.kind == MeldKind.CHI:
                for d in (-1, 0, 1):
                    tt = m.tile + d
                    if 0 <= tt < NUM_TILE_TYPES:
                        tile_block[base + 3, tt] = 1.0
            elif m.kind == MeldKind.GANG and not m.concealed:
                tile_block[base + 4, m.tile] = 1.0

    # ---- ch 36..39: own discard thermometer (mirror of ch0..3) ----
    own_disc_counts = [0] * NUM_TILE_TYPES
    for t in ps.discards:
        own_disc_counts[t] += 1
    for t in range(NUM_TILE_TYPES):
        dc = own_disc_counts[t]
        if dc >= 1:
            tile_block[36, t] = 1.0
        if dc >= 2:
            tile_block[37, t] = 1.0
        if dc >= 3:
            tile_block[38, t] = 1.0
        if dc == 4:
            tile_block[39, t] = 1.0

    # ---- ch 24/25/26: last_discard / last_drawn / pending_bu_gang one-hots ----
    is_draw = (engine.phase == Phase.DRAW)
    is_claim = (engine.phase == Phase.CLAIM)
    if s.last_discard >= 0 and (is_draw or is_claim):
        tile_block[CH_LAST_DISCARD, s.last_discard] = 1.0
    if s.last_drawn_tile >= 0 and is_draw:
        tile_block[CH_OWN_LAST_DRAWN, s.last_drawn_tile] = 1.0
    if s.pending_bu_gang_tile >= 0:
        tile_block[CH_PENDING_BU_GANG, s.pending_bu_gang_tile] = 1.0

    # ---- ch 27..29: shown_tile_counts {==1, ==2, ==3} ----
    for t in range(NUM_TILE_TYPES):
        sc = s.shown_tile_counts[t]
        if sc == 1:
            tile_block[CH_SHOWN_EQ1, t] = 1.0
        elif sc == 2:
            tile_block[CH_SHOWN_EQ2, t] = 1.0
        elif sc == 3:
            tile_block[CH_SHOWN_EQ3, t] = 1.0

    # ---- ch 30..35: static suit / terminal-honor / wind / dragon ----
    tile_block[CH_STATIC_BASE : CH_STATIC_BASE + 6] = _STATIC_TABLE

    # ---- scalars ----
    # 0..3: phase one-hot
    if engine.phase == Phase.DRAW:
        scalars[0] = 1.0
    elif engine.phase == Phase.MELD_DISCARD:
        scalars[1] = 1.0
    elif engine.phase == Phase.CLAIM:
        scalars[2] = 1.0
    elif engine.phase == Phase.QGH_POLL:
        scalars[3] = 1.0
    # 4..7: seat-wind one-hot, 8..11: prevalent-wind one-hot
    seat_wind = (actor - s.dealer) % NUM_PLAYERS
    scalars[4 + seat_wind] = 1.0
    scalars[8 + s.prevalent_wind] = 1.0
    # 12: last_action_was_kong
    scalars[12] = 1.0 if s.last_action_was_kong else 0.0
    # 13: own meld count / 4
    own_meld_count = len(ps.melds)
    scalars[13] = own_meld_count / 4.0
    # 14: own an_gang_n / 4, 15: own_open
    an_gang_n = sum(1 for m in ps.melds if m.kind == MeldKind.GANG and m.concealed)
    # C++ obsSystem: `mm.kind != MeldNone && !mm.concealed` — any non-concealed meld.
    # In Python every entry in ps.melds is a real meld, so just check concealed.
    own_open = any(not m.concealed for m in ps.melds)
    scalars[14] = an_gang_n / 4.0
    scalars[15] = 1.0 if own_open else 0.0
    # 16: own wall_size / 21, 17: own hand_total / 14, 18: total wall / 84
    scalars[16] = s.wall_size(actor) / 21.0
    own_hand_total = sum(ps.hand_counts)
    scalars[17] = own_hand_total / 14.0
    wall_total = sum(s.wall_size(p) for p in range(NUM_PLAYERS))
    scalars[18] = wall_total / 84.0
    # 19..30: per-opponent (3 × 4 fields):
    #   base+0 meld_count/4, +1 opp_open, +2 disc_total/21, +3 opp_has_an
    for off in range(1, NUM_PLAYERS):
        opp = (actor + off) % NUM_PLAYERS
        opp_ps = s.players[opp]
        base = 19 + (off - 1) * 4
        scalars[base + 0] = len(opp_ps.melds) / 4.0
        opp_open = any(not m.concealed for m in opp_ps.melds)
        opp_has_an = any(m.kind == MeldKind.GANG and m.concealed for m in opp_ps.melds)
        scalars[base + 1] = 1.0 if opp_open else 0.0
        scalars[base + 2] = len(opp_ps.discards) / 21.0
        scalars[base + 3] = 1.0 if opp_has_an else 0.0
    # 31: last_discarder offset / 3 (gated)
    if s.last_discard >= 0 and (is_draw or is_claim):
        last_off = (s.last_discarder - actor) % NUM_PLAYERS
        scalars[31] = last_off / 3.0
    # 32: locked_fan / 24 (lower-bound from current melds)
    locked = 0
    prev_w_tile = 27 + s.prevalent_wind          # 27..30
    seat_w_tile = 27 + seat_wind
    for m in ps.melds:
        if m.kind == MeldKind.CHI:
            continue
        t = m.tile
        if 31 <= t <= 33:
            locked += 2
        elif t == prev_w_tile:
            locked += 2
        elif t == seat_w_tile:
            locked += 2
        elif t < 27:
            rank = t % 9
            if rank == 0 or rank == 8:
                locked += 1
        if m.kind == MeldKind.GANG and m.concealed:
            locked += 1  # 暗杠
    scalars[SCALAR_LOCKED_FAN] = locked / 24.0
    # 33..36: per-suit unseen / {36, 36, 36, 28}. C++ bucket assignment is by
    # tile-id range (0..8, 9..17, 18..26, 27..33), regardless of the
    # SCALAR_UNSEEN_MAN/PIN/SOU constant names which can be misleading.
    unseen = [0, 0, 0, 0]
    for t in range(NUM_TILE_TYPES):
        un = 4 - s.shown_tile_counts[t] - ps.hand_counts[t]
        if un < 0:
            un = 0
        if t < 9:
            unseen[0] += un
        elif t < 18:
            unseen[1] += un
        elif t < 27:
            unseen[2] += un
        else:
            unseen[3] += un
    scalars[SCALAR_UNSEEN_MAN] = unseen[0] / 36.0
    scalars[SCALAR_UNSEEN_PIN] = unseen[1] / 36.0
    scalars[SCALAR_UNSEEN_SOU] = unseen[2] / 36.0
    scalars[SCALAR_UNSEEN_HONOR] = unseen[3] / 28.0

    # ---- v3.1: ch 46 + scalars 37..39 (tenpai / fan hints) ----
    _compute_tenpai_features(s, actor, tile_block, scalars)

    return obs


def encode_v3_action_history(engine: MahjongEngine, actor: int) -> torch.Tensor:
    """Returns [MAX_HISTORY, HISTORY_FIELDS] int64 tensor with player remapped
    to actor-relative seat (0=self, 1=next, 2=opposite, 3=prev). Empty slots
    are sentinel (-1, 0, -1). Mirrors env/madrona_vec_env.py:_snapshot."""
    out = torch.full((MAX_HISTORY, HISTORY_FIELDS), -1, dtype=torch.int64)
    # Zero sentinel for kind column so it matches madrona's (-1, 0, -1).
    out[:, 1] = 0
    hist = engine.state.action_history
    for i, (p_abs, kind, tile) in enumerate(hist[:MAX_HISTORY]):
        rel = (p_abs - actor) % NUM_PLAYERS
        out[i, 0] = rel
        out[i, 1] = int(kind)
        out[i, 2] = int(tile)
    return out
