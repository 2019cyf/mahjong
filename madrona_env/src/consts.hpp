#pragma once

#include <cstdint>

namespace mjm {

namespace consts {

// Chinese Standard Mahjong, Botzone judge variant (per-player 34-tile wall,
// no flowers). Matches game/tiles.py + game/gpu_state.py in the existing repo.
inline constexpr int32_t numPlayers = 4;
inline constexpr int32_t numTileTypes = 34;             // W1..W9, T1..T9, B1..B9, F1..F4, J1..J3
inline constexpr int32_t deckPerType = 4;
inline constexpr int32_t deckSize = numTileTypes * deckPerType;  // 136
inline constexpr int32_t handInitial = 13;
inline constexpr int32_t wallPerPlayer = numTileTypes;  // 34 — Botzone layout
inline constexpr int32_t maxMelds = 4;                  // 4 mianzi max per player

// Action space (109 discrete actions). Layout MUST match env/gpu_legality.py:
//   0           : PASS
//   1           : HU
//   2           : PENG
//   3, 4, 5     : CHI low / mid / high
//   6           : MING_GANG
//   7..40       : DISCARD tile 0..33
//   41..74      : AN_GANG tile 0..33
//   75..108     : BU_GANG tile 0..33
inline constexpr int32_t numActions = 109;
inline constexpr int32_t idxPass = 0;
inline constexpr int32_t idxHu = 1;
inline constexpr int32_t idxPeng = 2;
inline constexpr int32_t idxChiLow = 3;
inline constexpr int32_t idxChiMid = 4;
inline constexpr int32_t idxChiHigh = 5;
inline constexpr int32_t idxMingGang = 6;
inline constexpr int32_t idxDiscardBase = 7;
inline constexpr int32_t idxAnGangBase = idxDiscardBase + numTileTypes;  // 41
inline constexpr int32_t idxBuGangBase = idxAnGangBase + numTileTypes;   // 75

// Observation layout (1601 floats, v3 token-model extended).
//   46 tile-channels × 34 tile types + 37 scalar features
//
// Tile channels 0..35: unchanged from v3.0 (see obsSystem in sim.cpp).
// New channels 36..45 expose:
//   [36..39] own_disc_≥1, ≥2, ≥3, =4    (own discard pile thermometer)
//   [40, 41] opp+1 disc_≥3, disc_=4    (higher count layers, used to
//             reconstruct exact counts past 2)
//   [42, 43] opp+2 disc_≥3, disc_=4
//   [44, 45] opp+3 disc_≥3, disc_=4
//
// Scalars [0..36]: unchanged from v3.0.
//   [0..31]  phase / winds / counts / last_discarder (v1)
//   [32]     locked_fan / 24 — sum of fan locked in by current melds
//            (PENG/GANG of dragons +2, yakuhai +2, terminal +1, AN_GANG +1).
//   [33..36] per-suit "unseen" / max (man / pin / sou / honor).
// v3.1: +1 channel (winning_tile_max_fan), +3 scalars
// (is_tenpai, max_winning_fan, shanten) at indices 46 / 37..39.
inline constexpr int32_t obsNumChannels = 47;
inline constexpr int32_t obsScalarLen = 40;
inline constexpr int32_t obsLen = obsNumChannels * numTileTypes + obsScalarLen;
static_assert(obsLen == 47 * 34 + 40, "obs layout sanity");

// Global action history (option C — full sequence of state-changing actions
// per episode, in chronological order). Exported as a separate
// [N, maxHistory, historyFields] int32 tensor — independent of the flat obs.
// Each slot stores (absolute_player, action_kind, tile).
//   - absolute_player: 0..3 seat id. Sentinel -1 = empty slot.
//   - action_kind: matches ActionKind enum (ActDiscard / ActPeng / ActChi /
//     ActMingGang / ActAnGang / ActBuGang / ActHu). ActPass is NOT recorded
//     (passes during CLAIM are not state-changing).
//   - tile: 0..33; for CHI we record the MID tile (= meld center).
// Bound: 128 covers a max MCR game (84 draws + claims + kongs + final HU).
// Truncates silently if the bound is exceeded.
inline constexpr int32_t maxHistory = 128;
inline constexpr int32_t historyFields = 3;

// Phase IDs (mirror gpu_state.PHASE_* exactly).
enum Phase : int32_t {
    PhaseDraw = 0,
    PhaseMeldDiscard = 1,
    PhaseClaim = 2,
    PhaseQGHPoll = 3,
    PhaseDone = 4,
};

// Action kind IDs (mirror gpu_state.ACTION_*).
enum ActionKind : int32_t {
    ActPass = 0,
    ActDiscard = 1,
    ActPeng = 2,
    ActChi = 3,
    ActMingGang = 4,
    ActAnGang = 5,
    ActBuGang = 6,
    ActHu = 7,
};

// Meld kinds.
enum MeldKind : int32_t {
    MeldNone = -1,
    MeldPeng = 0,
    MeldGang = 1,
    MeldChi = 2,
};

// Hu kinds (terminal labeling).
enum HuKind : int32_t {
    HuNone = 0,
    HuZimo = 1,
    HuRon = 2,
    HuQGH = 3,   // 抢杠胡
    HuDraw = 4,  // 荒庄
};

// Minimum fan to declare a valid HU under MCR rules.
inline constexpr int32_t minFan = 8;

}  // namespace consts

}  // namespace mjm
