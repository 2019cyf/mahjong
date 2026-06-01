// MCR (Chinese Standard Mahjong, Botzone judge variant) — Madrona ECS sim.
//
// Single-decision-per-step semantics, mirroring TensorMahjongEngine in
// game/gpu_engine.py: each `step()` consumes one ActionInput for the
// current actor and advances the per-world state until the next decision
// point (or PHASE_DONE).
//
// State lives entirely in singletons. The current actor is derived from the
// state (current_player during DRAW/MELD_DISCARD, claim_queue[claim_pos]
// during CLAIM/QGH_POLL). HU finalization uses the ported PyMahjongGB fan
// calculator linked from src/fan/.

#include <madrona/mw_gpu_entry.hpp>

#include <algorithm>  // std::sort on tiny arrays only — see notes in fan_calculator port

#include "sim.hpp"
#include "fan/fan_calculator.h"
#include "fan/tile.h"
#include "fan/shanten.h"

using namespace madrona;

namespace mjm {

// ===========================================================================
// Helpers: encoding, indexing, RNG.
// ===========================================================================

// 0..33 tile id → PyMahjongGB tile_t (0xSR layout).
static inline mahjong::tile_t toPymjTile(int32_t tid) {
    static constexpr mahjong::tile_t kMap[34] = {
        mahjong::TILE_1m, mahjong::TILE_2m, mahjong::TILE_3m, mahjong::TILE_4m, mahjong::TILE_5m,
        mahjong::TILE_6m, mahjong::TILE_7m, mahjong::TILE_8m, mahjong::TILE_9m,
        mahjong::TILE_1s, mahjong::TILE_2s, mahjong::TILE_3s, mahjong::TILE_4s, mahjong::TILE_5s,
        mahjong::TILE_6s, mahjong::TILE_7s, mahjong::TILE_8s, mahjong::TILE_9s,
        mahjong::TILE_1p, mahjong::TILE_2p, mahjong::TILE_3p, mahjong::TILE_4p, mahjong::TILE_5p,
        mahjong::TILE_6p, mahjong::TILE_7p, mahjong::TILE_8p, mahjong::TILE_9p,
        mahjong::TILE_E, mahjong::TILE_S, mahjong::TILE_W, mahjong::TILE_N,
        mahjong::TILE_C, mahjong::TILE_F, mahjong::TILE_P,
    };
    return kMap[tid];
}

static inline bool isSuited(int32_t tid) { return tid < 27; }

// Compute the decision-making seat for the current state. Returns -1 in
// PHASE_DONE. Matches gpu_state.TensorMahjongState.current_actor().
static inline int32_t currentActor(const MahjongState& s) {
    if (s.phase == consts::PhaseDone) return -1;
    if (s.phase == consts::PhaseClaim || s.phase == consts::PhaseQGHPoll) {
        int32_t pos = s.claim_pos;
        if (pos < 0) pos = 0;
        if (pos >= consts::numPlayers - 1) pos = consts::numPlayers - 2;
        return s.claim_queue[pos];
    }
    return s.current_player;
}

// Decode policy's discrete action index into (kind, tile, chi_mid). Pure
// function of (action_idx, last_discard). Mirrors decode_action_index in
// env/gpu_legality.py.
struct DecodedAction {
    int32_t kind;
    int32_t tile;
    int32_t chi_mid;
};
static inline DecodedAction decodeAction(int32_t a, int32_t last_disc) {
    DecodedAction d = {consts::ActPass, -1, -1};
    if (a == consts::idxPass) {
        d.kind = consts::ActPass;
    } else if (a == consts::idxHu) {
        d.kind = consts::ActHu;
    } else if (a == consts::idxPeng) {
        d.kind = consts::ActPeng;
        d.tile = last_disc;
    } else if (a == consts::idxChiLow) {
        d.kind = consts::ActChi; d.tile = last_disc; d.chi_mid = last_disc + 1;
    } else if (a == consts::idxChiMid) {
        d.kind = consts::ActChi; d.tile = last_disc; d.chi_mid = last_disc;
    } else if (a == consts::idxChiHigh) {
        d.kind = consts::ActChi; d.tile = last_disc; d.chi_mid = last_disc - 1;
    } else if (a == consts::idxMingGang) {
        d.kind = consts::ActMingGang; d.tile = last_disc;
    } else if (a >= consts::idxDiscardBase && a < consts::idxAnGangBase) {
        d.kind = consts::ActDiscard; d.tile = a - consts::idxDiscardBase;
    } else if (a >= consts::idxAnGangBase && a < consts::idxBuGangBase) {
        d.kind = consts::ActAnGang; d.tile = a - consts::idxAnGangBase;
    } else if (a >= consts::idxBuGangBase && a < consts::numActions) {
        d.kind = consts::ActBuGang; d.tile = a - consts::idxBuGangBase;
    }
    return d;
}

// ===========================================================================
// Deal / draw / discard / claim / kong / HU / terminal.
// All mutate `s` (the per-world MahjongState singleton).
// ===========================================================================

// Build a randomized 136-tile deck split across 4 per-player walls of 34, then
// deal 13 to each player, then pop dealer's first draw. Mirrors
// TensorMahjongEngine._reset_indices.
//
// If override_tiles != nullptr, use the supplied [4][34] layout instead of
// shuffling. This is the path used by tests/diff_vs_legacy_inject.py to
// feed identical deals to both engines for bit-exact comparison.
static void dealNewGame(MahjongState& s, RandKey base_key, uint32_t episode_id,
                        int32_t dealer, int32_t prevalent_wind,
                        const int32_t (*override_tiles)[consts::wallPerPlayer] = nullptr) {
    // Per-episode RNG: split base_key by (episode_id, world idx). We don't
    // have access to worldID() here — caller should have set up s.rng before.
    (void)base_key; (void)episode_id;

    if (override_tiles != nullptr) {
        // Use caller-supplied wall layout verbatim.
        for (int32_t p = 0; p < consts::numPlayers; ++p) {
            for (int32_t k = 0; k < consts::wallPerPlayer; ++k) {
                s.wall_tiles[p][k] = override_tiles[p][k];
            }
        }
    } else {
        // 1) Build canonical 136-tile bag, then Fisher-Yates shuffle.
        int32_t deck[consts::deckSize];
        for (int32_t t = 0, k = 0; t < consts::numTileTypes; ++t) {
            for (int32_t c = 0; c < consts::deckPerType; ++c, ++k) {
                deck[k] = t;
            }
        }
        for (int32_t i = consts::deckSize - 1; i > 0; --i) {
            uint32_t r = s.rng.sampleI32(0, i + 1);
            int32_t tmp = deck[i]; deck[i] = deck[(int32_t)r]; deck[(int32_t)r] = tmp;
        }
        // 2) Layout per-player walls: 4 × 34.
        for (int32_t p = 0; p < consts::numPlayers; ++p) {
            for (int32_t k = 0; k < consts::wallPerPlayer; ++k) {
                s.wall_tiles[p][k] = deck[p * consts::wallPerPlayer + k];
            }
        }
    }

    // 3) Zero hand_counts / discards / shown_tile_counts.
    for (int32_t p = 0; p < consts::numPlayers; ++p) {
        for (int32_t t = 0; t < consts::numTileTypes; ++t) {
            s.hand_counts[p][t] = 0;
            s.discards[p][t] = 0;
        }
    }
    for (int32_t t = 0; t < consts::numTileTypes; ++t) {
        s.shown_tile_counts[t] = 0;
    }

    // 4) Initial deal: pop the BACK 13 of each player's wall into hand
    //    (matching gpu_engine.py: deal_slice = wall_block[:, :, 21:34]).
    for (int32_t p = 0; p < consts::numPlayers; ++p) {
        s.wall_size[p] = consts::wallPerPlayer;
        for (int32_t k = 0; k < consts::handInitial; ++k) {
            int32_t pos = consts::wallPerPlayer - consts::handInitial + k;  // 21..33
            int32_t tile = s.wall_tiles[p][pos];
            s.hand_counts[p][tile] += 1;
        }
        s.wall_size[p] = consts::wallPerPlayer - consts::handInitial;  // 21
    }

    // 5) Dealer's first draw: pop the back-most remaining tile (pos 20).
    int32_t first_pos = s.wall_size[dealer] - 1;
    int32_t first_tile = s.wall_tiles[dealer][first_pos];
    s.hand_counts[dealer][first_tile] += 1;
    s.wall_size[dealer] -= 1;

    // 6) Reset everything derived.
    for (int32_t p = 0; p < consts::numPlayers; ++p) {
        s.meld_count[p] = 0;
        for (int32_t m = 0; m < consts::maxMelds; ++m) {
            s.melds[p][m] = {consts::MeldNone, -1, 0, 0};
        }
    }
    s.last_discard = -1;
    s.last_discarder = -1;
    s.current_player = dealer;
    s.last_drawn_tile = first_tile;
    s.last_action_was_kong = 0;
    s.pending_bu_gang_tile = -1;
    s.pending_bu_gang_player = -1;
    s.phase = consts::PhaseDraw;
    s.dealer = dealer;
    s.prevalent_wind = prevalent_wind;
    for (int32_t i = 0; i < consts::numPlayers - 1; ++i) {
        s.claim_queue[i] = -1;
        s.claims_kind[i] = consts::ActPass;
        s.claims_tile[i] = -1;
        s.claims_chi_mid[i] = -1;
    }
    s.claim_pos = 0;
    s.terminal = 0;
    s.winner = -1;
    s.fan_total = 0;
    s.hu_kind = consts::HuNone;
    s.turn_count = 0;
    s.history_count = 0;
    for (int32_t i = 0; i < consts::maxHistory; ++i) {
        s.action_history[i][0] = -1;  // player sentinel
        s.action_history[i][1] = 0;   // kind sentinel (ActPass)
        s.action_history[i][2] = -1;  // tile sentinel
    }
    for (int32_t p = 0; p < consts::numPlayers; ++p) {
        s.score_delta[p] = 0;
        s.win_reward_seat[p] = 0;
    }
}

// Append an action record to the per-episode history log. Silent truncation
// past the bound — `maxHistory` is sized for the max plausible MCR game.
static inline void recordAction(MahjongState& s, int32_t player,
                                int32_t kind, int32_t tile) {
    if (s.history_count < consts::maxHistory) {
        s.action_history[s.history_count][0] = player;
        s.action_history[s.history_count][1] = kind;
        s.action_history[s.history_count][2] = tile;
        s.history_count += 1;
    }
}

// Wall draw for current_player. If wall empty → 荒庄 (draw end).
static void drawForCurrent(MahjongState& s, bool kong_replacement);

static inline void endInDraw(MahjongState& s) {
    s.terminal = 1;
    s.winner = -1;
    s.hu_kind = consts::HuDraw;
    s.fan_total = 0;
    for (int32_t p = 0; p < consts::numPlayers; ++p) {
        s.score_delta[p] = 0;
        s.win_reward_seat[p] = 0;
    }
    s.phase = consts::PhaseDone;
}

static void drawForCurrent(MahjongState& s, bool kong_replacement) {
    int32_t cp = s.current_player;
    int32_t ws = s.wall_size[cp];
    if (ws <= 0) {
        endInDraw(s);
        return;
    }
    int32_t pos = ws - 1;
    int32_t tile = s.wall_tiles[cp][pos];
    s.hand_counts[cp][tile] += 1;
    s.wall_size[cp] = ws - 1;
    s.last_drawn_tile = tile;
    s.last_action_was_kong = kong_replacement ? 1 : 0;
    s.phase = consts::PhaseDraw;
}

// Build a 14-tile flat list (counts → standing_tiles) for fan calculator.
// Returns count written. Caller-owned buffer must hold 14 slots.
static int32_t flattenHand(const MahjongState& s, int32_t seat, mahjong::tile_t* out) {
    int32_t n = 0;
    for (int32_t t = 0; t < consts::numTileTypes; ++t) {
        int32_t c = s.hand_counts[seat][t];
        while (c-- > 0) out[n++] = toPymjTile(t);
    }
    return n;
}

// Translate our internal Meld to PyMahjongGB pack_t.
static int32_t buildFixedPacks(const MahjongState& s, int32_t seat,
                               mahjong::pack_t* out) {
    int32_t n = s.meld_count[seat];
    for (int32_t i = 0; i < n; ++i) {
        const Meld& m = s.melds[seat][i];
        mahjong::tile_t t = toPymjTile(m.tile);
        if (m.kind == consts::MeldChi) {
            out[i] = mahjong::make_pack((uint8_t)m.offer, PACK_TYPE_CHOW, t);
        } else if (m.kind == consts::MeldPeng) {
            out[i] = mahjong::make_pack((uint8_t)m.offer, PACK_TYPE_PUNG, t);
        } else {  // MeldGang
            uint8_t off = m.concealed ? 0 : (uint8_t)m.offer;
            out[i] = mahjong::make_pack(off, PACK_TYPE_KONG, t);
        }
    }
    return n;
}

// Call fan calculator. Returns the total fan if win is valid (≥minFan),
// otherwise returns 0 (caller decides what to do).
//
// hand_excludes_win_tile=true: standing_tiles does NOT include the win tile
//   (ron path). PyMahjongGB will add it back internally. In this case the
//   caller must arrange that hand_counts[seat][win_tile] is the count WITHOUT
//   the win tile (which is true on ron — the discarded tile is in the
//   discarder's pile, not in winner's hand).
// hand_excludes_win_tile=false: standing_tiles INCLUDES the win tile (zimo
//   path). We drop one copy before calling so the PyMahjongGB API is happy
//   (it expects standing without winTile).
static int32_t computeFanTotal(const MahjongState& s, int32_t seat,
                               int32_t win_tile, bool is_self_drawn,
                               bool is_about_kong, bool is_wall_last,
                               bool is_4th_tile,
                               bool hand_excludes_win_tile) {
    mahjong::tile_t standing[14];
    int32_t n = 0;

    // Build the flat standing list. If the hand currently includes the
    // win tile (zimo), drop one copy.
    int32_t drop_remaining = hand_excludes_win_tile ? 0 : 1;
    for (int32_t t = 0; t < consts::numTileTypes; ++t) {
        int32_t c = s.hand_counts[seat][t];
        if (drop_remaining > 0 && t == win_tile && c > 0) {
            c -= 1;
            drop_remaining -= 1;
        }
        while (c-- > 0) standing[n++] = toPymjTile(t);
    }

    mahjong::calculate_param_t p = {};
    p.hand_tiles.tile_count = n;
    for (int32_t i = 0; i < n; ++i) p.hand_tiles.standing_tiles[i] = standing[i];
    p.hand_tiles.pack_count = buildFixedPacks(s, seat, p.hand_tiles.fixed_packs);

    p.win_tile = toPymjTile(win_tile);
    uint8_t flag = 0;
    if (is_self_drawn) flag |= WIN_FLAG_SELF_DRAWN;
    if (is_4th_tile)   flag |= WIN_FLAG_4TH_TILE;
    if (is_about_kong) flag |= WIN_FLAG_ABOUT_KONG;
    if (is_wall_last)  flag |= WIN_FLAG_WALL_LAST;
    p.win_flag = flag;

    // Seat wind = (seat - dealer) mod 4. Prevalent fixed by world cfg.
    int32_t seat_wind = (seat - s.dealer + consts::numPlayers) % consts::numPlayers;
    p.prevalent_wind = (mahjong::wind_t)s.prevalent_wind;
    p.seat_wind = (mahjong::wind_t)seat_wind;

    mahjong::fan_table_t ft = {};
    int ret = mahjong::calculate_fan(&p, &ft);
    if (ret < 0) return 0;
    int32_t total = 0;
    for (int32_t i = 1; i < mahjong::FAN_TABLE_SIZE; ++i) {
        if (ft[i]) total += ft[i] * mahjong::fan_value_table[i];
    }
    return total;
}

// ---------------------------------------------------------------------------
// Tenpai feature extraction for obs.
//
// Outputs:
//   per_tile_fan[34] : per-winning-tile fan / 24  (0 if not a winning tile)
//   *is_tenpai_out   : 1.0 if hand is basic-form tenpai, else 0.0
//   *max_fan_out     : max fan over all winning tiles / 24
//   *shanten_out     : basic-form shanten / 8 (clamped 0..1); 0 when tenpai
//
// Only meaningful when the actor's hand is in a 13-tile state
// (standing_cnt + 3 * pack_count == 13). For post-draw 14-tile states
// (PhaseDraw / PhaseMeldDiscard) we skip and leave outputs zero — the model
// can read CH_OWN_HAND_* to know it has 14 tiles and infer that the tenpai
// scalars are sentinel-zero in that phase.
//
// Uses basic_form_shanten + computeFanTotal — captures the majority of
// hands; 七对/十三幺/全不靠 etc. would each need separate fan calls and are
// left out to keep per-step cost bounded (≤ 1 + 7 fan_calc per actor).
// ---------------------------------------------------------------------------
static void computeTenpaiFeatures(const MahjongState& s, int32_t seat,
                                  float* per_tile_fan,
                                  float* is_tenpai_out,
                                  float* max_fan_out,
                                  float* shanten_out) {
    for (int i = 0; i < consts::numTileTypes; ++i) per_tile_fan[i] = 0.f;
    *is_tenpai_out = 0.f;
    *max_fan_out = 0.f;
    *shanten_out = 1.f;  // 8 / 8 = max

    // Build standing tiles from hand_counts.
    mahjong::tile_t standing[14];
    int32_t n = 0;
    for (int32_t t = 0; t < consts::numTileTypes; ++t) {
        int32_t c = s.hand_counts[seat][t];
        while (c-- > 0) {
            if (n < 14) standing[n++] = toPymjTile(t);
        }
    }

    // Build packs from melds.
    mahjong::pack_t packs[4];
    int32_t pack_n = buildFixedPacks(s, seat, packs);

    // Only meaningful for "tenpai-checkable" 13-tile state.
    int32_t total = n + 3 * pack_n;
    if (total != 13) return;

    // basic_form_shanten populates `useful` with tiles that improve shanten
    // by 1 — so when sh=0 (tenpai), `useful` is the set of winning tiles.
    mahjong::useful_table_t useful = {};
    int sh = mahjong::basic_form_shanten(standing, n, &useful);
    if (sh < 0) sh = 0;
    if (sh > 8) sh = 8;
    *shanten_out = (float)sh / 8.f;
    if (sh > 0) return;

    *is_tenpai_out = 1.f;

    // For each useful (winning) tile, compute hypothetical ron-style fan.
    // Using ron flag is conservative — zimo would add 1 fan (自摸) but we
    // can't tell the model the timing in advance.
    int32_t max_fan = 0;
    for (int32_t t = 0; t < consts::numTileTypes; ++t) {
        mahjong::tile_t pymjt = toPymjTile(t);
        if (!useful[pymjt]) continue;
        int32_t fan = computeFanTotal(s, seat, t,
                                       /*is_self_drawn=*/false,
                                       /*is_about_kong=*/false,
                                       /*is_wall_last=*/false,
                                       /*is_4th_tile=*/false,
                                       /*hand_excludes_win_tile=*/true);
        if (fan < 8) continue;  // doesn't meet 8-fan minimum
        per_tile_fan[t] = (float)fan / 24.f;
        if (fan > max_fan) max_fan = fan;
    }
    *max_fan_out = (float)max_fan / 24.f;
}

// Score payouts per MCR: zimo — all 3 losers pay (8+fan); ron/qgh — dianpao
// pays (8+fan), other 2 pay 8 each. Score sums to zero per env.
static void finalizeWin(MahjongState& s, int32_t winner, int32_t fan_total,
                        int32_t hu_kind, int32_t dianpao) {
    s.terminal = 1;
    s.winner = winner;
    s.hu_kind = hu_kind;
    s.fan_total = fan_total;
    s.phase = consts::PhaseDone;
    int32_t big = 8 + fan_total;
    int32_t small = 8;
    for (int32_t p = 0; p < consts::numPlayers; ++p) {
        if (p == winner) {
            s.win_reward_seat[p] = 1;
            if (hu_kind == consts::HuZimo) s.score_delta[p] = 3 * big;
            else                            s.score_delta[p] = big + 2 * small;
        } else {
            s.win_reward_seat[p] = -1;
            if (hu_kind == consts::HuZimo) {
                s.score_delta[p] = -big;
            } else {
                s.score_delta[p] = (p == dianpao) ? -big : -small;
            }
        }
    }
}

// ---------- DISCARD (DRAW or MELD_DISCARD → CLAIM) ----------
static void applyDiscard(MahjongState& s, int32_t tile) {
    int32_t actor = s.current_player;
    s.hand_counts[actor][tile] -= 1;
    s.discards[actor][tile] += 1;
    s.last_discard = tile;
    s.last_discarder = actor;
    s.turn_count += 1;
    recordAction(s, actor, consts::ActDiscard, tile);
    // last_action_was_kong is preserved through the claim phase so a downstream
    // RON in CLAIM can read 杠上炮 correctly.
    for (int32_t off = 1; off < consts::numPlayers; ++off) {
        s.claim_queue[off - 1] = (actor + off) % consts::numPlayers;
    }
    s.claim_pos = 0;
    for (int32_t i = 0; i < consts::numPlayers - 1; ++i) {
        s.claims_kind[i] = consts::ActPass;
        s.claims_tile[i] = -1;
        s.claims_chi_mid[i] = -1;
    }
    s.phase = consts::PhaseClaim;
}

// ---------- PENG ----------
static void applyPeng(MahjongState& s, int32_t player, int32_t tile) {
    s.hand_counts[player][tile] -= 2;
    int32_t discarder = s.last_discarder;
    s.discards[discarder][tile] -= 1;  // tile leaves discarder's river
    int32_t offer = (discarder - player + consts::numPlayers) % consts::numPlayers;
    int32_t k = s.meld_count[player];
    s.melds[player][k] = {consts::MeldPeng, tile, offer, 0};
    s.meld_count[player] = k + 1;
    s.shown_tile_counts[tile] += 3;
    s.current_player = player;
    s.last_action_was_kong = 0;
    s.phase = consts::PhaseMeldDiscard;
    recordAction(s, player, consts::ActPeng, tile);
}

// ---------- CHI ----------
static void applyChi(MahjongState& s, int32_t player, int32_t claimed_tile, int32_t mid) {
    int32_t low = mid - 1;
    int32_t high = mid + 1;
    if (claimed_tile != low)  s.hand_counts[player][low]  -= 1;
    if (claimed_tile != mid)  s.hand_counts[player][mid]  -= 1;
    if (claimed_tile != high) s.hand_counts[player][high] -= 1;
    int32_t discarder = s.last_discarder;
    s.discards[discarder][claimed_tile] -= 1;
    s.shown_tile_counts[low]  += 1;
    s.shown_tile_counts[mid]  += 1;
    s.shown_tile_counts[high] += 1;
    int32_t offer = claimed_tile - low + 1;  // {1,2,3}
    int32_t k = s.meld_count[player];
    s.melds[player][k] = {consts::MeldChi, mid, offer, 0};
    s.meld_count[player] = k + 1;
    s.current_player = player;
    s.last_action_was_kong = 0;
    s.phase = consts::PhaseMeldDiscard;
    recordAction(s, player, consts::ActChi, mid);
}

// ---------- MING_GANG (claim discard, 3 in hand) ----------
static void applyMingGang(MahjongState& s, int32_t player, int32_t tile) {
    s.hand_counts[player][tile] -= 3;
    int32_t discarder = s.last_discarder;
    s.discards[discarder][tile] -= 1;
    int32_t offer = (discarder - player + consts::numPlayers) % consts::numPlayers;
    int32_t k = s.meld_count[player];
    s.melds[player][k] = {consts::MeldGang, tile, offer, 0};
    s.meld_count[player] = k + 1;
    s.shown_tile_counts[tile] = 4;
    s.current_player = player;
    s.last_action_was_kong = 1;
    recordAction(s, player, consts::ActMingGang, tile);
    drawForCurrent(s, /*kong_replacement=*/true);
}

// ---------- AN_GANG (concealed kong from hand of 4) ----------
static void applyAnGang(MahjongState& s, int32_t tile) {
    int32_t p = s.current_player;
    s.hand_counts[p][tile] -= 4;
    int32_t k = s.meld_count[p];
    s.melds[p][k] = {consts::MeldGang, tile, 0, /*concealed=*/1};
    s.meld_count[p] = k + 1;
    // shown_tile_counts NOT updated — judge treats an_gang as concealed.
    recordAction(s, p, consts::ActAnGang, tile);
    drawForCurrent(s, /*kong_replacement=*/true);
}

// ---------- BU_GANG (upgrade existing PENG of `tile` to GANG) → QGH poll ----------
static void applyBuGang(MahjongState& s, int32_t tile) {
    int32_t p = s.current_player;
    // Locate the PENG slot for `tile`. We trust the caller (legality is
    // upstream); fall back silently to first slot if not found.
    int32_t slot = -1;
    for (int32_t m = 0; m < s.meld_count[p]; ++m) {
        if (s.melds[p][m].kind == consts::MeldPeng && s.melds[p][m].tile == tile) {
            slot = m; break;
        }
    }
    if (slot < 0) slot = 0;
    s.hand_counts[p][tile] -= 1;
    s.melds[p][slot].kind = consts::MeldGang;
    s.melds[p][slot].concealed = 0;
    s.shown_tile_counts[tile] = 4;
    s.pending_bu_gang_tile = tile;
    s.pending_bu_gang_player = p;
    s.last_action_was_kong = 1;
    recordAction(s, p, consts::ActBuGang, tile);
    // Begin QGH_POLL (queue ordered by seat distance from declarer).
    for (int32_t off = 1; off < consts::numPlayers; ++off) {
        s.claim_queue[off - 1] = (p + off) % consts::numPlayers;
    }
    s.claim_pos = 0;
    for (int32_t i = 0; i < consts::numPlayers - 1; ++i) {
        s.claims_kind[i] = consts::ActPass;
        s.claims_tile[i] = -1;
        s.claims_chi_mid[i] = -1;
    }
    s.phase = consts::PhaseQGHPoll;
}

// ---------- All-PASS resolution → discard becomes visible, next player draws ----------
static void applyAllPass(MahjongState& s) {
    int32_t discarder = s.last_discarder;
    int32_t discard = s.last_discard;
    s.shown_tile_counts[discard] += 1;
    s.current_player = (discarder + 1) % consts::numPlayers;
    drawForCurrent(s, /*kong_replacement=*/false);
}

// ---------- HU paths ----------
// Helper: wall_size of the player AFTER `ref` (used for 海底/妙手 detection).
static inline int32_t nextWallSizeOf(const MahjongState& s, int32_t ref) {
    return s.wall_size[(ref + 1) % consts::numPlayers];
}

// Fan total for the LEGAL-MASK HU check, using the same win flags as the apply
// path (applyZimoHu / applyRonHu / applyQGHHu). The legal mask must offer HU
// only when the hand actually reaches >=minFan, not merely a winning shape —
// otherwise sub-8-fan shapes are offered then silently force-discarded/passed,
// diverging from the Python engine (which runs the full fan check in
// legal_actions).
static int32_t huFanForLegal(const MahjongState& s, int32_t actor,
                             int32_t win_tile, bool is_draw, bool is_claim,
                             bool is_qgh) {
    (void)is_qgh;
    bool self_drawn = is_draw;
    bool fourth = (s.shown_tile_counts[win_tile] >= 3);
    bool about_kong, wall_last, hand_excl;
    if (is_draw) {
        about_kong = s.last_action_was_kong != 0;
        wall_last  = (nextWallSizeOf(s, actor) == 0);
        hand_excl  = false;                 // zimo: hand_counts includes win tile
    } else if (is_claim) {
        about_kong = s.last_action_was_kong != 0;
        wall_last  = (nextWallSizeOf(s, s.last_discarder) == 0);
        hand_excl  = true;
    } else { // qgh
        about_kong = true;
        wall_last  = (nextWallSizeOf(s, s.pending_bu_gang_player) == 0);
        hand_excl  = true;
    }
    return computeFanTotal(s, actor, win_tile, self_drawn, about_kong,
                           wall_last, fourth, hand_excl);
}

static void applyZimoHu(MahjongState& s) {
    int32_t p = s.current_player;
    int32_t win_tile = s.last_drawn_tile;
    bool about_kong = s.last_action_was_kong != 0;
    bool wall_last = (nextWallSizeOf(s, p) == 0);
    bool fourth = (s.shown_tile_counts[win_tile] >= 3);
    int32_t fan = computeFanTotal(s, p, win_tile, /*self_drawn=*/true,
                                  about_kong, wall_last, fourth,
                                  /*hand_excludes_win_tile=*/false);
    if (fan >= consts::minFan) {
        recordAction(s, p, consts::ActHu, win_tile);
        finalizeWin(s, p, fan, consts::HuZimo, /*dianpao=*/-1);
    } else {
        // Invalid HU → force-discard the just-drawn tile so the env doesn't
        // stall (matches existing engine behavior).
        applyDiscard(s, win_tile);
    }
}

static void applyRonHu(MahjongState& s, int32_t player) {
    int32_t win_tile = s.last_discard;
    int32_t dianpao = s.last_discarder;
    bool about_kong = s.last_action_was_kong != 0;
    bool wall_last = (nextWallSizeOf(s, dianpao) == 0);
    bool fourth = (s.shown_tile_counts[win_tile] >= 3);
    int32_t fan = computeFanTotal(s, player, win_tile, /*self_drawn=*/false,
                                  about_kong, wall_last, fourth,
                                  /*hand_excludes_win_tile=*/true);
    if (fan >= consts::minFan) {
        recordAction(s, player, consts::ActHu, win_tile);
        finalizeWin(s, player, fan, consts::HuRon, dianpao);
    } else {
        // Invalid RON vote silently passes (everyone-passed semantics).
        applyAllPass(s);
    }
}

static void applyQGHHu(MahjongState& s, int32_t player) {
    int32_t win_tile = s.pending_bu_gang_tile;
    int32_t dianpao = s.pending_bu_gang_player;
    bool wall_last = (nextWallSizeOf(s, dianpao) == 0);
    bool fourth = (s.shown_tile_counts[win_tile] >= 3);
    int32_t fan = computeFanTotal(s, player, win_tile, /*self_drawn=*/false,
                                  /*about_kong=*/true, wall_last, fourth,
                                  /*hand_excludes_win_tile=*/true);
    if (fan >= consts::minFan) {
        recordAction(s, player, consts::ActHu, win_tile);
        finalizeWin(s, player, fan, consts::HuQGH, dianpao);
    } else {
        s.pending_bu_gang_tile = -1;
        s.pending_bu_gang_player = -1;
        drawForCurrent(s, /*kong_replacement=*/true);
    }
}

// ---------- Claim resolution (after 3 claim responses collected) ----------
static int32_t claimPriority(int32_t kind) {
    if (kind == consts::ActHu) return 4;
    if (kind == consts::ActMingGang) return 3;
    if (kind == consts::ActPeng) return 2;
    if (kind == consts::ActChi) return 1;
    return 0;
}

static void resolveClaims(MahjongState& s) {
    // Find highest-priority claim, ties broken by lowest slot (closest to discarder).
    int32_t best = 0;
    int32_t best_prio = claimPriority(s.claims_kind[0]);
    for (int32_t i = 1; i < consts::numPlayers - 1; ++i) {
        int32_t pr = claimPriority(s.claims_kind[i]);
        if (pr > best_prio) { best = i; best_prio = pr; }
    }
    int32_t wp = s.claim_queue[best];
    int32_t kind = s.claims_kind[best];
    int32_t tile = s.claims_tile[best];
    int32_t chi_mid = s.claims_chi_mid[best];

    if (best_prio == 0)                         applyAllPass(s);
    else if (kind == consts::ActHu)             applyRonHu(s, wp);
    else if (kind == consts::ActMingGang)       applyMingGang(s, wp, tile);
    else if (kind == consts::ActPeng)           applyPeng(s, wp, tile);
    else if (kind == consts::ActChi)            applyChi(s, wp, tile, chi_mid);
}

static void resolveQGH(MahjongState& s) {
    int32_t hu_slot = -1;
    for (int32_t i = 0; i < consts::numPlayers - 1; ++i) {
        if (s.claims_kind[i] == consts::ActHu) { hu_slot = i; break; }
    }
    if (hu_slot >= 0) {
        applyQGHHu(s, s.claim_queue[hu_slot]);
    } else {
        s.pending_bu_gang_tile = -1;
        s.pending_bu_gang_player = -1;
        drawForCurrent(s, /*kong_replacement=*/true);
    }
}

// Forward decl for the shape check (defined alongside legalSystem below).
static bool huShapeCheck(const int32_t* hc_excluding_win, int32_t meld_cnt,
                         int32_t win_tile);

// Mirrors legalSystem's CLAIM / QGH legality. Returns true if the current
// claim_actor has ANY non-PASS action available (PENG / CHI / MING_GANG / HU).
// Cheap checks first; HU shape check (expensive PyMahjongGB call) last.
static bool claimActorHasNonPassOption(const MahjongState& s) {
    if (s.claim_pos < 0 || s.claim_pos >= consts::numPlayers - 1) return false;
    int32_t actor = s.claim_queue[s.claim_pos];
    if (actor < 0) return false;
    bool is_claim = (s.phase == consts::PhaseClaim);
    bool is_qgh = (s.phase == consts::PhaseQGHPoll);
    if (!is_claim && !is_qgh) return false;

    if (is_claim && s.last_discard >= 0) {
        int ld = s.last_discard;
        int h = s.hand_counts[actor][ld];
        if (h >= 2) return true;  // PENG (also covers MING_GANG when h>=3)
        bool next_of = (actor == (s.last_discarder + 1) % consts::numPlayers);
        if (next_of && isSuited(ld)) {
            int suit_low = (ld / 9) * 9;
            int suit_high = suit_low + 8;
            int dm2 = ld - 2, dm1 = ld - 1, dp1 = ld + 1, dp2 = ld + 2;
            auto have = [&](int idx) {
                if (idx < 0 || idx >= consts::numTileTypes) return false;
                return s.hand_counts[actor][idx] >= 1;
            };
            if (dp2 <= suit_high && have(dp1) && have(dp2)) return true;
            if (dm1 >= suit_low && dp1 <= suit_high && have(dm1) && have(dp1)) return true;
            if (dm2 >= suit_low && have(dm2) && have(dm1)) return true;
        }
    }

    int32_t win_tile = is_claim ? s.last_discard : s.pending_bu_gang_tile;
    bool can_hu_phase = is_claim || (is_qgh && actor != s.pending_bu_gang_player);
    if (win_tile >= 0 && can_hu_phase) {
        int32_t excl[consts::numTileTypes];
        for (int t = 0; t < consts::numTileTypes; ++t) excl[t] = s.hand_counts[actor][t];
        if (huShapeCheck(excl, s.meld_count[actor], win_tile)
            && huFanForLegal(s, actor, win_tile, /*is_draw=*/false, is_claim,
                             is_qgh) >= consts::minFan)
            return true;
    }
    return false;
}

// Fast-forward through any CLAIM / QGH seat whose only legal action is PASS.
// In MCR ~70% of CLAIM responses are forced-PASS; skipping them inside the
// env reclaims those policy steps. Individual PASS responses aren't recorded
// in action_history (resolveClaims / resolveQGH record the outcome instead),
// so this transformation is invisible to the policy.
static void autoSkipPasses(MahjongState& s) {
    while ((s.phase == consts::PhaseClaim || s.phase == consts::PhaseQGHPoll)
           && s.claim_pos < consts::numPlayers - 1
           && !claimActorHasNonPassOption(s)) {
        int32_t pos = s.claim_pos;
        s.claims_kind[pos] = consts::ActPass;
        s.claims_tile[pos] = -1;
        s.claims_chi_mid[pos] = -1;
        s.claim_pos = pos + 1;
        if (s.claim_pos == consts::numPlayers - 1) {
            if (s.phase == consts::PhaseClaim) resolveClaims(s);
            else                                resolveQGH(s);
            return;
        }
    }
}

// ===========================================================================
// ECS systems.
// ===========================================================================

// One decision step. Reads ActionInput, dispatches by current phase.
inline void stepSystem(Engine& ctx, MahjongState& s) {
    auto& a_in = ctx.singleton<ActionInput>();
    if (s.phase == consts::PhaseDone) return;  // env terminated, await reset
    DecodedAction d = decodeAction(a_in.action, s.last_discard);

    if (s.phase == consts::PhaseDraw || s.phase == consts::PhaseMeldDiscard) {
        if (d.kind == consts::ActDiscard) {
            applyDiscard(s, d.tile);
        } else if (s.phase == consts::PhaseDraw && d.kind == consts::ActAnGang) {
            applyAnGang(s, d.tile);
        } else if (s.phase == consts::PhaseDraw && d.kind == consts::ActBuGang) {
            applyBuGang(s, d.tile);
        } else if (s.phase == consts::PhaseDraw && d.kind == consts::ActHu) {
            applyZimoHu(s);
        }
        // else: illegal under-trust-caller — silently ignore.
    } else if (s.phase == consts::PhaseClaim) {
        // Record this seat's response; resolve when we have all 3.
        int32_t pos = s.claim_pos;
        s.claims_kind[pos] = d.kind;
        s.claims_tile[pos] = d.tile;
        s.claims_chi_mid[pos] = d.chi_mid;
        s.claim_pos = pos + 1;
        if (s.claim_pos == consts::numPlayers - 1) {
            resolveClaims(s);
        }
    } else if (s.phase == consts::PhaseQGHPoll) {
        int32_t pos = s.claim_pos;
        // QGH only cares about HU vs not-HU.
        s.claims_kind[pos] = (d.kind == consts::ActHu) ? consts::ActHu : consts::ActPass;
        s.claim_pos = pos + 1;
        if (s.claim_pos == consts::numPlayers - 1) {
            resolveQGH(s);
        }
    }

    // After any transition into / within CLAIM or QGH, fast-forward
    // forced-PASS responses so the next decision step belongs to an actor
    // with a real choice.
    autoSkipPasses(s);
}

// Reset system — applies WorldReset.reset==1 OR (autoReset && terminal).
inline void resetSystem(Engine& ctx, WorldReset& reset) {
    auto& s = ctx.singleton<MahjongState>();
    bool should_reset = (reset.reset != 0);
    if (ctx.data().autoReset && s.terminal != 0) {
        should_reset = true;
    }
    if (!should_reset) return;
    reset.reset = 0;
    uint32_t epi = ++ctx.data().curWorldEpisode;
    // Refresh per-episode RNG by re-splitting initRandKey with episode and world.
    s.rng = madrona::RNG(madrona::rand::split_i(
        ctx.data().initRandKey, epi, (uint32_t)ctx.worldID().idx));
    s.episode_id = epi;
    auto& deck = ctx.singleton<DeckOverride>();
    const int32_t (*override_tiles)[consts::wallPerPlayer] =
        (deck.use != 0) ? deck.tiles : nullptr;
    dealNewGame(s, ctx.data().initRandKey, epi,
                ctx.data().defaultDealer, ctx.data().defaultPrevalentWind,
                override_tiles);
}

// ===========================================================================
// Observation encoder — mirrors env/gpu_observation.py layout (36×34 + 32).
// Channels and scalars indexed from the current actor's POV.
// ===========================================================================

// Static per-tile suit/honor table (6 × 34). Layout:
//   row 0..2: is_man / is_pin / is_sou
//   row 3:    is_terminal_or_honor (1/9 of suits + all honors)
//   row 4:    is_wind  (F1..F4)
//   row 5:    is_dragon (J1..J3)
struct TileStaticTable {
    float v[6][consts::numTileTypes];
    constexpr TileStaticTable() : v{} {
        for (int i = 0; i < 9; ++i) v[0][i] = 1.0f;
        for (int i = 9; i < 18; ++i) v[1][i] = 1.0f;
        for (int i = 18; i < 27; ++i) v[2][i] = 1.0f;
        int term_idxs[6] = {0, 8, 9, 17, 18, 26};
        for (int i = 0; i < 6; ++i) v[3][term_idxs[i]] = 1.0f;
        for (int i = 27; i < 34; ++i) v[3][i] = 1.0f;
        for (int i = 27; i < 31; ++i) v[4][i] = 1.0f;
        for (int i = 31; i < 34; ++i) v[5][i] = 1.0f;
    }
};
static constexpr TileStaticTable kTileStaticTable{};

inline void obsSystem(Engine& ctx, MahjongState& s) {
    auto& obs = ctx.singleton<Obs>();
    float* tile_block = obs.v;                                         // [36, 34]
    float* scalars = obs.v + consts::obsNumChannels * consts::numTileTypes;
    for (int i = 0; i < consts::obsLen; ++i) obs.v[i] = 0.f;

    int32_t actor = currentActor(s);
    if (actor < 0) return;  // PHASE_DONE — zeros are fine.

    auto set_ch = [&](int ch, int tile, float val) {
        tile_block[ch * consts::numTileTypes + tile] = val;
    };
    auto get_ch = [&](int ch, int tile) -> float& {
        return tile_block[ch * consts::numTileTypes + tile];
    };

    // ---- channels 0..3: own hand counts {>=1, >=2, >=3, ==4} ----
    for (int t = 0; t < consts::numTileTypes; ++t) {
        int c = s.hand_counts[actor][t];
        if (c >= 1) set_ch(0, t, 1.f);
        if (c >= 2) set_ch(1, t, 1.f);
        if (c >= 3) set_ch(2, t, 1.f);
        if (c == 4) set_ch(3, t, 1.f);
    }

    // ---- channels 4..8: own meld bookkeeping ----
    // 4: an_gang_done (concealed kong tile)
    // 5: any meld touches this tile
    // 6: peng tile
    // 7: chi includes (mid ± 1)
    // 8: open gang tile
    for (int m = 0; m < s.meld_count[actor]; ++m) {
        const Meld& mm = s.melds[actor][m];
        if (mm.kind == consts::MeldGang) {
            if (mm.concealed) set_ch(4, mm.tile, 1.f);
            else              set_ch(8, mm.tile, 1.f);
            set_ch(5, mm.tile, 1.f);
        } else if (mm.kind == consts::MeldPeng) {
            set_ch(6, mm.tile, 1.f);
            set_ch(5, mm.tile, 1.f);
        } else if (mm.kind == consts::MeldChi) {
            for (int d = -1; d <= 1; ++d) {
                int tt = mm.tile + d;
                if (tt >= 0 && tt < consts::numTileTypes) {
                    set_ch(7, tt, 1.f);
                    set_ch(5, tt, 1.f);
                }
            }
        }
    }

    // ---- channels 9..23: per-opponent (offsets +1, +2, +3) ----
    // Per opp (5 channels at base = 9 + (off-1)*5):
    //   +0  disc_≥1
    //   +1  disc_≥2
    //   +2  peng
    //   +3  chi mid±1
    //   +4  open gang
    // Higher disc layers (≥3, =4) live in channels 40..45 (added v3 token-model)
    // because we wanted to keep the original 24-channel block stable across
    // checkpoints.
    for (int off = 1; off < consts::numPlayers; ++off) {
        int opp = (actor + off) % consts::numPlayers;
        int base = 9 + (off - 1) * 5;
        int high_base = 40 + (off - 1) * 2;   // 40, 42, 44 → (≥3, =4)
        for (int t = 0; t < consts::numTileTypes; ++t) {
            int dc = s.discards[opp][t];
            if (dc >= 1) set_ch(base + 0, t, 1.f);
            if (dc >= 2) set_ch(base + 1, t, 1.f);
            if (dc >= 3) set_ch(high_base + 0, t, 1.f);
            if (dc == 4) set_ch(high_base + 1, t, 1.f);
        }
        for (int m = 0; m < s.meld_count[opp]; ++m) {
            const Meld& mm = s.melds[opp][m];
            if (mm.kind == consts::MeldPeng) {
                set_ch(base + 2, mm.tile, 1.f);
            } else if (mm.kind == consts::MeldChi) {
                for (int d = -1; d <= 1; ++d) {
                    int tt = mm.tile + d;
                    if (tt >= 0 && tt < consts::numTileTypes) set_ch(base + 3, tt, 1.f);
                }
            } else if (mm.kind == consts::MeldGang && !mm.concealed) {
                // Concealed kong of opponent: tile is hidden, so only show open gangs.
                set_ch(base + 4, mm.tile, 1.f);
            }
        }
    }

    // ---- channels 36..39: own discard thermometer (NEW v3 token-model) ----
    // Mirror layout to ch0..3 (own hand thermometer) for symmetry; lets the
    // token model use the same Linear projection for both.
    for (int t = 0; t < consts::numTileTypes; ++t) {
        int dc = s.discards[actor][t];
        if (dc >= 1) set_ch(36, t, 1.f);
        if (dc >= 2) set_ch(37, t, 1.f);
        if (dc >= 3) set_ch(38, t, 1.f);
        if (dc == 4) set_ch(39, t, 1.f);
    }

    // ---- channels 24..26: one-hots for last_discard / last_drawn / pending_bu_gang ----
    // Phase-aware gating (mirrors env/gpu_observation.py:178-205):
    //   - ch24 (last_discard): only during DRAW / CLAIM phases (the tile is
    //         in play; in DONE / between rounds it shouldn't influence policy).
    //   - ch25 (last_drawn_tile): only during DRAW (the actor IS the drawer
    //         then). In CLAIM/QGH_POLL the actor is NOT the drawer, so showing
    //         the drawer's just-drawn tile would leak hidden information to
    //         the claimer.
    //   - ch26 (pending_bu_gang_tile): always (only nonzero during QGH_POLL
    //         when it's deliberately public anyway).
    bool _is_draw = (s.phase == consts::PhaseDraw);
    bool _is_claim = (s.phase == consts::PhaseClaim);
    if (s.last_discard >= 0 && (_is_draw || _is_claim))
        set_ch(24, s.last_discard, 1.f);
    if (s.last_drawn_tile >= 0 && _is_draw)
        set_ch(25, s.last_drawn_tile, 1.f);
    if (s.pending_bu_gang_tile >= 0)
        set_ch(26, s.pending_bu_gang_tile, 1.f);

    // ---- channels 27..29: shown counts {==1,==2,==3} ----
    for (int t = 0; t < consts::numTileTypes; ++t) {
        int sc = s.shown_tile_counts[t];
        if (sc == 1) set_ch(27, t, 1.f);
        if (sc == 2) set_ch(28, t, 1.f);
        if (sc == 3) set_ch(29, t, 1.f);
    }

    // ---- channels 30..35: static suit/honor ----
    for (int ch = 0; ch < 6; ++ch)
        for (int t = 0; t < consts::numTileTypes; ++t)
            set_ch(30 + ch, t, kTileStaticTable.v[ch][t]);

    // ---- scalars (32) ----
    scalars[0] = (s.phase == consts::PhaseDraw)        ? 1.f : 0.f;
    scalars[1] = (s.phase == consts::PhaseMeldDiscard) ? 1.f : 0.f;
    scalars[2] = (s.phase == consts::PhaseClaim)       ? 1.f : 0.f;
    scalars[3] = (s.phase == consts::PhaseQGHPoll)     ? 1.f : 0.f;
    int seat_wind = (actor - s.dealer + consts::numPlayers) % consts::numPlayers;
    scalars[4 + seat_wind] = 1.f;
    scalars[8 + s.prevalent_wind] = 1.f;
    scalars[12] = s.last_action_was_kong ? 1.f : 0.f;
    scalars[13] = (float)s.meld_count[actor] / 4.f;
    int an_gang_n = 0;
    bool own_open = false;
    for (int m = 0; m < s.meld_count[actor]; ++m) {
        if (s.melds[actor][m].kind == consts::MeldGang && s.melds[actor][m].concealed)
            an_gang_n += 1;
        if (s.melds[actor][m].kind != consts::MeldNone && !s.melds[actor][m].concealed)
            own_open = true;
    }
    scalars[14] = (float)an_gang_n / 4.f;
    scalars[15] = own_open ? 1.f : 0.f;
    scalars[16] = (float)s.wall_size[actor] / 21.f;
    int own_hand_total = 0;
    for (int t = 0; t < consts::numTileTypes; ++t) own_hand_total += s.hand_counts[actor][t];
    scalars[17] = (float)own_hand_total / 14.f;
    int wall_total = 0;
    for (int p = 0; p < consts::numPlayers; ++p) wall_total += s.wall_size[p];
    scalars[18] = (float)wall_total / 84.f;
    for (int off = 1; off < consts::numPlayers; ++off) {
        int opp = (actor + off) % consts::numPlayers;
        int base = 19 + (off - 1) * 4;
        scalars[base + 0] = (float)s.meld_count[opp] / 4.f;
        bool opp_open = false; bool opp_has_an = false;
        for (int m = 0; m < s.meld_count[opp]; ++m) {
            if (s.melds[opp][m].kind != consts::MeldNone && !s.melds[opp][m].concealed) opp_open = true;
            if (s.melds[opp][m].kind == consts::MeldGang && s.melds[opp][m].concealed) opp_has_an = true;
        }
        scalars[base + 1] = opp_open ? 1.f : 0.f;
        int opp_disc_total = 0;
        for (int t = 0; t < consts::numTileTypes; ++t) opp_disc_total += s.discards[opp][t];
        scalars[base + 2] = (float)opp_disc_total / 21.f;
        scalars[base + 3] = opp_has_an ? 1.f : 0.f;
    }
    // Gate last_discarder offset to DRAW/CLAIM phases (matches ch24 gating;
    // in MELD_DISCARD / QGH_POLL the actor has no FRESH discard to react
    // to — exposing the stale last_discarder would confuse training).
    if (s.last_discard >= 0 && (_is_draw || _is_claim)) {
        int last_off = (s.last_discarder - actor + consts::numPlayers) % consts::numPlayers;
        scalars[31] = (float)last_off / 3.f;
    } else {
        scalars[31] = 0.f;
    }

    // ---- scalar 32: locked fan from current melds (lower-bound, no fan_calc) ----
    // Sums per-meld fan contributions: yakuhai (dragon / prevalent / seat-wind)
    // triplets +2 each; suited terminal triplets +1 each; concealed kong +1 each.
    // Multi-meld combo fan (双暗杠 / 三杠 / 四杠 / 碰碰胡 etc.) deliberately NOT
    // computed here — those need the full hand and are paid by HU-time fan_calc.
    int32_t locked_fan = 0;
    int32_t prev_w_tile = 27 + s.prevalent_wind;       // 27..30
    int32_t seat_w_tile = 27 + seat_wind;              // 27..30
    for (int32_t m = 0; m < s.meld_count[actor]; ++m) {
        const Meld& mm = s.melds[actor][m];
        if (mm.kind == consts::MeldChi) continue;
        int32_t t = mm.tile;
        // Yakuhai checks (dragons, prevalent wind, seat wind).
        if (t >= 31 && t <= 33) {
            locked_fan += 2;
        } else if (t == prev_w_tile) {
            locked_fan += 2;
        } else if (t == seat_w_tile) {
            locked_fan += 2;
        } else if (t < 27) {
            // Suited terminal triplet (1 or 9 of any suit).
            int32_t rank = t % 9;
            if (rank == 0 || rank == 8) locked_fan += 1;
        }
        if (mm.kind == consts::MeldGang && mm.concealed) {
            locked_fan += 1;  // 暗杠 itself, per kong
        }
    }
    scalars[32] = (float)locked_fan / 24.f;  // 24 ~ practical upper bound

    // ---- scalars 33..36: per-suit "unseen" counts (4 - shown - own_hand) ----
    // Tells the model how much of each suit is still hidden — useful for
    // tenpai / ukeire estimation. Max per suit: man/pin/sou = 36, honors = 28.
    int32_t unseen_per_suit[4] = {0, 0, 0, 0};   // man, pin, sou, honors
    for (int32_t t = 0; t < consts::numTileTypes; ++t) {
        int32_t un = 4 - s.shown_tile_counts[t] - s.hand_counts[actor][t];
        if (un < 0) un = 0;
        int32_t suit = (t < 9) ? 0 : (t < 18) ? 1 : (t < 27) ? 2 : 3;
        unseen_per_suit[suit] += un;
    }
    scalars[33] = (float)unseen_per_suit[0] / 36.f;
    scalars[34] = (float)unseen_per_suit[1] / 36.f;
    scalars[35] = (float)unseen_per_suit[2] / 36.f;
    scalars[36] = (float)unseen_per_suit[3] / 28.f;

    // ---- channel 46 + scalars 37..39: tenpai / fan hints ----
    // Compute basic-form shanten + per-winning-tile fan for the actor's
    // hand. Only meaningful in 13-tile states (Claim / QGHPoll, or pre-draw);
    // 14-tile post-draw states leave these outputs at zero (the model can
    // tell from CH_OWN_HAND_* that it's the 14-tile state).
    float* tenpai_chan = &tile_block[46 * consts::numTileTypes];
    computeTenpaiFeatures(s, actor, tenpai_chan,
                           &scalars[37], &scalars[38], &scalars[39]);
}

// Copy MahjongState.action_history → exported ActionHistoryExport singleton.
// Runs after obsSystem so the trainer always sees the post-step history (the
// action that just happened is already in the log).
inline void historySystem(Engine& ctx, MahjongState& s) {
    auto& out = ctx.singleton<ActionHistoryExport>();
    for (int32_t i = 0; i < consts::maxHistory; ++i) {
        int32_t base = i * consts::historyFields;
        out.v[base + 0] = s.action_history[i][0];
        out.v[base + 1] = s.action_history[i][1];
        out.v[base + 2] = s.action_history[i][2];
    }
}

// ===========================================================================
// Legal mask — mirrors env/gpu_legality.py.
// ===========================================================================

// Quick "can-win shape" check using PyMahjongGB's shanten helpers.
// `hc_excluding_win` is the count vector NOT including win_tile; meld_cnt is
// the number of fixed melds (the corresponding tiles are also excluded from
// hc — they live in `melds[]`). Returns true if adding win_tile gives a valid
// shape: basic (4 mianzi + 1 pair), seven pairs, or thirteen orphans.
static bool huShapeCheck(const int32_t* hc_excluding_win, int32_t meld_cnt,
                         int32_t win_tile) {
    int32_t expected = 13 - 3 * meld_cnt;
    int32_t total = 0;
    mahjong::tile_t standing[14];
    int32_t n = 0;
    for (int t = 0; t < consts::numTileTypes; ++t) {
        int c = hc_excluding_win[t];
        total += c;
        while (c-- > 0) standing[n++] = toPymjTile(t);
    }
    if (total != expected || n != expected) return false;
    mahjong::tile_t pyt = toPymjTile(win_tile);
    if (mahjong::is_basic_form_win(standing, n, pyt)) return true;
    if (meld_cnt == 0) {
        if (mahjong::is_seven_pairs_win(standing, n, pyt)) return true;
        if (mahjong::is_thirteen_orphans_win(standing, n, pyt)) return true;
        if (mahjong::is_knitted_straight_win(standing, n, pyt)) return true;
        if (mahjong::is_honors_and_knitted_tiles_win(standing, n, pyt)) return true;
    }
    return false;
}

inline void legalSystem(Engine& ctx, MahjongState& s) {
    auto& m = ctx.singleton<LegalMask>();
    for (int i = 0; i < consts::numActions; ++i) m.v[i] = 0;
    if (s.phase == consts::PhaseDone) return;

    int32_t actor = currentActor(s);
    if (actor < 0) return;
    bool is_draw = (s.phase == consts::PhaseDraw);
    bool is_meld_discard = (s.phase == consts::PhaseMeldDiscard);
    bool is_claim = (s.phase == consts::PhaseClaim);
    bool is_qgh = (s.phase == consts::PhaseQGHPoll);

    // PASS allowed in CLAIM / QGH only.
    if (is_claim || is_qgh) m.v[consts::idxPass] = 1;

    // HU: shape check on hand-excluding-win-tile + the win tile separately.
    int32_t win_tile = -1;
    if (is_draw)       win_tile = s.last_drawn_tile;
    else if (is_claim) win_tile = s.last_discard;
    else if (is_qgh)   win_tile = s.pending_bu_gang_tile;
    bool can_hu_phase = is_draw || is_claim
        || (is_qgh && actor != s.pending_bu_gang_player);
    if (win_tile >= 0 && can_hu_phase) {
        int32_t excl[consts::numTileTypes];
        for (int t = 0; t < consts::numTileTypes; ++t) excl[t] = s.hand_counts[actor][t];
        // For DRAW the hand already includes the drawn tile; remove it to get
        // the "excluding win tile" form expected by is_basic_form_win.
        if (is_draw && excl[win_tile] > 0) excl[win_tile] -= 1;
        if (huShapeCheck(excl, s.meld_count[actor], win_tile)
            && huFanForLegal(s, actor, win_tile, is_draw, is_claim, is_qgh)
                   >= consts::minFan) {
            m.v[consts::idxHu] = 1;
        }
    }

    // Discard / an_gang / bu_gang / claims.
    bool kong_legal = (s.wall_size[actor] > 0)
                      && (s.wall_size[(actor + 1) % consts::numPlayers] > 0);

    if (is_draw || is_meld_discard) {
        for (int t = 0; t < consts::numTileTypes; ++t) {
            if (s.hand_counts[actor][t] > 0) {
                m.v[consts::idxDiscardBase + t] = 1;
            }
        }
    }
    if (is_draw) {
        for (int t = 0; t < consts::numTileTypes; ++t) {
            if (s.hand_counts[actor][t] == 4 && kong_legal) {
                m.v[consts::idxAnGangBase + t] = 1;
            }
        }
        // BU_GANG: need an existing PENG meld of this tile + ≥1 in hand
        bool peng[consts::numTileTypes] = {};
        for (int mm = 0; mm < s.meld_count[actor]; ++mm) {
            if (s.melds[actor][mm].kind == consts::MeldPeng) {
                int tt = s.melds[actor][mm].tile;
                if (tt >= 0 && tt < consts::numTileTypes) peng[tt] = true;
            }
        }
        for (int t = 0; t < consts::numTileTypes; ++t) {
            if (peng[t] && s.hand_counts[actor][t] >= 1 && kong_legal) {
                m.v[consts::idxBuGangBase + t] = 1;
            }
        }
    }
    if (is_claim && s.last_discard >= 0) {
        int ld = s.last_discard;
        int h = s.hand_counts[actor][ld];
        if (h >= 2) m.v[consts::idxPeng] = 1;
        if (h >= 3 && kong_legal) m.v[consts::idxMingGang] = 1;
        // CHI only by next-of-discarder & suited
        bool next_of = (actor == (s.last_discarder + 1) % consts::numPlayers);
        if (next_of && isSuited(ld)) {
            int suit_low = (ld / 9) * 9;
            int suit_high = suit_low + 8;
            int dm2 = ld - 2, dm1 = ld - 1, dp1 = ld + 1, dp2 = ld + 2;
            auto have = [&](int idx) {
                if (idx < 0 || idx >= consts::numTileTypes) return false;
                return s.hand_counts[actor][idx] >= 1;
            };
            if (dp2 <= suit_high && have(dp1) && have(dp2))
                m.v[consts::idxChiLow] = 1;
            if (dm1 >= suit_low && dp1 <= suit_high && have(dm1) && have(dp1))
                m.v[consts::idxChiMid] = 1;
            if (dm2 >= suit_low && have(dm2) && have(dm1))
                m.v[consts::idxChiHigh] = 1;
        }
    }
}

// ---------- Final export: actor, done, rewards, terminal info ----------
inline void finalSystem(Engine& ctx, MahjongState& s) {
    ctx.singleton<Actor>().v = currentActor(s);
    auto& done = ctx.singleton<Done>();
    auto& wr = ctx.singleton<WinReward>();
    auto& sr = ctx.singleton<ScoreReward>();
    auto& ti = ctx.singleton<TerminalInfo>();
    done.v = (s.terminal != 0) ? 1 : 0;
    for (int p = 0; p < consts::numPlayers; ++p) {
        wr.v[p] = (s.terminal != 0) ? (float)s.win_reward_seat[p] : 0.f;
        sr.v[p] = (s.terminal != 0) ? (float)s.score_delta[p] : 0.f;
    }
    ti.winner = s.winner;
    ti.hu_kind = s.hu_kind;
    ti.fan_total = s.fan_total;
    ti._pad = 0;
}

// ===========================================================================
// Registration + task graph.
// ===========================================================================

void Sim::registerTypes(ECSRegistry& registry, const Config& /*cfg*/) {
    base::registerTypes(registry);

    registry.registerSingleton<MahjongState>();
    registry.registerSingleton<WorldReset>();
    registry.registerSingleton<ActionInput>();
    registry.registerSingleton<Obs>();
    registry.registerSingleton<LegalMask>();
    registry.registerSingleton<WinReward>();
    registry.registerSingleton<ScoreReward>();
    registry.registerSingleton<Done>();
    registry.registerSingleton<Actor>();
    registry.registerSingleton<TerminalInfo>();
    registry.registerSingleton<DeckOverride>();
    registry.registerSingleton<ActionHistoryExport>();
    registry.registerSingleton<WorldIDExport>();

    registry.exportSingleton<WorldReset>((uint32_t)ExportID::Reset);
    registry.exportSingleton<ActionInput>((uint32_t)ExportID::ActionInput);
    registry.exportSingleton<Obs>((uint32_t)ExportID::Obs);
    registry.exportSingleton<LegalMask>((uint32_t)ExportID::LegalMask);
    registry.exportSingleton<WinReward>((uint32_t)ExportID::WinReward);
    registry.exportSingleton<ScoreReward>((uint32_t)ExportID::ScoreReward);
    registry.exportSingleton<Done>((uint32_t)ExportID::Done);
    registry.exportSingleton<Actor>((uint32_t)ExportID::Actor);
    registry.exportSingleton<TerminalInfo>((uint32_t)ExportID::TerminalInfo);
    registry.exportSingleton<DeckOverride>((uint32_t)ExportID::DeckOverride);
    registry.exportSingleton<ActionHistoryExport>((uint32_t)ExportID::ActionHistory);
    registry.exportSingleton<WorldIDExport>((uint32_t)ExportID::WorldIDExport);
}

void Sim::setupTasks(TaskGraphManager& mgr, const Config& /*cfg*/) {
    TaskGraphBuilder& b = mgr.init(TaskGraphID::Step);

    // Order: step → obs → legal → final → reset (terminal-then-reset semantics
    // matches escape_room: rewards/done are visible to the trainer for the
    // step that terminated, THEN reset rebuilds the next episode).
    auto step = b.addToGraph<ParallelForNode<Engine, stepSystem, MahjongState>>({});
    auto obs = b.addToGraph<ParallelForNode<Engine, obsSystem, MahjongState>>({step});
    auto legal = b.addToGraph<ParallelForNode<Engine, legalSystem, MahjongState>>({obs});
    auto hist = b.addToGraph<ParallelForNode<Engine, historySystem, MahjongState>>({legal});
    auto fin = b.addToGraph<ParallelForNode<Engine, finalSystem, MahjongState>>({hist});
    auto reset = b.addToGraph<ParallelForNode<Engine, resetSystem, WorldReset>>({fin});
    (void)reset;
}

Sim::Sim(Engine& ctx, const Config& cfg, const WorldInit& /*init*/)
    : WorldBase(ctx),
      initRandKey(cfg.initRandKey),
      autoReset(cfg.autoReset),
      defaultDealer(cfg.defaultDealer),
      defaultPrevalentWind(cfg.defaultPrevalentWind),
      curWorldEpisode(0) {
    auto& s = ctx.singleton<MahjongState>();
    s.rng = madrona::RNG(madrona::rand::split_i(
        cfg.initRandKey, 0, (uint32_t)ctx.worldID().idx));
    s.episode_id = 0;
    // Initialize DeckOverride to "off" — the trainer must explicitly set
    // .use=1 (and populate .tiles) BEFORE triggering reset to inject a deck.
    auto& deck = ctx.singleton<DeckOverride>();
    deck.use = 0;
    for (int p = 0; p < consts::numPlayers; ++p)
        for (int k = 0; k < consts::wallPerPlayer; ++k)
            deck.tiles[p][k] = 0;
    dealNewGame(s, cfg.initRandKey, 0, cfg.defaultDealer, cfg.defaultPrevalentWind);

    // Zero the export singletons.
    ctx.singleton<WorldReset>().reset = 0;
    ctx.singleton<ActionInput>().action = 0;
    for (int i = 0; i < consts::obsLen; ++i) ctx.singleton<Obs>().v[i] = 0.f;
    for (int i = 0; i < consts::numActions; ++i) ctx.singleton<LegalMask>().v[i] = 0;
    for (int p = 0; p < consts::numPlayers; ++p) {
        ctx.singleton<WinReward>().v[p] = 0.f;
        ctx.singleton<ScoreReward>().v[p] = 0.f;
    }
    ctx.singleton<Done>().v = 0;
    ctx.singleton<Actor>().v = currentActor(s);
    ctx.singleton<TerminalInfo>() = {-1, consts::HuNone, 0, 0};

    // Stamp this row's worldID for trainer-side defensive assert. WorldID
    // is fixed for a row's lifetime; if any future task-graph change
    // sorts the singleton archetype, this will diverge from row index
    // and the trainer will fail-fast on next snap.
    ctx.singleton<WorldIDExport>().v = ctx.worldID().idx;

    // Zero ActionHistoryExport — dealNewGame already cleared MahjongState's
    // copy; we mirror that here so the first exported snap is consistent.
    auto& hist_out = ctx.singleton<ActionHistoryExport>();
    for (int i = 0; i < consts::maxHistory * consts::historyFields; ++i) {
        // Sentinel pattern matches dealNewGame: player=-1, kind=0, tile=-1.
        int field = i % consts::historyFields;
        hist_out.v[i] = (field == 1) ? 0 : -1;
    }

    // Compute initial obs / legal mask so the trainer can sample on first step.
    obsSystem(ctx, s);
    legalSystem(ctx, s);
}

}  // namespace mjm

// Required by Madrona's GPU path; harmless on CPU executor.
MADRONA_BUILD_MWGPU_ENTRY(mjm::Engine, mjm::Sim, mjm::Sim::Config, mjm::Sim::WorldInit)
