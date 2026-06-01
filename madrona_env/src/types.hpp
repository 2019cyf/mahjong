#pragma once

#include <madrona/components.hpp>
#include <madrona/rand.hpp>

#include "consts.hpp"

namespace mjm {

using madrona::Entity;
using madrona::RandKey;
using madrona::CountT;

// --------------------------------------------------------------------------
// I/O singletons — exported to Python as tensors.
// --------------------------------------------------------------------------

// External / internal reset trigger. Mirrors escape_room's WorldReset:
// set reset=1 to force a fresh deal next step. Auto-reset (after terminal)
// is controlled by Sim::autoReset config flag.
struct WorldReset {
    int32_t reset;
};

// Per-world input: the action index sampled by the policy for the current
// actor. Range [0, 109). Interpretation depends on env's phase (see
// consts.hpp comment block for the 109-action layout).
struct ActionInput {
    int32_t action;
};

// Per-world deal override. Lets the trainer / test harness skip the
// internal RNG-driven shuffle and supply a fixed per-player wall layout.
// Used by tests/diff_vs_legacy_inject.py to feed identical deals to both
// Madrona and the legacy TensorMahjongEngine, eliminating RNG variance
// as a confound when comparing behaviour.
//
//   use   = 1  →  on next reset, ignore RNG and use `tiles` instead.
//   use   = 0  →  shuffle internally (normal training path).
//   tiles      :  [4, 34] int32 — per-player wall layout. Hand is dealt
//                 from the back 13 of each row, dealer's first draw is at
//                 position 20 (matching dealNewGame's normal path).
struct DeckOverride {
    int32_t use;
    int32_t tiles[consts::numPlayers][consts::wallPerPlayer];
};

// Per-world flat observation vector (1261 floats, v3 extended; current-actor POV).
struct Obs {
    float v[consts::obsLen];
};

// Per-world global action history: chronological log of all state-changing
// actions in the episode. Stored as [maxHistory, 3] = (player, kind, tile).
// Empty slots are sentinel (player=-1, kind=0, tile=-1).
//
// This is exported as a SEPARATE tensor from Obs because (a) it's int32 not
// float32 and (b) it's variable-length info that the policy may want to embed
// before mixing with the flat obs, not project linearly.
struct ActionHistoryExport {
    int32_t v[consts::maxHistory * consts::historyFields];
};

// Per-world legal-action mask. int32 (not bool) because madrona's tensor
// export expects fixed-width fields with no implicit packing.
struct LegalMask {
    int32_t v[consts::numActions];
};

// Per-world reward + termination. Dual reward (win + score) as in
// SingleEnv: phase-A trainer fits win, phase-D fine-tune fits score.
// Reward tensors are NONZERO only on the step that ended an episode.
struct WinReward {
    float v[consts::numPlayers];
};
struct ScoreReward {
    float v[consts::numPlayers];
};
struct Done {
    int32_t v;  // 1 only on the step that finalized an episode
};

// Per-world current decision-maker seat ∈ {-1..3}. -1 means env is in
// PHASE_DONE (waiting for reset).
struct Actor {
    int32_t v;
};

// Defensive-export: the engine's view of this row's worldID. Written once
// at Sim construction; the trainer asserts `world_id_tensor[i] == i` after
// every step to fail-fast if a future task-graph change introduces archetype
// sorting (which would silently shuffle the row→world mapping).
struct WorldIDExport {
    int32_t v;
};

// Per-world terminal info (only valid when Done.v=1). Lets the trainer
// inspect what kind of HU happened (zimo/ron/qgh/draw) without re-decoding
// from rewards. Mirrors gpu_state.HU_*.
struct TerminalInfo {
    int32_t winner;   // -1 on draw
    int32_t hu_kind;  // HuKind enum
    int32_t fan_total;
    int32_t _pad;
};

// --------------------------------------------------------------------------
// Internal state — NOT exported. Holds the full game state per world.
// Field layout chosen to mirror gpu_state.TensorMahjongState so the
// differential test against the legacy engine has a one-to-one mapping.
// --------------------------------------------------------------------------

// Per-player meld slot.
struct Meld {
    int32_t kind;       // MeldKind
    int32_t tile;       // 0..33; for CHI, the MID tile
    int32_t offer;      // 0=self (an gang / bu gang from self); 1..3 = relative seat of supplier
    int32_t concealed;  // 1 only for AN_GANG, else 0
};

struct MahjongState {
    // Per-player closed hands — counts per tile type.
    int32_t hand_counts[consts::numPlayers][consts::numTileTypes];

    // Per-player wall (face-down draws). wall_tiles is the full 34-slot
    // buffer; wall_size is how many tiles remain (drawn from the back).
    int32_t wall_tiles[consts::numPlayers][consts::wallPerPlayer];
    int32_t wall_size[consts::numPlayers];

    // Per-player melds (max 4 slots). meld_count tracks the next free slot.
    Meld melds[consts::numPlayers][consts::maxMelds];
    int32_t meld_count[consts::numPlayers];

    // Per-player discards. We track counts (count-based pile, order is unused
    // by MCR rules outside of last_discard / last_discarder).
    int32_t discards[consts::numPlayers][consts::numTileTypes];

    // Per-tile visibility (all opens + all discards). Used by the observation
    // encoder and for 和绝张 (winning on a tile that's already shown 3 times
    // elsewhere).
    int32_t shown_tile_counts[consts::numTileTypes];

    // Last-action tracking.
    int32_t last_discard;       // -1 if none
    int32_t last_discarder;     // -1 if none
    int32_t current_player;     // seat 0..3 of whoever is "moving"
    int32_t last_drawn_tile;    // -1 if none
    int32_t last_action_was_kong;  // 1 if the most recent draw was a kong-replacement

    int32_t pending_bu_gang_tile;
    int32_t pending_bu_gang_player;

    int32_t phase;              // Phase enum
    int32_t dealer;
    int32_t prevalent_wind;     // 0..3

    // CLAIM / QGH_POLL response queue. claim_queue lists the three non-actors
    // in priority order (by seat distance from the discarder). claim_pos
    // counts how many responses we've collected so far this poll.
    int32_t claim_queue[consts::numPlayers - 1];   // size 3
    int32_t claim_pos;
    int32_t claims_kind[consts::numPlayers - 1];
    int32_t claims_tile[consts::numPlayers - 1];
    int32_t claims_chi_mid[consts::numPlayers - 1];

    // Terminal info.
    int32_t terminal;
    int32_t winner;
    int32_t fan_total;
    int32_t score_delta[consts::numPlayers];
    int32_t win_reward_seat[consts::numPlayers];
    int32_t hu_kind;

    int32_t turn_count;

    // Global action log (chronological). Mirrors ActionHistoryExport but stays
    // in MahjongState because that's where game logic mutates it. A copy is
    // pushed to the exported singleton in the obs system.
    int32_t action_history[consts::maxHistory][consts::historyFields];
    int32_t history_count;

    // Per-world RNG state for shuffles & misc draws.
    madrona::RNG rng;
    uint32_t episode_id;  // increments each reset
};

}  // namespace mjm
