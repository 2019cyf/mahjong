// C ABI shim around mahjong::calculate_fan for ctypes-based diff testing
// against the upstream PyMahjongGB. Inputs and outputs are POD; no STL on the
// boundary. Keep the layout in sync with tools/fan_diff.py.
//
// Inputs are 0-based tile ids 0..33 (W1..W9, T1..T9, B1..B9, F1..F4, J1..J3),
// translated here to PyMahjongGB's TILE_xx encoding (which uses a 0x{suit}{rank}
// layout).
#include <cstdint>
#include <cstring>

#include "fan_calculator.h"
#include "tile.h"

// Madrona builds with -fvisibility=hidden by default; export our C-ABI
// symbols explicitly so ctypes can find them.
#define SHIM_EXPORT __attribute__((visibility("default")))

extern "C" {

// Map our 0..33 tile id space onto PyMahjongGB's encoded tile_t.
static mahjong::tile_t kTileMap[34] = {
    mahjong::TILE_1m, mahjong::TILE_2m, mahjong::TILE_3m, mahjong::TILE_4m, mahjong::TILE_5m,
    mahjong::TILE_6m, mahjong::TILE_7m, mahjong::TILE_8m, mahjong::TILE_9m,
    mahjong::TILE_1s, mahjong::TILE_2s, mahjong::TILE_3s, mahjong::TILE_4s, mahjong::TILE_5s,
    mahjong::TILE_6s, mahjong::TILE_7s, mahjong::TILE_8s, mahjong::TILE_9s,
    mahjong::TILE_1p, mahjong::TILE_2p, mahjong::TILE_3p, mahjong::TILE_4p, mahjong::TILE_5p,
    mahjong::TILE_6p, mahjong::TILE_7p, mahjong::TILE_8p, mahjong::TILE_9p,
    mahjong::TILE_E, mahjong::TILE_S, mahjong::TILE_W, mahjong::TILE_N,
    mahjong::TILE_C, mahjong::TILE_F, mahjong::TILE_P,
};

// Pack kind constants matching mahjong::PACK_TYPE_*
enum PackKind : int32_t {
    kPackChow = 1,
    kPackPung = 2,
    kPackKong = 3,
    kPackPair = 4,  // unused on input; calculator builds it internally
};

// Layout:
//   standing[0..n)  tile ids 0..33 (concealed hand, EXCLUDING the win tile
//                   for ron, INCLUDING for zimo — same convention as
//                   PyMahjongGB).
//   packs[i] = (kind, tile_id, offer)  for each fixed (open) meld.
//     kind ∈ {kPackChow, kPackPung, kPackKong}; an-gang represented as kong
//     with concealed_flags bit set in pack_concealed[i].
struct FanInput {
    int32_t standing_cnt;
    int32_t standing_tiles[14];     // up to 14 (zimo case has 14 with win included; ron 13)
    int32_t pack_cnt;
    int32_t pack_kind[5];
    int32_t pack_tile[5];           // tile id 0..33 (chow uses MIDDLE tile)
    int32_t pack_offer[5];          // 0=self (an gang / bu gang from self), 1..3 otherwise
    int32_t pack_concealed[5];      // 1 for an-gang, else 0
    int32_t win_tile;               // tile id 0..33
    int32_t win_flag;               // WIN_FLAG_* bitmask
    int32_t prevalent_wind;         // 0..3
    int32_t seat_wind;              // 0..3
};

// Build a PyMahjongGB pack_t for chow/pung/kong using its helper macros.
static mahjong::pack_t make_pack(int32_t kind, int32_t tile_id_0_33, int32_t offer, int32_t concealed) {
    using namespace mahjong;
    tile_t t = kTileMap[tile_id_0_33];
    if (kind == kPackChow) {
        return make_pack(static_cast<uint8_t>(offer), PACK_TYPE_CHOW, t);
    }
    if (kind == kPackPung) {
        return make_pack(static_cast<uint8_t>(offer), PACK_TYPE_PUNG, t);
    }
    if (kind == kPackKong) {
        uint8_t off = concealed ? 0 : static_cast<uint8_t>(offer);
        return make_pack(off, PACK_TYPE_KONG, t);
    }
    return 0;
}

// Returns calculate_fan ret code; writes fan_table_t into out_fan_table (size 82+).
SHIM_EXPORT
int32_t mahjong_calculate_fan_shim(const FanInput* in,
                                   uint16_t* out_fan_table,
                                   int32_t out_fan_table_capacity) {
    using namespace mahjong;
    if (out_fan_table_capacity < FAN_TABLE_SIZE) return -100;

    calculate_param_t p = {};
    fan_table_t ft = {};

    if (in->standing_cnt < 0 || in->standing_cnt > 14) return -101;
    p.hand_tiles.tile_count = in->standing_cnt;
    for (int i = 0; i < in->standing_cnt; ++i) {
        int tid = in->standing_tiles[i];
        if (tid < 0 || tid >= 34) return -102;
        p.hand_tiles.standing_tiles[i] = kTileMap[tid];
    }

    if (in->pack_cnt < 0 || in->pack_cnt > 4) return -103;
    p.hand_tiles.pack_count = in->pack_cnt;
    for (int i = 0; i < in->pack_cnt; ++i) {
        p.hand_tiles.fixed_packs[i] = make_pack(
            in->pack_kind[i], in->pack_tile[i], in->pack_offer[i], in->pack_concealed[i]);
    }

    if (in->win_tile < 0 || in->win_tile >= 34) return -104;
    p.win_tile = kTileMap[in->win_tile];
    p.win_flag = static_cast<win_flag_t>(in->win_flag);
    p.prevalent_wind = static_cast<wind_t>(in->prevalent_wind);
    p.seat_wind = static_cast<wind_t>(in->seat_wind);

    int ret = calculate_fan(&p, &ft);
    std::memcpy(out_fan_table, ft, sizeof(uint16_t) * FAN_TABLE_SIZE);
    return ret;
}

SHIM_EXPORT
int32_t mahjong_fan_table_size() {
    return static_cast<int32_t>(mahjong::FAN_TABLE_SIZE);
}

SHIM_EXPORT
uint16_t mahjong_fan_value(int32_t fan_idx) {
    if (fan_idx < 0 || fan_idx >= mahjong::FAN_TABLE_SIZE) return 0;
    return mahjong::fan_value_table[fan_idx];
}

SHIM_EXPORT
const char* mahjong_fan_name(int32_t fan_idx) {
    if (fan_idx < 0 || fan_idx >= mahjong::FAN_TABLE_SIZE) return "";
    return mahjong::fan_name[fan_idx];
}

}  // extern "C"
