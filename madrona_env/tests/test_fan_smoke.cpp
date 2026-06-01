// Sanity check for the ported fan calculator. Replays a handful of hands
// where the expected output is well-known from PyMahjongGB.
#include <cstdio>
#include <cstdlib>
#include "fan_calculator.h"

using namespace mahjong;

namespace {

struct Case {
    const char* name;
    tile_t standing[14];
    int standing_cnt;
    tile_t win_tile;
    win_flag_t win_flag;
    wind_t prevalent;
    wind_t seat;
    int expected_total;
};

int run_case(const Case& c) {
    calculate_param_t p = {};
    fan_table_t ft = {};
    p.hand_tiles.tile_count = c.standing_cnt;
    for (int i = 0; i < c.standing_cnt; ++i) {
        p.hand_tiles.standing_tiles[i] = c.standing[i];
    }
    p.win_tile = c.win_tile;
    p.win_flag = c.win_flag;
    p.prevalent_wind = c.prevalent;
    p.seat_wind = c.seat;

    int ret = calculate_fan(&p, &ft);
    if (ret < 0) {
        std::printf("[%s] calculate_fan ret=%d (error)\n", c.name, ret);
        return 1;
    }
    int total = 0;
    for (int i = 1; i < FAN_TABLE_SIZE; ++i) {
        if (ft[i]) total += ft[i] * fan_value_table[i];
    }
    if (total != c.expected_total) {
        std::printf("[%s] FAIL: total=%d expected=%d\n", c.name, total, c.expected_total);
        for (int i = 1; i < FAN_TABLE_SIZE; ++i) {
            if (ft[i]) {
                std::printf("    fan[%d]=%d val=%d\n", i, ft[i], fan_value_table[i]);
            }
        }
        return 1;
    }
    std::printf("[%s] OK total=%d\n", c.name, total);
    return 0;
}

}  // namespace

int main() {
    int fails = 0;

    // Case 1: 一色双龙会 (W123 W123 W789 W789) + 将 W5, 自摸 W5.
    // Expected: 64 (一色双龙会) + 4 (不求人) + 1 (自摸) = 69
    fails += run_case({
        "yi_se_shuang_long_hui_zimo",
        {TILE_1m,TILE_2m,TILE_3m,
         TILE_1m,TILE_2m,TILE_3m,
         TILE_7m,TILE_8m,TILE_9m,
         TILE_7m,TILE_8m,TILE_9m,
         TILE_5m},
        13, TILE_5m, WIN_FLAG_SELF_DRAWN,
        wind_t::EAST, wind_t::EAST, 69
    });

    // Case 2: 十三幺 自摸 (单钓 1万). In MCR 十三幺 = 88 番 and it implies
    // 门前清/不求人/单钓将/五门齐/全带幺/混幺九 (all absorbed). Only 自摸
    // remains uncombined as it labels the win circumstance.
    fails += run_case({
        "shi_san_yao_zimo",
        {TILE_1m,TILE_9m,TILE_1s,TILE_9s,TILE_1p,TILE_9p,
         TILE_E,TILE_S,TILE_W,TILE_N,TILE_C,TILE_F,TILE_P},
        13, TILE_1m, WIN_FLAG_SELF_DRAWN,
        wind_t::EAST, wind_t::EAST,
        88 /*十三幺*/ + 1 /*自摸*/
    });

    // Case 3: 平和 — 4 顺 + 1 番牌外的将 + 点和 + 单门花色但有不同花色边张?
    // 国标 "平和" 要求 4 顺 + 字以外的将 + 无字 + 不是 单钓/边/坎张和。
    // 用 W123 W345 W678 T234 T55 — 全顺 + 5T 将（非役牌）+ 点和 W6 (在 345 顺中)
    fails += run_case({
        "pin_he_ron_simple",
        {TILE_1m,TILE_2m,TILE_3m,
         TILE_3m,TILE_4m,TILE_5m,
         TILE_7m,TILE_8m,TILE_9m,
         TILE_2s,TILE_3s,TILE_4s,
         TILE_5s},
        13, TILE_5s, WIN_FLAG_DISCARD,
        wind_t::EAST, wind_t::EAST,
        2 /*平和*/ + 1 /*门前清*/ + 1 /*单钓将*/ + 1 /*缺一门*/ + 1 /*无字*/
    });

    if (fails) {
        std::printf("FAILED %d\n", fails);
        return 1;
    }
    std::printf("ALL OK\n");
    return 0;
}
