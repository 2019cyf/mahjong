"""Differential test: ported mahjong_fan_shim.so vs upstream PyMahjongGB.

Generates random valid 14-tile MCR winning hands (standard form, seven pairs,
thirteen orphans) and runs both implementations on identical inputs. Compares
the produced fan list (treated as a multiset over (fan_value, fan_name)).

Run from build dir:
    LD_LIBRARY_PATH=$LIBCXX_PATH:$LD_LIBRARY_PATH \\
    python ../tests/fan_diff.py --num 100000
"""
from __future__ import annotations

import argparse
import ctypes
import os
import random
import sys
from collections import Counter
from pathlib import Path

# Make PyMahjongGB importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "PyMahjongGB-master"))
from MahjongGB import MahjongFanCalculator  # type: ignore

TILE_CODES = (
    [f"W{i}" for i in range(1, 10)]
    + [f"T{i}" for i in range(1, 10)]
    + [f"B{i}" for i in range(1, 10)]
    + [f"F{i}" for i in range(1, 5)]
    + [f"J{i}" for i in range(1, 4)]
)
NUM_TYPES = 34


def load_shim(so_path: Path):
    lib = ctypes.CDLL(str(so_path))

    class FanInput(ctypes.Structure):
        _fields_ = [
            ("standing_cnt", ctypes.c_int32),
            ("standing_tiles", ctypes.c_int32 * 14),
            ("pack_cnt", ctypes.c_int32),
            ("pack_kind", ctypes.c_int32 * 5),
            ("pack_tile", ctypes.c_int32 * 5),
            ("pack_offer", ctypes.c_int32 * 5),
            ("pack_concealed", ctypes.c_int32 * 5),
            ("win_tile", ctypes.c_int32),
            ("win_flag", ctypes.c_int32),
            ("prevalent_wind", ctypes.c_int32),
            ("seat_wind", ctypes.c_int32),
        ]

    lib.mahjong_calculate_fan_shim.restype = ctypes.c_int32
    lib.mahjong_calculate_fan_shim.argtypes = [
        ctypes.POINTER(FanInput),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32,
    ]
    lib.mahjong_fan_table_size.restype = ctypes.c_int32
    lib.mahjong_fan_value.restype = ctypes.c_uint16
    lib.mahjong_fan_value.argtypes = [ctypes.c_int32]
    lib.mahjong_fan_name.restype = ctypes.c_char_p
    lib.mahjong_fan_name.argtypes = [ctypes.c_int32]
    return lib, FanInput


def is_suited(tid: int) -> bool:
    return tid < 27


def suit(tid: int) -> int:
    return tid // 9 if tid < 27 else 3 + (tid - 27) // 4


# ---------- random hand generators ------------------------------------------

def gen_standard(rng: random.Random) -> tuple[list[int], int]:
    """Return (14 standing tiles, win_tile). Standard form: 4 mianzi + 1 pair."""
    while True:
        tiles: list[int] = []
        used = [0] * NUM_TYPES
        ok = True
        for _ in range(4):
            if rng.random() < 0.5:
                # 顺 — pick a suited start 1..7 of some suit
                start_suit = rng.randint(0, 2)
                start = start_suit * 9 + rng.randint(0, 6)
                for t in (start, start + 1, start + 2):
                    if used[t] >= 4:
                        ok = False
                        break
                    used[t] += 1
                    tiles.append(t)
                if not ok:
                    break
            else:
                # 刻 — any tile
                t = rng.randint(0, NUM_TYPES - 1)
                if used[t] + 3 > 4:
                    ok = False
                    break
                used[t] += 3
                tiles.extend([t, t, t])
        if not ok:
            continue
        # Pair
        for _ in range(20):
            t = rng.randint(0, NUM_TYPES - 1)
            if used[t] + 2 <= 4:
                used[t] += 2
                tiles.extend([t, t])
                break
        else:
            continue
        if len(tiles) != 14:
            continue
        # Designate a win tile
        win = rng.choice(tiles)
        return tiles, win


def gen_seven_pairs(rng: random.Random) -> tuple[list[int], int]:
    while True:
        pick = rng.sample(range(NUM_TYPES), 7)
        tiles: list[int] = []
        for t in pick:
            tiles.extend([t, t])
        win = rng.choice(tiles)
        return tiles, win


def gen_thirteen_orphans(rng: random.Random) -> tuple[list[int], int]:
    terminals = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
    pair = rng.choice(terminals)
    tiles = list(terminals) + [pair]
    win = pair
    return tiles, win


def gen_standard_with_packs(rng: random.Random):
    """Standard form with 1..3 fixed packs (open melds).

    Returns (standing_tiles_excluding_packs, packs, win_tile, kind_label).
    Packs are list of (kind_int, tile_id_0_33, offer_int, concealed_flag) with
    kind_int matching PackKind enum in fan_shim.cpp:
      1=CHOW, 2=PUNG, 3=KONG.
    """
    while True:
        num_packs = rng.randint(1, 3)
        used = [0] * NUM_TYPES
        packs = []
        ok = True
        # Build packs first
        for _ in range(num_packs):
            ptype = rng.choice(["chow", "pung", "kong_ming", "kong_an"])
            if ptype == "chow":
                start_suit = rng.randint(0, 2)
                start = start_suit * 9 + rng.randint(0, 6)
                if any(used[start + d] >= 4 for d in range(3)):
                    ok = False
                    break
                for d in range(3):
                    used[start + d] += 1
                packs.append((1, start + 1, rng.randint(1, 3), 0))  # chow uses MIDDLE tile
            elif ptype == "pung":
                t = rng.randint(0, NUM_TYPES - 1)
                if used[t] + 3 > 4:
                    ok = False
                    break
                used[t] += 3
                packs.append((2, t, rng.randint(1, 3), 0))
            elif ptype == "kong_ming":
                t = rng.randint(0, NUM_TYPES - 1)
                if used[t] + 4 > 4:
                    ok = False
                    break
                used[t] += 4
                packs.append((3, t, rng.randint(1, 3), 0))
            elif ptype == "kong_an":
                t = rng.randint(0, NUM_TYPES - 1)
                if used[t] + 4 > 4:
                    ok = False
                    break
                used[t] += 4
                packs.append((3, t, 0, 1))  # an gang: offer=0, concealed=1
        if not ok:
            continue
        # Build remaining (4 - num_packs) mianzi + 1 pair in standing tiles
        standing: list[int] = []
        for _ in range(4 - num_packs):
            placed = False
            for _try in range(50):
                if rng.random() < 0.5:
                    start_suit = rng.randint(0, 2)
                    start = start_suit * 9 + rng.randint(0, 6)
                    if all(used[start + d] < 4 for d in range(3)):
                        for d in range(3):
                            used[start + d] += 1
                            standing.append(start + d)
                        placed = True
                        break
                else:
                    t = rng.randint(0, NUM_TYPES - 1)
                    if used[t] + 3 <= 4:
                        used[t] += 3
                        standing.extend([t, t, t])
                        placed = True
                        break
            if not placed:
                ok = False
                break
        if not ok:
            continue
        # Pair
        placed = False
        for _ in range(50):
            t = rng.randint(0, NUM_TYPES - 1)
            if used[t] + 2 <= 4:
                used[t] += 2
                standing.extend([t, t])
                placed = True
                break
        if not placed:
            continue
        if len(standing) != (4 - num_packs) * 3 + 2:
            continue
        win = rng.choice(standing)
        return standing, packs, win, f"melded_{num_packs}"


def gen_random_hand(rng: random.Random):
    """Returns (standing_tiles, packs, win_tile, kind_label)."""
    r = rng.random()
    if r < 0.50:
        t, w = gen_standard(rng)
        return t, [], w, "standard"
    if r < 0.85:
        return gen_standard_with_packs(rng)
    if r < 0.95:
        t, w = gen_seven_pairs(rng)
        return t, [], w, "7pairs"
    t, w = gen_thirteen_orphans(rng)
    return t, [], w, "13orphans"


# ---------- adapters --------------------------------------------------------

_PACK_TYPE_TO_STR = {1: "CHI", 2: "PENG", 3: "GANG"}


def call_pymj(tiles: list[int], packs: list[tuple[int, int, int, int]],
              win_tile: int, win_flag: int,
              prevalent: int, seat: int) -> list[tuple[int, str]]:
    is_zimo = bool(win_flag & 1)
    about_kong = bool(win_flag & 4)
    wall_last = bool(win_flag & 8)
    fourth = bool(win_flag & 2)
    h = list(tiles)
    h.remove(win_tile)
    hand = tuple(TILE_CODES[t] for t in h)
    # PyMahjongGB pack format: (typeStr, tileStr, offer). For an-gang it
    # represents concealed via offer=0 (engine convention).
    pack_t = tuple(
        (_PACK_TYPE_TO_STR[kind], TILE_CODES[tile], offer)
        for (kind, tile, offer, _concealed) in packs
    )
    try:
        res = MahjongFanCalculator(
            pack=pack_t, hand=hand, winTile=TILE_CODES[win_tile],
            flowerCount=0, isSelfDrawn=is_zimo, is4thTile=fourth,
            isAboutKong=about_kong, isWallLast=wall_last,
            seatWind=seat, prevalentWind=prevalent,
        )
    except Exception as e:
        return [("ERROR", str(e))]  # type: ignore
    return sorted([(int(v), str(n)) for v, n in res])


def call_shim(lib, FanInput, tiles: list[int], packs: list[tuple[int, int, int, int]],
              win_tile: int, win_flag: int,
              prevalent: int, seat: int) -> tuple[int, list[tuple[int, str]]]:
    """Return (ret_code, sorted list of (fan_value, fan_name))."""
    fi = FanInput()
    h = list(tiles)
    h.remove(win_tile)
    fi.standing_cnt = len(h)
    for i, t in enumerate(h):
        fi.standing_tiles[i] = t
    fi.pack_cnt = len(packs)
    for i, (kind, tile, offer, concealed) in enumerate(packs):
        fi.pack_kind[i] = kind
        fi.pack_tile[i] = tile
        fi.pack_offer[i] = offer
        fi.pack_concealed[i] = concealed
    fi.win_tile = win_tile
    fi.win_flag = win_flag
    fi.prevalent_wind = prevalent
    fi.seat_wind = seat

    cap = lib.mahjong_fan_table_size()
    out = (ctypes.c_uint16 * cap)()
    ret = lib.mahjong_calculate_fan_shim(ctypes.byref(fi), out, cap)
    if ret < 0:
        return ret, []
    # Match PyMahjongGB Python binding's aggregation
    # (mahjong.cpp:147 → Py_BuildValue("is", value_table[i] * fan_table[i], name)).
    items: list[tuple[int, str]] = []
    for i in range(1, cap):
        if out[i]:
            val = lib.mahjong_fan_value(i)
            name = lib.mahjong_fan_name(i).decode("utf-8")
            items.append((int(val) * int(out[i]), name))
    return ret, sorted(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0xBEEF)
    ap.add_argument("--so",
                    default=str(Path(__file__).resolve().parents[1]
                                / "build" / "libmahjong_fan_shim.so"))
    args = ap.parse_args()

    lib, FanInput = load_shim(Path(args.so))
    rng = random.Random(args.seed)

    mismatches = 0
    matches = 0
    invalid = 0
    by_kind: Counter[str] = Counter()

    for n in range(args.num):
        tiles, packs, win, kind = gen_random_hand(rng)
        # zimo or ron, no flowers, neither 4th tile nor about-kong/wall-last
        is_zimo = rng.random() < 0.5
        flag = 1 if is_zimo else 0
        if rng.random() < 0.05: flag |= 2   # 4th tile (和绝张)
        if rng.random() < 0.05: flag |= 4   # about_kong (杠上花/抢杠胡)
        if rng.random() < 0.05: flag |= 8   # wall_last (海底/妙手)
        prev = rng.randint(0, 3)
        seat = rng.randint(0, 3)
        py_res = call_pymj(tiles, packs, win, flag, prev, seat)
        sh_ret, sh_res = call_shim(lib, FanInput, tiles, packs, win, flag, prev, seat)

        py_err = bool(py_res and py_res[0][0] == "ERROR")
        if py_err and sh_ret < 0:
            invalid += 1
            continue
        if py_err != (sh_ret < 0):
            mismatches += 1
            print(f"[{n}] kind={kind} validity-mismatch py_err={py_err} sh_ret={sh_ret}")
            print(f"  tiles={tiles} win={win} flag={flag}")
            if mismatches < 10:
                print(f"  py={py_res}\n  sh={sh_res}")
            continue
        if py_res != sh_res:
            mismatches += 1
            if mismatches <= 10:
                print(f"[{n}] kind={kind} DIFF")
                print(f"  tiles={tiles} win={win} flag={flag} prev={prev} seat={seat}")
                print(f"  py={py_res}")
                print(f"  sh={sh_res}")
        else:
            matches += 1
        by_kind[kind] += 1

    print(f"\n=== Summary ===")
    print(f"  total          {args.num}")
    print(f"  matches        {matches}")
    print(f"  invalid (both) {invalid}")
    print(f"  MISMATCHES     {mismatches}")
    print(f"  by kind        {dict(by_kind)}")
    sys.exit(0 if mismatches == 0 else 1)


if __name__ == "__main__":
    main()
