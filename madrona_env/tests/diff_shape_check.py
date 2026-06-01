"""Direct shape-check alignment: legacy hu_shape_batched vs PyMahjongGB's
is_*_win family (which is what Madrona's huShapeCheck wraps).

This bypasses both the trajectory-divergence issue (where random play never
reaches special shapes) and the state-injection problem (Madrona has no
state setter). Both engines' shape checks are pure functions of
(hand_counts, win_tile, pack_count). We feed identical inputs and compare.

A mismatch here means legacy and Madrona disagree on what counts as a
winning shape — a real alignment bug.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "PyMahjongGB-master"))

# Legacy shape check
from game.gpu_hu import hu_shape_batched

# PyMahjongGB low-level is_*_win functions are NOT exposed via the Python
# binding (only MahjongFanCalculator and MahjongShanten are). The Madrona
# C++ huShapeCheck wraps them. Easiest reproduction: use ctypes against our
# fan_shim.so, but the shim doesn't expose shape checks directly. So we use
# MahjongFanCalculator with try-and-catch: if it returns a fan list, the
# hand IS a winning shape; if it raises ERROR_NOT_WIN, it's not.
from MahjongGB import MahjongFanCalculator  # type: ignore

TILE_CODES = (
    [f"W{i}" for i in range(1, 10)]
    + [f"T{i}" for i in range(1, 10)]
    + [f"B{i}" for i in range(1, 10)]
    + [f"F{i}" for i in range(1, 5)]
    + [f"J{i}" for i in range(1, 4)]
)


def is_winning_shape_pymj(tiles: list[int], win_tile: int, packs=()) -> bool:
    """Returns True iff PyMahjongGB recognises (tiles, packs, win_tile) as a
    winning shape — regardless of fan threshold."""
    hand = list(tiles)
    hand.remove(win_tile)  # PyMahjongGB expects hand WITHOUT win_tile
    hand_codes = tuple(TILE_CODES[t] for t in hand)
    try:
        # Use zimo flag so HU is valid even if fan is small. We still need
        # fan>=8 by MCR rule, but we only care about shape recognition here.
        # The 'NO_VALID_PATTERN' error means shape is fine but fan<8; we
        # treat that as "shape OK".
        res = MahjongFanCalculator(
            pack=packs, hand=hand_codes, winTile=TILE_CODES[win_tile],
            flowerCount=0, isSelfDrawn=True, is4thTile=False,
            isAboutKong=False, isWallLast=False, seatWind=0, prevalentWind=0,
        )
        return True  # got fans → valid shape
    except Exception as e:
        # PyMahjongGB throws "ERROR_NOT_WIN" or similar for non-winning shapes;
        # throws "INVALID_NUM_TILES" for bad inputs. Treat ANY error as "no".
        # We also see "ERROR_NO_FAN_PATTERN" or similar when shape is OK but
        # no fan ≥ 1 — that's still a winning shape.
        msg = str(e)
        if "FAN" in msg.upper() or "PATTERN" in msg.upper():
            # No fan but shape is valid — still counts as winning shape.
            # Conservatively treat as True.
            return True
        return False


def hand_counts_from_tiles(tiles: list[int]) -> torch.Tensor:
    hc = torch.zeros(34, dtype=torch.int32)
    for t in tiles:
        hc[t] += 1
    return hc


# ---------- generators -----------------------------------------------------

YAO = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
KNITTED_PERMS = [
    # (suit_a tiles for 1/4/7, suit_b for 2/5/8, suit_c for 3/6/9)
    # tile ids: W=0..8, T=9..17, B=18..26
    ([0, 3, 6], [10, 13, 16], [20, 23, 26]),  # 147W 258T 369B
    ([0, 3, 6], [11, 14, 17], [18, 21, 24]),  # 147W 369T 258B
    ([1, 4, 7], [9, 12, 15], [20, 23, 26]),   # 258W 147T 369B
    ([1, 4, 7], [11, 14, 17], [18, 21, 24]),  # 258W 369T 147B
    ([2, 5, 8], [9, 12, 15], [19, 22, 25]),   # 369W 147T 258B
    ([2, 5, 8], [10, 13, 16], [18, 21, 24]),  # 369W 258T 147B
]


def gen_standard(rng: random.Random):
    while True:
        tiles, used = [], [0] * 34
        ok = True
        for _ in range(4):
            if rng.random() < 0.5:
                base = rng.randint(0, 2) * 9 + rng.randint(0, 6)
                if any(used[base + d] >= 4 for d in range(3)):
                    ok = False; break
                for d in range(3):
                    used[base + d] += 1; tiles.append(base + d)
            else:
                t = rng.randint(0, 33)
                if used[t] + 3 > 4: ok = False; break
                used[t] += 3; tiles.extend([t, t, t])
        if not ok: continue
        for _ in range(20):
            t = rng.randint(0, 33)
            if used[t] + 2 <= 4:
                used[t] += 2; tiles.extend([t, t])
                return tiles, rng.choice(tiles)
        else:
            continue


def gen_seven_pairs(rng):
    pick = rng.sample(range(34), 7)
    tiles = []
    for t in pick: tiles.extend([t, t])
    return tiles, rng.choice(tiles)


def gen_thirteen_orphans(rng):
    pair = rng.choice(YAO)
    tiles = list(YAO) + [pair]
    return tiles, pair


def gen_knitted_straight(rng):
    """9 knitted tiles + 1 meld + 1 pair = 14 tiles."""
    perm = rng.choice(KNITTED_PERMS)
    knitted = perm[0] + perm[1] + perm[2]
    # Add a standard meld (顺 or 刻) + pair from the remaining tiles.
    used = [0] * 34
    for t in knitted: used[t] += 1
    tiles = list(knitted)
    # Meld
    for _ in range(50):
        if rng.random() < 0.5:
            base = rng.randint(0, 2) * 9 + rng.randint(0, 6)
            if all(used[base + d] < 4 for d in range(3)):
                for d in range(3): used[base + d] += 1; tiles.append(base + d)
                break
        else:
            t = rng.randint(0, 33)
            if used[t] + 3 <= 4:
                used[t] += 3; tiles.extend([t, t, t])
                break
    if len(tiles) != 12: return None
    # Pair
    for _ in range(50):
        t = rng.randint(0, 33)
        if used[t] + 2 <= 4:
            used[t] += 2; tiles.extend([t, t])
            return tiles, rng.choice(tiles)
    return None


def gen_honors_knitted(rng):
    """全不靠 / 七星不靠: 9 knitted suit tiles (from one of the 6 perms) +
    5 honor tiles (or fewer + extras from knitted)."""
    perm = rng.choice(KNITTED_PERMS)
    knitted_pool = perm[0] + perm[1] + perm[2]  # 9 tiles
    honors_pool = [27, 28, 29, 30, 31, 32, 33]  # 7 honors

    # Pick subset of knitted (n_kn ∈ [5, 9]) and complete with honors (n_h = 14 - n_kn).
    n_kn = rng.randint(7, 9)
    knitted_used = rng.sample(knitted_pool, n_kn)
    n_h = 14 - n_kn
    if n_h > 7: return None
    honors_used = rng.sample(honors_pool, n_h)
    tiles = knitted_used + honors_used
    # 全不靠 requires all 14 tiles distinct, no duplicates allowed. Check.
    if len(set(tiles)) != 14: return None
    return tiles, rng.choice(tiles)


# ---------- main diff loop ------------------------------------------------

def run_case(tiles: list[int], win_tile: int, packs=()):
    """Returns (legacy_ok, madrona_ok) where each is a bool."""
    hc = hand_counts_from_tiles(tiles)  # [34]
    # Repeat into batch [1, 4, 34] — set player 0 to our hand.
    # Legacy hu_shape_batched expects [N, 34] hand_counts + [N] pack_count.
    out = hu_shape_batched(hc.unsqueeze(0), torch.tensor([len(packs)], dtype=torch.int32))
    legacy_ok = bool(out[0])
    madrona_ok = is_winning_shape_pymj(tiles, win_tile, packs)
    return legacy_ok, madrona_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    generators = {
        "standard": gen_standard,
        "seven_pairs": gen_seven_pairs,
        "thirteen_orphans": gen_thirteen_orphans,
        "knitted_straight": gen_knitted_straight,
        "honors_knitted": gen_honors_knitted,
    }

    total = Counter()
    agree = Counter()
    legacy_only = Counter()
    madrona_only = Counter()
    examples = {}

    for n in range(args.num):
        kind = rng.choice(list(generators.keys()))
        gen = generators[kind]
        res = gen(rng)
        if res is None: continue
        tiles, win = res
        leg_ok, mad_ok = run_case(tiles, win)
        total[kind] += 1
        if leg_ok == mad_ok:
            agree[kind] += 1
        elif leg_ok and not mad_ok:
            legacy_only[kind] += 1
            if (kind, "leg_only") not in examples:
                examples[(kind, "leg_only")] = (tiles, win)
        else:
            madrona_only[kind] += 1
            if (kind, "mad_only") not in examples:
                examples[(kind, "mad_only")] = (tiles, win)

    print("=== Shape check alignment (legacy hu_shape_batched vs PyMahjongGB) ===\n")
    print(f"  {'kind':<22} {'total':>6} {'agree':>6} {'leg_only':>9} {'mad_only':>9}")
    for k in generators.keys():
        print(f"  {k:<22} {total[k]:>6} {agree[k]:>6} {legacy_only[k]:>9} {madrona_only[k]:>9}")

    if examples:
        print("\nExample disagreements:")
        for (kind, which), (tiles, win) in examples.items():
            codes = [TILE_CODES[t] for t in tiles]
            print(f"  [{kind}/{which}] win={TILE_CODES[win]} hand={codes}")

    fail = sum(legacy_only.values()) + sum(madrona_only.values())
    sys.exit(0 if fail == 0 else 1)


if __name__ == "__main__":
    main()
