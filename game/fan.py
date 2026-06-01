"""Fan calculation thin wrapper around PyMahjongGB.

`MahjongFanCalculator(pack, hand, winTile, flowerCount, isSelfDrawn,
                      is4thTile, isAboutKong, isWallLast, seatWind, prevalentWind)`
returns a tuple of (fan_count, fan_name) tuples; raises if not winning.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from MahjongGB import MahjongFanCalculator, MahjongShanten

from .actions import Meld
from .tiles import to_code, to_codes


def fan_breakdown(
    melds: List[Meld],
    hand_tiles: List[int],
    win_tile: int,
    *,
    is_self_drawn: bool,
    is_4th_tile: bool,
    is_about_kong: bool,
    is_wall_last: bool,
    seat_wind: int,
    prevalent_wind: int,
    flower_count: int = 0,
) -> Optional[Tuple[Tuple[int, str], ...]]:
    """Returns the fan breakdown tuple, or None if hand cannot win (incl. <8 fan).

    MCR requires fan>=8 minimum. MahjongFanCalculator itself does NOT enforce
    this — it returns the breakdown for any valid mahjong structure including
    low-fan hands. We apply the 8-fan threshold here so callers can use
    `bd is None` as the single "can-HU?" check, matching the GPU engine
    (gpu_engine._apply_zimo_hu_batched: `valid = fan_total >= 8`).
    """
    pack = tuple(m.to_pack_tuple() for m in melds)
    hand_codes = to_codes(hand_tiles)
    try:
        bd = MahjongFanCalculator(
            pack,
            hand_codes,
            to_code(win_tile),
            int(flower_count),
            bool(is_self_drawn),
            bool(is_4th_tile),
            bool(is_about_kong),
            bool(is_wall_last),
            int(seat_wind),
            int(prevalent_wind),
        )
    except Exception:
        return None
    if sum(int(f) for f, _ in bd) < 8:
        return None
    return bd


def fan_total(breakdown: Tuple[Tuple[int, str], ...]) -> int:
    return sum(int(f) for f, _ in breakdown)


def shanten(melds: List[Meld], hand_tiles: List[int]) -> int:
    pack = tuple(m.to_pack_tuple() for m in melds)
    return int(MahjongShanten(pack, to_codes(hand_tiles)))
