"""Tile encoding for Chinese Standard Mahjong (MCR).

34 tile types, 4 copies each = 136 tiles, no flowers (Botzone judge default).
Tile id 0..33, code strings used by PyMahjongGB.
"""
from __future__ import annotations

from typing import List, Tuple

TILE_CODES: Tuple[str, ...] = tuple(
    [f"W{i}" for i in range(1, 10)]
    + [f"T{i}" for i in range(1, 10)]
    + [f"B{i}" for i in range(1, 10)]
    + [f"F{i}" for i in range(1, 5)]
    + [f"J{i}" for i in range(1, 4)]
)
NUM_TILE_TYPES = len(TILE_CODES)  # 34
assert NUM_TILE_TYPES == 34
NUM_PLAYERS = 4
HAND_SIZE = 13
DECK_PER_TYPE = 4
DECK_SIZE = NUM_TILE_TYPES * DECK_PER_TYPE  # 136

CODE_TO_ID = {c: i for i, c in enumerate(TILE_CODES)}


def is_suited(tile_id: int) -> bool:
    """Suited = W/T/B (chi-eligible)."""
    return tile_id < 27


def suit_of(tile_id: int) -> int:
    """0=W,1=T,2=B,3=F,4=J"""
    if tile_id < 9:
        return 0
    if tile_id < 18:
        return 1
    if tile_id < 27:
        return 2
    if tile_id < 31:
        return 3
    return 4


def rank_of(tile_id: int) -> int:
    """1-indexed rank within suit."""
    if tile_id < 27:
        return tile_id % 9 + 1
    if tile_id < 31:
        return tile_id - 27 + 1
    return tile_id - 31 + 1


def to_code(tile_id: int) -> str:
    return TILE_CODES[tile_id]


def to_codes(ids) -> Tuple[str, ...]:
    return tuple(TILE_CODES[i] for i in ids)


def from_code(code: str) -> int:
    return CODE_TO_ID[code]


def fresh_deck() -> List[int]:
    """136-tile deck (4 copies each, no flowers)."""
    deck: List[int] = []
    for tid in range(NUM_TILE_TYPES):
        deck.extend([tid] * DECK_PER_TYPE)
    return deck
