"""Action and meld definitions for MCR engine."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class ActionKind(IntEnum):
    PASS = 0
    DISCARD = 1       # tile from hand
    PENG = 2          # claim discard, two matching in hand
    CHI = 3           # claim discard (suited), mid-tile is sequence center
    MING_GANG = 4     # claim discard with three matching in hand
    AN_GANG = 5       # concealed kong from hand (4 in hand)
    BU_GANG = 6       # add to existing peng
    HU = 7            # ron or zimo


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    tile: int = -1
    chi_mid: int = -1  # for CHI: middle tile id of the 3-tile sequence

    def __repr__(self) -> str:
        if self.kind == ActionKind.PASS:
            return "PASS"
        if self.kind == ActionKind.HU:
            return "HU"
        if self.kind == ActionKind.CHI:
            return f"CHI(mid={self.chi_mid},take={self.tile})"
        return f"{self.kind.name}({self.tile})"


PASS = Action(ActionKind.PASS)
HU = Action(ActionKind.HU)


class MeldKind(IntEnum):
    PENG = 0
    GANG = 1   # ming gang or an gang or bu gang (track separately via concealed flag)
    CHI = 2


@dataclass
class Meld:
    kind: MeldKind
    tile: int           # for PENG/GANG: the tile; for CHI: middle tile of seq
    from_player: int    # offset from owner: 0=self (an gang / bu gang from self), else 1..3 = relative
    concealed: bool = False   # true only for AN_GANG

    def to_pack_tuple(self) -> tuple:
        """Format for MahjongFanCalculator pack arg.

        Pack tuple: (kind_str, tile_code, offer_int)
        - PENG: ("PENG", tile, offer) where offer ∈ {1,2,3} = which opponent (1=lower, 2=opposite, 3=upper)
        - CHI:  ("CHI", mid_tile, offer) where offer ∈ {1,2,3} = which tile of the sequence was claimed (1=low,2=mid,3=high)
        - GANG: ("GANG", tile, offer) where offer = 0 for an_gang/bu_gang-from-self, else 1..3 like PENG
        """
        from .tiles import to_code

        kind_str = {MeldKind.PENG: "PENG", MeldKind.CHI: "CHI", MeldKind.GANG: "GANG"}[self.kind]
        return (kind_str, to_code(self.tile), int(self.from_player))
