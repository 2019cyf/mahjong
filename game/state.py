"""Per-player and per-game state structures (Botzone judge MCR layout)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .actions import Meld
from .tiles import NUM_PLAYERS, NUM_TILE_TYPES


@dataclass
class PlayerState:
    seat: int                                          # 0..3
    hand_counts: List[int] = field(default_factory=lambda: [0] * NUM_TILE_TYPES)
    melds: List[Meld] = field(default_factory=list)
    discards: List[int] = field(default_factory=list)
    flower_count: int = 0                              # always 0; Botzone judge has no flowers in deck

    def hand_tiles(self) -> List[int]:
        out: List[int] = []
        for t, c in enumerate(self.hand_counts):
            out.extend([t] * c)
        return out

    def hand_size(self) -> int:
        return sum(self.hand_counts)

    def has_hand(self, tile: int, n: int = 1) -> bool:
        return self.hand_counts[tile] >= n

    def add_hand(self, tile: int, n: int = 1) -> None:
        self.hand_counts[tile] += n

    def remove_hand(self, tile: int, n: int = 1) -> None:
        assert self.hand_counts[tile] >= n
        self.hand_counts[tile] -= n


@dataclass
class GameState:
    """Mirrors the Botzone judge layout: each seat owns a 34-tile pTileWall;
    normal draws come from the FRONT of the current player's pTileWall, and
    kong-replacement draws come from the BACK of the NEXT player's pTileWall.
    """
    prevalent_wind: int = 0           # 圈风 (quan)
    dealer: int = 0
    p_tile_wall: List[List[int]] = field(default_factory=list)   # length 4, each ~34 long
    players: List[PlayerState] = field(default_factory=list)
    current_player: int = 0

    last_discard: int = -1
    last_discarder: int = -1
    last_drawn_tile: int = -1
    last_action_was_kong: bool = False  # set on kong replacement draw, cleared on next normal draw

    # Visible-copy counter (per tile id) used for the `is_4th_tile` fan flag.
    # Counts: every tile in any discard pile + every tile in any open meld.
    # AN_GANG (concealed kong) is also counted because Botzone judge treats it as visible.
    shown_tile_counts: List[int] = field(default_factory=lambda: [0] * NUM_TILE_TYPES)

    # qiang-gang-hu state (set during BU_GANG poll)
    pending_bu_gang_tile: int = -1
    pending_bu_gang_player: int = -1

    terminal: bool = False
    winner: int = -1
    fan_total: int = 0
    fan_breakdown: List = field(default_factory=list)
    score_delta: List[int] = field(default_factory=lambda: [0] * NUM_PLAYERS)
    win_reward: List[int] = field(default_factory=lambda: [0] * NUM_PLAYERS)
    hu_kind: str = "none"        # "zimo" | "ron" | "qiang_gang" | "draw" | "none"
    turn_count: int = 0

    # Chronological action log: (player_abs, kind_int, tile). PASS is NOT
    # recorded — only state-changing actions. Layout mirrors madrona env's
    # action_history (sim.cpp:recordAction).
    action_history: List = field(default_factory=list)

    # ---- conveniences ---------------------------------------------------

    def wall_size(self, player: int) -> int:
        return len(self.p_tile_wall[player])

    def next_wall_size(self, player: int) -> int:
        return len(self.p_tile_wall[(player + 1) % NUM_PLAYERS])

    def total_wall_remaining(self) -> int:
        return sum(len(w) for w in self.p_tile_wall)
