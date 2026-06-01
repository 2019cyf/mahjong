"""Minimal rule agent: take HU if offered; else discard the tile that
maximally lowers shanten; pass on opponent claims by default.

This is a placeholder baseline so we have a non-random opponent for
training-time evaluation. Heavier hand-crafted heuristics live downstream.
"""
from __future__ import annotations

import random
from typing import List, Optional

from game import Action, ActionKind, MahjongEngine
from game.fan import shanten


class RuleAgent:
    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)

    def select(self, engine: MahjongEngine, player: int) -> Action:
        legal: List[Action] = engine.legal_actions()
        # Always take HU when available
        for a in legal:
            if a.kind == ActionKind.HU:
                return a

        # In CLAIM phase: pass on opponent claims (very conservative baseline)
        kinds = {a.kind for a in legal}
        if ActionKind.PASS in kinds:
            return Action(ActionKind.PASS)

        # In DRAW / MELD_DISCARD phase: prefer discard that minimizes shanten
        ps = engine.state.players[player]
        discard_actions = [a for a in legal if a.kind == ActionKind.DISCARD]
        if not discard_actions:
            return self.rng.choice(legal)

        best: List[Action] = []
        best_shanten = 99
        for a in discard_actions:
            ps.remove_hand(a.tile, 1)
            try:
                sh = shanten(ps.melds, ps.hand_tiles())
            finally:
                ps.add_hand(a.tile, 1)
            if sh < best_shanten:
                best_shanten = sh
                best = [a]
            elif sh == best_shanten:
                best.append(a)
        return self.rng.choice(best)
