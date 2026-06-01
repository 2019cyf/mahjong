"""Uniform-random agent over legal actions."""
from __future__ import annotations

import random
from typing import Optional

from game import Action, MahjongEngine


class RandomAgent:
    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)

    def select(self, engine: MahjongEngine, player: int) -> Action:
        legal = engine.legal_actions()
        if not legal:
            raise RuntimeError("no legal actions")
        return self.rng.choice(legal)
