"""v3 env package — two backends share this namespace.

* **madrona C++ sim** (`MadronaVecEnv`): the fast batched simulator used for
  PPO training and batched evaluation. Importing it requires the prebuilt
  `madrona_mahjong` extension (build `madrona_env/`); see README.
* **pure-Python engine** (`game/` TensorMahjongEngine): drives human-vs-AI play
  (`scripts/play_ui.py`) and the per-action analysis tools. No native dep.

Backend-agnostic constants (NUM_ACTIONS, OBS_LEN, ...) always import. The
madrona backend is imported lazily under a guard so a play-only checkout that
never built the C++ sim can still `from env import NUM_ACTIONS`.
"""
from .constants import (
    HISTORY_FIELDS,
    MAX_HISTORY,
    NUM_ACTIONS,
    NUM_ACTION_KINDS,
    NUM_PLAYERS,
    NUM_TILE_TYPES,
    OBS_LEN,
)

try:  # madrona backend is optional (needs the prebuilt madrona_mahjong .so)
    from .madrona_vec_env import MadronaVecEnv

    # Legacy alias so `from env import VecMahjongEnv` keeps working in the
    # training/eval stack.
    VecMahjongEnv = MadronaVecEnv
except Exception:  # pragma: no cover - native extension not built (play-only)
    MadronaVecEnv = None
    VecMahjongEnv = None

__all__ = [
    "MadronaVecEnv",
    "VecMahjongEnv",
    "NUM_ACTIONS",
    "NUM_ACTION_KINDS",
    "NUM_PLAYERS",
    "NUM_TILE_TYPES",
    "OBS_LEN",
    "MAX_HISTORY",
    "HISTORY_FIELDS",
]
