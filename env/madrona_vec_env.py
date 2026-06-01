"""Madrona-backed vectorized MCR env.

Thin wrapper around `madrona_mahjong.SimManager` exposing the same dict-snap
API as v1's `VecMahjongEnv`:

    env = MadronaVecEnv(num_envs=N, device='cpu' | 'cuda', seed=...)
    snap = env.reset()
        {"actor": [N] int64, "observation": [N, OBS_LEN] f32,
         "legal_mask": [N, NUM_ACTIONS] bool}
    snap = env.step(action_idx)   # action_idx: [N] int64
        snap |= {"win_reward": [N, 4] f32, "score_reward": [N, 4] f32,
                 "done": [N] bool}                      # done True only on
                                                         # the step that ended
    The manager auto-resets terminal envs; rewards are masked to zero on
    non-terminal steps so the GAE pass behaves the same as v1.

Tensor lifetime:
    The madrona Manager exports zero-copy views into its internal arena.
    Every call to `step()` mutates them in place. We therefore clone the
    obs / legal / actor views into fresh tensors per snap so callers can hold
    on to them across the next step without aliasing the new state.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch

from .constants import NUM_ACTIONS, NUM_PLAYERS, OBS_LEN

# ---------------------------------------------------------------------------
# madrona_mahjong import — locate the prebuilt .so under madrona_env/build/.
# Importing here so the cost is paid once per process.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MADRONA_BUILD = _REPO_ROOT / "madrona_env" / "build"
if str(_MADRONA_BUILD) not in sys.path:
    sys.path.insert(0, str(_MADRONA_BUILD))

try:
    import madrona_mahjong as _mm                # noqa: E402
except ImportError as e:
    raise ImportError(
        f"failed to import madrona_mahjong from {_MADRONA_BUILD}. "
        f"Did you build the env? See madrona_env/CMakeLists.txt. "
        f"Original error: {e}"
    )


def _resolve_exec_mode(device: torch.device) -> "_mm.madrona.ExecMode":
    if device.type == "cuda":
        return _mm.madrona.ExecMode.CUDA
    return _mm.madrona.ExecMode.CPU


def _auto_device(d: Optional[torch.device | str]) -> torch.device:
    if d is not None:
        return torch.device(d)
    if torch.cuda.is_available():
        try:
            free, _total = torch.cuda.mem_get_info()
            if free > 1 << 30:
                return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def _auto_num_envs(device: torch.device) -> int:
    """Match v1 vec_env's default sizing heuristic."""
    if device.type == "cuda":
        try:
            free, _ = torch.cuda.mem_get_info(device)
            return max(64, min(8192, int(free // (4 * 1024))))
        except Exception:
            return 256
    return 64


class MadronaVecEnv:
    """Vectorized MCR env backed by the madrona simulator."""

    def __init__(
        self,
        num_envs: Optional[int] = None,
        *,
        device: Optional[torch.device | str] = None,
        seed: Optional[int] = None,
        prevalent_wind: int = -1,
        dealer: int = 0,
        auto_reset: bool = True,
    ) -> None:
        self.device = _auto_device(device)
        if num_envs is None:
            num_envs = _auto_num_envs(self.device)
        self.num_envs = int(num_envs)
        self._seed = 0 if seed is None else int(seed)

        # Madrona stores `prevalent_wind` as an int32; -1 means "randomise per
        # reset" inside the simulator (same convention as v1's gpu_engine).
        self._mgr = _mm.SimManager(
            exec_mode=_resolve_exec_mode(self.device),
            gpu_id=(self.device.index or 0) if self.device.type == "cuda" else 0,
            num_worlds=self.num_envs,
            rand_seed=self._seed,
            auto_reset=auto_reset,
            default_dealer=int(dealer),
            default_prevalent_wind=int(prevalent_wind),
        )

        # Cache zero-copy views.
        self._obs_buf = self._mgr.obs_tensor().to_torch()              # [N, 1256] f32
        self._legal_buf = self._mgr.legal_mask_tensor().to_torch()     # [N, 109] i32
        self._actor_buf = self._mgr.actor_tensor().to_torch()          # [N, 1] i32
        self._action_buf = self._mgr.action_tensor().to_torch()        # [N, 1] i32 — WRITE
        self._done_buf = self._mgr.done_tensor().to_torch()            # [N, 1] i32
        self._win_buf = self._mgr.win_reward_tensor().to_torch()       # [N, 4] f32
        self._score_buf = self._mgr.score_reward_tensor().to_torch()   # [N, 4] f32
        self._term_info_buf = self._mgr.terminal_info_tensor().to_torch()  # [N, 4] i32
        self._history_buf = self._mgr.action_history_tensor().to_torch()   # [N, MAX_HISTORY, 3] i32
        self._worldid_buf = self._mgr.world_id_tensor().to_torch()         # [N, 1] i32

        # Madrona's Sim constructor allocates state but doesn't compute the
        # opening obs/legal_mask until the first task graph run. Step once with
        # action_buf zeroed so callers see a valid initial snap from reset().
        self._action_buf.zero_()
        self._mgr.step()
        # Defensive: assert row i corresponds to worldID i. madrona's GPU
        # path will silently shuffle archetype rows if a SortArchetype node
        # is ever added to the task graph; this catches that on first step.
        self._assert_worldid_identity()

    # -----------------------------------------------------------------

    def reset(self) -> Dict[str, torch.Tensor]:
        """Returns the current (or first-call: initial) snap.

        Doesn't force a global reset — the simulator auto-resets terminal
        envs in `step()`, so a sustained training loop only needs the initial
        snap here.
        """
        return self._snapshot()

    def _assert_worldid_identity(self) -> None:
        # Sample at most 32 rows to keep this cheap. The check runs each step,
        # so over many steps we'd notice any drift quickly even with sampling.
        n = self.num_envs
        idx_dev = self._worldid_buf.device
        if n <= 32:
            sample = torch.arange(n, device=idx_dev)
        else:
            sample = torch.randint(0, n, (32,), device=idx_dev)
        got = self._worldid_buf[sample, 0].long()
        expected = sample.long()
        if not torch.equal(got, expected):
            mismatches = (got != expected).nonzero(as_tuple=False).flatten()
            example_i = sample[mismatches[0]].item()
            example_got = got[mismatches[0]].item()
            raise RuntimeError(
                f"madrona env worldID shuffle detected: "
                f"row {example_i} reports worldID {example_got}. "
                f"This invalidates per-env trajectory tracking. Check whether "
                f"SortArchetype was added to the task graph."
            )

    def step(self, action_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        if action_idx.shape != (self.num_envs,):
            raise ValueError(
                f"action_idx shape {tuple(action_idx.shape)} != ({self.num_envs},)"
            )
        # Madrona's action buf is [N, 1] int32; copy as int32.
        self._action_buf[:, 0] = action_idx.to(self._action_buf.dtype)

        self._mgr.step()
        self._assert_worldid_identity()

        done = self._done_buf[:, 0].bool()                    # [N]
        done_f = done.to(torch.float32).unsqueeze(1)          # [N, 1]
        # Mask rewards to zero outside the termination step so they're
        # identical to v1's per-step contract.
        win_r = self._win_buf * done_f                         # [N, 4]
        score_r = self._score_buf * done_f                     # [N, 4]

        snap = self._snapshot()
        snap["win_reward"] = win_r.contiguous()
        snap["score_reward"] = score_r.contiguous()
        snap["done"] = done.clone()
        return snap

    # -----------------------------------------------------------------

    def _snapshot(self) -> Dict[str, torch.Tensor]:
        """Clone the exported tensors so callers can stash them across step().

        `action_history` is included on every snap: shape
        [num_envs, MAX_HISTORY, 3] int64. The first column is **actor-relative
        seat** (0 = self, 1 = right, 2 = opposite, 3 = left), already
        translated from the absolute seat stored by madrona — the conversion
        depends on the *current* actor, which the env knows. Empty slots
        keep sentinel `(-1, 0, -1)`.

        cols: (player_rel, action_kind, tile)
            - player_rel: -1 for empty slots, else 0..3
            - action_kind: ACT_* (Pass=0 not recorded; sentinel uses 0 too —
                          callers must check player_rel == -1 to detect empty)
            - tile: 0..33; -1 for sentinel
        """
        actor = self._actor_buf[:, 0].long().clone()                      # [N]
        history = self._history_buf.long().clone()                         # [N, M, 3]
        player_abs = history[..., 0]                                       # [N, M]
        valid = (player_abs >= 0)                                          # [N, M] bool
        # Modulo only meaningful for valid rows; keep sentinel -1 elsewhere.
        rel = (player_abs - actor.unsqueeze(1)) % 4
        history[..., 0] = torch.where(valid, rel, player_abs)
        return {
            "actor": actor,
            "observation": self._obs_buf.clone(),
            "legal_mask": self._legal_buf.bool().clone(),
            "action_history": history,
        }

    # -----------------------------------------------------------------

    def trigger_reset(self, world_idx: int) -> None:
        """Force-reset a single world on the next step()."""
        self._mgr.trigger_reset(int(world_idx))

    def terminal_info(self) -> torch.Tensor:
        """[N, 4] int32 view: (winner, hu_kind, fan, _pad).

        Caller is responsible for cloning if they want to keep the values
        across the next step(). hu_kind = 0(NONE)/1(ZIMO)/2(RON)/3(QGH)/4(DRAW).
        """
        return self._term_info_buf
