"""Baselines for v3.

Only the **random** baseline is available out of the box — the madrona env
intentionally doesn't export the engine's internal hand/meld/wall tensors to
Python, so the heavy "RuleBaseline v2" (shanten + ukeire + fan-validated HU)
from v1 has no observable state to read.

Two options if you want a rule baseline back:
  * Mirror v1's rule baseline by running v1's TensorMahjongEngine *in
    parallel* with madrona on the same deck seed (matchable via the
    `deck_override_tensor`) and read the engine state from there.
  * Extend `madrona_env/src/bindings.cpp` to export hand_counts/melds/discards
    and rebuild — the rule baseline then becomes a thin reskin of v1's.

For early v3 training the random baseline is enough to track raw progress;
the harder eval signal is model-vs-model (`ModelBaseline`).
"""
from __future__ import annotations

import torch


class RandomBaseline:
    """Uniform-random over legal mask. Fully tensorised, env-state-free."""

    def __init__(self, seed: int = 0, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))

    def act(self, snap: dict, *_unused) -> torch.Tensor:
        m = snap["legal_mask"]
        logits = torch.where(
            m, torch.zeros_like(m, dtype=torch.float32),
            torch.full_like(m, -1e9, dtype=torch.float32),
        )
        g = -torch.log(-torch.log(
            torch.rand(m.shape, generator=self.gen, device=m.device).clamp_(min=1e-12)
        ))
        return (logits + g).argmax(dim=1)


class ModelBaseline:
    """Wrap a loaded model checkpoint as a baseline opponent.

    Deterministic argmax — sampling noise on the baseline side blows up eval
    variance, and we want the baseline to play "its best move" against the
    learner.
    """

    def __init__(
        self,
        ckpt_path: str,
        *,
        device: torch.device | str = "cpu",
        model_name: str = "hybrid",
    ) -> None:
        from model import MODEL_REGISTRY
        from env.constants import NUM_ACTIONS

        self.device = torch.device(device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model_state" in state:
            sd = state["model_state"]
            cfg = state.get("cfg", {}) or {}
            model_name = cfg.get("model", model_name)
        else:
            sd = state
        model = MODEL_REGISTRY[model_name](num_actions=NUM_ACTIONS).to(self.device)
        model.load_state_dict(sd)
        model.eval()
        self.model = model

    @torch.no_grad()
    def act(self, snap: dict, *_unused) -> torch.Tensor:
        action, _, _ = self.model.act(
            snap["observation"], snap["legal_mask"],
            snap.get("action_history"),
            deterministic=True,
        )
        return action


# Tile-id 0..33 → PyMahjongGB string. Matches sim.cpp toPymjTile()'s order
# (man, then 索/T, then 筒/B, then winds, then dragons).
def _tile_id_to_str(t: int) -> str:
    if t < 9:  return f"W{t + 1}"
    if t < 18: return f"T{t - 8}"
    if t < 27: return f"B{t - 17}"
    if t < 31: return f"F{t - 26}"
    return f"J{t - 30}"


_TILE_STR = tuple(_tile_id_to_str(t) for t in range(34))


class RuleBaseline:
    """Rule baseline that decodes own state from `observation` and picks the
    discard minimising shanten (via PyMahjongGB's MahjongShanten).

    Mirrors v2's RuleAgent strategy:
      * Take HU when legal.
      * In CLAIM / QGH phases (PASS is legal there): always PASS.
      * In DRAW / MELD_DISCARD: enumerate legal discards, pick one minimising
        shanten of the remaining hand given the current fixed melds.
      * Fallback: random legal action (covers gang/bu_gang edge cases).

    Information used is decoded from the exported obs (channels 0..8 cover
    own hand 0..4 + own melds). No engine-internal state is needed —
    earlier docstring saying otherwise was wrong; obs is sufficient.
    """

    def __init__(self, seed: int = 0, device: "torch.device | str" = "cpu") -> None:
        import numpy as np
        self.device = torch.device(device)
        self._np = np
        self._rng = np.random.default_rng(int(seed))
        # PyMahjongGB exposes MahjongShanten via the MahjongGB module installed
        # at /usr/local/lib/python3.10/dist-packages/ on the gpu-server (see
        # reference_remote_omaha_machine memory note for the build quirk).
        from MahjongGB import MahjongShanten
        self._shanten_fn = MahjongShanten

    def act(self, snap: dict, *_unused) -> torch.Tensor:
        from env.constants import NUM_CHANNELS, NUM_TILE_TYPES
        obs = snap["observation"].cpu().numpy()
        legal = snap["legal_mask"].cpu().numpy().astype(bool)
        N = obs.shape[0]
        tile_block_len = NUM_CHANNELS * NUM_TILE_TYPES
        tile_block = obs[:, :tile_block_len].reshape(N, NUM_CHANNELS, NUM_TILE_TYPES)

        actions = self._np.zeros(N, dtype=self._np.int64)
        for i in range(N):
            actions[i] = self._select_one(tile_block[i], legal[i])
        return torch.from_numpy(actions).to(self.device)

    def _select_one(self, ch, mask) -> int:
        from env.constants import (
            IDX_PASS, IDX_HU, IDX_DISCARD_BASE,
            CH_OWN_HAND_GE1, CH_OWN_HAND_GE2, CH_OWN_HAND_GE3, CH_OWN_HAND_EQ4,
            CH_OWN_AN_GANG, CH_OWN_PENG, CH_OWN_CHI, CH_OWN_MING_GANG,
        )
        # 1. HU when offered.
        if mask[IDX_HU]:
            return IDX_HU
        # 2. PASS in CLAIM/QGH (very conservative — same as v2 RuleAgent).
        if mask[IDX_PASS]:
            return IDX_PASS

        # 3. Try discard moves. Enumerate legal discards and pick the one
        # that minimises shanten of remaining hand given current melds.
        discard_choices = self._np.where(mask[IDX_DISCARD_BASE:IDX_DISCARD_BASE + 34])[0]
        if discard_choices.size > 0:
            # Decode hand counts (sum the four "≥k / ==4" layers; per the
            # ch0/ch1/ch2/ch3 = (≥1, ≥2, ≥3, ==4) encoding, this sum == count).
            hand_counts = self._np.zeros(34, dtype=int)
            for t in range(34):
                hand_counts[t] = int(
                    ch[CH_OWN_HAND_GE1, t] + ch[CH_OWN_HAND_GE2, t]
                    + ch[CH_OWN_HAND_GE3, t] + ch[CH_OWN_HAND_EQ4, t]
                )
            # Decode fixed melds → pack tuple.
            pack = []
            for t in range(34):
                if ch[CH_OWN_AN_GANG, t]:
                    pack.append(("GANG", _TILE_STR[t], 0))
                if ch[CH_OWN_PENG, t]:
                    pack.append(("PENG", _TILE_STR[t], 1))
                if ch[CH_OWN_MING_GANG, t]:
                    pack.append(("GANG", _TILE_STR[t], 1))
            # CHI heuristic: scan ch7 (which carries mid±1 occupancy) for
            # non-overlapping triples. Imperfect when two CHIs share a tile
            # but rare enough in practice to ignore for the baseline.
            chi_mask = (ch[CH_OWN_CHI] > 0).copy()
            for t in range(1, 33):
                if chi_mask[t - 1] and chi_mask[t] and chi_mask[t + 1]:
                    pack.append(("CHI", _TILE_STR[t], 1))
                    chi_mask[t - 1] = chi_mask[t] = chi_mask[t + 1] = False
            pack_tuple = tuple(pack)

            best_shanten = 99
            best_tile = int(discard_choices[0])
            for t_arr in discard_choices:
                t = int(t_arr)
                if hand_counts[t] < 1:
                    continue
                hand_counts[t] -= 1
                try:
                    hand_tiles = []
                    for tt in range(34):
                        if hand_counts[tt] > 0:
                            hand_tiles.extend([_TILE_STR[tt]] * hand_counts[tt])
                    if not hand_tiles:
                        sh = 99
                    else:
                        sh = self._shanten_fn(pack=pack_tuple, hand=tuple(hand_tiles))
                except Exception:
                    sh = 99
                hand_counts[t] += 1
                if sh < best_shanten:
                    best_shanten = sh
                    best_tile = t
            return IDX_DISCARD_BASE + best_tile

        # 4. Fallback: random legal (handles BU_GANG / AN_GANG / claims that
        # aren't filtered above).
        legal_idx = self._np.where(mask)[0]
        if legal_idx.size == 0:
            return 0
        return int(self._rng.choice(legal_idx))
