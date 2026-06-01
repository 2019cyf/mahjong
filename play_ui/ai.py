"""Model wrapper for the play UI: load a v3 cnn_lstm checkpoint, score actions.

Defaults to the v3 obs encoder (47ch + 40sc + 128-step action history) so
inference features match the training/eval pipeline byte-for-byte. Older
hybrid-policy checkpoints can still be loaded via `model_key="hybrid"` if
needed, falling back to the legacy obs encoder.

Falls back to a uniform-over-legal-actions stub if no checkpoint is given.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from env import NUM_ACTIONS
from env.observation import encode_observation as encode_obs_legacy
from env.v3_observation import encode_v3_action_history, encode_v3_obs
from game import Action, ActionKind, MahjongEngine
from model import MODEL_REGISTRY, MODELS_NEED_HISTORY


def action_to_idx(a: Action) -> int:
    k = a.kind
    if k == ActionKind.PASS:
        return 0
    if k == ActionKind.HU:
        return 1
    if k == ActionKind.PENG:
        return 2
    if k == ActionKind.CHI:
        if a.chi_mid == a.tile + 1:
            return 3
        if a.chi_mid == a.tile:
            return 4
        if a.chi_mid == a.tile - 1:
            return 5
        raise ValueError(f"bad CHI action {a}")
    if k == ActionKind.MING_GANG:
        return 6
    if k == ActionKind.DISCARD:
        return 7 + a.tile
    if k == ActionKind.AN_GANG:
        return 41 + a.tile
    if k == ActionKind.BU_GANG:
        return 75 + a.tile
    raise ValueError(f"unknown action {a}")


class ModelInference:
    """Wraps a v3 cnn_lstm (or legacy hybrid) checkpoint for inference.

    `score(engine, actor)` returns a numpy array of length NUM_ACTIONS with
    masked softmax over only-legal actions (illegal entries are 0). If no
    checkpoint loaded, returns uniform-over-legal.
    """

    def __init__(
        self,
        checkpoint: Optional[str],
        model_key: str = "cnn_lstm",
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model_key = model_key
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"unknown model '{model_key}'")
        self.needs_history = model_key in MODELS_NEED_HISTORY
        self.model = MODEL_REGISTRY[model_key](num_actions=NUM_ACTIONS).to(self.device)
        self.model.eval()
        self.checkpoint_path: Optional[str] = None
        self.iteration: Optional[int] = None
        self.loaded = False
        if checkpoint:
            self.load(checkpoint)

    def load(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        state = torch.load(p, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model_state" in state:
            self.model.load_state_dict(state["model_state"])
            self.iteration = state.get("iteration")
        else:
            self.model.load_state_dict(state)
            self.iteration = None
        self.model.eval()
        self.checkpoint_path = str(p)
        self.loaded = True

    def _legal_mask(self, legal: List[Action]) -> torch.Tensor:
        m = torch.zeros(NUM_ACTIONS, dtype=torch.bool, device=self.device)
        for a in legal:
            m[action_to_idx(a)] = True
        return m

    def _encode_inputs(self, engine: MahjongEngine, actor: int):
        if self.needs_history:
            obs = encode_v3_obs(engine, actor).to(self.device).unsqueeze(0)
            hist = encode_v3_action_history(engine, actor).to(self.device).unsqueeze(0)
            return obs, hist
        obs = encode_obs_legacy(engine, actor, device=self.device).unsqueeze(0)
        return obs, None

    @torch.no_grad()
    def score(self, engine: MahjongEngine, actor: int) -> np.ndarray:
        legal = engine.legal_actions()
        mask = self._legal_mask(legal)
        if not self.loaded:
            probs = mask.float()
            s = probs.sum().item()
            if s > 0:
                probs = probs / s
            return probs.cpu().numpy()
        obs, hist = self._encode_inputs(engine, actor)
        if self.needs_history:
            logits, _ = self.model.forward(obs, hist)
        else:
            logits, _ = self.model.forward(obs)
        masked = logits.masked_fill(~mask.unsqueeze(0), -1e9)
        probs = F.softmax(masked, dim=1).squeeze(0)
        return probs.cpu().numpy()

    @torch.no_grad()
    def choose(
        self,
        engine: MahjongEngine,
        actor: int,
        stochastic: bool = True,
    ) -> Action:
        legal = engine.legal_actions()
        probs = self.score(engine, actor)
        idx_to_action = {action_to_idx(a): a for a in legal}
        legal_idxs = np.array(list(idx_to_action.keys()), dtype=np.int64)
        legal_probs = probs[legal_idxs]
        if legal_probs.sum() <= 0:
            chosen = int(np.random.choice(legal_idxs))
        elif stochastic:
            p = legal_probs / legal_probs.sum()
            chosen = int(np.random.choice(legal_idxs, p=p))
        else:
            chosen = int(legal_idxs[int(np.argmax(legal_probs))])
        return idx_to_action[chosen]
