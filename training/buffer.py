"""Rollout buffer with per-(env, player) GAE for MCR self-play.

Identical algorithm to v1 — included verbatim here because v3's env package
doesn't ship the full game state module that v1's buffer used to import
NUM_PLAYERS from. We pull it straight from `env.constants` instead.

Each rollout step is a single decision by `actor[t, env_id]`. Across the
rollout, the four players' decisions interleave inside each env. GAE has
to be computed per-player chain, not per-step:

    For each (env, player):
      • Walk forward, splitting the rollout into game segments separated
        by `done=True` steps.
      • Within a terminal segment, the player's reward is
        `win_reward[end, env, player]` (or score_reward), applied at the
        player's *last* action in that segment.
      • Within a truncated (non-terminal) segment, self-bootstrap from
        V at the player's last action (delta ≈ 0 for γ=1).
      • Other players' decisions or post-reset transitions get adv=0 and
        are masked out via `valid_mask`.

That last point is critical: post-reset decisions in a second game within
one rollout would otherwise pollute value-loss with adv=0 / ret=0 targets.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch

from env.constants import HISTORY_FIELDS, MAX_HISTORY, NUM_PLAYERS


@dataclass
class RolloutBatch:
    obs: torch.Tensor             # [B, OBS_LEN]
    legal_masks: torch.Tensor     # [B, A] bool
    actions: torch.Tensor         # [B] int64
    log_probs: torch.Tensor       # [B] float
    advantages: torch.Tensor      # [B] float
    returns: torch.Tensor         # [B] float
    action_history: torch.Tensor  # [B, MAX_HISTORY, 3] int64

    def __len__(self) -> int:
        return self.obs.shape[0]


class RolloutBuffer:
    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        obs_dim: int,
        num_actions: int,
        device: torch.device,
    ) -> None:
        T, N = rollout_steps, num_envs
        self.T = T
        self.N = N
        self.device = device
        self.obs = torch.zeros(T, N, obs_dim, dtype=torch.float32, device=device)
        self.legal_mask = torch.zeros(T, N, num_actions, dtype=torch.bool, device=device)
        self.actor = torch.zeros(T, N, dtype=torch.int64, device=device)
        self.action = torch.zeros(T, N, dtype=torch.int64, device=device)
        self.log_prob = torch.zeros(T, N, dtype=torch.float32, device=device)
        self.value = torch.zeros(T, N, dtype=torch.float32, device=device)
        self.done = torch.zeros(T, N, dtype=torch.bool, device=device)
        self.win_reward = torch.zeros(T, N, NUM_PLAYERS, dtype=torch.float32, device=device)
        self.score_reward = torch.zeros(T, N, NUM_PLAYERS, dtype=torch.float32, device=device)
        # Action history stored as int16 to save memory — values fit in [-1, 127]
        # for player and tile (kind ≤ 7). Converted to int64 on read for model.
        # Cost: T * N * MAX_HISTORY * 3 * 2 bytes — e.g. 256 * 1024 * 128 * 3 * 2 ≈ 200 MB.
        self.action_history = torch.zeros(
            T, N, MAX_HISTORY, HISTORY_FIELDS, dtype=torch.int16, device=device,
        )
        self.write_idx = 0

    def reset(self) -> None:
        self.write_idx = 0

    def add(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor,
        actor: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        done: torch.Tensor,
        win_reward: torch.Tensor,
        score_reward: torch.Tensor,
        action_history: torch.Tensor,
    ) -> None:
        i = self.write_idx
        self.obs[i] = obs
        self.legal_mask[i] = legal_mask
        self.actor[i] = actor.to(torch.int64)
        self.action[i] = action.to(torch.int64)
        self.log_prob[i] = log_prob
        self.value[i] = value
        self.done[i] = done
        self.win_reward[i] = win_reward.to(torch.float32)
        self.score_reward[i] = score_reward.to(torch.float32)
        self.action_history[i] = action_history.to(torch.int16)
        self.write_idx += 1

    # -----------------------------------------------------------------
    # Per-(env, player) GAE — fully vectorized along the env axis.
    # -----------------------------------------------------------------

    def compute_per_player_gae(
        self, gamma: float, lam: float, reward_channel: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized per-(env, player) GAE.

        The algorithm is mathematically identical to the per-env Python loop
        used in v1/v2 (a reference numpy version is kept in `_gae_reference`
        for offline correctness tests). Replacing the loop with a single
        backward T-scan over [N, P] tensors keeps the cost ~ O(T) tensor ops
        independent of N. On GPU this scales to millions of envs cheaply.

        Returns (adv, ret, valid) of shape [T, N] on `self.device`.
        """
        actor = self.actor                                    # [T, N] int64
        value = self.value                                    # [T, N] float
        done = self.done                                      # [T, N] bool
        rew_src = self.win_reward if reward_channel == "win_reward" else self.score_reward
        rew = rew_src.to(torch.float32)                       # [T, N, P]

        T, N = actor.shape
        P = NUM_PLAYERS
        device = self.device

        done_long = done.long()
        seg_id = torch.cumsum(done_long, dim=0) - done_long   # [T, N] int, segment id of each step
        total_dones = done_long.sum(dim=0)                    # [N]
        is_terminal_seg = seg_id < total_dones.unsqueeze(0)   # [T, N] bool

        # next_done_idx[t, n] = smallest t' >= t with done[t', n]=True, else -1.
        # Cheap backward T-scan over [N] tensors.
        next_done_idx = torch.full((T, N), -1, dtype=torch.long, device=device)
        cur = torch.full((N,), -1, dtype=torch.long, device=device)
        for t in range(T - 1, -1, -1):
            t_const = torch.full((N,), t, dtype=torch.long, device=device)
            cur = torch.where(done[t], t_const, cur)
            next_done_idx[t] = cur

        # broadcast_rew[t, n, p] = rew[next_done_idx[t, n], n, p] when t is in a
        # terminal segment, else 0. One gather + mask.
        safe_idx = next_done_idx.clamp_min(0)                  # avoid -1 → 0
        rew_flat = rew.reshape(T, N * P)
        idx_flat = safe_idx.unsqueeze(-1).expand(T, N, P).reshape(T, N * P)
        gathered = torch.gather(rew_flat, dim=0, index=idx_flat).reshape(T, N, P)
        broadcast_rew = gathered * is_terminal_seg.to(gathered.dtype).unsqueeze(-1)

        # seg_start_backward[t, n] = True iff t is the FIRST step of a segment
        # encountered going backward — i.e., done[t, n]=True (terminal segment's
        # last step) or t = T-1 (truncated tail's last step or terminal tail).
        seg_start_backward = done.clone()
        seg_start_backward[T - 1] = True

        adv = torch.zeros(T, N, dtype=torch.float32, device=device)
        ret = torch.zeros(T, N, dtype=torch.float32, device=device)
        valid = torch.zeros(T, N, dtype=torch.bool, device=device)

        # State carried backward: per (env, player).
        next_v = torch.zeros((N, P), dtype=torch.float32, device=device)
        next_gae = torch.zeros((N, P), dtype=torch.float32, device=device)
        seen = torch.zeros((N, P), dtype=torch.bool, device=device)

        zero_p = torch.zeros((N, P), dtype=torch.float32, device=device)
        zero_p_b = torch.zeros((N, P), dtype=torch.bool, device=device)

        for t in range(T - 1, -1, -1):
            reset_mask = seg_start_backward[t].unsqueeze(1)    # [N, 1]
            if reset_mask.any():
                next_v = torch.where(reset_mask, zero_p, next_v)
                next_gae = torch.where(reset_mask, zero_p, next_gae)
                seen = torch.where(reset_mask, zero_p_b, seen)

            actor_t = actor[t]                                  # [N]
            v_t = value[t]                                      # [N]
            actor_oh = (
                torch.nn.functional.one_hot(actor_t.clamp(min=0), P).bool()
                & (actor_t.unsqueeze(1) >= 0)
            )                                                   # [N, P] — 1-hot of acting player

            is_term_t = is_terminal_seg[t].unsqueeze(1)         # [N, 1]
            term_r_t = broadcast_rew[t]                          # [N, P]

            first_time = actor_oh & ~seen                       # [N, P]
            intermediate = actor_oh & seen                      # [N, P]

            v_t_p = v_t.unsqueeze(1)                            # [N, 1]
            # delta_first depends on terminal vs truncated.
            delta_first = torch.where(
                is_term_t, term_r_t - v_t_p, (gamma - 1.0) * v_t_p,
            )
            # delta_inter: γ * next_v - v_t (no terminal reward in intermediate).
            delta_inter = gamma * next_v - v_t_p
            gae_first = delta_first
            gae_inter = delta_inter + gamma * lam * next_gae

            # New gae per player slot: use gae_first if first_time, gae_inter if
            # intermediate, else carry over next_gae (non-acting players).
            new_gae = torch.where(
                first_time, gae_first,
                torch.where(intermediate, gae_inter, next_gae),
            )
            new_next_v = torch.where(actor_oh, v_t_p.expand_as(next_v), next_v)
            new_seen = seen | actor_oh

            # Write outputs only for the acting player.
            gae_at_t = (new_gae * actor_oh.to(new_gae.dtype)).sum(dim=1)  # [N]
            valid_at_t = actor_oh.any(dim=1)
            adv[t] = torch.where(valid_at_t, gae_at_t, torch.zeros_like(gae_at_t))
            ret[t] = torch.where(valid_at_t, gae_at_t + v_t, torch.zeros_like(v_t))
            valid[t] = valid_at_t

            next_v = new_next_v
            next_gae = new_gae
            seen = new_seen

        return adv, ret, valid

    @staticmethod
    def _gae_reference(
        actor: np.ndarray, value: np.ndarray, done: np.ndarray,
        rew: np.ndarray, gamma: float, lam: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-env / per-player GAE — readable numpy reference. Kept for
        regression tests (`scripts/verify_gae.py`). Equivalent to the
        vectorized `compute_per_player_gae` above."""
        T, N = actor.shape
        adv = np.zeros((T, N), dtype=np.float32)
        ret = np.zeros((T, N), dtype=np.float32)
        valid = np.zeros((T, N), dtype=bool)

        for env_id in range(N):
            done_steps = np.flatnonzero(done[:, env_id])
            cur_start = 0
            for end in done_steps:
                RolloutBuffer._gae_segment(
                    adv, ret, valid, env_id, cur_start, int(end), True,
                    actor, value, rew, gamma, lam,
                )
                cur_start = int(end) + 1
            if cur_start < T:
                RolloutBuffer._gae_segment(
                    adv, ret, valid, env_id, cur_start, T - 1, False,
                    actor, value, rew, gamma, lam,
                )
        return adv, ret, valid

    @staticmethod
    def _gae_segment(
        adv: np.ndarray,
        ret: np.ndarray,
        valid: np.ndarray,
        env_id: int,
        seg_start: int,
        seg_end: int,
        is_terminal: bool,
        actor: np.ndarray,
        value: np.ndarray,
        rew: np.ndarray,
        gamma: float,
        lam: float,
    ) -> None:
        """Reference implementation helper — used by `_gae_reference` only."""
        for player in range(NUM_PLAYERS):
            steps = [
                t for t in range(seg_start, seg_end + 1)
                if actor[t, env_id] == player
            ]
            if not steps:
                continue
            K = len(steps)
            if is_terminal:
                terminal_reward = float(rew[seg_end, env_id, player])
                bootstrap_v = 0.0
            else:
                terminal_reward = 0.0
                bootstrap_v = float(value[steps[-1], env_id])

            gae = 0.0
            next_v = bootstrap_v
            for k in range(K - 1, -1, -1):
                t = steps[k]
                v_t = float(value[t, env_id])
                if k == K - 1:
                    if is_terminal:
                        delta = terminal_reward - v_t
                    else:
                        delta = gamma * bootstrap_v - v_t
                    gae = delta
                else:
                    delta = gamma * next_v - v_t
                    gae = delta + gamma * lam * gae
                adv[t, env_id] = gae
                ret[t, env_id] = gae + v_t
                valid[t, env_id] = True
                next_v = v_t

    # -----------------------------------------------------------------
    # Flatten + filter
    # -----------------------------------------------------------------

    def to_batch(
        self, adv: torch.Tensor, ret: torch.Tensor, valid: torch.Tensor,
    ) -> RolloutBatch:
        flat_obs = self.obs.reshape(-1, self.obs.shape[-1])
        flat_mask = self.legal_mask.reshape(-1, self.legal_mask.shape[-1])
        flat_action = self.action.reshape(-1)
        flat_logp = self.log_prob.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_ret = ret.reshape(-1)
        flat_valid = valid.reshape(-1)
        flat_hist = self.action_history.reshape(-1, MAX_HISTORY, HISTORY_FIELDS)
        idx = flat_valid.nonzero(as_tuple=False).squeeze(-1)
        return RolloutBatch(
            obs=flat_obs[idx],
            legal_masks=flat_mask[idx],
            actions=flat_action[idx],
            log_probs=flat_logp[idx],
            advantages=flat_adv[idx],
            returns=flat_ret[idx],
            action_history=flat_hist[idx].to(torch.int64),
        )
