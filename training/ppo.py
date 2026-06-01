"""PPO trainer for MCR self-play (v3 / madrona-backed env).

Single policy plays all four seats. After each rollout we run the
per-(env, player) GAE pass (see buffer.py) and PPO with action-mask-aware
log-probabilities and entropy.

Algorithm and hyperparameter contract are identical to v1; only the env
backend changes (TensorMahjongEngine → madrona SimManager).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from env import NUM_ACTIONS, OBS_LEN, MadronaVecEnv
from model import MODEL_REGISTRY

from .buffer import RolloutBatch, RolloutBuffer


@dataclass
class PPOConfig:
    num_envs: int = 1024
    rollout_steps: int = 256
    total_iterations: int = 1_000_000_000
    ppo_epochs: int = 4
    # v3 rule: PPO is ALWAYS full-batch (no minibatching). All collected
    # transitions go into a single PPO step per epoch. To fit GPU memory we
    # split the forward pass into `chunk_size` pieces and ACCUMULATE gradients
    # — this is mathematically equivalent to one forward over the full batch,
    # not a minibatch update.
    chunk_size: int = 8192
    lr: float = 2e-4
    gamma: float = 1.0
    gae_lambda: float = 0.995
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.05
    max_grad_norm: float = 0.5
    reward_channel: str = "score_reward"         # or "win_reward"
    model: str = "token"                         # MODEL_REGISTRY key (default v3 token model)
    device: str = "cuda"
    seed: int = 0
    # Optional: how to derive obs/inference device when the env runs on CPU.
    # Default mirrors `device`; set to "cpu" to keep training on CPU only.
    inference_device: Optional[str] = None


@dataclass
class IterationStats:
    iteration: int
    rollout_seconds: float
    train_seconds: float
    n_transitions: int
    n_terminations: int
    hu_rate: float
    avg_winner_fan: float
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float


class PPOTrainer:
    def __init__(self, cfg: PPOConfig) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)

        # Madrona currently builds CPU-only locally — auto-fall-back when the
        # caller asked for cuda but cuda isn't available. The model can still
        # live on cuda; we'll move tensors between devices in the rollout loop
        # if the inference device differs from the env device.
        self.env = MadronaVecEnv(num_envs=cfg.num_envs, device=cfg.device, seed=cfg.seed)
        self.env_device = self.env.device

        # Inference / model device — defaults to env device, but if env had to
        # fall back to CPU the user may still want the model on cuda.
        if cfg.inference_device:
            self.device = torch.device(cfg.inference_device)
        else:
            self.device = self.env_device

        if cfg.model not in MODEL_REGISTRY:
            raise ValueError(
                f"unknown model '{cfg.model}'; choices: {list(MODEL_REGISTRY)}"
            )
        self.model = MODEL_REGISTRY[cfg.model](num_actions=NUM_ACTIONS).to(self.device)
        self.optimizer = AdamW(self.model.parameters(), lr=cfg.lr)
        self.buffer = RolloutBuffer(
            rollout_steps=cfg.rollout_steps,
            num_envs=cfg.num_envs,
            obs_dim=OBS_LEN,
            num_actions=NUM_ACTIONS,
            device=self.device,
        )
        self._snap = self.env.reset()
        # Pre-move snap tensors onto model device if they differ.
        if self.env_device != self.device:
            self._snap = {k: v.to(self.device) for k, v in self._snap.items()}

    # -----------------------------------------------------------------
    # Checkpointing
    # -----------------------------------------------------------------

    def load_checkpoint(self, path: str, *, restore_optim: bool = True) -> int:
        state = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model_state" in state:
            self.model.load_state_dict(state["model_state"])
            if restore_optim and "optim_state" in state:
                try:
                    self.optimizer.load_state_dict(state["optim_state"])
                except Exception:
                    self.optimizer = AdamW(self.model.parameters(), lr=self.cfg.lr)
            it = int(state.get("iteration", 0))
        else:
            # Bare state_dict (the published baseline format).
            self.model.load_state_dict(state)
            it = 0
        # Caller's cfg.lr always wins after a restore.
        for g in self.optimizer.param_groups:
            g["lr"] = self.cfg.lr
        return it

    # -----------------------------------------------------------------
    # Rollout
    # -----------------------------------------------------------------

    def collect_rollout(self) -> tuple[RolloutBatch, dict]:
        self.buffer.reset()
        n_term = 0
        n_hu = 0
        sum_winner_fan = 0.0
        snap = self._snap
        for _ in range(self.cfg.rollout_steps):
            obs = snap["observation"]
            legal = snap["legal_mask"]
            actor = snap["actor"]
            history = snap["action_history"]
            action, log_prob, value = self.model.act(obs, legal, history)

            # If env lives on a different device, ferry the action back.
            env_action = action.to(self.env_device) if self.env_device != self.device else action
            env_snap = self.env.step(env_action)
            if self.env_device != self.device:
                snap = {k: v.to(self.device) for k, v in env_snap.items()}
            else:
                snap = env_snap

            self.buffer.add(
                obs=obs, legal_mask=legal, actor=actor, action=action,
                log_prob=log_prob, value=value, done=snap["done"],
                win_reward=snap["win_reward"], score_reward=snap["score_reward"],
                action_history=history,
            )
            done_mask = snap["done"]
            if done_mask.any():
                n_term += int(done_mask.sum().item())
                wr = snap["win_reward"][done_mask]                  # [#term, 4]
                hu_in_batch = (wr.max(dim=1).values == 1)
                n_hu += int(hu_in_batch.sum().item())
                if hu_in_batch.any():
                    sr = snap["score_reward"][done_mask][hu_in_batch]
                    winner_delta = sr.max(dim=1).values.float()
                    sum_winner_fan += float((winner_delta - 24.0).clamp_min(8.0).sum().item())
        self._snap = snap

        adv, ret, valid = self.buffer.compute_per_player_gae(
            gamma=self.cfg.gamma,
            lam=self.cfg.gae_lambda,
            reward_channel=self.cfg.reward_channel,
        )
        if valid.any():
            adv_mean = adv[valid].mean()
            adv_std = adv[valid].std().clamp_min(1e-6)
            adv = (adv - adv_mean) / adv_std

        batch = self.buffer.to_batch(adv, ret, valid)
        info = {
            "n_terminations": n_term,
            "hu_rate": (n_hu / n_term) if n_term > 0 else 0.0,
            "avg_winner_fan": (sum_winner_fan / n_hu) if n_hu > 0 else 0.0,
        }
        return batch, info

    # -----------------------------------------------------------------
    # PPO update
    # -----------------------------------------------------------------

    def ppo_update(self, batch: RolloutBatch) -> dict:
        """Full-batch PPO update with gradient accumulation.

        ONE optimizer.step() per PPO epoch over ALL `B` transitions. The
        forward pass is sliced into `chunk_size` chunks to bound activation
        memory; each chunk's loss is scaled by `chunk_n / B` and `.backward()`
        called so gradients accumulate. The optimizer.step() then applies a
        gradient mathematically equivalent to one forward over the full batch.

        We intentionally do NOT shuffle or split the batch into minibatches —
        v3 spec is full-batch only. Different epochs see the same batch
        composition; ppo_epochs > 1 means multiple full-batch updates over
        the same rollout data.
        """
        cfg = self.cfg
        B = len(batch)
        if B == 0:
            return dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, approx_kl=0.0)
        chunk_size = cfg.chunk_size if cfg.chunk_size > 0 else B

        sums = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, approx_kl=0.0, n=0)
        for _ in range(cfg.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            acc = dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0)
            for c_start in range(0, B, chunk_size):
                c_end = min(c_start + chunk_size, B)
                chunk_n = c_end - c_start
                weight = chunk_n / B
                obs_c = batch.obs[c_start:c_end]
                act_c = batch.actions[c_start:c_end]
                old_logp_c = batch.log_probs[c_start:c_end]
                adv_c = batch.advantages[c_start:c_end]
                ret_c = batch.returns[c_start:c_end]
                legal_c = batch.legal_masks[c_start:c_end]
                hist_c = batch.action_history[c_start:c_end]

                new_logp, entropy, value = self.model.evaluate_actions(
                    obs_c, act_c, legal_c, hist_c,
                )
                ratio = (new_logp - old_logp_c).exp()
                surr1 = ratio * adv_c
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv_c
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(value, ret_c)
                ent = entropy.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent
                (loss * weight).backward()

                with torch.no_grad():
                    approx_kl = (old_logp_c - new_logp).mean()
                acc["pl"] += float(policy_loss.item()) * weight
                acc["vl"] += float(value_loss.item()) * weight
                acc["ent"] += float(ent.item()) * weight
                acc["kl"] += float(approx_kl.item()) * weight

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
            self.optimizer.step()

            sums["policy_loss"] += acc["pl"]
            sums["value_loss"] += acc["vl"]
            sums["entropy"] += acc["ent"]
            sums["approx_kl"] += acc["kl"]
            sums["n"] += 1

        n = max(sums["n"], 1)
        return dict(
            policy_loss=sums["policy_loss"] / n,
            value_loss=sums["value_loss"] / n,
            entropy=sums["entropy"] / n,
            approx_kl=sums["approx_kl"] / n,
        )

    # -----------------------------------------------------------------
    # Periodic baseline eval
    # -----------------------------------------------------------------

    def eval_match(self, baseline_name: str, num_games: int = 128):
        # Local import to avoid pulling evaluation deps at module import time.
        from evaluation import run_match

        was_training = self.model.training
        self.model.eval()
        try:
            r = run_match(
                self.model,
                baseline_name=baseline_name,
                num_games=num_games,
                device=self.env_device,
                model_device=self.device,
                seed=self.cfg.seed + 17,
                rotate_seats=True,
            )
        finally:
            if was_training:
                self.model.train()
        return r

    # -----------------------------------------------------------------
    # Top-level training loop
    # -----------------------------------------------------------------

    def train(
        self,
        log_fn: Optional[Callable[[IterationStats], None]] = None,
        eval_fn: Optional[Callable[[int, "PPOTrainer"], None]] = None,
    ) -> list[IterationStats]:
        history: list[IterationStats] = []
        for it in range(self.cfg.total_iterations):
            t0 = time.perf_counter()
            batch, info = self.collect_rollout()
            t1 = time.perf_counter()
            losses = self.ppo_update(batch)
            t2 = time.perf_counter()
            stats = IterationStats(
                iteration=it,
                rollout_seconds=t1 - t0,
                train_seconds=t2 - t1,
                n_transitions=len(batch),
                n_terminations=info["n_terminations"],
                hu_rate=info["hu_rate"],
                avg_winner_fan=info["avg_winner_fan"],
                **losses,
            )
            history.append(stats)
            if log_fn is not None:
                log_fn(stats)
            if eval_fn is not None:
                eval_fn(it, self)
        return history
