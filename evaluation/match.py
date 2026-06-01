"""Match runner: model vs N-1 baseline opponents.

Each env runs ONE game; we stop counting an env after its first termination.
Per-env, the model controls a designated seat (`model_seat[i]` in 0..3),
baselines control the other 3.

The signature differs from v1 in one place: `model_device` lets the caller
keep the model on cuda while the env lives on cpu (madrona builds CPU-only
locally), or vice-versa. Tensors are moved across when needed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import torch

from env import MadronaVecEnv
from env.constants import NUM_PLAYERS

from .baseline import ModelBaseline, RandomBaseline


@dataclass
class MatchResult:
    n_games: int
    n_steps: int
    wall_seconds: float
    win_rate: float
    draw_rate: float
    loss_rate: float
    mean_score: float
    score_std: float
    mean_winning_fan: float
    by_seat_win_rate: dict


def _make_baseline(name: str, seed: int, device: torch.device):
    if name == "random":
        return RandomBaseline(seed=seed, device=device)
    if name.startswith("model:"):
        return ModelBaseline(name[len("model:"):], device=device)
    if name == "rule":
        from .baseline import RuleBaseline
        return RuleBaseline(seed=seed, device=device)
    raise ValueError(f"unknown baseline: {name}")


def run_match(
    model,
    baseline_name: str,
    *,
    num_games: int,
    device: str | torch.device = "cpu",
    model_device: Optional[str | torch.device] = None,
    seed: int = 0,
    rotate_seats: bool = True,
    max_steps: int = 4096,
) -> MatchResult:
    """Run `num_games` games. The model plays one seat per env; the rest play
    `baseline_name`. If `rotate_seats`, model_seat is distributed evenly
    across 0..3 to control for seat advantage.

    Args:
        device: env device (must be 'cpu' on local builds without CUDA-madrona).
        model_device: device the policy lives on. Defaults to `device`.
    """
    env_device = torch.device(device)
    mdl_device = torch.device(model_device) if model_device is not None else env_device
    model.eval()

    env = MadronaVecEnv(num_envs=num_games, device=env_device, seed=seed)
    snap = env.reset()
    baseline = _make_baseline(baseline_name, seed=seed + 1, device=env_device)

    if rotate_seats:
        model_seat = torch.arange(num_games, device=env_device, dtype=torch.long) % NUM_PLAYERS
    else:
        model_seat = torch.zeros(num_games, dtype=torch.long, device=env_device)

    finished = torch.zeros(num_games, dtype=torch.bool, device=env_device)
    final_win_reward = torch.zeros(num_games, dtype=torch.float32, device=env_device)
    final_score = torch.zeros(num_games, dtype=torch.float32, device=env_device)
    n_steps = 0
    t0 = time.perf_counter()

    while not finished.all() and n_steps < max_steps:
        n_steps += 1
        legal = snap["legal_mask"]
        actor = snap["actor"]
        history = snap["action_history"]

        # Model action — deterministic, on model_device.
        with torch.no_grad():
            obs_m = snap["observation"].to(mdl_device) if mdl_device != env_device else snap["observation"]
            legal_m = legal.to(mdl_device) if mdl_device != env_device else legal
            hist_m = history.to(mdl_device) if mdl_device != env_device else history
            model_action, _, _ = model.act(
                obs_m, legal_m, hist_m, deterministic=True,
            )
        if mdl_device != env_device:
            model_action = model_action.to(env_device)

        baseline_action = baseline.act(snap)

        is_model = actor.long() == model_seat
        action_idx = torch.where(is_model, model_action, baseline_action)

        snap = env.step(action_idx)

        done_now = snap["done"] & ~finished
        if done_now.any():
            wr = snap["win_reward"]
            sr = snap["score_reward"]
            arN = torch.arange(num_games, device=env_device)
            wr_my = wr[arN, model_seat]
            sr_my = sr[arN, model_seat]
            final_win_reward = torch.where(done_now, wr_my, final_win_reward)
            final_score = torch.where(done_now, sr_my, final_score)
            finished = finished | done_now

    wall_seconds = time.perf_counter() - t0

    n_finished = int(finished.sum().item())
    n_games_used = max(n_finished, 1)
    wins = (final_win_reward == 1) & finished
    draws = (final_win_reward == 0) & finished
    losses = (final_win_reward == -1) & finished
    win_rate = float(wins.sum().item()) / n_games_used
    draw_rate = float(draws.sum().item()) / n_games_used
    loss_rate = float(losses.sum().item()) / n_games_used
    score_used = final_score[finished]
    mean_score = float(score_used.mean().item()) if n_finished else 0.0
    score_std = float(score_used.std().item()) if n_finished else 0.0
    if wins.any():
        win_scores = final_score[wins]
        mean_winning_fan = float((win_scores - 24.0).clamp_min(8.0).mean().item())
    else:
        mean_winning_fan = 0.0

    by_seat_win_rate = {}
    for seat in range(NUM_PLAYERS):
        seat_mask = (model_seat == seat) & finished
        n_seat = int(seat_mask.sum().item())
        if n_seat:
            seat_wins = int(((final_win_reward == 1) & seat_mask).sum().item())
            by_seat_win_rate[seat] = seat_wins / n_seat
        else:
            by_seat_win_rate[seat] = 0.0

    return MatchResult(
        n_games=n_finished,
        n_steps=n_steps,
        wall_seconds=wall_seconds,
        win_rate=win_rate,
        draw_rate=draw_rate,
        loss_rate=loss_rate,
        mean_score=mean_score,
        score_std=score_std,
        mean_winning_fan=mean_winning_fan,
        by_seat_win_rate=by_seat_win_rate,
    )
