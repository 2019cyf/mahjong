"""PPO self-play training entry point for v3 (madrona env).

Usage:
    python3 scripts/train.py --device cpu --num_envs 256 --rollout_steps 256 \\
        --total_iterations 200 --checkpoint_dir checkpoints

Stats are logged to stdout and to JSON-lines files in `--checkpoint_dir`.

On the local box (no CUDA-madrona) keep --device cpu. The model lives on
the same device as the env by default; pass `--model_device cuda` to keep
inference on cuda while the env stays on cpu (uses extra host↔device copies
per rollout step but lets you exercise the cuda PPO update path).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import IterationStats, PPOConfig, PPOTrainer  # noqa: E402


def _stats_dict(s: IterationStats) -> dict:
    return {
        "iteration": s.iteration,
        "rollout_s": round(s.rollout_seconds, 3),
        "train_s": round(s.train_seconds, 3),
        "transitions": s.n_transitions,
        "terms": s.n_terminations,
        "hu_rate": round(s.hu_rate, 3),
        "avg_winner_fan": round(s.avg_winner_fan, 2),
        "policy_loss": round(s.policy_loss, 4),
        "value_loss": round(s.value_loss, 4),
        "entropy": round(s.entropy, 4),
        "approx_kl": round(s.approx_kl, 4),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="token",
                   help="MODEL_REGISTRY key: 'token' (v3 default, uses history) | 'hybrid' (legacy CNN+Transformer)")
    p.add_argument("--device", default="cpu",
                   help="env device. Local madrona is CPU-only; on the remote "
                        "box rebuild with CUDA_SUPPORT to use 'cuda'.")
    p.add_argument("--model_device", default=None,
                   help="policy device (defaults to --device). Set to 'cuda' to "
                        "keep model on gpu while env runs on cpu.")
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--rollout_steps", type=int, default=256)
    p.add_argument("--total_iterations", type=int, default=1_000_000_000)
    p.add_argument("--ppo_epochs", type=int, default=4)
    p.add_argument("--chunk_size", type=int, default=8192,
                   help="forward-pass chunk size for gradient accumulation. v3 PPO is "
                        "ALWAYS full-batch — chunking only bounds activation memory; "
                        "the optimizer step still uses the gradient computed over the "
                        "complete batch.")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae_lambda", type=float, default=0.995)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--entropy_coef", type=float, default=0.05)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--reward_channel", choices=["win_reward", "score_reward"],
                   default="score_reward")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint_dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--checkpoint_every", type=int, default=20)
    p.add_argument("--resume_from", default=None,
                   help="path to a .pt checkpoint to resume model+optimizer state")
    p.add_argument("--no_restore_optim", action="store_true",
                   help="when resuming, only load model weights (fresh AdamW state)")
    p.add_argument("--log_file", default=None)
    p.add_argument("--eval_every", type=int, default=0,
                   help="run vs random eval every N iterations; 0 disables")
    p.add_argument("--eval_games", type=int, default=300,
                   help="games per baseline per eval cycle")
    p.add_argument("--eval_baselines", default="random",
                   help="comma-separated baselines: 'random', 'rule', "
                        "'model:<ckpt>'. 'rule' is routed through eval_ckpt.py "
                        "/ evaluation.baseline.RuleBaseline (needs PyMahjongGB).")
    p.add_argument("--eval_log_file", default=None)
    args = p.parse_args()

    cfg = PPOConfig(
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_iterations=args.total_iterations,
        ppo_epochs=args.ppo_epochs,
        chunk_size=args.chunk_size,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        reward_channel=args.reward_channel,
        model=args.model,
        device=args.device,
        inference_device=args.model_device,
        seed=args.seed,
    )
    print(f"[init] config: {cfg}")
    trainer = PPOTrainer(cfg)
    print(f"[init] env device: {trainer.env_device}  model device: {trainer.device}")
    print(f"[init] model params: {sum(p.numel() for p in trainer.model.parameters()):,}")
    if args.resume_from:
        prev_it = trainer.load_checkpoint(args.resume_from, restore_optim=not args.no_restore_optim)
        print(f"[init] resumed from {args.resume_from} (saved iter={prev_it})")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file) if args.log_file else (ckpt_dir / "train_log.jsonl")
    log_f = log_path.open("a", buffering=1)
    eval_log_path = Path(args.eval_log_file) if args.eval_log_file else (ckpt_dir / "eval_log.jsonl")
    eval_log_f = eval_log_path.open("a", buffering=1) if args.eval_every > 0 else None
    eval_baselines = [b.strip() for b in args.eval_baselines.split(",") if b.strip()]

    started = time.time()

    def log_fn(s: IterationStats) -> None:
        d = _stats_dict(s)
        log_f.write(json.dumps(d) + "\n")
        elapsed = time.time() - started
        print(
            f"[it={s.iteration:04d}  t={elapsed:6.0f}s] "
            f"transitions={d['transitions']:>6}  terms={d['terms']:>4}  "
            f"hu_rate={d['hu_rate']:.3f}  fan={d['avg_winner_fan']:5.1f}  "
            f"pi_loss={d['policy_loss']:+.3f}  v_loss={d['value_loss']:.3f}  "
            f"H={d['entropy']:.3f}  kl={d['approx_kl']:+.4f}  "
            f"rollout={d['rollout_s']:.2f}s  train={d['train_s']:.2f}s"
        )
        if (s.iteration + 1) % args.checkpoint_every == 0:
            ckpt = ckpt_dir / f"policy_it{s.iteration+1:05d}.pt"
            torch.save(
                {
                    "iteration": s.iteration + 1,
                    "model_state": trainer.model.state_dict(),
                    "optim_state": trainer.optimizer.state_dict(),
                    "cfg": cfg.__dict__,
                },
                ckpt,
            )
            print(f"[ckpt] saved {ckpt}")

    # Async eval state. Eval is launched as a subprocess so training doesn't
    # block on the slow rule baseline (1000 games × ~3s/game ≈ 50 min).
    import os
    import shutil
    import subprocess
    pending = {"proc": None, "out_path": None, "iter": -1}

    # --- best-checkpoint tracking ---------------------------------------
    # When an eval produces a new highest mean_score for a baseline, copy that
    # iteration's checkpoint to best/best_<baseline>.pt (overwriting). Peaks are
    # persisted to best/best_meta.json so restarts don't regress.
    best_dir = ckpt_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_meta_path = best_dir / "best_meta.json"
    if best_meta_path.exists():
        try:
            best_scores = json.loads(best_meta_path.read_text())
        except Exception:
            best_scores = {}
    else:
        best_scores = {}

    def _maybe_save_best(row: dict) -> None:
        try:
            baseline = row["baseline"]
            score = float(row["mean_score"])
            it = int(row["iteration"])
        except (KeyError, TypeError, ValueError):
            return
        prev = best_scores.get(baseline, {}).get("score")
        if prev is not None and score <= prev:
            return
        src = ckpt_dir / f"policy_it{it:05d}.pt"
        if not src.exists():
            print(f"[best] new best vs {baseline} ({score:+.2f} @ it{it:05d}) "
                  f"but {src.name} missing — skipped")
            return
        dst = best_dir / f"best_{baseline}.pt"
        shutil.copyfile(src, dst)
        best_scores[baseline] = {"score": score, "iteration": it,
                                 "win_rate": row.get("win_rate"),
                                 "win_fan": row.get("win_fan")}
        try:
            best_meta_path.write_text(json.dumps(best_scores, indent=2))
        except Exception:
            pass
        print(f"[best] NEW BEST vs {baseline}: {score:+.2f} "
              f"(prev {prev if prev is not None else float('-inf'):+.2f}) "
              f"@ it{it:05d} -> {dst.name}")

    def _reap_pending() -> None:
        """If the async eval subprocess finished, copy its results into
        eval_log.jsonl and clear the pending slot."""
        p = pending["proc"]
        if p is None:
            return
        rc = p.poll()
        if rc is None:
            return  # still running
        out = Path(pending["out_path"])
        if out.exists() and eval_log_f is not None:
            with out.open() as f:
                for line in f:
                    line = line.strip()
                    if line:
                        eval_log_f.write(line + "\n")
                        try:
                            row = json.loads(line)
                            print(
                                f"[eval it={row['iteration']:04d}  vs {row['baseline']:6s}] "
                                f"win={row['win_rate']:.3f}  draw={row['draw_rate']:.3f}  "
                                f"loss={row['loss_rate']:.3f}  score={row['mean_score']:+5.1f}  "
                                f"fan={row['win_fan']:.1f}  ({row['n_games']}g, {row['wall_s']:.0f}s)"
                            )
                            _maybe_save_best(row)
                        except Exception:
                            pass
            out.unlink()
        else:
            print(f"[eval] subprocess exit={rc} but no output at {out}")
        pending["proc"] = None
        pending["out_path"] = None
        pending["iter"] = -1

    async_ckpt = ckpt_dir / "policy_async_eval.pt"

    def eval_fn(it_idx: int, tr) -> None:
        _reap_pending()
        if args.eval_every <= 0 or (it_idx + 1) % args.eval_every != 0:
            return
        if pending["proc"] is not None:
            print(f"[eval it={it_idx+1:04d}] previous eval (iter {pending['iter']}) "
                  f"still running, skipping launch")
            return
        # Snapshot model state to a fixed path the subprocess can load.
        torch.save({
            "iteration": it_idx + 1,
            "model_state": tr.model.state_dict(),
            "cfg": cfg.__dict__,
        }, async_ckpt)
        # Spawn subprocess. Env: CPU env (fast enough for eval); model on CPU
        # too so we don't fight the trainer for CUDA memory.
        out_path = ckpt_dir / f"eval_async_iter{it_idx+1:05d}.jsonl"
        out_path.unlink(missing_ok=True)
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts" / "eval_ckpt.py"),
            "--ckpt", str(async_ckpt),
            "--baselines", args.eval_baselines,
            "--num_games", str(args.eval_games),
            "--device", "cpu",
            "--model_device", "cpu",
            "--iteration", str(it_idx + 1),
            "--output_jsonl", str(out_path),
        ]
        # Inherit env so LD_LIBRARY_PATH / PYTHONPATH carry over.
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
        )
        pending["proc"] = proc
        pending["out_path"] = str(out_path)
        pending["iter"] = it_idx + 1
        print(f"[eval it={it_idx+1:04d}] launched async eval subprocess pid={proc.pid}, "
              f"baselines={args.eval_baselines}, games={args.eval_games}")

    try:
        trainer.train(log_fn=log_fn, eval_fn=eval_fn)
    finally:
        # Reap pending async eval before exit.
        _reap_pending()
        if pending["proc"] is not None:
            print(f"[eval] terminating in-flight subprocess pid={pending['proc'].pid}")
            pending["proc"].terminate()
        log_f.close()
        if eval_log_f is not None:
            eval_log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
