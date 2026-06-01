"""Eval a checkpoint against one or more baselines.

Used as a standalone script (interactive eval) and as the subprocess target
launched asynchronously by train.py's eval_fn — see scripts/train.py.

Usage:
    python3 scripts/eval_ckpt.py --ckpt checkpoints/.../policy_it00050.pt
    python3 scripts/eval_ckpt.py --ckpt latest \
        --baselines random,rule --num_games 1000 \
        --output_jsonl checkpoints/.../eval_log.jsonl --iteration 50
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.constants import NUM_ACTIONS  # noqa: E402
from evaluation import run_match  # noqa: E402
from model import MODEL_REGISTRY  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", help="checkpoint path; if 'latest' picks newest in --checkpoint_dir")
    p.add_argument("--checkpoint_dir", default=str(ROOT / "checkpoints" / "run_v3_token_overnight"))
    p.add_argument("--model_name", default="token")
    p.add_argument("--num_games", type=int, default=256,
                   help="games per baseline")
    p.add_argument("--baselines", default="random",
                   help="comma-separated list, e.g. 'random,rule'")
    p.add_argument("--device", default="cpu",
                   help="env device for eval")
    p.add_argument("--model_device", default=None,
                   help="policy device (defaults to --device)")
    p.add_argument("--max_steps", type=int, default=4096)
    p.add_argument("--iteration", type=int, default=-1,
                   help="iteration number to record in JSONL row")
    p.add_argument("--output_jsonl", default=None,
                   help="append one JSONL row per baseline to this file")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ckpt_path = args.ckpt
    if ckpt_path is None or ckpt_path == "latest":
        ckpts = sorted(glob.glob(f"{args.checkpoint_dir}/policy_it*.pt"))
        if not ckpts:
            print(f"no checkpoints in {args.checkpoint_dir}", flush=True)
            return 1
        ckpt_path = ckpts[-1]
    print(f"loading {ckpt_path}", flush=True)

    device = torch.device(args.device)
    mdl_device = torch.device(args.model_device) if args.model_device else device
    state = torch.load(ckpt_path, map_location=mdl_device, weights_only=False)
    if isinstance(state, dict) and "model_state" in state:
        cfg = state.get("cfg", {}) or {}
        model_name = cfg.get("model", args.model_name)
        sd = state["model_state"]
        iteration = state.get("iteration", args.iteration)
    else:
        sd = state
        model_name = args.model_name
        iteration = args.iteration
    model = MODEL_REGISTRY[model_name](num_actions=NUM_ACTIONS).to(mdl_device)
    model.load_state_dict(sd)
    model.eval()
    print(f"  model: {model_name}  iteration: {iteration}  "
          f"params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    out_f = open(args.output_jsonl, "a", buffering=1) if args.output_jsonl else None
    baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]
    for bl in baselines:
        t0 = time.perf_counter()
        r = run_match(
            model, baseline_name=bl,
            num_games=args.num_games, device=args.device,
            model_device=args.model_device,
            seed=args.seed, max_steps=args.max_steps,
        )
        wall_s = time.perf_counter() - t0
        row = {
            "iteration": int(iteration) if iteration != -1 else -1,
            "baseline": bl,
            "n_games": r.n_games,
            "win_rate": round(r.win_rate, 3),
            "draw_rate": round(r.draw_rate, 3),
            "loss_rate": round(r.loss_rate, 3),
            "mean_score": round(r.mean_score, 2),
            "win_fan": round(r.mean_winning_fan, 2),
            "wall_s": round(wall_s, 1),
        }
        print(f"  vs {bl:6s} ({r.n_games}g, {wall_s:.0f}s): "
              f"win={row['win_rate']:.3f}  draw={row['draw_rate']:.3f}  "
              f"loss={row['loss_rate']:.3f}  score={row['mean_score']:+.2f}  "
              f"fan={row['win_fan']:.1f}", flush=True)
        if out_f is not None:
            out_f.write(json.dumps(row) + "\n")
    if out_f is not None:
        out_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
