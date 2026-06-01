"""Print a compact training-progress summary for the overnight run.

Usage:
    python3 scripts/training_status.py
    python3 scripts/training_status.py --dir checkpoints/run_v3_token_overnight
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="checkpoints/run_v3_token_overnight")
    args = p.parse_args()
    d = Path(args.dir)

    train_log = d / "train_log.jsonl"
    eval_log = d / "eval_log.jsonl"
    stdout_log = d / "stdout.log"

    if not train_log.exists():
        print(f"no train_log at {train_log}")
        return 1

    train = [json.loads(line) for line in train_log.read_text().splitlines() if line.strip()]
    if not train:
        print("train log empty")
        return 0

    print(f"=== iters: {len(train)} ===")
    fields = ("iteration", "terms", "hu_rate", "avg_winner_fan",
              "policy_loss", "value_loss", "entropy", "approx_kl",
              "rollout_s", "train_s")
    hdr = "  ".join(f"{f:>10}" for f in fields)
    print(hdr)
    show_iters = [0, 1, 2, 4, 9, 19, 29, 49, 79, 99]
    last_idx = len(train) - 1
    if last_idx not in show_iters:
        show_iters.append(last_idx)
    for i in sorted(set(show_iters)):
        if i >= len(train):
            continue
        row = train[i]
        cells = []
        for f in fields:
            v = row.get(f)
            if isinstance(v, float):
                cells.append(f"{v:>10.3f}")
            elif v is not None:
                cells.append(f"{v:>10}")
            else:
                cells.append(f"{'-':>10}")
        print("  ".join(cells))

    # totals
    total_terms = sum(r.get("terms", 0) for r in train)
    total_hus = sum(r.get("terms", 0) * r.get("hu_rate", 0) for r in train)
    total_iter_time = sum(r.get("rollout_s", 0) + r.get("train_s", 0) for r in train)
    print(f"\ntotal terms: {total_terms}  total HU: {int(total_hus)}  "
          f"total iter wall: {total_iter_time:.0f}s "
          f"(~{total_iter_time/max(len(train),1):.1f}s/iter)")

    # Eval log
    if eval_log.exists() and eval_log.stat().st_size > 0:
        evals = [json.loads(line) for line in eval_log.read_text().splitlines() if line.strip()]
        print(f"\n=== evals: {len(evals)} ===")
        for e in evals:
            print(f"  it={e.get('iteration'):>4} vs {e.get('baseline'):>6} "
                  f"win={e.get('win_rate'):.3f} draw={e.get('draw_rate'):.3f} "
                  f"score={e.get('mean_score'):+.2f} fan={e.get('win_fan'):.1f} "
                  f"({e.get('n_games')} games)")

    # tail of stdout
    if stdout_log.exists():
        lines = stdout_log.read_text().splitlines()[-3:]
        print("\nstdout tail:")
        for line in lines:
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
