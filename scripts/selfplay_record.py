"""Self-play the cnn_lstm model (4 copies, deterministic argmax) and record a
full game log (牌谱) per game to JSONL, including per-decision info needed for
action-quality analysis.

Each game record:
{
  "game": int, "winner": int, "fan_total": int, "hu_type": str|None,
  "fan_breakdown": [[name, cnt], ...], "score_delta": [..4..], "n_steps": int,
  "draw": bool,
  "actions": [
     {"i": step, "actor": p, "phase": "DRAW"|..., "kind": "DISCARD"|...,
      "tile": t, "p_chosen": float, "top": [[idx,prob],..],
      "hand": [sorted tile ids actor held BEFORE the action],
      "legal_n": int}
     , ...
  ]
}

Usage:
  python3 scripts/selfplay_record.py --ckpt /tmp/best_rule.pt --games 2000 \
      --out /tmp/paipu.jsonl --max_steps 300
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from play_ui.ai import ModelInference, action_to_idx
from game.engine import MahjongEngine, Phase
from game.actions import Action, ActionKind


def act_label(a: Action) -> tuple[str, int]:
    """(kind, tile) compact label. tile = -1 if N/A; CHI encodes chi_mid."""
    k = a.kind
    if k == ActionKind.PASS: return ("PASS", -1)
    if k == ActionKind.HU: return ("HU", -1)
    if k == ActionKind.PENG: return ("PENG", a.tile)
    if k == ActionKind.CHI: return ("CHI", a.chi_mid)   # mid tile of the run
    if k == ActionKind.MING_GANG: return ("MGANG", a.tile)
    if k == ActionKind.AN_GANG: return ("AGANG", a.tile)
    if k == ActionKind.BU_GANG: return ("BGANG", a.tile)
    if k == ActionKind.DISCARD: return ("DISCARD", a.tile)
    return (str(k), -1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--out", default="/tmp/paipu.jsonl")
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--progress_every", type=int, default=200)
    args = ap.parse_args()

    ai = ModelInference(checkpoint=args.ckpt, model_key="cnn_lstm", device="cpu")
    assert ai.loaded, "model failed to load"

    out = open(args.out, "w", buffering=1)
    t0 = time.time()
    n_draw = 0
    wins_by_seat = [0, 0, 0, 0]
    fan_sum = 0
    fan_games = 0
    aborted = 0

    for g in range(args.games):
        random.seed(args.seed * 1_000_003 + g)
        np.random.seed(args.seed * 1_000_003 + g)
        eng = MahjongEngine(prevalent_wind=0, dealer=0)
        actions = []
        ok = True
        for step in range(args.max_steps):
            if eng.phase == Phase.DONE:
                break
            actor = eng.current_actor
            legal = eng.legal_actions()
            if not legal:
                ok = False
                break
            probs = ai.score(eng, actor)          # full NUM_ACTIONS prob vector
            idx_to_a = {action_to_idx(a): a for a in legal}
            legal_idxs = list(idx_to_a.keys())
            lp = np.array([probs[i] for i in legal_idxs], dtype=np.float64)
            if lp.sum() <= 0:
                chosen_idx = random.choice(legal_idxs)
            else:
                chosen_idx = legal_idxs[int(np.argmax(lp))]
            a = idx_to_a[chosen_idx]
            kind, tile = act_label(a)
            # top-3 legal alternatives by prob (for analysis)
            order = sorted(range(len(legal_idxs)), key=lambda j: -lp[j])[:3]
            top = [[int(legal_idxs[j]), round(float(lp[j]), 4)] for j in order]
            psum = float(lp.sum()) or 1.0
            actions.append({
                "i": step, "actor": actor, "phase": eng.phase.name,
                "kind": kind, "tile": tile,
                "p_chosen": round(float(probs[chosen_idx]) / psum, 4),
                "top": top, "legal_n": len(legal),
                "hand": sorted(eng.state.players[actor].hand_tiles()),
            })
            try:
                eng.step(a)
            except Exception:
                ok = False
                break
        if not ok:
            aborted += 1
            continue

        st = eng.state
        winner = st.winner
        draw = winner < 0
        if draw:
            n_draw += 1
        else:
            wins_by_seat[winner] += 1
            fan_sum += st.fan_total
            fan_games += 1
        rec = {
            "game": g, "winner": winner, "draw": draw,
            "fan_total": st.fan_total,
            "fan_breakdown": [[int(c), str(n)] for (c, n) in
                              (st.fan_breakdown or [])],
            "score_delta": list(st.score_delta),
            "n_steps": len(actions),
            "actions": actions,
        }
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if (g + 1) % args.progress_every == 0:
            el = time.time() - t0
            print(f"[{g+1}/{args.games}] {el:.0f}s rate={(g+1)/el:.1f}g/s "
                  f"draw={n_draw} aborted={aborted} "
                  f"avg_fan={(fan_sum/max(fan_games,1)):.1f}", flush=True)

    out.close()
    el = time.time() - t0
    print("\n=== summary ===")
    print(f"games={args.games}  draws={n_draw}  aborted={aborted}  "
          f"wins_by_seat={wins_by_seat}")
    print(f"avg_winner_fan={(fan_sum/max(fan_games,1)):.2f}  "
          f"hu_rate={fan_games/max(args.games-aborted,1):.3f}")
    print(f"wall={el:.0f}s  out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
