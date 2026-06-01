"""Analyze self-play 牌谱.

Part A (cheap, all games from JSONL): outcomes, action-type distribution,
claim rates, decision confidence, fan composition.

Part B (replay a subset with the model + RegularShanten): per-DISCARD efficiency
(did the model pick a shanten-minimising discard?), reliable missed-HU
detection, and worst-example collection for hand-by-hand review.

Usage:
  python3 scripts/analyze_paipu.py --paipu /tmp/paipu.jsonl --ckpt /tmp/best_rule.pt \
      --replay_games 300
"""
from __future__ import annotations
import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from MahjongGB import RegularShanten
from play_ui.ai import ModelInference, action_to_idx
from game.engine import MahjongEngine, Phase
from game.actions import Action, ActionKind
from game.tiles import to_code, to_codes


# ---------- Part A: aggregate from JSONL ----------
def part_a(paipu_path: str) -> None:
    recs = [json.loads(l) for l in open(paipu_path)]
    n = len(recs)
    draws = sum(r["draw"] for r in recs)
    hus = [r for r in recs if not r["draw"]]
    fans = [r["fan_total"] for r in hus]
    seat_wins = Counter(r["winner"] for r in hus)

    kind_cnt = Counter()
    conf_by_kind = defaultdict(list)
    claim_decisions = Counter()      # in CLAIM phase, what did actor do
    fan_name_cnt = Counter()
    fan_name_pts = Counter()
    for r in recs:
        for a in r["actions"]:
            kind_cnt[a["kind"]] += 1
            conf_by_kind[a["kind"]].append(a["p_chosen"])
            if a["phase"] == "CLAIM":
                claim_decisions[a["kind"]] += 1
        for c, name in r["fan_breakdown"]:
            fan_name_cnt[name] += 1
            fan_name_pts[name] += c

    print("=" * 60)
    print(f"PART A — aggregate over {n} games")
    print("=" * 60)
    print(f"hu_rate={len(hus)/n:.3f}  draw_rate={draws/n:.3f}")
    if fans:
        fa = np.array(fans)
        print(f"winner_fan: mean={fa.mean():.2f} median={np.median(fa):.0f} "
              f"min={fa.min()} max={fa.max()} std={fa.std():.1f}")
        # fan distribution buckets
        buckets = [(8,8),(9,12),(13,24),(25,48),(49,10_000)]
        for lo,hi in buckets:
            c = int(((fa>=lo)&(fa<=hi)).sum())
            lab = f"{lo}" if lo==hi else (f"{lo}-{hi}" if hi<10_000 else f"{lo}+")
            print(f"   fan {lab:>6}: {c:5d} ({100*c/len(fa):4.1f}%)")
    print(f"seat win balance: {[seat_wins.get(s,0) for s in range(4)]}")
    print(f"\naction-type counts (total {sum(kind_cnt.values())}):")
    for k, c in kind_cnt.most_common():
        mp = np.mean(conf_by_kind[k])
        print(f"   {k:8s}: {c:7d} ({100*c/sum(kind_cnt.values()):4.1f}%)  "
              f"avg p_chosen={mp:.3f}")
    tot_claim = sum(claim_decisions.values())
    if tot_claim:
        print(f"\nCLAIM-phase decisions (total {tot_claim}):")
        for k, c in claim_decisions.most_common():
            print(f"   {k:8s}: {c:7d} ({100*c/tot_claim:4.1f}%)")
    print(f"\ntop fan types (by frequency, over {len(hus)} wins):")
    for name, c in fan_name_cnt.most_common(12):
        print(f"   {name:12s} x{c:5d}  (avg pts {fan_name_pts[name]/c:.1f})")


# ---------- Part B: replay subset with shanten diagnostics ----------
def standing_shanten(counts, pack_n) -> int:
    """RegularShanten of a standing-tile multiset (len == 13 - 3*pack_n)."""
    codes = []
    for t in range(34):
        codes.extend([to_code(t)] * counts[t])
    if len(codes) + 3 * pack_n != 13:
        return 99
    try:
        sh, _ = RegularShanten(codes)
        return sh
    except Exception:
        return 99


def part_b(ckpt: str, n_games: int, seed: int) -> None:
    ai = ModelInference(checkpoint=ckpt, model_key="cnn_lstm", device="cpu")
    disc_total = 0
    disc_ineff = 0           # chose discard with worse shanten than best legal discard
    ineff_delta = Counter()  # how much worse (shanten units)
    missed_hu = 0
    hu_legal_total = 0
    claim_peng_chi = 0       # took peng/chi
    claim_pass_when_could = 0
    worst = []               # (delta, game, step, info) for deep-dive

    for g in range(n_games):
        random.seed(seed * 1_000_003 + g)
        np.random.seed(seed * 1_000_003 + g)
        eng = MahjongEngine(prevalent_wind=0, dealer=0)
        for step in range(300):
            if eng.phase == Phase.DONE:
                break
            actor = eng.current_actor
            legal = eng.legal_actions()
            if not legal:
                break
            probs = ai.score(eng, actor)
            idx_to_a = {action_to_idx(a): a for a in legal}
            legal_idxs = list(idx_to_a.keys())
            lp = np.array([probs[i] for i in legal_idxs])
            chosen_idx = legal_idxs[int(np.argmax(lp))] if lp.sum() > 0 else random.choice(legal_idxs)
            a = idx_to_a[chosen_idx]

            # --- missed HU ---
            hu_legal = any(x.kind == ActionKind.HU for x in legal)
            if hu_legal:
                hu_legal_total += 1
                if a.kind != ActionKind.HU:
                    missed_hu += 1

            # --- claim behaviour ---
            if eng.phase == Phase.CLAIM:
                if a.kind in (ActionKind.PENG, ActionKind.CHI, ActionKind.MING_GANG):
                    claim_peng_chi += 1
                elif a.kind == ActionKind.PASS and any(
                        x.kind in (ActionKind.PENG, ActionKind.CHI, ActionKind.MING_GANG)
                        for x in legal):
                    claim_pass_when_could += 1

            # --- discard efficiency (DRAW / MELD_DISCARD self-discard) ---
            if a.kind == ActionKind.DISCARD and eng.phase in (Phase.DRAW, Phase.MELD_DISCARD):
                ps = eng.state.players[actor]
                pack_n = len(ps.melds)
                counts = list(ps.hand_counts)
                disc_tiles = [x.tile for x in legal if x.kind == ActionKind.DISCARD]
                sh_of = {}
                for t in set(disc_tiles):
                    if counts[t] <= 0:
                        continue
                    counts[t] -= 1
                    sh_of[t] = standing_shanten(counts, pack_n)
                    counts[t] += 1
                if sh_of:
                    best = min(sh_of.values())
                    chosen_sh = sh_of.get(a.tile, 99)
                    disc_total += 1
                    d = chosen_sh - best
                    if d > 0:
                        disc_ineff += 1
                        ineff_delta[d] += 1
                        if len(worst) < 40 or d > worst[-1][0]:
                            worst.append((d, g, step, actor, a.tile, best, chosen_sh,
                                          sorted(ps.hand_tiles())))
                            worst.sort(key=lambda z: -z[0])
                            worst[:] = worst[:40]
            try:
                eng.step(a)
            except Exception:
                break

    print("\n" + "=" * 60)
    print(f"PART B — replay {n_games} games, shanten diagnostics")
    print("=" * 60)
    print(f"HU legal occurrences: {hu_legal_total}   missed_HU: {missed_hu} "
          f"({100*missed_hu/max(hu_legal_total,1):.2f}%)")
    print(f"claim took peng/chi/mgang: {claim_peng_chi}   "
          f"passed when could claim: {claim_pass_when_could}")
    print(f"\ndiscard decisions analysed: {disc_total}")
    print(f"shanten-inefficient discards: {disc_ineff} "
          f"({100*disc_ineff/max(disc_total,1):.2f}%)")
    print("   (chose a discard that leaves higher shanten than the best legal discard;")
    print("    RegularShanten only — does not credit 7-pairs/knitted forms)")
    for d in sorted(ineff_delta):
        print(f"   +{d} shanten worse: {ineff_delta[d]}")
    print(f"\nworst {min(10,len(worst))} inefficient discards (for review):")
    for (d, g, step, actor, tile, best, cho, hand) in worst[:10]:
        print(f"   g{g} s{step} seat{actor}: discarded {to_code(tile)} "
              f"(best_sh={best} chosen_sh={cho}, +{d})  hand={[to_code(t) for t in hand]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paipu", default="/tmp/paipu.jsonl")
    ap.add_argument("--ckpt", default="/tmp/best_rule.pt")
    ap.add_argument("--replay_games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_b", action="store_true")
    args = ap.parse_args()
    part_a(args.paipu)
    if not args.skip_b:
        part_b(args.ckpt, args.replay_games, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
