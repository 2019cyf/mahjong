"""Per-session game state for the play UI."""
from __future__ import annotations

import random
import threading
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from game import Action, ActionKind, MahjongEngine, NUM_PLAYERS, to_code
from game.engine import Phase
from game.tiles import NUM_TILE_TYPES

from .ai import ModelInference, action_to_idx


_DIGITS_ZH = "一二三四五六七八九"


def hu_fan_preview(engine, actor: int):
    """If the actor can declare HU at the current state, return
    (fan_total, [(name, fan), ...]). Otherwise return None.

    Reuses the engine's private breakdown helpers so this matches exactly
    what the engine would award on a real HU.
    """
    from game.fan import fan_total as _fan_total, fan_breakdown as _fb
    state = engine.state
    if state.terminal:
        return None
    bd = None
    if engine.phase == Phase.DRAW:
        bd = engine._hu_breakdown_for_zimo(actor)
    elif engine.phase == Phase.CLAIM:
        if state.last_discard < 0:
            return None
        bd = engine._hu_breakdown_for_ron(actor, int(state.last_discard))
    elif engine.phase == Phase.QGH_POLL:
        ps = state.players[actor]
        tile = int(state.pending_bu_gang_tile)
        if tile < 0:
            return None
        bd = _fb(
            ps.melds, ps.hand_tiles(), tile,
            is_self_drawn=False,
            is_4th_tile=(state.shown_tile_counts[tile] == 3),
            is_about_kong=True,
            is_wall_last=(state.next_wall_size(state.pending_bu_gang_player) == 0),
            seat_wind=(actor - state.dealer) % NUM_PLAYERS,
            prevalent_wind=state.prevalent_wind,
            flower_count=ps.flower_count,
        )
    if bd is None:
        return None
    return _fan_total(bd), [(name, int(fan)) for fan, name in bd]


def visible_fan_from_melds(melds, hand_counts, seat_wind: int, prevalent_wind: int):
    """Fan that is already LOCKED IN from a player's existing melds AND any
    concealed triplets of yakuhai tiles in their hand — things that will end
    up in the breakdown regardless of how the hand completes.

    Returns (total_fan, [(name, fan)...]).

    Conservative — only counts yaku that the melds/concealed-刻 alone guarantee:
      * peng of dragons (中/發/白)              2 fan each
      * peng of prevalent wind                  2 fan
      * peng of seat wind                       2 fan
      * concealed triplet (≥3 in hand) of any of the above — same fan
      * AN_GANG (concealed kong)                2 fan
      * MING/BU GANG (extra over peng)          1 fan
    """
    from game.actions import MeldKind
    total = 0
    bd = []
    dragon_name = ["箭刻(中)", "箭刻(發)", "箭刻(白)"]

    def add_yakuhai_for_tile(tile_id, tag=""):
        nonlocal total
        if 31 <= tile_id <= 33:
            total += 2; bd.append((dragon_name[tile_id - 31] + tag, 2))
        elif tile_id == 27 + prevalent_wind:
            total += 2; bd.append(("圈风刻" + tag, 2))
        elif tile_id == 27 + seat_wind:
            total += 2; bd.append(("门风刻" + tag, 2))

    # 1) Locked-in fan from already-melded sets
    for m in melds:
        t = int(m.tile)
        if m.kind == MeldKind.PENG:
            add_yakuhai_for_tile(t)
        elif m.kind == MeldKind.GANG:
            if m.concealed:
                total += 2; bd.append(("暗杠", 2))
            else:
                total += 1; bd.append(("明杠", 1))
            add_yakuhai_for_tile(t)

    # 2) Concealed triplets in hand (≥3 of a yakuhai tile in your remaining hand).
    #    These will count as 暗刻 once you win, regardless of which extra tile is the 将.
    for t in range(34):
        if hand_counts[t] >= 3:
            add_yakuhai_for_tile(t, "·暗")

    return total, bd


def fan_estimate(engine, actor: int):
    """Always returns something:
    - {"kind": "winnable", "fan": N, "breakdown": [...]} if currently can HU
    - {"kind": "tenpai",   "fan": N, "breakdown": [...]} if one swap from winning
    - {"kind": "shanten",  "shanten": N}                  otherwise

    For a 14-tile hand the tenpai search examines every (discard, win-tile)
    pair (up to 14*34 = 476 fan_breakdown calls, gated by shanten≤0). For a
    13-tile hand it just iterates the 34 candidate win tiles.
    """
    from game.fan import fan_breakdown as _fb, shanten as _sh, fan_total as _fan_total
    state = engine.state
    if state.terminal:
        return None
    me = state.players[actor]
    seat_wind = (actor - state.dealer) % NUM_PLAYERS
    pw = state.prevalent_wind

    # Fan already locked in from melds + concealed yakuhai 刻 in hand.
    vis_total, vis_bd = visible_fan_from_melds(me.melds, me.hand_counts, seat_wind, pw)

    # 1. Already winnable?
    cur = hu_fan_preview(engine, actor)
    if cur is not None:
        return {"kind": "winnable", "fan": cur[0], "breakdown": cur[1],
                "visible_fan": vis_total, "visible_breakdown": vis_bd}

    hand = me.hand_tiles()
    best_total = 0
    best_bd = None

    def _try(base, tile, self_drawn):
        nonlocal best_total, best_bd
        bd = _fb(
            me.melds, base, tile,
            is_self_drawn=self_drawn, is_4th_tile=False,
            is_about_kong=False, is_wall_last=False,
            seat_wind=seat_wind, prevalent_wind=pw, flower_count=me.flower_count,
        )
        if bd:
            t = _fan_total(bd)
            if t > best_total:
                best_total = t
                best_bd = bd

    # Compute shanten upfront — needed for gating the deeper search.
    shanten_hand = hand
    if len(hand) == 14 and state.last_drawn_tile >= 0:
        shanten_hand = hand.copy()
        try:
            shanten_hand.remove(int(state.last_drawn_tile))
        except ValueError:
            pass
    try:
        sh = int(_sh(me.melds, shanten_hand))
    except Exception:
        sh = None

    if len(hand) == 13:
        for tile in range(NUM_TILE_TYPES):
            _try(hand, tile, self_drawn=False)
    elif len(hand) == 14:
        # First pass: tenpai (shanten(H-X) == 0 for some X) — fast, ~14 calls.
        for i in range(len(hand)):
            base = hand[:i] + hand[i + 1:]
            if _sh(me.melds, base) > 0:
                continue
            for tile in range(NUM_TILE_TYPES):
                _try(base, tile, self_drawn=True)
        # Light 1-swap search: only when shanten == 1. For higher shanten the
        # search is fundamentally pointless (too many candidates, results too
        # speculative). We just show shanten distance.
        if best_bd is None and sh == 1:
            seen_bases = set()
            for i in range(len(hand)):
                base13 = hand[:i] + hand[i + 1:]
                for swap_in in range(NUM_TILE_TYPES):
                    new14 = base13 + [swap_in]
                    for j in range(len(new14)):
                        base2 = new14[:j] + new14[j + 1:]
                        key = tuple(sorted(base2))
                        if key in seen_bases:
                            continue
                        seen_bases.add(key)
                        if _sh(me.melds, base2) > 0:
                            continue
                        for win in range(NUM_TILE_TYPES):
                            _try(base2, win, self_drawn=True)

    if best_bd is not None:
        kind = "tenpai" if (sh is None or sh == 0) else "shanten"
        return {
            "kind": kind,
            "fan": best_total,
            "shanten": int(sh) if sh else 0,
            "breakdown": [(name, int(fan)) for fan, name in best_bd],
            "visible_fan": vis_total,
            "visible_breakdown": vis_bd,
        }

    if sh == 0:
        return {"kind": "tenpai_short",
                "visible_fan": vis_total, "visible_breakdown": vis_bd}

    if sh is None:
        return None
    return {"kind": "shanten", "shanten": sh,
            "visible_fan": vis_total, "visible_breakdown": vis_bd}


def tile_zh(tile_id: int) -> str:
    """Return the human-friendly Chinese name for a tile id (e.g. 18 -> '1筒')."""
    if tile_id < 0:
        return "?"
    if tile_id < 9:
        return f"{tile_id + 1}万"
    if tile_id < 18:
        return f"{tile_id - 8}条"
    if tile_id < 27:
        return f"{tile_id - 17}筒"
    # winds: 27=东 28=南 29=西 30=北
    if tile_id < 31:
        return ["东", "南", "西", "北"][tile_id - 27]
    # dragons: 31=中 32=發 33=白
    return ["中", "發", "白"][tile_id - 31]


def _action_label(a: Action) -> str:
    """Compact Chinese label, e.g. '打 5万' / '吃 6条 (4-5-6条)' / '碰 1筒'."""
    k = a.kind
    if k == ActionKind.PASS:
        return "过"
    if k == ActionKind.HU:
        return "胡牌！"
    if k == ActionKind.PENG:
        return f"碰 {tile_zh(a.tile)}"
    if k == ActionKind.CHI:
        # build the sequence around chi_mid
        m = a.chi_mid
        seq = f"{tile_zh(m - 1)}-{tile_zh(m)}-{tile_zh(m + 1)}"
        return f"吃 {tile_zh(a.tile)}（用{seq}）"
    if k == ActionKind.MING_GANG:
        return f"明杠 {tile_zh(a.tile)}"
    if k == ActionKind.AN_GANG:
        return f"暗杠 {tile_zh(a.tile)}"
    if k == ActionKind.BU_GANG:
        return f"补杠 {tile_zh(a.tile)}"
    if k == ActionKind.DISCARD:
        return f"打 {tile_zh(a.tile)}"
    return repr(a)


@dataclass
class HistoryEvent:
    seat: int
    label: str
    is_human: bool
    game_idx: int
    kind: str = "action"              # "action" | "draw" — frontend can mask draws
    tile: int = -1                    # for draw events: the tile drawn


@dataclass
class GameResult:
    winner: int                       # -1 = draw
    hu_kind: str
    fan_total: int
    fan_breakdown: list
    score_delta: List[int]
    win_reward: List[int]


@dataclass
class Session:
    sid: str
    name: str
    human_seat: int
    seed: int                         # base seed, advanced per game
    owner: str = ""                   # username that owns this session
    engine: MahjongEngine = field(init=False)
    game_idx: int = 0                 # how many games started (0 = first in progress)
    current_dealer: int = 0           # rotates each new game
    started: bool = False             # False after deal until user clicks "开始本局"
    history: List[HistoryEvent] = field(default_factory=list)
    cumulative_score: List[int] = field(default_factory=lambda: [0] * NUM_PLAYERS)
    wins: List[int] = field(default_factory=lambda: [0] * NUM_PLAYERS)
    losses: List[int] = field(default_factory=lambda: [0] * NUM_PLAYERS)
    draws: int = 0
    last_result: Optional[GameResult] = None
    lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self) -> None:
        # Pick a random initial dealer derived from the session seed so the
        # human isn't always P0/dealer at session creation. Reproducible per
        # seed.
        self.current_dealer = random.Random(self.seed).randint(0, NUM_PLAYERS - 1)
        self.engine = MahjongEngine(seed=self.seed, dealer=self.current_dealer)
        self.game_idx = 1
        self.started = False
        self._log_initial_draw()

    def start(self) -> None:
        """User clicked '开始本局' — flip the gate and burn any forced PASSes
        that may appear before the first real decision."""
        self.started = True
        self.burn_forced_passes()

    def _log_initial_draw(self) -> None:
        tile = int(self.engine.state.last_drawn_tile)
        if tile < 0:
            return
        seat = self.engine.current_actor
        self.history.append(HistoryEvent(
            seat=seat,
            label=f"摸 {tile_zh(tile)}（开局）",
            is_human=(seat == self.human_seat),
            game_idx=self.game_idx,
            kind="draw",
            tile=tile,
        ))

    # -- internal --

    def _record_terminal(self) -> None:
        s = self.engine.state
        winner = s.winner
        score = list(s.score_delta)
        wr = list(s.win_reward)
        for i in range(NUM_PLAYERS):
            self.cumulative_score[i] += score[i]
            if wr[i] == 1:
                self.wins[i] += 1
            elif wr[i] == -1:
                self.losses[i] += 1
        if winner < 0:
            self.draws += 1
        self.last_result = GameResult(
            winner=winner,
            hu_kind=s.hu_kind,
            fan_total=s.fan_total,
            fan_breakdown=list(s.fan_breakdown),
            score_delta=score,
            win_reward=wr,
        )

    def apply_action(self, action: Action, *, silent: bool = False) -> None:
        """Apply one action.

        If `silent`, the action itself is NOT logged to history (used for
        forced-PASS situations where there's no real decision to make). The
        engine's induced draw events are still logged unconditionally.
        """
        actor = self.engine.current_actor
        prev_drawn = self.engine.state.last_drawn_tile
        legal = self.engine.legal_actions()
        if action not in legal:
            raise ValueError(f"illegal action {action}; legal={legal}")
        self.engine.step(action)
        if not silent:
            self.history.append(HistoryEvent(
                seat=actor,
                label=_action_label(action),
                is_human=(actor == self.human_seat),
                game_idx=self.game_idx,
            ))
        # The engine may auto-draw for the next player after this step. Log it.
        if (not self.engine.state.terminal
                and self.engine.phase == Phase.DRAW
                and self.engine.state.last_drawn_tile >= 0
                and (self.engine.state.last_drawn_tile != prev_drawn
                     or self.engine.current_actor != actor)):
            drawer = self.engine.current_actor
            tile = int(self.engine.state.last_drawn_tile)
            is_kong_repl = self.engine.state.last_action_was_kong
            verb = "杠后摸" if is_kong_repl else "摸"
            self.history.append(HistoryEvent(
                seat=drawer,
                label=f"{verb} {tile_zh(tile)}",
                is_human=(drawer == self.human_seat),
                game_idx=self.game_idx,
                kind="draw",
                tile=tile,
            ))
        if self.engine.state.terminal:
            self._record_terminal()

    def burn_forced_passes(self, max_steps: int = 200) -> int:
        """Advance silently through every seat whose only legal action is PASS.

        Stops as soon as the current actor has a real decision (>1 legal
        option) or the game is terminal. Skipped PASSes are NOT logged to
        history — they don't represent meaningful gameplay. Engine-induced
        draw events between passes are still logged.
        """
        steps = 0
        while not self.engine.state.terminal:
            legal = self.engine.legal_actions()
            if len(legal) == 1 and legal[0].kind == ActionKind.PASS:
                self.apply_action(legal[0], silent=True)
                steps += 1
                if steps > max_steps:
                    raise RuntimeError("forced-pass loop overflow")
            else:
                break
        return steps

    def step_one_ai(self, model: ModelInference, stochastic: bool = True) -> bool:
        """Advance by ONE visible event.

        Burns forced-PASS-only turns silently. If the burn produced a visible
        draw event (e.g., last claim PASS triggered the next player's
        auto-draw), we STOP there so the UI can animate that draw before the
        AI's discard arrives. Otherwise we take one real AI action.

        Returns True iff anything happened that the client should re-render.
        """
        if self.engine.state.terminal:
            return False
        prev_draws = sum(1 for h in self.history if h.kind == "draw")
        self.burn_forced_passes()
        new_draws = sum(1 for h in self.history if h.kind == "draw") - prev_draws
        if self.engine.state.terminal:
            return new_draws > 0
        actor = self.engine.current_actor
        if actor == self.human_seat:
            return new_draws > 0
        if new_draws > 0:
            # Let the client paint the draw animation; the AI's discard will
            # come in the next /ai_step call.
            return True
        action = model.choose(self.engine, actor, stochastic=stochastic)
        self.apply_action(action)
        return True

    def step_ai_until_human_or_done(self, model: ModelInference,
                                    stochastic: bool = True,
                                    max_steps: int = 4000) -> int:
        """Run AI steps until human has a real decision or game is terminal.

        Forced-PASS turns (for any seat) are silently burned.
        """
        steps = 0
        while not self.engine.state.terminal:
            self.burn_forced_passes()
            if self.engine.state.terminal:
                break
            actor = self.engine.current_actor
            if actor == self.human_seat:
                break
            action = model.choose(self.engine, actor, stochastic=stochastic)
            self.apply_action(action)
            steps += 1
            if steps >= max_steps:
                raise RuntimeError("AI loop hit step limit")
        return steps

    def start_new_game(self) -> None:
        # Rotate dealer to the next seat each game so the human only deals
        # 1 out of every 4 hands.
        self.current_dealer = (self.current_dealer + 1) % NUM_PLAYERS
        new_seed = self.seed + self.game_idx * 10_007
        self.engine = MahjongEngine(seed=new_seed, dealer=self.current_dealer)
        self.game_idx += 1
        self.last_result = None
        self.started = False
        self._log_initial_draw()


class SessionManager:
    def __init__(self, default_seed: int = 0) -> None:
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.RLock()
        self._counter_by_user: Dict[str, int] = {}
        self._default_seed = default_seed

    def create(self, owner: str,
               name: Optional[str] = None,
               human_seat: int = 0,
               seed: Optional[int] = None) -> Session:
        if not owner:
            raise ValueError("owner required")
        with self._lock:
            n = self._counter_by_user.get(owner, 0) + 1
            self._counter_by_user[owner] = n
            sid = uuid.uuid4().hex[:8]
            if name is None:
                name = f"Session {n}"
            if seed is None:
                seed = self._default_seed + abs(hash(owner)) % 10007 + n * 1009
            s = Session(sid=sid, name=name, human_seat=human_seat, seed=seed, owner=owner)
            self._sessions[sid] = s
            return s

    def get(self, sid: str, owner: Optional[str] = None) -> Session:
        with self._lock:
            if sid not in self._sessions:
                raise KeyError(f"no session {sid}")
            s = self._sessions[sid]
            if owner is not None and s.owner != owner:
                raise PermissionError(f"session {sid} not owned by {owner}")
            return s

    def delete(self, sid: str, owner: Optional[str] = None) -> None:
        with self._lock:
            s = self._sessions.get(sid)
            if s is None:
                return
            if owner is not None and s.owner != owner:
                raise PermissionError(f"session {sid} not owned by {owner}")
            self._sessions.pop(sid, None)

    def list(self, owner: Optional[str] = None) -> List[Session]:
        with self._lock:
            if owner is None:
                return list(self._sessions.values())
            return [s for s in self._sessions.values() if s.owner == owner]
