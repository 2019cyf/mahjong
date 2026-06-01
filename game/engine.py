"""Chinese Standard Mahjong (MCR) turn-based engine.

Aligned with `Chinese-Standard-Mahjong-master/judge/main.cpp` (Botzone /
IJCAI 2020 format), per direction from the user. Key Botzone-specific
rules implemented here:

- **Per-player wall (pTileWall)**: 136-tile deck (no flowers) shuffled,
  split into 4 segments of 34. Each player draws from the *back* of their
  own segment. (judge:382-396, 414-424)
- **Kong replacement**: comes from the same source — the *back of the
  declarer's own pTileWall*. A kong is illegal when either the declarer's
  or the next player's pTileWall is empty (judge:215, 232).
- **流局 (HUANG)**: when the player about to draw has an empty pTileWall
  (judge:413-422).
- **抢杠胡 (qiang gang hu)**: opponents are polled for HU on the tile being
  added during BU_GANG before the kong replacement is drawn (judge:376).
- **is_4th_tile (和绝张)**: shown_tile_counts[T] == 3 at HU check time.
  shown counts mirror Botzone's update order: bumped on PENG/CHI/MING_GANG
  immediately, on AN_GANG NOT bumped (concealed), on BU_GANG set to 4 at
  declaration, and on plain river-deposit only after all opponents PASS
  the discard (judge:244,287,305,343,531).
- **is_about_kong (杠上开花/杠上炮)**: True when the just-acted tile came
  from a kong replacement. Stays True through the discard so a RON in the
  ensuing claim phase reads the flag.
- **is_wall_last (海底/河底)**: next-of-discarder/drawer pTileWall empty
  (judge:117).

Public API: `engine.current_actor`, `engine.legal_actions()`,
`engine.step(action)`. Driver loops until `engine.state.terminal`.

Phases:
- DRAW           : current_player just drew. Legal: HU(zimo)/AN_GANG/BU_GANG/DISCARD.
- MELD_DISCARD   : current_player just claimed Peng/Chi. Legal: DISCARD only.
- CLAIM          : last_discard sits on the table. Poll non-discarders.
                    Resolution priority: HU > MING_GANG > PENG > CHI > all PASS.
- QGH_POLL       : current_player just declared BU_GANG. Poll opponents for
                    HU on `pending_bu_gang_tile`. Resolution: any HU wins
                    (closest-to-declarer breaks ties); else kong replacement.
- DONE           : terminal.
"""
from __future__ import annotations

import random
from enum import IntEnum
from typing import List, Optional, Sequence, Tuple

from .actions import Action, ActionKind, Meld, MeldKind
from .fan import fan_breakdown, fan_total
from .state import GameState, PlayerState
from .tiles import (
    HAND_SIZE,
    NUM_PLAYERS,
    NUM_TILE_TYPES,
    fresh_deck,
    is_suited,
    rank_of,
    suit_of,
)


class Phase(IntEnum):
    DRAW = 0
    MELD_DISCARD = 1
    CLAIM = 2
    QGH_POLL = 3
    DONE = 4


class MahjongEngine:
    def __init__(
        self,
        seed: Optional[int] = None,
        *,
        prevalent_wind: int = 0,
        dealer: int = 0,
        wall_override: Optional[List[List[int]]] = None,
    ) -> None:
        self.rng = random.Random(seed)
        self.state = GameState()
        self.state.prevalent_wind = prevalent_wind
        self.state.dealer = dealer
        self.phase: Phase = Phase.DRAW

        self._claim_queue: List[int] = []
        self._claims_collected: List[Tuple[int, Action]] = []

        self._wall_override = wall_override
        self._deal()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def current_actor(self) -> int:
        if self.phase in (Phase.DRAW, Phase.MELD_DISCARD):
            return self.state.current_player
        if self.phase in (Phase.CLAIM, Phase.QGH_POLL):
            return self._claim_queue[0]
        return -1

    def legal_actions(self) -> List[Action]:
        if self.phase == Phase.DONE:
            return []
        if self.phase == Phase.DRAW:
            return self._legal_actions_draw(self.state.current_player)
        if self.phase == Phase.MELD_DISCARD:
            return self._legal_actions_meld_discard(self.state.current_player)
        if self.phase == Phase.CLAIM:
            return self._legal_actions_claim(self._claim_queue[0])
        if self.phase == Phase.QGH_POLL:
            return self._legal_actions_qgh(self._claim_queue[0])
        return []

    def step(self, action: Action) -> None:
        if self.phase == Phase.DONE:
            raise RuntimeError("Game already terminal")

        if self.phase in (Phase.DRAW, Phase.MELD_DISCARD):
            self._apply_self_action(self.state.current_player, action)
            self._auto_skip_passes()
            return

        if self.phase in (Phase.CLAIM, Phase.QGH_POLL):
            actor = self._claim_queue.pop(0)
            self._claims_collected.append((actor, action))
            if self._claim_queue:
                self._auto_skip_passes()
                return
            if self.phase == Phase.CLAIM:
                self._resolve_claims()
            else:
                self._resolve_qgh()
            self._auto_skip_passes()
            return

    def _auto_skip_passes(self) -> None:
        """Mirror madrona sim.cpp:autoSkipPasses. If we're in CLAIM/QGH_POLL
        and the current claimer's only legal action is PASS, append PASS for
        them and advance, repeating until either someone has a real choice
        or the queue resolves.
        """
        while self.phase in (Phase.CLAIM, Phase.QGH_POLL) and self._claim_queue:
            legal = self.legal_actions()
            if len(legal) != 1 or legal[0].kind != ActionKind.PASS:
                return
            actor = self._claim_queue.pop(0)
            self._claims_collected.append((actor, legal[0]))
            if not self._claim_queue:
                if self.phase == Phase.CLAIM:
                    self._resolve_claims()
                else:
                    self._resolve_qgh()
                # Continue the loop in case resolve put us back in a CLAIM/QGH
                # state (rare but possible: e.g. PENG → new discard → new CLAIM).

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _deal(self) -> None:
        if self._wall_override is not None:
            # Caller supplies the 4 per-player walls (each length 34) verbatim,
            # in the same layout madrona uses: wall_tiles[p][k]. Lets a test
            # reproduce a madrona deal byte-exactly.
            assert len(self._wall_override) == NUM_PLAYERS, "wall_override must be 4 lists"
            self.state.p_tile_wall = [list(w) for w in self._wall_override]
        else:
            deck = fresh_deck()
            self.rng.shuffle(deck)
            # Per Botzone judge: split into 4 contiguous segments of 34 each.
            seg = len(deck) // NUM_PLAYERS  # 34
            self.state.p_tile_wall = [
                list(deck[i * seg : (i + 1) * seg]) for i in range(NUM_PLAYERS)
            ]
        self.state.players = [PlayerState(seat=i) for i in range(NUM_PLAYERS)]
        # Initial deal: each player pops 13 from BACK of their own pTileWall.
        for i in range(NUM_PLAYERS):
            for _ in range(HAND_SIZE):
                tile = self.state.p_tile_wall[i].pop()
                self.state.players[i].add_hand(tile)
        self.state.current_player = self.state.dealer
        self._draw_for_current()

    # ------------------------------------------------------------------
    # Wall draws
    # ------------------------------------------------------------------

    def _draw_for_current(self) -> None:
        """Normal draw: pop back of current player's own pTileWall.
        If their wall is empty, the round ends in 流局 (HUANG)."""
        wall = self.state.p_tile_wall[self.state.current_player]
        if not wall:
            self._end_in_draw()
            return
        tile = wall.pop()
        self.state.players[self.state.current_player].add_hand(tile)
        self.state.last_drawn_tile = tile
        self.state.last_action_was_kong = False
        self.phase = Phase.DRAW

    def _draw_kong_replacement(self) -> None:
        """Kong replacement: also from the back of the declarer's own pTileWall
        (Botzone judge convention; the next-player wall check in judge:215 is a
        legality precondition, not the replacement source)."""
        wall = self.state.p_tile_wall[self.state.current_player]
        if not wall:
            self._end_in_draw()
            return
        tile = wall.pop()
        self.state.players[self.state.current_player].add_hand(tile)
        self.state.last_drawn_tile = tile
        self.state.last_action_was_kong = True
        self.phase = Phase.DRAW

    def _kong_legal(self, player: int) -> bool:
        """Botzone: kong is illegal if declarer's OR next player's wall is
        empty (judge:215, 232). The next-wall check guards the 海底 boundary."""
        return (
            len(self.state.p_tile_wall[player]) > 0
            and len(self.state.p_tile_wall[(player + 1) % NUM_PLAYERS]) > 0
        )

    def _end_in_draw(self) -> None:
        self.state.terminal = True
        self.state.winner = -1
        self.state.hu_kind = "draw"
        self.state.fan_total = 0
        self.state.score_delta = [0] * NUM_PLAYERS
        self.state.win_reward = [0] * NUM_PLAYERS
        self.phase = Phase.DONE

    # ------------------------------------------------------------------
    # shown_tile_counts (visible-copy bookkeeping for is_4th_tile fan)
    # ------------------------------------------------------------------
    # Update timing matches judge:
    # - DISCARD: nothing immediately. +1 only on all-PASS resolution.
    # - PENG: shown[T] += 3 (the discard + 2 from claimer's hand).
    # - MING_GANG: shown[T] = 4 (the only legal config has shown[T] = 0 before).
    # - CHI: shown[t1] += 1 for each of the 3 sequence tiles.
    # - AN_GANG: NO update (concealed; not visible to others per judge).
    # - BU_GANG: shown[T] = 4 (was 3 from existing PENG, the +1 finishes it).

    # ------------------------------------------------------------------
    # Self-action (DRAW or MELD_DISCARD phase)
    # ------------------------------------------------------------------

    def _apply_self_action(self, player: int, action: Action) -> None:
        ps = self.state.players[player]

        if action.kind == ActionKind.HU:
            self._try_hu_zimo(player)
            return

        if action.kind == ActionKind.AN_GANG:
            assert self.phase == Phase.DRAW, "an_gang only in DRAW phase"
            assert self._kong_legal(player), "an_gang requires non-empty own & next wall"
            assert ps.has_hand(action.tile, 4)
            ps.remove_hand(action.tile, 4)
            ps.melds.append(Meld(MeldKind.GANG, action.tile, from_player=0, concealed=True))
            # AN_GANG does NOT update shown_tile_counts (concealed per judge).
            self._record_action(player, ActionKind.AN_GANG, action.tile)
            self._draw_kong_replacement()
            return

        if action.kind == ActionKind.BU_GANG:
            assert self.phase == Phase.DRAW, "bu_gang only in DRAW phase"
            assert self._kong_legal(player), "bu_gang requires non-empty own & next wall"
            target = next(
                (m for m in ps.melds if m.kind == MeldKind.PENG and m.tile == action.tile),
                None,
            )
            assert target is not None, "bu_gang requires existing peng"
            assert ps.has_hand(action.tile, 1)
            ps.remove_hand(action.tile, 1)
            target.kind = MeldKind.GANG
            target.concealed = False
            self.state.shown_tile_counts[action.tile] = 4
            self.state.pending_bu_gang_tile = action.tile
            self.state.pending_bu_gang_player = player
            self.state.last_action_was_kong = True
            self._record_action(player, ActionKind.BU_GANG, action.tile)
            self._begin_qgh_poll(player)
            return

        if action.kind == ActionKind.DISCARD:
            assert ps.has_hand(action.tile, 1)
            ps.remove_hand(action.tile, 1)
            ps.discards.append(action.tile)
            self.state.last_discard = action.tile
            self.state.last_discarder = player
            self.state.turn_count += 1
            # last_action_was_kong is preserved through the discard so a RON
            # downstream (杠上炮) reads it correctly. It's reset on the next
            # normal draw.
            self._record_action(player, ActionKind.DISCARD, action.tile)
            self._begin_claim()
            return

        raise ValueError(f"illegal self action {action} in phase {self.phase}")

    # ------------------------------------------------------------------
    # CLAIM phase (other players react to a discard)
    # ------------------------------------------------------------------

    def _begin_claim(self) -> None:
        d = self.state.last_discarder
        self._claim_queue = [(d + i) % NUM_PLAYERS for i in range(1, NUM_PLAYERS)]
        self._claims_collected = []
        self.phase = Phase.CLAIM

    def _resolve_claims(self) -> None:
        d = self.state.last_discarder
        tile = self.state.last_discard

        # HU is resolved in DISTANCE order (下家先): Botzone judge polls
        # checkInputPLAY1 over (discarder+1, +2, +3) and the first HU wins
        # (main.cpp:515). Do NOT switch this to seat order — that would
        # diverge from the judge.
        def hu_order_key(item: Tuple[int, Action]) -> Tuple[int]:
            player, _ = item
            return ((player - d - 1) % NUM_PLAYERS,)

        hus = [c for c in self._claims_collected if c[1].kind == ActionKind.HU]
        if hus:
            hus.sort(key=hu_order_key)
            self._try_hu_ron(hus[0][0], tile, dianpao=d)
            return

        # PENG / MING_GANG share ONE priority tier resolved in absolute SEAT
        # order (0,1,2,3): the judge's checkInputPLAY2 loop (main.cpp:519)
        # scans seats in index order and the first non-PASS PENG-or-GANG wins
        # — it does NOT prefer GANG over PENG by type. We mirror that here.
        #   NB: at most one player can ever claim PENG-or-GANG on a given
        #   discard (needs >=2 / >=3 copies of the tile; two claimants would
        #   require >4 total), so this ordering is a no-op in practice and is
        #   kept only to match the judge byte-for-byte.
        peng_gang = [
            c for c in self._claims_collected
            if c[1].kind in (ActionKind.MING_GANG, ActionKind.PENG)
        ]
        if peng_gang:
            peng_gang.sort(key=lambda item: item[0])  # absolute seat order
            actor, action = peng_gang[0]
            if action.kind == ActionKind.MING_GANG:
                self._apply_ming_gang(actor, tile, dianpao=d)
            else:
                self._apply_peng(actor, tile, dianpao=d)
            return

        chis = [c for c in self._claims_collected if c[1].kind == ActionKind.CHI]
        if chis:
            actor, action = chis[0]
            self._apply_chi(actor, mid_tile=action.chi_mid, claimed_tile=tile)
            return

        # All PASS → discard becomes a permanent river tile, next player draws.
        self.state.shown_tile_counts[tile] += 1
        self.state.current_player = (d + 1) % NUM_PLAYERS
        self._draw_for_current()

    # ------------------------------------------------------------------
    # Claim application
    # ------------------------------------------------------------------

    def _apply_peng(self, player: int, tile: int, dianpao: int) -> None:
        ps = self.state.players[player]
        ps.remove_hand(tile, 2)
        # PENG'd tile leaves the discarder's river (now in claimer's open meld).
        self.state.players[dianpao].discards.remove(tile)
        offer = (dianpao - player) % NUM_PLAYERS  # 1=下家 / 2=对家 / 3=上家
        ps.melds.append(Meld(MeldKind.PENG, tile, from_player=offer, concealed=False))
        self.state.shown_tile_counts[tile] += 3
        self.state.current_player = player
        self.state.last_action_was_kong = False
        self._record_action(player, ActionKind.PENG, tile)
        self.phase = Phase.MELD_DISCARD

    def _apply_ming_gang(self, player: int, tile: int, dianpao: int) -> None:
        if not self._kong_legal(player):
            # Kong on 海底 forbidden — fall through to PASS effectively.
            # In judge this would be a player error; in our env we just pass it.
            self.state.shown_tile_counts[tile] += 1
            self.state.current_player = (dianpao + 1) % NUM_PLAYERS
            self._draw_for_current()
            return
        ps = self.state.players[player]
        ps.remove_hand(tile, 3)
        # MING_GANG'd tile leaves the discarder's river (now in the meld).
        self.state.players[dianpao].discards.remove(tile)
        offer = (dianpao - player) % NUM_PLAYERS
        ps.melds.append(Meld(MeldKind.GANG, tile, from_player=offer, concealed=False))
        self.state.shown_tile_counts[tile] = 4
        self.state.current_player = player
        self.state.last_action_was_kong = True
        self._record_action(player, ActionKind.MING_GANG, tile)
        self._draw_kong_replacement()

    def _apply_chi(self, player: int, mid_tile: int, claimed_tile: int) -> None:
        ps = self.state.players[player]
        for t in (mid_tile - 1, mid_tile, mid_tile + 1):
            if t == claimed_tile:
                continue
            ps.remove_hand(t, 1)
            self.state.shown_tile_counts[t] += 1
        # The claimed tile also becomes visible (now in meld instead of river).
        self.state.shown_tile_counts[claimed_tile] += 1
        # And it leaves the discarder's river.
        self.state.players[self.state.last_discarder].discards.remove(claimed_tile)
        offer = claimed_tile - (mid_tile - 1) + 1  # 1=low, 2=mid, 3=high
        ps.melds.append(Meld(MeldKind.CHI, mid_tile, from_player=offer, concealed=False))
        self.state.current_player = player
        self.state.last_action_was_kong = False
        self._record_action(player, ActionKind.CHI, mid_tile)
        self.phase = Phase.MELD_DISCARD

    # ------------------------------------------------------------------
    # QGH (qiang gang hu) phase: opponents respond to BU_GANG
    # ------------------------------------------------------------------

    def _begin_qgh_poll(self, declarer: int) -> None:
        self._claim_queue = [(declarer + i) % NUM_PLAYERS for i in range(1, NUM_PLAYERS)]
        self._claims_collected = []
        self.phase = Phase.QGH_POLL

    def _resolve_qgh(self) -> None:
        declarer = self.state.pending_bu_gang_player
        tile = self.state.pending_bu_gang_tile

        def order_key(item: Tuple[int, Action]) -> Tuple[int]:
            player, _ = item
            return ((player - declarer - 1) % NUM_PLAYERS,)

        hus = [c for c in self._claims_collected if c[1].kind == ActionKind.HU]
        if hus:
            hus.sort(key=order_key)
            self._try_hu_qgh(hus[0][0], tile, dianpao=declarer)
            return

        # No qiang-gang-hu → BU_GANG completes; declarer draws kong replacement.
        self.state.pending_bu_gang_tile = -1
        self.state.pending_bu_gang_player = -1
        self.state.current_player = declarer
        self._draw_kong_replacement()

    def _legal_actions_qgh(self, player: int) -> List[Action]:
        """Only PASS or HU during qiang-gang-hu poll."""
        ps = self.state.players[player]
        tile = self.state.pending_bu_gang_tile
        out: List[Action] = [Action(ActionKind.PASS)]
        bd = fan_breakdown(
            ps.melds, ps.hand_tiles(), tile,
            is_self_drawn=False,
            is_4th_tile=(self.state.shown_tile_counts[tile] == 3),
            is_about_kong=True,        # qiang-gang IS an about-kong win
            is_wall_last=(self.state.next_wall_size(self.state.pending_bu_gang_player) == 0),
            seat_wind=(player - self.state.dealer) % NUM_PLAYERS,
            prevalent_wind=self.state.prevalent_wind,
            flower_count=ps.flower_count,
        )
        if bd is not None:
            out.append(Action(ActionKind.HU))
        return out

    # ------------------------------------------------------------------
    # Hu resolution
    # ------------------------------------------------------------------

    def _hu_breakdown_for_zimo(self, player: int):
        ps = self.state.players[player]
        win_tile = self.state.last_drawn_tile
        ps.remove_hand(win_tile, 1)
        try:
            return fan_breakdown(
                ps.melds, ps.hand_tiles(), win_tile,
                is_self_drawn=True,
                is_4th_tile=(self.state.shown_tile_counts[win_tile] == 3),
                is_about_kong=self.state.last_action_was_kong,
                is_wall_last=(self.state.next_wall_size(player) == 0),
                seat_wind=(player - self.state.dealer) % NUM_PLAYERS,
                prevalent_wind=self.state.prevalent_wind,
                flower_count=ps.flower_count,
            )
        finally:
            ps.add_hand(win_tile, 1)

    def _hu_breakdown_for_ron(self, player: int, win_tile: int):
        ps = self.state.players[player]
        return fan_breakdown(
            ps.melds, ps.hand_tiles(), win_tile,
            is_self_drawn=False,
            is_4th_tile=(self.state.shown_tile_counts[win_tile] == 3),
            # 杠上炮: ron on a discard that came right after a kong replacement.
            is_about_kong=self.state.last_action_was_kong,
            is_wall_last=(self.state.next_wall_size(self.state.last_discarder) == 0),
            seat_wind=(player - self.state.dealer) % NUM_PLAYERS,
            prevalent_wind=self.state.prevalent_wind,
            flower_count=ps.flower_count,
        )

    def _try_hu_zimo(self, player: int) -> None:
        win_tile = self.state.last_drawn_tile
        bd = self._hu_breakdown_for_zimo(player)
        if bd is None:
            raise ValueError("Illegal HU(zimo): hand does not satisfy ≥8 fan")
        self._record_action(player, ActionKind.HU, win_tile)
        self._finalize_win(player, bd, dianpao=-1, win_tile=win_tile, kind="zimo")

    def _try_hu_ron(self, player: int, win_tile: int, dianpao: int) -> None:
        bd = self._hu_breakdown_for_ron(player, win_tile)
        if bd is None:
            raise ValueError("Illegal HU(ron): hand does not satisfy ≥8 fan")
        self._record_action(player, ActionKind.HU, win_tile)
        self._finalize_win(player, bd, dianpao=dianpao, win_tile=win_tile, kind="ron")

    def _try_hu_qgh(self, player: int, win_tile: int, dianpao: int) -> None:
        ps = self.state.players[player]
        bd = fan_breakdown(
            ps.melds, ps.hand_tiles(), win_tile,
            is_self_drawn=False,
            is_4th_tile=(self.state.shown_tile_counts[win_tile] == 3),
            is_about_kong=True,
            is_wall_last=(self.state.next_wall_size(self.state.pending_bu_gang_player) == 0),
            seat_wind=(player - self.state.dealer) % NUM_PLAYERS,
            prevalent_wind=self.state.prevalent_wind,
            flower_count=ps.flower_count,
        )
        if bd is None:
            raise ValueError("Illegal HU(qgh): hand does not satisfy ≥8 fan")
        self._record_action(player, ActionKind.HU, win_tile)
        self._finalize_win(player, bd, dianpao=dianpao, win_tile=win_tile, kind="qiang_gang")

    def _finalize_win(self, winner: int, breakdown, *, dianpao: int, win_tile: int, kind: str) -> None:
        total = fan_total(breakdown)
        self.state.fan_breakdown = list(breakdown)
        self.state.fan_total = total
        self.state.winner = winner
        self.state.hu_kind = kind
        self.state.terminal = True

        delta = [0] * NUM_PLAYERS
        if kind == "zimo":
            for p in range(NUM_PLAYERS):
                if p == winner:
                    continue
                delta[p] -= (8 + total)
                delta[winner] += (8 + total)
        else:
            # ron / qiang_gang: dianpao pays 8+fan, others pay 8 each.
            for p in range(NUM_PLAYERS):
                if p == winner:
                    continue
                if p == dianpao:
                    delta[p] -= (8 + total)
                    delta[winner] += (8 + total)
                else:
                    delta[p] -= 8
                    delta[winner] += 8
        self.state.score_delta = delta

        wr = [0] * NUM_PLAYERS
        wr[winner] = 1
        for p in range(NUM_PLAYERS):
            if p != winner:
                wr[p] = -1
        self.state.win_reward = wr
        self.phase = Phase.DONE

    # ------------------------------------------------------------------
    # action_history bookkeeping (mirrors madrona sim.cpp:recordAction)
    # ------------------------------------------------------------------
    # Layout: each entry is (player_abs, kind_int, tile). PASS is NOT
    # recorded. Capped at MAX_HISTORY to mirror madrona's silent truncation.

    _MAX_HISTORY = 128

    def _record_action(self, player: int, kind: ActionKind, tile: int) -> None:
        if len(self.state.action_history) < self._MAX_HISTORY:
            self.state.action_history.append((int(player), int(kind), int(tile)))

    # ------------------------------------------------------------------
    # Legal action enumeration
    # ------------------------------------------------------------------

    def _legal_actions_draw(self, player: int) -> List[Action]:
        ps = self.state.players[player]
        out: List[Action] = []

        # HU(zimo)
        if self.state.last_drawn_tile >= 0 and self._hu_breakdown_for_zimo(player) is not None:
            out.append(Action(ActionKind.HU))

        if self._kong_legal(player):
            for t in range(NUM_TILE_TYPES):
                if ps.hand_counts[t] == 4:
                    out.append(Action(ActionKind.AN_GANG, t))
            peng_tiles = {m.tile for m in ps.melds if m.kind == MeldKind.PENG}
            for t in peng_tiles:
                if ps.hand_counts[t] >= 1:
                    out.append(Action(ActionKind.BU_GANG, t))

        for t in range(NUM_TILE_TYPES):
            if ps.hand_counts[t] > 0:
                out.append(Action(ActionKind.DISCARD, t))
        return out

    def _legal_actions_meld_discard(self, player: int) -> List[Action]:
        ps = self.state.players[player]
        return [Action(ActionKind.DISCARD, t) for t in range(NUM_TILE_TYPES) if ps.hand_counts[t] > 0]

    def _legal_actions_claim(self, player: int) -> List[Action]:
        ps = self.state.players[player]
        tile = self.state.last_discard
        d = self.state.last_discarder
        out: List[Action] = [Action(ActionKind.PASS)]

        bd = self._hu_breakdown_for_ron(player, tile)
        if bd is not None:
            out.append(Action(ActionKind.HU))

        if self._kong_legal(player) and ps.hand_counts[tile] >= 3:
            out.append(Action(ActionKind.MING_GANG, tile))
        if ps.hand_counts[tile] >= 2:
            out.append(Action(ActionKind.PENG, tile))
        if player == (d + 1) % NUM_PLAYERS and is_suited(tile):
            r = rank_of(tile)
            s = suit_of(tile)
            base = s * 9
            for mid_rank in (r - 1, r, r + 1):
                if 2 <= mid_rank <= 8:
                    mid_tile = base + (mid_rank - 1)
                    needed = [base + (mid_rank - 2), base + (mid_rank - 1), base + mid_rank]
                    needed.remove(tile)
                    if all(ps.hand_counts[t] >= 1 for t in needed):
                        out.append(Action(ActionKind.CHI, tile=tile, chi_mid=mid_tile))
        return out

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def play_one_game(self, agents: Sequence) -> GameState:
        max_steps = 4096
        for _ in range(max_steps):
            if self.state.terminal:
                break
            actor = self.current_actor
            agent = agents[actor]
            action = agent.select(self, actor)
            self.step(action)
        return self.state
