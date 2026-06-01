"""Pure-Transformer token-based policy for MCR (v3).

Architecture brief (no CNN; everything is tokens + one transformer):

    Inputs:
      obs            [N, 46*34 + 37]                 raw obs (madrona format)
      action_history [N, 128, 3]   int64             (player_rel, kind, tile)
                                                     player_rel = -1 means empty slot

    Snapshot tokens (37 total) — each concept becomes ONE token, built by
    Linear-projecting a 34-d (or 37-d for CLS) feature vector to dim:

           idx  | token                            | input features
        ---------+----------------------------------+--------------------------
          0     | CLS                              | 37 scalars
          1-4   | own_hand_≥1, ≥2, ≥3, =4         | 34-d each (own hand thermometer)
          5-8   | own_disc_≥1, ≥2, ≥3, =4         | 34-d each (own discard)
          9     | own_peng                         | 34-d
          10    | own_chi                          | 34-d  (mid±1 occupancy)
          11    | own_ming_gang                    | 34-d
          12    | own_an_gang                      | 34-d
          13-19 | opp+1 : peng, chi, ming, disc≥1, ≥2, ≥3, =4  (7 tokens)
          20-26 | opp+2 : 7 tokens
          27-33 | opp+3 : 7 tokens
          34    | last_discard                     | 34-d one-hot
          35    | own_last_drawn                   | 34-d one-hot
          36    | pending_bu_gang                  | 34-d one-hot

    Tile-slot tokens (34, output queries for DISCARD/AN_GANG/BU_GANG heads):
          37-70 | tile_slot_0..tile_slot_33        | learned

    History tokens (128, sequence of actions in episode log):
          71-198| hist_0..hist_127                 | sum(pos_emb + player_rel_emb
                                                          + kind_emb + tile_emb)
                                                   masked out where player_rel == -1

    Total seq length: 199.
    Same transformer (dim=768, 4 layers, 8 heads, ff=3072) over all 199 tokens.

    Outputs:
      CLS  → claim_head (Linear(dim → 7)):  PASS / HU / PENG / CHI×3 / MING_GANG
      CLS  → value_head (Linear(dim → 1))
      tile_slot_t  → 3 heads → DISCARD_t / AN_GANG_t / BU_GANG_t logit each

    Final action logits assembled as [claim 7, discard 34, an_gang 34,
    bu_gang 34] = 109, matching env/gpu_legality.

Projection sharing — same concept across players shares Linear weights and
is differentiated only by `owner_emb`:
    proj_hand_layer    34→dim    (own only, 4 layers via layer_emb)
    proj_disc_layer    34→dim    (4 players × 4 layers, layer_emb + owner_emb)
    proj_peng          34→dim    (4 players via owner_emb)
    proj_chi           34→dim    (4 players)
    proj_ming_gang     34→dim    (4 players)
    proj_an_gang       34→dim    (own only)
    proj_last_action   34→dim    (3 last-action one-hots, kind_emb differentiates)
    proj_cls           37→dim    (scalars)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env.constants import (
    CH_LAST_DISCARD,
    CH_OWN_AN_GANG,
    CH_OWN_CHI,
    CH_OWN_DISC_EQ4,
    CH_OWN_DISC_GE1,
    CH_OWN_DISC_GE2,
    CH_OWN_DISC_GE3,
    CH_OWN_HAND_EQ4,
    CH_OWN_HAND_GE1,
    CH_OWN_HAND_GE2,
    CH_OWN_HAND_GE3,
    CH_OWN_LAST_DRAWN,
    CH_OWN_MING_GANG,
    CH_OWN_PENG,
    CH_PENDING_BU_GANG,
    MAX_HISTORY,
    NUM_ACTION_KINDS,
    NUM_ACTIONS,
    NUM_CHANNELS,
    NUM_PLAYERS,
    NUM_TILE_TYPES,
    OBS_LEN,
    SCALAR_LEN,
    opp_base,
    opp_disc_high_base,
)


# Token-type ids — used to index `type_emb`.
TYPE_CLS = 0
TYPE_HAND = 1
TYPE_DISC = 2
TYPE_PENG = 3
TYPE_CHI = 4
TYPE_MING_GANG = 5
TYPE_AN_GANG = 6
TYPE_LAST_ACTION = 7
TYPE_TILE_SLOT = 8
TYPE_HISTORY = 9
NUM_TOKEN_TYPES = 10

# Owner ids.
OWNER_SELF = 0
OWNER_OPP1 = 1
OWNER_OPP2 = 2
OWNER_OPP3 = 3
OWNER_GLOBAL = 4
NUM_OWNERS = 5

# Action layout sanity — final logits are assembled in this order.
NUM_CLAIM = 7
DISCARD_OFFSET = 7
AN_GANG_OFFSET = 41
BU_GANG_OFFSET = 75
assert DISCARD_OFFSET + 3 * NUM_TILE_TYPES == NUM_ACTIONS

# Snapshot token positions in the sequence (no MAX_HISTORY / tile_slot offset yet).
SNAP_CLS = 0
SNAP_OWN_HAND_BASE = 1                     # 4 tokens (≥1..=4)
SNAP_OWN_DISC_BASE = 5                     # 4 tokens
SNAP_OWN_PENG = 9
SNAP_OWN_CHI = 10
SNAP_OWN_MING_GANG = 11
SNAP_OWN_AN_GANG = 12
SNAP_OPP_BASE = 13                         # 3 opps × 7 tokens each
SNAP_OPP_BLOCK = 7
SNAP_LAST_DISCARD = 34
SNAP_OWN_LAST_DRAWN = 35
SNAP_PENDING_BU_GANG = 36
NUM_SNAPSHOT_TOKENS = 37
TILE_SLOT_START = NUM_SNAPSHOT_TOKENS                                     # 37
HISTORY_START = TILE_SLOT_START + NUM_TILE_TYPES                          # 71
SEQ_LEN = HISTORY_START + MAX_HISTORY                                     # 199

# Within an opponent's 7-token block (relative to opp's start position).
SNAP_OPP_PENG = 0
SNAP_OPP_CHI = 1
SNAP_OPP_MING_GANG = 2
SNAP_OPP_DISC_BASE = 3                     # 4 tokens (≥1..=4)


class MahjongTokenPolicy(nn.Module):
    NUM_ACTIONS = NUM_ACTIONS
    OBS_LEN = OBS_LEN
    OBS_TILE_LEN = NUM_CHANNELS * NUM_TILE_TYPES

    def __init__(
        self,
        num_actions: int = NUM_ACTIONS,
        dim: int = 768,
        n_xformer_layers: int = 4,
        n_heads: int = 8,
        ff_dim: int = 3072,
    ) -> None:
        super().__init__()
        assert num_actions == NUM_ACTIONS, "logit assembly is wired to 109"
        self.dim = dim

        # ---- Per-concept Linear projections (shared across players for the
        # same concept; differentiated downstream by owner_emb + layer_emb).
        self.proj_hand = nn.Linear(NUM_TILE_TYPES, dim)
        self.proj_disc = nn.Linear(NUM_TILE_TYPES, dim)
        self.proj_peng = nn.Linear(NUM_TILE_TYPES, dim)
        self.proj_chi = nn.Linear(NUM_TILE_TYPES, dim)
        self.proj_ming_gang = nn.Linear(NUM_TILE_TYPES, dim)
        self.proj_an_gang = nn.Linear(NUM_TILE_TYPES, dim)
        self.proj_last_action = nn.Linear(NUM_TILE_TYPES, dim)
        self.proj_cls = nn.Linear(SCALAR_LEN, dim)

        # ---- Embedding tables (added to projected tokens).
        self.type_emb = nn.Parameter(torch.randn(NUM_TOKEN_TYPES, dim) * 0.02)
        self.owner_emb = nn.Parameter(torch.randn(NUM_OWNERS, dim) * 0.02)
        # Layer 0..3 = ≥1 / ≥2 / ≥3 / =4 for both hand and disc tokens.
        self.layer_emb = nn.Parameter(torch.randn(4, dim) * 0.02)
        # Last-action kind 0..2 = last_discard / own_last_drawn / pending_bu_gang.
        self.last_action_kind_emb = nn.Parameter(torch.randn(3, dim) * 0.02)

        # ---- Tile-slot output query tokens (learned, one per tile id).
        self.tile_slot_emb = nn.Parameter(torch.randn(NUM_TILE_TYPES, dim) * 0.02)

        # ---- History embeddings.
        # `history_player_emb` slot 4 is the sentinel ("empty slot") — caller
        # remaps player_rel=-1 to index 4 before lookup.
        self.history_pos_emb = nn.Parameter(torch.randn(MAX_HISTORY, dim) * 0.02)
        self.history_player_emb = nn.Parameter(torch.randn(NUM_PLAYERS + 1, dim) * 0.02)
        self.history_kind_emb = nn.Parameter(torch.randn(NUM_ACTION_KINDS, dim) * 0.02)
        # +1 sentinel tile slot for empty rows (mapped to index 34).
        self.history_tile_emb = nn.Parameter(
            torch.randn(NUM_TILE_TYPES + 1, dim) * 0.02
        )

        # ---- Transformer over all 199 tokens.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_xformer_layers
        )
        self.out_norm = nn.LayerNorm(dim)

        # ---- Output heads.
        self.head_claim = nn.Linear(dim, NUM_CLAIM)              # CLS → 7 logits
        self.head_discard = nn.Linear(dim, 1)                    # per tile_slot
        self.head_an_gang = nn.Linear(dim, 1)
        self.head_bu_gang = nn.Linear(dim, 1)
        self.head_value = nn.Linear(dim, 1)

        # Small-init heads keep π near uniform and V near zero on init.
        for m in (
            self.head_claim, self.head_discard, self.head_an_gang,
            self.head_bu_gang, self.head_value,
        ):
            nn.init.orthogonal_(m.weight, gain=0.01)
            nn.init.zeros_(m.bias)

    # -----------------------------------------------------------------
    # Token construction helpers
    # -----------------------------------------------------------------

    def _add(self, x: torch.Tensor, *terms: torch.Tensor) -> torch.Tensor:
        """Add embedding terms to a token batch. Each term broadcasts to x's
        shape; final result is `x + sum(terms)`. Wrapper is just for clarity."""
        out = x
        for t in terms:
            out = out + t
        return out

    def _build_snapshot_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns [N, NUM_SNAPSHOT_TOKENS=37, dim]."""
        N = obs.shape[0]
        tile_block = obs[:, : self.OBS_TILE_LEN].view(
            N, NUM_CHANNELS, NUM_TILE_TYPES
        )                                                            # [N, 46, 34]
        scalars = obs[:, self.OBS_TILE_LEN :]                        # [N, 37]
        dim = self.dim
        device = obs.device

        # We assemble all snapshot tokens into a single [N, 37, dim] tensor.
        snap = torch.empty(N, NUM_SNAPSHOT_TOKENS, dim, device=device, dtype=obs.dtype)

        # --- CLS (idx 0) ---
        cls = self.proj_cls(scalars)                                 # [N, dim]
        snap[:, SNAP_CLS] = self._add(
            cls,
            self.type_emb[TYPE_CLS],
            self.owner_emb[OWNER_GLOBAL],
        )

        # --- Own hand 4 layers (idx 1..4) ---
        # Stack: [N, 4, 34]
        own_hand = torch.stack(
            [
                tile_block[:, CH_OWN_HAND_GE1],
                tile_block[:, CH_OWN_HAND_GE2],
                tile_block[:, CH_OWN_HAND_GE3],
                tile_block[:, CH_OWN_HAND_EQ4],
            ],
            dim=1,
        )
        hand_proj = self.proj_hand(own_hand)                         # [N, 4, dim]
        snap[:, SNAP_OWN_HAND_BASE : SNAP_OWN_HAND_BASE + 4] = self._add(
            hand_proj,
            self.type_emb[TYPE_HAND],
            self.owner_emb[OWNER_SELF],
            self.layer_emb,                                           # [4, dim] broadcasts
        )

        # --- Own disc 4 layers (idx 5..8) ---
        own_disc = torch.stack(
            [
                tile_block[:, CH_OWN_DISC_GE1],
                tile_block[:, CH_OWN_DISC_GE2],
                tile_block[:, CH_OWN_DISC_GE3],
                tile_block[:, CH_OWN_DISC_EQ4],
            ],
            dim=1,
        )
        own_disc_proj = self.proj_disc(own_disc)
        snap[:, SNAP_OWN_DISC_BASE : SNAP_OWN_DISC_BASE + 4] = self._add(
            own_disc_proj,
            self.type_emb[TYPE_DISC],
            self.owner_emb[OWNER_SELF],
            self.layer_emb,
        )

        # --- Own peng / chi / ming_gang / an_gang (idx 9..12) ---
        snap[:, SNAP_OWN_PENG] = self._add(
            self.proj_peng(tile_block[:, CH_OWN_PENG]),
            self.type_emb[TYPE_PENG],
            self.owner_emb[OWNER_SELF],
        )
        snap[:, SNAP_OWN_CHI] = self._add(
            self.proj_chi(tile_block[:, CH_OWN_CHI]),
            self.type_emb[TYPE_CHI],
            self.owner_emb[OWNER_SELF],
        )
        snap[:, SNAP_OWN_MING_GANG] = self._add(
            self.proj_ming_gang(tile_block[:, CH_OWN_MING_GANG]),
            self.type_emb[TYPE_MING_GANG],
            self.owner_emb[OWNER_SELF],
        )
        snap[:, SNAP_OWN_AN_GANG] = self._add(
            self.proj_an_gang(tile_block[:, CH_OWN_AN_GANG]),
            self.type_emb[TYPE_AN_GANG],
            self.owner_emb[OWNER_SELF],
        )

        # --- Per-opponent 7 tokens each (idx 13..33) ---
        for off in (1, 2, 3):
            base = opp_base(off)                                     # 9, 14, 19
            high = opp_disc_high_base(off)                           # 40, 42, 44
            owner_id = (
                OWNER_OPP1 if off == 1
                else OWNER_OPP2 if off == 2
                else OWNER_OPP3
            )
            start = SNAP_OPP_BASE + (off - 1) * SNAP_OPP_BLOCK       # 13, 20, 27

            # Peng / Chi / MingGang (3 tokens)
            snap[:, start + SNAP_OPP_PENG] = self._add(
                self.proj_peng(tile_block[:, base + 2]),
                self.type_emb[TYPE_PENG],
                self.owner_emb[owner_id],
            )
            snap[:, start + SNAP_OPP_CHI] = self._add(
                self.proj_chi(tile_block[:, base + 3]),
                self.type_emb[TYPE_CHI],
                self.owner_emb[owner_id],
            )
            snap[:, start + SNAP_OPP_MING_GANG] = self._add(
                self.proj_ming_gang(tile_block[:, base + 4]),
                self.type_emb[TYPE_MING_GANG],
                self.owner_emb[owner_id],
            )
            # Disc 4 layers (≥1, ≥2 from low block; ≥3, =4 from high block)
            opp_disc = torch.stack(
                [
                    tile_block[:, base + 0],     # ≥1
                    tile_block[:, base + 1],     # ≥2
                    tile_block[:, high + 0],     # ≥3
                    tile_block[:, high + 1],     # =4
                ],
                dim=1,
            )
            opp_disc_proj = self.proj_disc(opp_disc)
            snap[:, start + SNAP_OPP_DISC_BASE : start + SNAP_OPP_DISC_BASE + 4] = self._add(
                opp_disc_proj,
                self.type_emb[TYPE_DISC],
                self.owner_emb[owner_id],
                self.layer_emb,
            )

        # --- Last-action tokens (idx 34..36) ---
        last_disc = tile_block[:, CH_LAST_DISCARD]
        last_drawn = tile_block[:, CH_OWN_LAST_DRAWN]
        pending_bu = tile_block[:, CH_PENDING_BU_GANG]
        snap[:, SNAP_LAST_DISCARD] = self._add(
            self.proj_last_action(last_disc),
            self.type_emb[TYPE_LAST_ACTION],
            self.owner_emb[OWNER_GLOBAL],
            self.last_action_kind_emb[0],
        )
        snap[:, SNAP_OWN_LAST_DRAWN] = self._add(
            self.proj_last_action(last_drawn),
            self.type_emb[TYPE_LAST_ACTION],
            self.owner_emb[OWNER_SELF],
            self.last_action_kind_emb[1],
        )
        snap[:, SNAP_PENDING_BU_GANG] = self._add(
            self.proj_last_action(pending_bu),
            self.type_emb[TYPE_LAST_ACTION],
            self.owner_emb[OWNER_GLOBAL],
            self.last_action_kind_emb[2],
        )

        return snap

    def _build_tile_slot_tokens(self, N: int, device, dtype) -> torch.Tensor:
        """Returns [N, 34, dim] — learned query slots, one per tile id."""
        base = self.tile_slot_emb + self.type_emb[TYPE_TILE_SLOT]
        return base.to(dtype).unsqueeze(0).expand(N, -1, -1).contiguous()

    def _build_history_tokens(
        self, history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (tokens [N, 128, dim], valid_mask [N, 128] bool)."""
        N = history.shape[0]
        player = history[..., 0].long()                              # [N, 128] in {-1, 0..3}
        kind = history[..., 1].long().clamp_(min=0, max=NUM_ACTION_KINDS - 1)
        tile = history[..., 2].long()                                # in {-1, 0..33}

        valid = player >= 0                                          # [N, 128]
        # Remap sentinels: player -1 → 4, tile -1 → 34.
        player_safe = torch.where(player < 0, torch.full_like(player, NUM_PLAYERS), player)
        tile_safe = torch.where(tile < 0, torch.full_like(tile, NUM_TILE_TYPES), tile)

        # Lookups
        pos = self.history_pos_emb.unsqueeze(0).expand(N, -1, -1)    # [N, 128, dim]
        p_emb = self.history_player_emb[player_safe]                 # [N, 128, dim]
        k_emb = self.history_kind_emb[kind]
        t_emb = self.history_tile_emb[tile_safe]
        tokens = pos + p_emb + k_emb + t_emb + self.type_emb[TYPE_HISTORY]
        return tokens, valid

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        obs: torch.Tensor,
        action_history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = obs.shape[0]
        device = obs.device
        dtype = obs.dtype

        snap = self._build_snapshot_tokens(obs)                       # [N, 37, dim]
        tile_slots = self._build_tile_slot_tokens(N, device, dtype)   # [N, 34, dim]
        hist, hist_valid = self._build_history_tokens(action_history) # [N, 128, dim]

        tokens = torch.cat([snap, tile_slots, hist.to(dtype)], dim=1)  # [N, 199, dim]

        # Key padding mask: True where to IGNORE. Snapshot + tile_slot always
        # valid; only history slots can be sentinel-padded.
        full_valid = torch.ones(N, SEQ_LEN, dtype=torch.bool, device=device)
        full_valid[:, HISTORY_START : HISTORY_START + MAX_HISTORY] = hist_valid
        key_padding_mask = ~full_valid

        out = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        out = self.out_norm(out)

        cls_out = out[:, SNAP_CLS]                                    # [N, dim]
        tile_slot_out = out[:, TILE_SLOT_START : TILE_SLOT_START + NUM_TILE_TYPES]
        # tile_slot_out: [N, 34, dim]

        # Output heads
        claim_logits = self.head_claim(cls_out)                       # [N, 7]
        discard_logits = self.head_discard(tile_slot_out).squeeze(-1) # [N, 34]
        an_gang_logits = self.head_an_gang(tile_slot_out).squeeze(-1)
        bu_gang_logits = self.head_bu_gang(tile_slot_out).squeeze(-1)
        value = self.head_value(cls_out).squeeze(-1)

        logits = torch.cat(
            [claim_logits, discard_logits, an_gang_logits, bu_gang_logits],
            dim=1,
        )                                                              # [N, 109]
        return logits, value

    # -----------------------------------------------------------------
    # act / evaluate_actions — same interface as the hybrid policy, but
    # both methods take an additional `action_history` argument.
    # -----------------------------------------------------------------

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor,
        action_history: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs, action_history)
        masked = logits.masked_fill(~legal_mask, -1e9)
        if deterministic:
            action = masked.argmax(dim=1)
        else:
            action = torch.distributions.Categorical(logits=masked).sample()
        log_prob = F.log_softmax(masked, dim=1).gather(1, action.unsqueeze(1)).squeeze(1)
        return action, log_prob, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        legal_mask: torch.Tensor,
        action_history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs, action_history)
        masked = logits.masked_fill(~legal_mask, -1e9)
        log_prob_all = F.log_softmax(masked, dim=1)
        log_prob = log_prob_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        prob = log_prob_all.exp()
        entropy = -(prob * log_prob_all.masked_fill(~legal_mask, 0.0)).sum(dim=1)
        return log_prob, entropy, value
