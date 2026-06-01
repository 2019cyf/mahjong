"""CNN + LSTM + state policy for MCR (v3).

Pipeline:
    obs            [N, 46*34 + 37]      raw obs (madrona format)
    action_history [N, 128, 3]          int64 (player_rel, kind, tile)

    1) Numbered tiles (27 = 3 suits × 9 values)
         tile_block[:, :, 0..26].view(N, 46, 3, 9) → permute → [N*3, 46, 9]
         → shared Conv1d(46→dim, k=1) + n_blocks × ResBlock1D(k=3)
         → reshape back to [N, dim, 27]  (only along-value conv; never cross-suit)

    2) Honor tiles (7 = E/S/W/N + R/G/W)
         tile_block[:, :, 27..33]        [N, 46, 7]
         → Conv1d(46→dim, k=1) + LayerNorm + GELU + Conv1d (pointwise MLP)
         → [N, dim, 7]

    3) Concat numbered + honor tile features → [N, dim, 34]
       + tile_pos embedding + type_emb (numbered vs honor)
       → [N, 34, dim] tile features

    4) LSTM over action_history (128 steps)
         each step embeds (player_rel, kind, tile) → cat → LSTM
         (run full 128 steps then gather output at last valid index;
          sentinel rows past `length` are filled but their final state is dropped)
         → [N, lstm_hidden] history vector

    5) State MLP
         scalars [N, 37] (includes locked_fan + per-suit unseen) → MLP → [N, dim]

    6) Context fusion
         context = Linear(lstm_hidden ‖ state_mlp) → [N, dim]

    7) Action heads
         per-tile:    Linear(2*dim → 1) on cat(tile_feat[t], context)
                      → DISCARD / AN_GANG / BU_GANG per tile  (3 × 34 = 102)
         claim:       Linear(2*dim → 7) on cat(focus_tile_feat, context)
                      where focus_tile_feat is gathered from last_discard or
                      pending_bu_gang one-hot channel
         value:       Linear(dim → 1) from context

    Final 109 logits: [claim 7, discard 34, an_gang 34, bu_gang 34]
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env.constants import (
    CH_LAST_DISCARD,
    CH_PENDING_BU_GANG,
    MAX_HISTORY,
    NUM_ACTION_KINDS,
    NUM_ACTIONS,
    NUM_CHANNELS,
    NUM_PLAYERS,
    NUM_TILE_TYPES,
    SCALAR_LEN,
)


NUM_NUMBERED = 27          # 3 suits × 9 values
NUM_HONOR = NUM_TILE_TYPES - NUM_NUMBERED   # 7
NUM_SUITS = 3
VALUES_PER_SUIT = 9


class ResBlock1D(nn.Module):
    """Pre-norm 1D residual block (GroupNorm → GELU → Conv1d, twice)."""

    def __init__(self, dim: int, kernel_size: int, num_groups: int = 8) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.norm1 = nn.GroupNorm(num_groups, dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size, padding=pad)
        self.norm2 = nn.GroupNorm(num_groups, dim)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size, padding=pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class MahjongCNNLSTMPolicy(nn.Module):
    NUM_ACTIONS = NUM_ACTIONS
    OBS_LEN = NUM_CHANNELS * NUM_TILE_TYPES + SCALAR_LEN
    OBS_TILE_LEN = NUM_CHANNELS * NUM_TILE_TYPES

    def __init__(
        self,
        num_actions: int = NUM_ACTIONS,
        dim: int = 256,
        lstm_hidden: int = 256,
        lstm_layers: int = 1,
        n_blocks: int = 6,
        hist_emb_dim: int = 64,
        gn_groups: int = 8,
    ) -> None:
        super().__init__()
        assert num_actions == NUM_ACTIONS, "heads wired to 109"
        assert dim % gn_groups == 0, "dim must divide num_groups"
        self.dim = dim
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers

        # ---- Numbered-tile CNN (shared across 3 suits) ---------------
        # Conv1d works on [N*3, 46, 9] — same weights across suits.
        self.numbered_input = nn.Conv1d(NUM_CHANNELS, dim, kernel_size=1)
        self.numbered_blocks = nn.Sequential(*[
            ResBlock1D(dim, kernel_size=3, num_groups=gn_groups)
            for _ in range(n_blocks)
        ])
        self.numbered_out_norm = nn.GroupNorm(gn_groups, dim)

        # ---- Honor-tile pointwise MLP --------------------------------
        # No spatial conv — honor tiles have no order. Each tile gets
        # its own learned transform via tile_pos embedding (added later).
        self.honor_input = nn.Conv1d(NUM_CHANNELS, dim, kernel_size=1)
        self.honor_norm1 = nn.GroupNorm(gn_groups, dim)
        self.honor_mlp = nn.Conv1d(dim, dim, kernel_size=1)
        self.honor_norm2 = nn.GroupNorm(gn_groups, dim)

        # ---- Tile-position + suit-type embeddings --------------------
        # 34 learned tile-id embeddings + binary type (numbered vs honor)
        # baked into tile_pos directly (no separate type_emb needed).
        self.tile_pos = nn.Parameter(torch.randn(NUM_TILE_TYPES, dim) * 0.02)

        # ---- History embeddings + LSTM -------------------------------
        # player_rel: 0..3 + sentinel 4
        # kind: 0..NUM_ACTION_KINDS-1
        # tile: 0..NUM_TILE_TYPES-1 + sentinel NUM_TILE_TYPES
        self.hist_player_emb = nn.Embedding(NUM_PLAYERS + 1, hist_emb_dim)
        self.hist_kind_emb = nn.Embedding(NUM_ACTION_KINDS, hist_emb_dim)
        self.hist_tile_emb = nn.Embedding(NUM_TILE_TYPES + 1, hist_emb_dim)
        self.lstm = nn.LSTM(
            input_size=3 * hist_emb_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
        )

        # ---- State (scalar) MLP --------------------------------------
        self.state_mlp = nn.Sequential(
            nn.Linear(SCALAR_LEN, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # ---- Context fusion ------------------------------------------
        self.context_fuse = nn.Sequential(
            nn.Linear(lstm_hidden + dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
        )

        # ---- Action heads --------------------------------------------
        self.head_discard = nn.Linear(2 * dim, 1)
        self.head_an_gang = nn.Linear(2 * dim, 1)
        self.head_bu_gang = nn.Linear(2 * dim, 1)
        self.head_claim = nn.Linear(2 * dim, 7)
        self.head_value = nn.Linear(dim, 1)

        # Small-init heads keep π near uniform / V near zero at init.
        for m in (
            self.head_discard, self.head_an_gang, self.head_bu_gang,
            self.head_claim, self.head_value,
        ):
            nn.init.orthogonal_(m.weight, gain=0.01)
            nn.init.zeros_(m.bias)

    # -----------------------------------------------------------------
    # Tile encoder: CNN over numbered + MLP over honors → [N, 34, dim]
    # -----------------------------------------------------------------

    def _encode_tiles(self, tile_block: torch.Tensor) -> torch.Tensor:
        """tile_block: [N, 46, 34] → tile features [N, 34, dim]."""
        N = tile_block.shape[0]

        # ---- Numbered tiles (3 × 9) — shared conv across suits ------
        # [N, 46, 27] → [N, 46, 3, 9] → [N, 3, 46, 9] → [N*3, 46, 9]
        numbered = tile_block[:, :, :NUM_NUMBERED].view(
            N, NUM_CHANNELS, NUM_SUITS, VALUES_PER_SUIT
        )
        numbered = numbered.permute(0, 2, 1, 3).contiguous().view(
            N * NUM_SUITS, NUM_CHANNELS, VALUES_PER_SUIT
        )
        h_num = self.numbered_input(numbered)                       # [N*3, dim, 9]
        h_num = self.numbered_blocks(h_num)
        h_num = self.numbered_out_norm(h_num)
        # → back to [N, dim, 27]
        h_num = h_num.view(N, NUM_SUITS, self.dim, VALUES_PER_SUIT)
        h_num = h_num.permute(0, 2, 1, 3).contiguous().view(N, self.dim, NUM_NUMBERED)

        # ---- Honor tiles (7) — pointwise MLP only -------------------
        honor = tile_block[:, :, NUM_NUMBERED:]                     # [N, 46, 7]
        h_hon = self.honor_input(honor)                             # [N, dim, 7]
        h_hon = self.honor_mlp(F.gelu(self.honor_norm1(h_hon)))
        h_hon = self.honor_norm2(h_hon)

        # ---- Concat → [N, dim, 34] → [N, 34, dim] -------------------
        h = torch.cat([h_num, h_hon], dim=2)                        # [N, dim, 34]
        h = h.transpose(1, 2)                                       # [N, 34, dim]
        h = h + self.tile_pos                                       # broadcast [34, dim]
        return h

    # -----------------------------------------------------------------
    # History encoder: LSTM → [N, lstm_hidden]
    # -----------------------------------------------------------------

    def _encode_history(self, history: torch.Tensor) -> torch.Tensor:
        """history: [N, 128, 3] int → [N, lstm_hidden]. Sentinel rows
        (player_rel == -1) are filled with sentinel embeddings then the
        LSTM output is gathered at the last valid index (length - 1).
        Samples with length == 0 (start of episode) get a zero vector."""
        N = history.shape[0]
        device = history.device

        player = history[..., 0].long()                              # [N, 128]
        kind = history[..., 1].long().clamp(0, NUM_ACTION_KINDS - 1)
        tile = history[..., 2].long()

        valid = player >= 0                                          # [N, 128]
        lengths = valid.sum(dim=1)                                   # [N]

        # Remap sentinels to safe embedding indices.
        player_safe = torch.where(
            player < 0, torch.full_like(player, NUM_PLAYERS), player
        )
        tile_safe = torch.where(
            tile < 0, torch.full_like(tile, NUM_TILE_TYPES), tile
        )

        p_emb = self.hist_player_emb(player_safe)                   # [N, 128, e]
        k_emb = self.hist_kind_emb(kind)
        t_emb = self.hist_tile_emb(tile_safe)
        inp = torch.cat([p_emb, k_emb, t_emb], dim=-1)              # [N, 128, 3e]

        out, _ = self.lstm(inp)                                     # [N, 128, h]

        # Gather output at (length - 1). For length == 0, use index 0
        # and then mask the result to zero.
        last_idx = (lengths - 1).clamp(min=0)                       # [N]
        idx = last_idx.view(N, 1, 1).expand(N, 1, self.lstm_hidden)
        final = out.gather(1, idx).squeeze(1)                       # [N, h]
        nonempty = (lengths > 0).unsqueeze(-1).to(final.dtype)
        final = final * nonempty                                    # zero for empty
        return final

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        obs: torch.Tensor,
        action_history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = obs.shape[0]
        tile_block = obs[:, : self.OBS_TILE_LEN].view(
            N, NUM_CHANNELS, NUM_TILE_TYPES
        )
        scalar_feat = obs[:, self.OBS_TILE_LEN :]                   # [N, 37]

        tile_feat = self._encode_tiles(tile_block)                  # [N, 34, dim]
        hist_feat = self._encode_history(action_history)            # [N, h]
        state_feat = self.state_mlp(scalar_feat)                    # [N, dim]

        context = self.context_fuse(
            torch.cat([hist_feat, state_feat], dim=-1)
        )                                                           # [N, dim]

        # Per-tile heads: cat(tile_feat, context.expand)
        ctx_exp = context.unsqueeze(1).expand(-1, NUM_TILE_TYPES, -1)  # [N, 34, dim]
        tile_ctx = torch.cat([tile_feat, ctx_exp], dim=-1)            # [N, 34, 2*dim]
        discard_logits = self.head_discard(tile_ctx).squeeze(-1)     # [N, 34]
        an_gang_logits = self.head_an_gang(tile_ctx).squeeze(-1)
        bu_gang_logits = self.head_bu_gang(tile_ctx).squeeze(-1)

        # Claim head: focus tile from last_discard (CLAIM phase) or
        # pending_bu_gang (QGH_POLL phase). At most one channel is hot.
        ld = tile_block[:, CH_LAST_DISCARD, :]                       # [N, 34]
        pbg = tile_block[:, CH_PENDING_BU_GANG, :]
        focus = ld + pbg                                             # [N, 34], ≤1-hot
        focus_feat = torch.einsum("ntd,nt->nd", tile_feat, focus)    # [N, dim]
        claim_logits = self.head_claim(
            torch.cat([focus_feat, context], dim=-1)
        )                                                            # [N, 7]

        logits = torch.cat(
            [claim_logits, discard_logits, an_gang_logits, bu_gang_logits],
            dim=1,
        )                                                            # [N, 109]
        value = self.head_value(context).squeeze(-1)                 # [N]
        return logits, value

    # -----------------------------------------------------------------
    # act / evaluate_actions — same interface as the token policy.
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
