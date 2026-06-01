"""Hybrid CNN + Transformer policy for MCR.

Pipeline:
    obs [N, 36*34 + 32]
        → split into tile grid [N, 36, 34] and scalars [N, 32]
        → 1×1 Conv1d project to dim
        → 4 × ResBlock1D(k=3) + 2 × ResBlock1D(k=5)        (local pattern features)
        → transpose to [N, 34, dim] tile tokens
        → concat [CLS] (built from scalar projection) → [N, 35, dim]
        → 4 × pre-norm Transformer encoder layer (dim=224, 8 heads, ff=896)
        → action heads:
            • per-tile DISCARD / AN_GANG / BU_GANG: each head sees [tile_token ‖ CLS]
            • claim head (PASS/HU/PENG/CHI×3/MING_GANG): sees [CLS ‖ focus_tile]
              where focus_tile is gathered from the last_discard or pending_bu_gang
              one-hot (channels 24 / 26 of the input)
            • value head: from CLS

Output action layout (NUM_ACTIONS = 109) matches `env.gpu_legality`:
    0       : PASS
    1       : HU
    2       : PENG
    3,4,5   : CHI low / mid / high
    6       : MING_GANG
    7..40   : DISCARD t for t in 0..33
    41..74  : AN_GANG  t for t in 0..33
    75..108 : BU_GANG  t for t in 0..33
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class MahjongHybridPolicy(nn.Module):
    # v3.1: NUM_CHANNELS 46→47 (+winning_tile_max_fan),
    # SCALAR_LEN 37→40 (+is_tenpai/max_winning_fan/shanten).
    # Weights NOT compatible with v3.0 ckpts.
    NUM_TILE_TYPES = 34
    NUM_CHANNELS = 47
    SCALAR_LEN = 40
    OBS_TILE_LEN = NUM_CHANNELS * NUM_TILE_TYPES        # 1598
    OBS_LEN = OBS_TILE_LEN + SCALAR_LEN                  # 1638
    NUM_ACTIONS = 109

    # Channel indices used to locate the "focus tile" for claim heads.
    LAST_DISCARD_CHAN = 24
    PENDING_BU_GANG_CHAN = 26

    def __init__(
        self,
        num_actions: int = 109,
        dim: int = 224,
        n_blocks_k3: int = 4,
        n_blocks_k5: int = 2,
        n_xformer_layers: int = 4,
        n_heads: int = 8,
        ff_dim: int = 896,
        gn_groups: int = 8,
    ) -> None:
        super().__init__()
        assert num_actions == self.NUM_ACTIONS, "head sizes are wired to 109"
        assert dim % gn_groups == 0, "dim must divide num_groups"
        self.dim = dim

        # ---- Tile encoder (1D CNN over 34-tile axis) -----------------
        self.tile_input = nn.Conv1d(self.NUM_CHANNELS, dim, kernel_size=1)
        blocks: list[nn.Module] = []
        for _ in range(n_blocks_k3):
            blocks.append(ResBlock1D(dim, kernel_size=3, num_groups=gn_groups))
        for _ in range(n_blocks_k5):
            blocks.append(ResBlock1D(dim, kernel_size=5, num_groups=gn_groups))
        self.cnn_blocks = nn.Sequential(*blocks)
        # Final norm so transformer sees normalized input.
        self.cnn_out_norm = nn.GroupNorm(gn_groups, dim)

        # ---- Scalar projection (becomes the [CLS] token) -------------
        self.scalar_proj = nn.Linear(self.SCALAR_LEN, dim)

        # ---- Learned positional embeddings ---------------------------
        # Tile positions matter because tile id 0..33 spans man/pin/sou/winds/dragons —
        # the CNN sees them as a flat sequence and needs a position cue.
        self.tile_pos = nn.Parameter(torch.randn(self.NUM_TILE_TYPES, dim) * 0.02)
        self.cls_pos = nn.Parameter(torch.randn(1, dim) * 0.02)

        # ---- Transformer over [CLS] + 34 tile tokens -----------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_xformer_layers)
        self.transformer_out_norm = nn.LayerNorm(dim)

        # ---- Action heads --------------------------------------------
        # Per-tile heads see [tile_token ‖ CLS] so they can mix global context.
        self.head_discard = nn.Linear(2 * dim, 1)
        self.head_an_gang = nn.Linear(2 * dim, 1)
        self.head_bu_gang = nn.Linear(2 * dim, 1)
        # Claim head sees [CLS ‖ focus_tile_token].
        self.head_claim = nn.Linear(2 * dim, 7)
        # Value head from CLS.
        self.head_value = nn.Linear(dim, 1)

        # Small-init heads keep π near uniform / V near zero at init.
        for m in (
            self.head_discard, self.head_an_gang, self.head_bu_gang,
            self.head_claim, self.head_value,
        ):
            nn.init.orthogonal_(m.weight, gain=0.01)
            nn.init.zeros_(m.bias)

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        N = obs.shape[0]
        tile_feat = obs[:, : self.OBS_TILE_LEN].view(N, self.NUM_CHANNELS, self.NUM_TILE_TYPES)
        scalar_feat = obs[:, self.OBS_TILE_LEN :]

        # CNN: [N, 36, 34] → [N, dim, 34]
        h = self.tile_input(tile_feat)
        h = self.cnn_blocks(h)
        h = self.cnn_out_norm(h)

        # → tokens [N, 35, dim]
        tile_tokens = h.transpose(1, 2) + self.tile_pos.unsqueeze(0)
        cls_token = self.scalar_proj(scalar_feat).unsqueeze(1) + self.cls_pos.unsqueeze(0)
        tokens = torch.cat([cls_token, tile_tokens], dim=1)

        h = self.transformer(tokens)
        h = self.transformer_out_norm(h)
        h_cls = h[:, 0]                         # [N, dim]
        h_tile = h[:, 1:]                       # [N, 34, dim]

        # ---- Per-tile heads with broadcast CLS ----------------------
        cls_b = h_cls.unsqueeze(1).expand(-1, self.NUM_TILE_TYPES, -1)   # [N, 34, dim]
        h_tile_cls = torch.cat([h_tile, cls_b], dim=2)                    # [N, 34, 2*dim]
        discard_logits = self.head_discard(h_tile_cls).squeeze(-1)         # [N, 34]
        an_gang_logits = self.head_an_gang(h_tile_cls).squeeze(-1)
        bu_gang_logits = self.head_bu_gang(h_tile_cls).squeeze(-1)

        # ---- Claim head with focus tile -----------------------------
        # The "focus" is the tile under decision: last_discard during CLAIM,
        # pending_bu_gang_tile during QGH_POLL. Both are one-hot input channels —
        # at most one can be hot at a time, so a sum gives a clean 1-hot
        # weighting. If neither phase, focus = 0 vector (claim head is masked
        # away by the legality mask anyway).
        ld = tile_feat[:, self.LAST_DISCARD_CHAN, :]          # [N, 34]
        pbg = tile_feat[:, self.PENDING_BU_GANG_CHAN, :]      # [N, 34]
        focus = ld + pbg                                       # [N, 34], at most 1-hot
        h_focus = torch.einsum("ntd,nt->nd", h_tile, focus)    # [N, dim]
        claim_in = torch.cat([h_cls, h_focus], dim=1)
        claim_logits = self.head_claim(claim_in)              # [N, 7]

        logits = torch.cat(
            [claim_logits, discard_logits, an_gang_logits, bu_gang_logits], dim=1
        )                                                      # [N, 109]
        value = self.head_value(h_cls).squeeze(-1)
        return logits, value

    # -----------------------------------------------------------------
    # act / evaluate_actions — same interface as the old transformer policy
    # -----------------------------------------------------------------

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor,
        action_history: torch.Tensor | None = None,  # ignored — hybrid doesn't use history
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del action_history
        logits, value = self.forward(obs)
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
        action_history: torch.Tensor | None = None,  # ignored
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del action_history
        logits, value = self.forward(obs)
        masked = logits.masked_fill(~legal_mask, -1e9)
        log_prob_all = F.log_softmax(masked, dim=1)
        log_prob = log_prob_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        prob = log_prob_all.exp()
        entropy = -(prob * log_prob_all.masked_fill(~legal_mask, 0.0)).sum(dim=1)
        return log_prob, entropy, value
