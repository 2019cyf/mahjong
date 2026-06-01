"""Verify history attention mask is correctly applied.

Two distinct checks:

1. **History MATTERS**: change the active history records → output changes.
   This confirms the model is actually consuming the history signal
   (vs. silently ignoring it via, say, a zero gain on its embedding path).

2. **Empty history slots DON'T matter**: garbage-fill the empty (player=-1)
   history rows. Output should NOT change because the attention mask
   should zero out their contribution.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import MadronaVecEnv  # noqa: E402
from env.constants import MAX_HISTORY  # noqa: E402
from model import MODEL_REGISTRY  # noqa: E402


def main() -> int:
    print("=== History attention mask correctness ===")
    torch.manual_seed(123)
    model = MODEL_REGISTRY["token"]()
    model.eval()

    env = MadronaVecEnv(num_envs=1, device="cpu", seed=42)
    snap = env.reset()
    # Walk so history gets populated (but not full).
    for _ in range(25):
        snap = env.step(snap["legal_mask"].float().argmax(dim=1))

    obs = snap["observation"]
    hist = snap["action_history"]                     # [1, 128, 3] int64
    filled = int((hist[0, :, 0] >= 0).sum().item())
    empty_slots = MAX_HISTORY - filled
    print(f"  history fill: {filled}/{MAX_HISTORY}  (empty slots: {empty_slots})")

    with torch.no_grad():
        logits_base, value_base = model(obs, hist)

    # --- (1) History MATTERS: change first record's tile → output should change ---
    hist_mod = hist.clone()
    # Change first record's tile to something different
    orig_tile = int(hist_mod[0, 0, 2].item())
    new_tile = (orig_tile + 7) % 34
    hist_mod[0, 0, 2] = new_tile
    with torch.no_grad():
        logits_mod, value_mod = model(obs, hist_mod)
    d_l = (logits_base - logits_mod).abs().max().item()
    d_v = (value_base - value_mod).abs().max().item()
    # Threshold: at random init the embedding-summed history path contributes
    # a small but non-zero signal (~1e-4). After training it should be larger.
    print(f"  (1) modify hist[0]: tile {orig_tile}→{new_tile}  "
          f"max |Δlogits|={d_l:.3e}  max |Δvalue|={d_v:.3e}  "
          f"{'✓ (history is consumed)' if d_l > 1e-5 else '✗ (history ignored!)'}")
    assert d_l > 1e-5, "History modification didn't change output — model ignoring history"

    # --- (2) Empty slot fills don't matter ---
    if empty_slots == 0:
        print(f"  (2) skipped: no empty slots to fill")
    else:
        hist_garbage = hist.clone()
        # Fill empty slots with arbitrary "garbage" — but keep sentinel player=-1.
        # The mask is based on player==-1, so other fields should be ignored.
        for s in range(filled, MAX_HISTORY):
            hist_garbage[0, s, 0] = -1                # keep sentinel
            hist_garbage[0, s, 1] = 7                 # bogus kind (ActHu)
            hist_garbage[0, s, 2] = 33                # bogus tile
        with torch.no_grad():
            logits_g, value_g = model(obs, hist_garbage)
        d_l = (logits_base - logits_g).abs().max().item()
        d_v = (value_base - value_g).abs().max().item()
        print(f"  (2) garbage-fill empty slots (keep player=-1)  "
              f"max |Δlogits|={d_l:.3e}  max |Δvalue|={d_v:.3e}  "
              f"{'✓' if d_l < 1e-4 else '✗ (empty slots leak!)'}")
        assert d_l < 1e-4, (
            f"Empty history slots affecting output (Δlogits={d_l}) — "
            f"attention mask is not zeroing them out"
        )

    # --- (3) Flip non-sentinel field of empty slot to ALSO non-sentinel ---
    # If we flip player from -1 to 0, the slot becomes "valid" and should now
    # affect output. This is the inverse test of (2).
    if empty_slots > 0:
        hist_unmask = hist.clone()
        # Make the first empty slot valid
        first_empty = filled
        hist_unmask[0, first_empty, 0] = 0            # player=0
        hist_unmask[0, first_empty, 1] = 1            # kind=Discard
        hist_unmask[0, first_empty, 2] = 5            # tile=5
        with torch.no_grad():
            logits_u, value_u = model(obs, hist_unmask)
        d_l = (logits_base - logits_u).abs().max().item()
        print(f"  (3) unmask empty slot (player -1 → 0)  "
              f"max |Δlogits|={d_l:.3e}  "
              f"{'✓ (mask responds to player ≥ 0)' if d_l > 1e-5 else '✗ (unmasking had no effect)'}")
        assert d_l > 1e-5

    print("\n✓ history attention mask correctly applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
