"""Verify that the same model produces identical logits/value on CPU and CUDA.

Useful for confirming that GPU inference doesn't introduce numerical drift
that would invalidate eval comparisons against CPU baselines.

Also tests the PPO `evaluate_actions` path (used in update) gives the same
log_prob/entropy/value on both devices.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import MadronaVecEnv  # noqa: E402
from model import MODEL_REGISTRY  # noqa: E402


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA not available — skipping")
        return 0
    print("=== Model CPU vs CUDA consistency ===")

    torch.manual_seed(42)
    model_cpu = MODEL_REGISTRY["token"]()
    state_dict = model_cpu.state_dict()
    model_gpu = MODEL_REGISTRY["token"]().cuda()
    model_gpu.load_state_dict(state_dict)
    model_cpu.eval(); model_gpu.eval()
    print(f"  model params: {sum(p.numel() for p in model_cpu.parameters()):,}")

    env = MadronaVecEnv(num_envs=32, device="cpu", seed=11)
    snap = env.reset()
    # Walk a few steps to populate history
    for _ in range(20):
        legal = snap["legal_mask"]
        a = legal.float().argmax(dim=1)
        snap = env.step(a)
    print(f"  rollout warmed up — sample actor={snap['actor'][:5].tolist()}")

    obs_cpu = snap["observation"]
    legal_cpu = snap["legal_mask"]
    hist_cpu = snap["action_history"]
    obs_gpu = obs_cpu.cuda()
    legal_gpu = legal_cpu.cuda()
    hist_gpu = hist_cpu.cuda()

    # Forward
    with torch.no_grad():
        logits_cpu, value_cpu = model_cpu(obs_cpu, hist_cpu)
        logits_gpu, value_gpu = model_gpu(obs_gpu, hist_gpu)
    d_logits = (logits_cpu - logits_gpu.cpu()).abs().max().item()
    d_value = (value_cpu - value_gpu.cpu()).abs().max().item()
    print(f"  forward    max |Δlogits|={d_logits:.3e}  max |Δvalue|={d_value:.3e}")
    assert d_logits < 1e-3, f"logits diverge: {d_logits}"
    assert d_value < 1e-3, f"value diverges: {d_value}"

    # act() — deterministic
    with torch.no_grad():
        a_cpu, lp_cpu, v_cpu = model_cpu.act(obs_cpu, legal_cpu, hist_cpu, deterministic=True)
        a_gpu, lp_gpu, v_gpu = model_gpu.act(obs_gpu, legal_gpu, hist_gpu, deterministic=True)
    actions_match = bool((a_cpu == a_gpu.cpu()).all())
    d_lp = (lp_cpu - lp_gpu.cpu()).abs().max().item()
    print(f"  act        actions_match={actions_match}  max |Δlog_prob|={d_lp:.3e}")
    assert actions_match, "deterministic act picks different actions on cpu vs cuda"
    assert d_lp < 1e-3

    # evaluate_actions
    with torch.no_grad():
        lp2_cpu, ent_cpu, v2_cpu = model_cpu.evaluate_actions(obs_cpu, a_cpu, legal_cpu, hist_cpu)
        lp2_gpu, ent_gpu, v2_gpu = model_gpu.evaluate_actions(obs_gpu, a_gpu, legal_gpu, hist_gpu)
    d_lp2 = (lp2_cpu - lp2_gpu.cpu()).abs().max().item()
    d_ent = (ent_cpu - ent_gpu.cpu()).abs().max().item()
    print(f"  eval_act   max |Δlog_prob|={d_lp2:.3e}  max |Δentropy|={d_ent:.3e}")
    assert d_lp2 < 1e-3 and d_ent < 1e-3

    # backward pass — gradient consistency
    obs_cpu_g = obs_cpu.clone()
    obs_gpu_g = obs_gpu.clone()
    hist_cpu_g = hist_cpu.clone()
    hist_gpu_g = hist_gpu.clone()

    model_cpu.zero_grad(set_to_none=True)
    model_gpu.zero_grad(set_to_none=True)
    logits_c, value_c = model_cpu(obs_cpu_g, hist_cpu_g)
    logits_g, value_g = model_gpu(obs_gpu_g, hist_gpu_g)
    loss_c = logits_c.sum() + value_c.sum()
    loss_g = logits_g.sum() + value_g.sum()
    loss_c.backward()
    loss_g.backward()

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(model_cpu.named_parameters(), model_gpu.named_parameters()):
        if p1.grad is None or p2.grad is None:
            continue
        d = (p1.grad - p2.grad.cpu()).abs().max().item()
        max_grad_diff = max(max_grad_diff, d)
    print(f"  backward   max |Δgrad| over all params = {max_grad_diff:.3e}")
    assert max_grad_diff < 1e-2, f"gradient diverges: {max_grad_diff}"

    print("\n✓ CPU and CUDA produce numerically equivalent outputs (within float32 tol)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
