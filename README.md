# mahjong-mcr-rl v3

PPO self-play agent for **Chinese Standard Mahjong (MCR)**, Botzone-judge
variant. Trained in a fast batched **madrona C++ simulator**; ships with a
pure-Python engine and a **human-vs-AI web UI** for play and analysis.

## Two backends, one action/obs contract

| Backend | Used for | Native dep |
|---|---|---|
| **madrona C++ sim** (`env/madrona_vec_env.py`, `madrona_env/`) | PPO training, batched eval | prebuilt `madrona_mahjong` ext |
| **pure-Python `TensorMahjongEngine`** (`game/`) | human-vs-AI play,牌谱 analysis | none |

Both share the same 109-action layout and the v3 observation
(`47 × 34 channels + 40 scalars = 1638` floats) plus a `[128, 3]`
`action_history` tensor. Backend-agnostic constants live in
`env/constants.py`; `from env import NUM_ACTIONS` works even without the
madrona extension built (the madrona import is guarded).

The two backends are kept behaviourally identical: a lockstep diff of the
Python engine vs madrona over 10,000+ random games (~1M steps) shows **zero
mismatches** across observation, action-history, legal-action mask, actor, and
terminal — after fixing the madrona legal mask to require ≥8 fan before
offering HU (`madrona_env/src/sim.cpp:huFanForLegal`, matching the Python
engine's `legal_actions`).

## Model

Default policy is **`MahjongCNNLSTMPolicy`** (`model/cnn_lstm_policy.py`,
~3.15M params): suit-shared CNN over numbered tiles + an LSTM over the
128-step action history + a state MLP. `model/{hybrid,token}_policy.py` are
kept for ablation. The reward channel used for the shipped weights is
`score_reward` (maximise winning fan).

### Shipped weights (`release/best_rule.pt`)

Best checkpoint by **EV vs the rule baseline** (deterministic argmax,
1000 fixed deals; figures come from the training run's eval logs and are not
reproducible from this repo alone):

| model | vs rule (EV / win%) | vs random (EV / win%) |
|---|---|---|
| `release/best_rule.pt` | **+11.69 / 39.7%** | +27.9 / 60.5% |

The model is **attached as a GitHub release asset**, not committed to git
history. Download:

```bash
gh release download v3.0 -p best_rule.pt -D release/    # or curl the asset URL
```

## Human-vs-AI play

```bash
pip install -r requirements.txt          # torch, numpy, MahjongGB, flask
python3 scripts/play_ui.py --checkpoint release/best_rule.pt --model cnn_lstm --device cpu
# open http://127.0.0.1:5000/  (register a user, then play a full hand vs 3 AI seats)
```

The UI runs entirely on the Python engine (no madrona build needed).
`MahjongGB` (PyMahjongGB) provides fan/shanten calc — `pip install MahjongGB`,
or build from https://github.com/ailab-pku/PyMahjongGB.

> Security note: `play_ui/users.json` (runtime-generated session tokens) is
> gitignored and must never be committed. `ModelInference.load` uses
> `torch.load(weights_only=False)` — only load checkpoints you trust.

## Self-play 牌谱 analysis

```bash
# record N self-play games (full action log + per-decision probs):
python3 scripts/selfplay_record.py --ckpt release/best_rule.pt --games 2000 --out paipu.jsonl
# aggregate stats + replay-based shanten/efficiency + deal-in diagnostics:
python3 scripts/analyze_paipu.py --paipu paipu.jsonl --ckpt release/best_rule.pt --replay_games 300
```

The analysis quantifies the agent's profile: strong tile efficiency (≈0
shanten-loss discards), no missed wins, aggressive big-hand play (avg ~14 fan)
— but **no defense** (it pushes throughout; ~3/4 of self-play wins are off
discards, and it deals into large hands). Improving defense needs reward
shaping / opponent modelling, not just hyper-params.

## Train (madrona backend)

```bash
# build the sim first (CPU):
cd madrona_env && cmake -S . -B build -DMADRONA_DISABLE_CUDA=ON && cmake --build build -j && cd ..

# CPU env + GPU model (the config the shipped weights were trained with):
python3 scripts/train.py --model cnn_lstm --device cpu --model_device cuda \
    --num_envs 4096 --rollout_steps 256 --chunk_size 512 \
    --ppo_epochs 5 --lr 1e-4 --entropy_coef 0.01 --reward_channel score_reward \
    --eval_every 10 --eval_games 1000 --eval_baselines random,rule \
    --checkpoint_dir checkpoints
```

`scripts/train.py` auto-saves the best checkpoint per eval baseline to
`checkpoints/best/best_<baseline>.pt` (tracks peak `mean_score`, persisted to
`best_meta.json`). For CUDA training rebuild madrona with CUDA and raise
`--num_envs`.

## Layout

```
env/        constants.py (NUM_*, OBS_LEN), madrona_vec_env.py, observation.py + v3_observation.py (Python encoders)
game/       pure-Python TensorMahjongEngine (engine, state, actions, tiles, fan) — drives play/analysis
model/      cnn_lstm_policy.py (default) + hybrid/token policies, MODEL_REGISTRY
play_ui/    Flask human-vs-AI server (ai.py inference, session.py, auth.py, index.html)
training/   ppo.py, buffer.py (per-player GAE, full-batch chunked update)
evaluation/ match.py, baseline.py (Random + Model + Rule; Rule decodes obs and minimises shanten via PyMahjongGB)
scripts/    train.py, eval_ckpt.py, play_ui.py, selfplay_record.py, analyze_paipu.py, verify_*.py
madrona_env/ C++ sim sources (build/ is gitignored — rebuild locally)
release/    best_rule.pt (shipped weights; release asset)
```

## Checkpoint format

`{"iteration": int, "model_state": dict, "optim_state": dict, "cfg": dict}`.
Bare `state_dict` files also load (`PPOTrainer.load_checkpoint` detects both).
The shipped `release/best_rule.pt` is inference-only — `optim_state` is
stripped (loads fine for play/eval; resume training from a full checkpoint).

## Credits

- Fan & shanten calculation: **mahjong-algorithm** by Jeff Wang (MIT) —
  vendored under `madrona_env/src/fan/`, and used at runtime via
  **[PyMahjongGB](https://github.com/ailab-pku/PyMahjongGB)** (ailab-pku).
- Batch simulator: the **[madrona](https://github.com/shacklettbp/madrona)**
  engine (build-time dependency).

See `NOTICE` for full third-party attribution. Licensed under MIT (`LICENSE`).
