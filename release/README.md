# Shipped weights

`best_rule.pt` is committed in this repo (~12 MB, inference weights only —
optimizer state stripped) — it is the model used by the human-vs-AI play UI
and the analysis tools. No separate download needed.

```bash
python3 scripts/play_ui.py --checkpoint release/best_rule.pt --model cnn_lstm --device cpu
```

| file | EV vs rule | win% vs rule | EV vs random | md5 |
|---|---|---|---|---|
| best_rule.pt | +11.69 | 39.7% | +27.9 | `4659d0766b51e1ff5e7247aa8459aea0` |

(Figures are from the training run's eval logs — 1000 fixed deals, deterministic
argmax — and are not reproducible from this repo alone.)
