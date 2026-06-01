# Released weights

`best_rule.pt` is **not** committed to git (37 MB; kept out of history).
It is published as a **GitHub release asset**.

## Get the model

```bash
gh release download v3.0 -p best_rule.pt -D release/
# or download the asset from the repo's Releases page into this folder
```

## Publish it (maintainer)

After pushing the repo:

```bash
gh release create v3.0 release/best_rule.pt --title "v3.0" \
    --notes "cnn_lstm score_reward best vs rule: +11.69 EV / 39.7% win (1000 deals, argmax)"
```

| file | EV vs rule | win% vs rule | EV vs random | md5 |
|---|---|---|---|---|
| best_rule.pt | +11.69 | 39.7% | +27.9 | `ef95dec0c78690087442bb82472abed8` |
