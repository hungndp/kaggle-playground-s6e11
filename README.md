# Predicting Credit Card Fraud — Kaggle Playground S6E11

LightGBM baseline for [playground-series-s6e11](https://www.kaggle.com/competitions/playground-series-s6e11)
(ROC AUC, 699,960 train / 299,984 test transactions, 1.67% fraud rate).

**v1 public score: 0.94257** (holdout AUC 0.94606) — submitted 2026-11-26, ref 58970055.

## Approach

- Raw features + two cheap ratios (`amount_to_balance`, `log_amount`)
- Native LightGBM categorical handling (merchant category, card type, auth method, channel, device)
- Stratified 90/10 holdout with early stopping on AUC, then retrain on the full train set
- GBDT: lr 0.05, 63 leaves, `scale_pos_weight` for the 1.67% positive rate

## Run it

```bash
kaggle competitions download playground-series-s6e11 -p data   # needs a Kaggle account + rules accepted
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python train.py   # writes submission.csv + cv.txt
```

See [BUILD-LOG.md](BUILD-LOG.md) for data facts, scores and the v2 plan.

## License

MIT
