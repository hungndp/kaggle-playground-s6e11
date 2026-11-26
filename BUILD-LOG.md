# playground-series-s6e11 — Build Log

Competition: **Predicting Credit Card Fraud** (Kaggle Playground Series S6E11)
Deadline: 2026-11-30 23:59 UTC · Reward: swag · 3,278 teams at build time
Metric: ROC AUC (sample submission = `id, is_fraud` probabilities)

## Data facts
- train.csv: 699,960 rows, 26 columns; test.csv: 299,984 rows; ids contiguous (test starts 699,960).
- Target `is_fraud`, base rate 1.67%.
- Features: 14 numeric (amount, velocity, distances, counts, scores), 5 categorical
  (merchant_category, card_type, auth_method, channel, device_type), 6 boolean flags
  (foreign txn, VPN, IP mismatch, AI-scam-attempt flag, ...).

## v1 (2026-11-26, submitted ~23:37 UTC)
- Pipeline (`train.py`): raw features + 2 cheap ratios (amount/balance, log amount),
  native LightGBM categorical handling, stratified 90/10 holdout, early stopping on AUC.
- LightGBM GBDT: lr 0.05, num_leaves 63, min_data_in_leaf 100, feature/bagging 0.9,
  scale_pos_weight = neg/pos, best iter 162 (holdout), final model retrained on full
  train at 178 rounds.
- **Holdout AUC 0.94606 → public score 0.94257** (submission ref **58970055**, COMPLETE).
- Note: predicted-probability mean is ~0.167 because scale_pos_weight inflates raw
  probabilities ~10x; AUC is rank-based so scoring is unaffected.

## v2 ideas (iterate before Nov 30)
- Stratified K-fold (5) ensembling instead of a single holdout model + seed averaging.
- Drop scale_pos_weight (or calibrate) and tune lr/leaves with the extra days.
- Feature work: target/frequency encoding of categoricals, hour x channel interactions,
  per-card-type amount percentiles; check the `is_ai_generated_scam_attempt` flag's lift.
- Compare against an XGBoost/CatBoost blend if time allows.
