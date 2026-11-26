"""playground-series-s6e11 v1: LightGBM fraud classifier (ROC AUC).

Clean baseline: raw features, native categorical handling, stratified
holdout for early stopping, then retrain on full train and predict test.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

DATA = "data"
TARGET = "is_fraud"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch",
         "is_ai_generated_scam_attempt"]


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in CATS:
        df[c] = df[c].astype("category")
    for c in BOOLS:
        df[c] = df[c].astype(int)
    # two cheap, monotone-safe ratio features
    df["amount_to_balance"] = df["amount_usd"] / (df["account_balance_usd"] + 1.0)
    df["log_amount"] = np.log1p(df["amount_usd"])
    return df


def main() -> None:
    train = prep(pd.read_csv(f"{DATA}/train.csv"))
    test = prep(pd.read_csv(f"{DATA}/test.csv"))
    feats = [c for c in train.columns if c not in ("id", TARGET)]
    X, y = train[feats], train[TARGET].astype(int)
    print(f"train {X.shape}, fraud rate {y.mean():.4f}, features {len(feats)}")

    pos = int(y.sum()); neg = int(len(y) - pos)
    params = dict(
        objective="binary", metric="auc", learning_rate=0.05,
        num_leaves=63, min_data_in_leaf=100, feature_fraction=0.9,
        bagging_fraction=0.9, bagging_freq=5, scale_pos_weight=neg / pos,
        num_threads=4, verbose=-1, seed=42,
    )

    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=42)
    m = lgb.LGBMClassifier(n_estimators=3000, **params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
          callbacks=[lgb.early_stopping(200, verbose=False)])
    va_pred = m.predict_proba(X_va)[:, 1]
    auc = roc_auc_score(y_va, va_pred)
    best = m.best_iteration_
    print(f"holdout AUC {auc:.5f} at iter {best}")

    rounds = int(best * 1.1)
    final = lgb.LGBMClassifier(n_estimators=rounds, **params)
    final.fit(X, y)
    test_pred = final.predict_proba(test[feats])[:, 1]

    sub = pd.DataFrame({"id": test["id"], TARGET: test_pred})
    sample = pd.read_csv(f"{DATA}/sample_submission.csv")
    assert list(sub.columns) == list(sample.columns)
    assert len(sub) == len(sample) and (sub["id"].values == sample["id"].values).all()
    sub.to_csv("submission.csv", index=False)
    print(f"submission.csv written: {len(sub)} rows, pred mean {test_pred.mean():.4f}")
    with open("cv.txt", "w") as f:
        f.write(f"holdout_auc={auc:.5f} best_iter={best} final_rounds={rounds}\n")


if __name__ == "__main__":
    main()
