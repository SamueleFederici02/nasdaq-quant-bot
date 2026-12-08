"""
Step 3 della Pipeline Meta-Labeling: Training & Walk-Forward Validation con LightGBM.
Addestra il meta-modello sui primi 18 mesi di dati (2024-12 -> 2026-06) e valuta
alla cieca (Out-of-Sample) sugli ultimi 6 mesi (2026-06 -> 2026-12) senza data leakage.
"""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_PATH = DATA_DIR / "meta_dataset.parquet"
MODEL_PATH = DATA_DIR / "meta_model_lgbm.pkl"

NUMERIC_FEATURES = [
    "hour_ny",
    "day_of_week",
    "intraday_pct",
    "dist_sma20_pct",
    "dist_ema20_h_pct",
    "atr_pct",
    "extension_in_atr",
    "dist_day_high_pct",
    "dist_day_low_pct",
    "rs_5d",
    "quality_rs",
    "qqq_intraday_pct",
    "qqq_dist_ema20_pct",
    "qqq_bounce_pct",
    "tim_exp_ret_pct",
    "tim_skew_ratio",
    "tim_early_drop_pct",
    "tim_early_spike_pct",
    "tim_path_long",
    "tim_path_short",
    "stop_dist_pct",
]

CATEGORICAL_FEATURES = ["side", "cluster"]


def evaluate_slice(df_sub: pd.DataFrame, label: str) -> None:
    if df_sub.empty:
        print(f"  {label:<28} | N=    0")
        return
    w = df_sub[df_sub["label_win"] == 1]["pnl_pct"]
    l = df_sub[df_sub["label_win"] == 0]["pnl_pct"]
    pf = w.sum() / abs(l.sum()) if len(l) > 0 and l.sum() != 0 else 999.0
    wr = df_sub["label_win"].mean() * 100.0
    avg_w = w.mean() if not w.empty else 0.0
    avg_l = l.mean() if not l.empty else 0.0
    mean_pnl = df_sub["pnl_pct"].mean()
    sum_pnl = df_sub["pnl_pct"].sum()
    print(
        f"  {label:<28} | N={len(df_sub):>5} | WR={wr:5.1f}% | "
        f"AvgW={avg_w:+.3f}% | AvgL={avg_l:+.3f}% | PF={pf:4.2f} | "
        f"Mean={mean_pnl:+.3f}% | Sum={sum_pnl:+7.2f}%"
    )


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset non trovato in {DATASET_PATH}")

    df = pd.read_parquet(DATASET_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Aggiunge feature derivate di interazione (direzione vs trend/mercato)
    df["side_num"] = np.where(df["side"] == "long", 1.0, -1.0)
    df["dir_intraday_align"] = df["intraday_pct"] * df["side_num"]
    df["dir_qqq_align"] = df["qqq_intraday_pct"] * df["side_num"]
    df["dir_sma20_align"] = df["dist_sma20_pct"] * df["side_num"]
    df["dir_ema20_align"] = df["dist_ema20_h_pct"] * df["side_num"]
    df["dir_rs_align"] = df["rs_5d"] * df["side_num"]
    df["dir_tim_align"] = df["tim_exp_ret_pct"] * df["side_num"]

    extra_features = [
        "dir_intraday_align",
        "dir_qqq_align",
        "dir_sma20_align",
        "dir_ema20_align",
        "dir_rs_align",
        "dir_tim_align",
    ]
    all_features = NUMERIC_FEATURES + extra_features + CATEGORICAL_FEATURES

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category")

    # Split temporale rigoroso (Walk-Forward):
    # Train: primi ~15 mesi | Val (early stopping): mesi 15-18 | Test Blind (OOS): ultimi 6 mesi
    cutoff_val = pd.Timestamp("2026-03-08", tz="UTC")
    cutoff_test = pd.Timestamp("2026-06-08", tz="UTC")

    train_df = df[df["timestamp"] < cutoff_val].copy()
    val_df = df[(df["timestamp"] >= cutoff_val) & (df["timestamp"] < cutoff_test)].copy()
    test_df = df[df["timestamp"] >= cutoff_test].copy()

    print(f"[*] Dataset Totale: {len(df):,} righe")
    print(f"    -> Train ({train_df['date'].min()} -> {train_df['date'].max()}): {len(train_df):,} righe")
    print(f"    -> Val   ({val_df['date'].min()} -> {val_df['date'].max()}): {len(val_df):,} righe")
    print(f"    -> Test  ({test_df['date'].min()} -> {test_df['date'].max()}): {len(test_df):,} righe (BLIND OOS)")

    X_train, y_train = train_df[all_features], train_df["label_win"]
    X_val, y_val = val_df[all_features], val_df["label_win"]
    X_test, y_test = test_df[all_features], test_df["label_win"]

    # Modello altamente regolarizzato per prevenire overfitting su serie finanziarie
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=800,
        learning_rate=0.025,
        max_depth=4,
        num_leaves=15,
        min_child_samples=120,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    test_probs = model.predict_proba(X_test)[:, 1]
    val_probs = model.predict_proba(X_val)[:, 1]

    print(f"\n[*] Best iteration: {model.best_iteration_}")
    print(f"[*] ROC-AUC Val : {roc_auc_score(y_val, val_probs):.4f} | LogLoss: {log_loss(y_val, val_probs):.4f}")
    print(f"[*] ROC-AUC Test: {roc_auc_score(y_test, test_probs):.4f} | LogLoss: {log_loss(y_test, test_probs):.4f}")

    test_df["pred_prob"] = test_probs

    print("\n=== VALUTAZIONE OUT-OF-SAMPLE (ULTIMI 6 MESI MAI VISTI DAL MODELLO) ===")
    evaluate_slice(test_df, "0. BASELINE (Tutti)")
    for th in [0.50, 0.53, 0.55, 0.57, 0.60, 0.63, 0.65]:
        evaluate_slice(test_df[test_df["pred_prob"] >= th], f"LightGBM P(win) >= {th:.2f}")

    print("\n--- BREAKDOWN TEST SET PER LATO (P >= 0.57) ---")
    sub57 = test_df[test_df["pred_prob"] >= 0.57]
    evaluate_slice(sub57[sub57["side"] == "long"], "LONG (P >= 0.57)")
    evaluate_slice(sub57[sub57["side"] == "short"], "SHORT (P >= 0.57)")

    print("\n=== TOP 12 FEATURE IMPORTANCE (GAIN) ===")
    imp = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=all_features).sort_values(ascending=False)
    for feat, val in imp.head(12).items():
        print(f"  {feat:<22}: {val:10.1f}")

    # Salva modello + lista feature
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "features": all_features, "categorical": CATEGORICAL_FEATURES}, f)
    print(f"\n[+] Modello salvato in {MODEL_PATH}")


if __name__ == "__main__":
    main()
