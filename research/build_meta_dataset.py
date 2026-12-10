"""
Step 2 della Pipeline Meta-Labeling: Generazione Feature & Simulatore Storico di Trade (Batch Optimized).
Scorre i 24 mesi di dati storici (bars_hourly_24m.parquet & bars_daily_24m.parquet),
calcola tutte le feature contestuali senza look-ahead bias, interroga Timestral-209M
in batch (B, 1, 196) per velocità 15x su CPU, e simula l'esito reale di ogni potenziale
trade (Long & Short) con la stessa logica della strategia live (Cricchetto Infinito, Tenaglia 85%, EOD Sweep).

Supporta checkpoint incrementali per singolo ticker in research/data/checkpoints/.
"""
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import DEFAULT_SYMBOLS, get_symbol_cluster  # noqa: E402
from adaptive_learner import compute_infinite_profit_lock  # noqa: E402
from features import (  # noqa: E402
    TIMESTRAL_CONTEXT_LEN,
    bar_features,
    build_base_features,
    ema_series,
    initial_stop,
    prepare_daily_context,
    prepare_qqq_hourly_context,
    qqq_features_at,
    session_stats,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
CKPT_DIR = DATA_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def simulate_trade_outcome(
    future_bars: pd.DataFrame,
    entry_price: float,
    initial_stop: float,
    is_short: bool,
    min_stop_pct: float = 2.5,
    slippage_pct: float = 0.04,
) -> Dict[str, Any]:
    """Simula fedelmente l'uscita del trade sulle barre orarie future della stessa seduta."""
    if future_bars.empty or entry_price <= 0:
        return {"pnl_pct": 0.0, "label_win": 0, "exit_reason": "no_bars", "mfe_pct": 0.0, "mae_pct": 0.0}

    stop_price = initial_stop
    peak_price = entry_price
    mfe_pct = 0.0
    mae_pct = 0.0
    r_threshold = min_stop_pct * 2.0

    for _, bar in future_bars.iterrows():
        b_high = float(bar["high"])
        b_low = float(bar["low"])
        b_close = float(bar["close"])

        if is_short:
            adv_pct = ((entry_price - b_high) / entry_price) * 100
            fav_pct_bar = ((entry_price - b_low) / entry_price) * 100
            mae_pct = min(mae_pct, adv_pct)
            mfe_pct = max(mfe_pct, fav_pct_bar)

            if b_high >= stop_price:
                net_pnl = ((entry_price - stop_price) / entry_price) * 100 - slippage_pct
                return {"pnl_pct": round(net_pnl, 3), "label_win": 1 if net_pnl > 0.0 else 0, "exit_reason": "stop_or_trailing", "mfe_pct": round(mfe_pct, 3), "mae_pct": round(mae_pct, 3)}
            peak_price = min(peak_price, b_low)
            fav_close = ((entry_price - b_close) / entry_price) * 100
        else:
            adv_pct = ((b_low - entry_price) / entry_price) * 100
            fav_pct_bar = ((b_high - entry_price) / entry_price) * 100
            mae_pct = min(mae_pct, adv_pct)
            mfe_pct = max(mfe_pct, fav_pct_bar)

            if b_low <= stop_price:
                net_pnl = ((stop_price - entry_price) / entry_price) * 100 - slippage_pct
                return {"pnl_pct": round(net_pnl, 3), "label_win": 1 if net_pnl > 0.0 else 0, "exit_reason": "stop_or_trailing", "mfe_pct": round(mfe_pct, 3), "mae_pct": round(mae_pct, 3)}
            peak_price = max(peak_price, b_high)
            fav_close = ((b_close - entry_price) / entry_price) * 100

        lock_eval = compute_infinite_profit_lock(entry_price, peak_price, is_short=is_short, min_trigger_pct=1.0)
        if lock_eval["active"]:
            cand_stop = lock_eval["stop_price"]
            if (is_short and cand_stop < stop_price) or (not is_short and cand_stop > stop_price):
                stop_price = cand_stop

        if fav_close >= r_threshold:
            t_lock_pct = round(fav_close * 0.85, 2)
            t_stop = round(entry_price * (1.0 - t_lock_pct / 100.0) if is_short else entry_price * (1.0 + t_lock_pct / 100.0), 2)
            if (is_short and t_stop < stop_price) or (not is_short and t_stop > stop_price):
                stop_price = t_stop

    last_close = float(future_bars["close"].iloc[-1])
    raw_pnl = ((entry_price - last_close) / entry_price) * 100 if is_short else ((last_close - entry_price) / entry_price) * 100
    net_pnl = raw_pnl - slippage_pct
    return {"pnl_pct": round(net_pnl, 3), "label_win": 1 if net_pnl > 0.0 else 0, "exit_reason": "eod_cash_sweep", "mfe_pct": round(mfe_pct, 3), "mae_pct": round(mae_pct, 3)}


def process_symbol(
    sym: str,
    df_sym: pd.DataFrame,
    daily_ctx: pd.DataFrame,
    qqq_ctx: pd.DataFrame,
    engine,
    ctx_len: int = TIMESTRAL_CONTEXT_LEN,
    batch_size: int = 64,
) -> pd.DataFrame:
    """
    Genera righe di training (feature + target simulato) per un singolo ticker usando batch inference.
    Tutte le feature passano dal modulo condiviso features.py (le stesse funzioni usate dal bot live).
    """
    ckpt_file = CKPT_DIR / f"{sym}.parquet"
    if ckpt_file.exists():
        print(f"  [SKIP] {sym}: checkpoint già presente ({ckpt_file.name})")
        return pd.read_parquet(ckpt_file)

    t0 = time.time()
    df_sym = df_sym.sort_values("timestamp").reset_index(drop=True)
    df_sym["ts_ny"] = pd.to_datetime(df_sym["timestamp"]).dt.tz_convert("America/New_York")
    df_sym["date_str"] = df_sym["ts_ny"].dt.strftime("%Y-%m-%d")

    opens_all = df_sym["open"].values.astype(float)
    closes_all = df_sym["close"].values.astype(float)
    highs_all = df_sym["high"].values.astype(float)
    lows_all = df_sym["low"].values.astype(float)
    dates_all = df_sym["date_str"].values
    regular_all = df_sym["is_regular_session"].values.astype(bool)
    ema20_all = ema_series(closes_all)

    # Step 1: Raccogli tutti i candidati validi e le finestre di lunghezza fissa ctx_len
    candidates = []
    contexts = []
    reg_indices = df_sym.index[df_sym["is_regular_session"]].tolist()

    for i in reg_indices:
        if i < ctx_len:
            continue
        row = df_sym.iloc[i]
        hour_ny = int(row["hour_ny"])
        if hour_ny < 10 or hour_ny >= 15:
            continue

        stats = session_stats(dates_all, regular_all, opens_all, highs_all, lows_all, i)
        if not stats or stats["day_open"] <= 0:
            continue

        ts = row["timestamp"]
        q_feats = qqq_features_at(qqq_ctx, ts)
        if q_feats is None:
            continue

        d_str = row["date_str"]
        future_bars = df_sym[(df_sym["date_str"] == d_str) & (df_sym.index > i) & (df_sym["is_regular_session"])]
        if future_bars.empty:
            continue

        hist_win = closes_all[i - ctx_len + 1:i + 1]
        if len(hist_win) != ctx_len:
            continue

        candidates.append((i, row, d_str, stats, q_feats, ts, future_bars))
        contexts.append(hist_win)

    if not candidates:
        return pd.DataFrame()

    # Step 2: Inferenza Timestral-209M in batch (stessa interpretazione dei quantili del bot live)
    t_preds = engine.predict_quantiles_batch(contexts, prediction_length=6, batch_size=batch_size)

    # Step 3: Costruzione feature + simulazione esito trade
    records: List[Dict[str, Any]] = []
    cluster_name = get_symbol_cluster(sym)

    for (i, row, d_str, stats, q_feats, ts, future_bars), t_res in zip(candidates, t_preds):
        bar = bar_features(closes_all, highs_all, lows_all, ema20_all, i, **stats)
        curr_price = bar["curr_price"]
        intraday_pct = bar["intraday_pct"]
        exp_ret = float(t_res["expected_return_pct"])

        # Pre-filtro largo: simula solo se esiste un minimo bias AI o momentum intraday
        need_long = (exp_ret > 0.10 or intraday_pct >= 1.5)
        need_short = (exp_ret < -0.10 or intraday_pct <= -1.5)
        if not need_long and not need_short:
            continue

        daily = {"sma20_prev": None, "rs_5d": 0.0, "quality_rs": 0.0}
        if daily_ctx is not None and d_str in daily_ctx.index:
            d_row = daily_ctx.loc[d_str]
            daily = {
                "sma20_prev": float(d_row["sma20_prev"]) if pd.notna(d_row["sma20_prev"]) else None,
                "rs_5d": float(d_row["rs_5d"]) if pd.notna(d_row["rs_5d"]) else 0.0,
                "quality_rs": float(d_row["quality_rs"]) if pd.notna(d_row["quality_rs"]) else 0.0,
            }

        base_features = {
            "timestamp": ts,
            "date": d_str,
            "symbol": sym,
            "cluster": cluster_name,
            "curr_price": curr_price,
            **build_base_features(bar, daily, q_feats, t_res,
                                  hour_ny=int(row["hour_ny"]), day_of_week=int(row["ts_ny"].weekday())),
        }

        if need_long:
            st = initial_stop(curr_price, bar["atr"], t_res, "long")
            if 1.4 <= st["stop_dist_pct"] <= 8.5:
                sim_l = simulate_trade_outcome(future_bars, curr_price, st["stop_price"], is_short=False)
                rec_l = dict(base_features)
                rec_l.update({"side": "long", "stop_dist_pct": round(st["stop_dist_pct"], 3), **sim_l})
                records.append(rec_l)

        if need_short:
            st = initial_stop(curr_price, bar["atr"], t_res, "short")
            if 1.4 <= st["stop_dist_pct"] <= 8.5:
                sim_s = simulate_trade_outcome(future_bars, curr_price, st["stop_price"], is_short=True)
                rec_s = dict(base_features)
                rec_s.update({"side": "short", "stop_dist_pct": round(st["stop_dist_pct"], 3), **sim_s})
                records.append(rec_s)

    df_out = pd.DataFrame(records)
    df_out.to_parquet(ckpt_file, index=False)
    elapsed = time.time() - t0
    wr = (df_out["label_win"].mean() * 100.0) if not df_out.empty else 0.0
    print(f"  [+] {sym:<5}: {len(df_out):>4} trade simulati | Win Rate base: {wr:5.1f}% | Tempo: {elapsed:.1f}s")
    return df_out


def main():
    hourly_path = DATA_DIR / "bars_hourly_24m.parquet"
    daily_path = DATA_DIR / "bars_daily_24m.parquet"
    if not hourly_path.exists() or not daily_path.exists():
        raise FileNotFoundError("Esegui prima research/collect_historical_data.py!")

    print("[*] Caricamento dataset Parquet...")
    df_hourly = pd.read_parquet(hourly_path)
    df_daily = pd.read_parquet(daily_path)

    print("[*] Calcolo contesti Daily e QQQ orario (zero look-ahead)...")
    daily_ctx_map = prepare_daily_context(df_daily)
    qqq_ctx = prepare_qqq_hourly_context(df_hourly)

    print("[*] Caricamento Timestral-209M...")
    from timestral_engine import TimestralEngine
    engine = TimestralEngine(model_id="mistralai/Timestral-209M")

    target_symbols = [s for s in DEFAULT_SYMBOLS if s not in ("QQQ", "SPY")]

    all_frames = []
    for sym in target_symbols:
        df_sym = df_hourly[df_hourly["symbol"] == sym]
        if df_sym.empty:
            continue
        res_df = process_symbol(sym, df_sym, daily_ctx_map.get(sym), qqq_ctx, engine)
        if not res_df.empty:
            all_frames.append(res_df)

    if all_frames:
        final_df = pd.concat(all_frames, ignore_index=True)
        final_df.sort_values(["timestamp", "symbol"], inplace=True)
        out_path = DATA_DIR / "meta_dataset.parquet"
        final_df.to_parquet(out_path, index=False)
        print(f"\n[SUCCESS] Dataset Meta-Labeling salvato in {out_path}!")
        print(f"  Totale righe: {len(final_df):,}")
        print(f"  Long: {len(final_df[final_df['side']=='long']):,} | Short: {len(final_df[final_df['side']=='short']):,}")
        print(f"  Win Rate medio grezzo: {final_df['label_win'].mean()*100:.2f}% | PnL medio: {final_df['pnl_pct'].mean():+.3f}%")


if __name__ == "__main__":
    main()
