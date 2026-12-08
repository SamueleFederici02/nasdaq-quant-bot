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

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import DEFAULT_SYMBOLS, get_symbol_cluster  # noqa: E402
from timestral_engine import TimestralEngine  # noqa: E402
from adaptive_learner import compute_infinite_profit_lock  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
CKPT_DIR = DATA_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def compute_atr_from_arrays(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    n = min(period + 1, len(closes))
    if n < 2:
        return float(closes[-1]) * 0.018 if len(closes) > 0 else 1.0
    h = highs[-n + 1:]
    l = lows[-n + 1:]
    prev_c = closes[-n:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return float(np.mean(tr)) if len(tr) > 0 else float(closes[-1]) * 0.018


def parse_timestral_batch(
    engine: TimestralEngine,
    contexts: List[np.ndarray],
    prediction_length: int = 6,
    batch_size: int = 64,
) -> List[Dict[str, Any]]:
    """Esegue inferenza Timestral-209M in batch su una lista di serie di lunghezza fissa."""
    results: List[Dict[str, Any]] = []
    for start in range(0, len(contexts), batch_size):
        chunk = contexts[start:start + batch_size]
        arr = np.stack(chunk, axis=0).astype(np.float32)  # (B, T)
        tensor = torch.from_numpy(arr).unsqueeze(1).to(engine.device)  # (B, 1, T)
        with torch.no_grad():
            forecast = engine.forecaster.forecast(context=tensor, prediction_length=prediction_length)

        q05_all = forecast.quantile(0.05).cpu().numpy()  # (B, 1, H) or (B, H)
        q50_all = forecast.median.cpu().numpy()
        q95_all = forecast.quantile(0.95).cpu().numpy()

        # Normalizza a shape (B, H)
        if q05_all.ndim == 3:
            q05_all = q05_all[:, 0, :]
            q50_all = q50_all[:, 0, :]
            q95_all = q95_all[:, 0, :]

        for k in range(len(chunk)):
            prices = chunk[k]
            last_price = float(prices[-1])
            q05 = q05_all[k]
            q50 = q50_all[k]
            q95 = q95_all[k]

            pred_end = float(q50[-1])
            dyn_stop_long = float(q05[0])
            dyn_stop_short = float(q95[0])
            if dyn_stop_short <= last_price:
                dyn_stop_short = last_price * 1.012
            target_high = float(q95[-1])
            target_low = float(q05[-1])

            exp_ret = ((pred_end - last_price) / last_price) * 100.0
            stop_dist_long_pct = ((last_price - dyn_stop_long) / last_price) * 100.0
            stop_dist_short_pct = ((dyn_stop_short - last_price) / last_price) * 100.0

            q50_list = [float(x) for x in q50]
            early = q50_list[:min(3, len(q50_list))]
            early_drop = max(0.0, ((last_price - min(early)) / last_price) * 100.0)
            early_spike = max(0.0, ((max(early) - last_price) / last_price) * 100.0)

            path_long = (early_drop <= stop_dist_long_pct * 0.8) and (pred_end > q50_list[0])
            path_short = (early_spike <= stop_dist_short_pct * 0.8) and (pred_end < q50_list[0])

            upside = max(0.001, target_high - pred_end)
            downside = max(0.001, pred_end - target_low)
            skew = round(downside / upside, 2)

            results.append({
                "expected_return_pct": round(exp_ret, 2),
                "dynamic_stop_loss": round(dyn_stop_long, 2),
                "dynamic_stop_loss_short": round(dyn_stop_short, 2),
                "skewness_ratio": skew,
                "early_drop_pct": round(early_drop, 2),
                "early_spike_pct": round(early_spike, 2),
                "path_consistent_long": path_long,
                "path_consistent_short": path_short,
            })
    return results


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


def prepare_daily_context(df_daily: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Pre-calcola SMA20 Daily, ATR14 Daily, RS 5d vs QQQ e Quality RS senza look-ahead bias."""
    df_daily = df_daily.copy()
    df_daily["date_str"] = pd.to_datetime(df_daily["timestamp"]).dt.strftime("%Y-%m-%d")
    qqq_d = df_daily[df_daily["symbol"] == "QQQ"].set_index("date_str")
    qqq_ret5 = qqq_d["close"].pct_change(5) * 100.0

    ctx = {}
    for sym, grp in df_daily.groupby("symbol"):
        g = grp.sort_values("date_str").reset_index(drop=True)
        g["sma20_prev"] = g["close"].rolling(20).mean().shift(1)
        g["ret5_prev"] = (g["close"].pct_change(5) * 100.0).shift(1)
        tr = np.maximum(
            g["high"] - g["low"],
            np.maximum(np.abs(g["high"] - g["close"].shift(1)), np.abs(g["low"] - g["close"].shift(1))),
        )
        g["atr14_prev"] = tr.rolling(14).mean().shift(1)
        g["close_prev"] = g["close"].shift(1)
        g["qqq_ret5_prev"] = g["date_str"].map(qqq_ret5.shift(1))
        g["rs_5d"] = g["ret5_prev"] - g["qqq_ret5_prev"]
        norm_atr = (g["atr14_prev"] / g["close_prev"]) * 100.0
        g["quality_rs"] = g["rs_5d"] / np.maximum(norm_atr, 0.5)
        ctx[sym] = g.set_index("date_str")
    return ctx


def prepare_qqq_hourly_context(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """Pre-calcola contesto QQQ orario (intraday_pct, ema20_dist, bounce_from_low)."""
    q = df_hourly[df_hourly["symbol"] == "QQQ"].sort_values("timestamp").copy()
    q["ts_ny"] = pd.to_datetime(q["timestamp"]).dt.tz_convert("America/New_York")
    q["date_str"] = q["ts_ny"].dt.strftime("%Y-%m-%d")
    q["ema20"] = q["close"].ewm(span=20, adjust=False).mean()
    q["dist_ema20_pct"] = ((q["close"] - q["ema20"]) / q["ema20"]) * 100.0

    reg = q[q["is_regular_session"]].copy()
    day_opens = reg.groupby("date_str")["open"].first()
    reg["day_open"] = reg["date_str"].map(day_opens)
    reg["session_low"] = reg.groupby("date_str")["low"].cummin()
    reg["qqq_intraday_pct"] = ((reg["close"] - reg["day_open"]) / reg["day_open"]) * 100.0
    reg["qqq_bounce_pct"] = ((reg["close"] - reg["session_low"]) / reg["session_low"]) * 100.0
    return reg.set_index("timestamp")[["qqq_intraday_pct", "dist_ema20_pct", "qqq_bounce_pct"]]


def process_symbol(
    sym: str,
    df_sym: pd.DataFrame,
    daily_ctx: pd.DataFrame,
    qqq_ctx: pd.DataFrame,
    engine: TimestralEngine,
    ctx_len: int = 196,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Genera righe di training (feature + target simulato) per un singolo ticker usando batch inference."""
    ckpt_file = CKPT_DIR / f"{sym}.parquet"
    if ckpt_file.exists():
        print(f"  [SKIP] {sym}: checkpoint già presente ({ckpt_file.name})")
        return pd.read_parquet(ckpt_file)

    t0 = time.time()
    df_sym = df_sym.sort_values("timestamp").reset_index(drop=True)
    df_sym["ts_ny"] = pd.to_datetime(df_sym["timestamp"]).dt.tz_convert("America/New_York")
    df_sym["date_str"] = df_sym["ts_ny"].dt.strftime("%Y-%m-%d")

    closes_all = df_sym["close"].values
    highs_all = df_sym["high"].values
    lows_all = df_sym["low"].values
    ema20_all = pd.Series(closes_all).ewm(span=20, adjust=False).mean().values

    reg_df = df_sym[df_sym["is_regular_session"]]
    day_opens = reg_df.groupby("date_str")["open"].first().to_dict()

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

        d_str = row["date_str"]
        day_open = day_opens.get(d_str)
        if not day_open or day_open <= 0:
            continue

        ts = row["timestamp"]
        if ts not in qqq_ctx.index:
            continue

        future_bars = df_sym[(df_sym["date_str"] == d_str) & (df_sym.index > i) & (df_sym["is_regular_session"])]
        if future_bars.empty:
            continue

        hist_win = closes_all[i - ctx_len + 1:i + 1]
        if len(hist_win) != ctx_len:
            continue

        candidates.append((i, row, d_str, day_open, ts, future_bars))
        contexts.append(hist_win)

    if not candidates:
        return pd.DataFrame()

    # Step 2: Inferenza Timestral-209M in batch!
    t_preds = parse_timestral_batch(engine, contexts, prediction_length=6, batch_size=batch_size)

    # Step 3: Costruzione feature + simulazione esito trade
    records: List[Dict[str, Any]] = []
    cluster_name = get_symbol_cluster(sym)

    for (i, row, d_str, day_open, ts, future_bars), t_res in zip(candidates, t_preds):
        q_row = qqq_ctx.loc[ts]
        if isinstance(q_row, pd.DataFrame):
            q_row = q_row.iloc[0]

        curr_price = float(row["close"])
        intraday_pct = ((curr_price - day_open) / day_open) * 100.0
        exp_ret = float(t_res["expected_return_pct"])

        # Pre-filtro largo: simula solo se esiste un minimo bias AI o momentum intraday
        need_long = (exp_ret > 0.10 or intraday_pct >= 1.5)
        need_short = (exp_ret < -0.10 or intraday_pct <= -1.5)
        if not need_long and not need_short:
            continue

        hist_start = max(0, i - 196)
        atr = compute_atr_from_arrays(highs_all[hist_start:i + 1], lows_all[hist_start:i + 1], closes_all[hist_start:i + 1])
        atr_pct = (atr / curr_price) * 100.0 if curr_price > 0 else 1.8
        extension_in_atr = abs(curr_price - day_open) / atr if atr > 0 else 0.0

        day_so_far = df_sym[(df_sym["date_str"] == d_str) & (df_sym.index <= i) & (df_sym["is_regular_session"])]
        day_high = float(day_so_far["high"].max()) if not day_so_far.empty else curr_price
        day_low = float(day_so_far["low"].min()) if not day_so_far.empty else curr_price
        dist_day_high_pct = ((day_high - curr_price) / day_high) * 100.0 if day_high > 0 else 0.0
        dist_day_low_pct = ((curr_price - day_low) / day_low) * 100.0 if day_low > 0 else 0.0

        sma20_d = np.nan
        rs_5d = 0.0
        q_rs = 0.0
        if daily_ctx is not None and d_str in daily_ctx.index:
            d_row = daily_ctx.loc[d_str]
            sma20_d = float(d_row["sma20_prev"]) if pd.notna(d_row["sma20_prev"]) else np.nan
            rs_5d = float(d_row["rs_5d"]) if pd.notna(d_row["rs_5d"]) else 0.0
            q_rs = float(d_row["quality_rs"]) if pd.notna(d_row["quality_rs"]) else 0.0

        dist_sma20_pct = ((curr_price - sma20_d) / sma20_d) * 100.0 if pd.notna(sma20_d) and sma20_d > 0 else 0.0
        ema20_h = float(ema20_all[i])
        dist_ema20_h_pct = ((curr_price - ema20_h) / ema20_h) * 100.0 if ema20_h > 0 else 0.0

        cushion = max(curr_price * 0.018, 1.5 * atr)
        base_features = {
            "timestamp": ts,
            "date": d_str,
            "symbol": sym,
            "cluster": cluster_name,
            "hour_ny": int(row["hour_ny"]),
            "day_of_week": int(row["ts_ny"].weekday()),
            "curr_price": curr_price,
            "intraday_pct": round(intraday_pct, 3),
            "dist_sma20_pct": round(dist_sma20_pct, 3),
            "dist_ema20_h_pct": round(dist_ema20_h_pct, 3),
            "atr_pct": round(atr_pct, 3),
            "extension_in_atr": round(extension_in_atr, 3),
            "dist_day_high_pct": round(dist_day_high_pct, 3),
            "dist_day_low_pct": round(dist_day_low_pct, 3),
            "rs_5d": round(rs_5d, 3),
            "quality_rs": round(q_rs, 3),
            "qqq_intraday_pct": round(float(q_row["qqq_intraday_pct"]), 3),
            "qqq_dist_ema20_pct": round(float(q_row["dist_ema20_pct"]), 3),
            "qqq_bounce_pct": round(float(q_row["qqq_bounce_pct"]), 3),
            "tim_exp_ret_pct": exp_ret,
            "tim_skew_ratio": float(t_res["skewness_ratio"]),
            "tim_early_drop_pct": float(t_res["early_drop_pct"]),
            "tim_early_spike_pct": float(t_res["early_spike_pct"]),
            "tim_path_long": int(t_res["path_consistent_long"]),
            "tim_path_short": int(t_res["path_consistent_short"]),
        }

        if need_long:
            stop_long = round(min(t_res["dynamic_stop_loss"], curr_price - cushion), 2)
            stop_dist_long = ((curr_price - stop_long) / curr_price) * 100.0
            if 1.4 <= stop_dist_long <= 8.5:
                sim_l = simulate_trade_outcome(future_bars, curr_price, stop_long, is_short=False)
                rec_l = dict(base_features)
                rec_l.update({"side": "long", "stop_dist_pct": round(stop_dist_long, 3), **sim_l})
                records.append(rec_l)

        if need_short:
            stop_short = round(max(t_res["dynamic_stop_loss_short"], curr_price + cushion), 2)
            stop_dist_short = ((stop_short - curr_price) / curr_price) * 100.0
            if 1.4 <= stop_dist_short <= 8.5:
                sim_s = simulate_trade_outcome(future_bars, curr_price, stop_short, is_short=True)
                rec_s = dict(base_features)
                rec_s.update({"side": "short", "stop_dist_pct": round(stop_dist_short, 3), **sim_s})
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
