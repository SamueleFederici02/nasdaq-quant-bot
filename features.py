"""
Feature Store condiviso: UNICA definizione delle feature usate dal Meta-Judge LightGBM.

Questo modulo viene importato sia dalla pipeline di ricerca (research/build_meta_dataset.py,
research/train_meta_model.py) sia dal bot live (strategy.py, meta_judge.py). In questo modo
le feature viste dal modello in produzione sono calcolate esattamente come quelle su cui è
stato addestrato (nessun train/serve skew).

Convenzioni (identiche al dataset di training):
- Candele orarie Alpaca (incluse le ore extended), timestamp = inizio candela.
- Sessione regolare = candele il cui inizio cade in [09:30, 16:00) New York. Con candele
  orarie allineate all'ora piena significa le candele delle 10:00 ... 15:00.
- Si usano SOLO candele completate: la decisione viene presa alla chiusura della candela,
  come nel simulatore storico.
- Apertura di giornata = open della prima candela regolare del giorno (la 10:00).
- Massimo/minimo di giornata = max/min delle candele regolari di oggi fino alla corrente.
- ATR orario = media semplice degli ultimi 14 True Range, SENZA pavimento percentuale.
- Feature giornaliere (SMA20, RS 5 giorni, Quality RS) calcolate solo su giorni chiusi
  (fino a ieri): nessuna candela giornaliera parziale.

Il modulo dipende solo da numpy/pandas, così si può testare senza broker né modelli.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

NY_TZ = "America/New_York"
REGULAR_START_MIN = 9 * 60 + 30
REGULAR_END_MIN = 16 * 60
BAR_DURATION = timedelta(hours=1)

TIMESTRAL_CONTEXT_LEN = 196   # lunghezza contesto Timestral usata in training
ATR_PERIOD = 14
EMA_SPAN = 20

# Parametri dello stop iniziale usati dal simulatore di training
TRAINING_MIN_STOP_PCT = 1.8
TRAINING_ATR_MULTIPLIER = 1.5

# Ordine delle colonne base del dataset (prima di side/stop_dist_pct e delle feature direzionali)
BASE_FEATURE_KEYS = [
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
]

DIRECTIONAL_FEATURES = {
    "dir_intraday_align": "intraday_pct",
    "dir_qqq_align": "qqq_intraday_pct",
    "dir_sma20_align": "dist_sma20_pct",
    "dir_ema20_align": "dist_ema20_h_pct",
    "dir_rs_align": "rs_5d",
    "dir_tim_align": "tim_exp_ret_pct",
}


# ---------------------------------------------------------------------------
# Sessione e candele
# ---------------------------------------------------------------------------
def regular_session_mask(ts_ny: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """True per le candele il cui inizio cade nella sessione regolare [09:30, 16:00) NY."""
    idx = pd.DatetimeIndex(ts_ny)
    mins = idx.hour * 60 + idx.minute
    return np.asarray((mins >= REGULAR_START_MIN) & (mins < REGULAR_END_MIN))


def normalize_bars(df: pd.DataFrame, symbol: Optional[str] = None) -> pd.DataFrame:
    """
    Converte la risposta Alpaca (MultiIndex symbol/timestamp oppure indice timestamp)
    in un DataFrame con indice DatetimeIndex UTC ordinato.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    out = df
    if isinstance(out.index, pd.MultiIndex):
        if symbol is not None and symbol in out.index.get_level_values(0):
            out = out.xs(symbol, level=0)
        else:
            out = out.droplevel(0)
    out = out.copy()
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out.index = idx
    return out.sort_index()


def completed_bars(df: pd.DataFrame, now_utc: Optional[datetime] = None) -> pd.DataFrame:
    """Scarta l'eventuale candela oraria ancora in formazione (inizio + 1h > adesso)."""
    if df is None or df.empty:
        return df
    now_utc = now_utc or datetime.now(timezone.utc)
    now_ts = pd.Timestamp(now_utc)
    now_ts = now_ts.tz_localize("UTC") if now_ts.tz is None else now_ts.tz_convert("UTC")
    return df[df.index + BAR_DURATION <= now_ts]


def hourly_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = ATR_PERIOD) -> float:
    """ATR orario: media degli ultimi `period` True Range (nessun pavimento percentuale)."""
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    closes = np.asarray(closes, dtype=float)
    n = min(period + 1, len(closes))
    if n < 2:
        return float(closes[-1]) * 0.018 if len(closes) > 0 else 1.0
    h = highs[-n + 1:]
    l = lows[-n + 1:]
    prev_c = closes[-n:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return float(np.mean(tr)) if len(tr) > 0 else float(closes[-1]) * 0.018


def ema_series(closes: np.ndarray, span: int = EMA_SPAN) -> np.ndarray:
    return pd.Series(np.asarray(closes, dtype=float)).ewm(span=span, adjust=False).mean().values


def session_stats(date_strs: np.ndarray, is_regular: np.ndarray, opens: np.ndarray,
                  highs: np.ndarray, lows: np.ndarray, i: int) -> Optional[Dict[str, float]]:
    """Apertura, massimo e minimo delle candele regolari del giorno della candela i, fino a i inclusa."""
    idx = np.arange(len(date_strs))
    mask = (date_strs == date_strs[i]) & is_regular & (idx <= i)
    if not mask.any():
        return None
    return {
        "day_open": float(opens[mask][0]),
        "day_high": float(highs[mask].max()),
        "day_low": float(lows[mask].min()),
    }


def bar_features(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, ema20: np.ndarray,
                 i: int, day_open: float, day_high: float, day_low: float) -> Dict[str, float]:
    """Feature di prezzo calcolate alla chiusura della candela i."""
    curr_price = float(closes[i])
    hist_start = max(0, i - TIMESTRAL_CONTEXT_LEN)
    atr = hourly_atr(highs[hist_start:i + 1], lows[hist_start:i + 1], closes[hist_start:i + 1])
    ema20_h = float(ema20[i])
    return {
        "curr_price": curr_price,
        "atr": atr,
        "atr_pct": (atr / curr_price) * 100.0 if curr_price > 0 else 1.8,
        "intraday_pct": ((curr_price - day_open) / day_open) * 100.0 if day_open > 0 else 0.0,
        "extension_in_atr": abs(curr_price - day_open) / atr if atr > 0 else 0.0,
        "ema20_h": ema20_h,
        "dist_ema20_h_pct": ((curr_price - ema20_h) / ema20_h) * 100.0 if ema20_h > 0 else 0.0,
        "day_open": day_open,
        "day_high": day_high,
        "day_low": day_low,
        "dist_day_high_pct": ((day_high - curr_price) / day_high) * 100.0 if day_high > 0 else 0.0,
        "dist_day_low_pct": ((curr_price - day_low) / day_low) * 100.0 if day_low > 0 else 0.0,
    }


def hourly_snapshot(df_bars: pd.DataFrame, now_utc: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """
    Snapshot live alla chiusura dell'ultima candela oraria COMPLETATA.
    Restituisce None se mancano dati o se l'ultima candela non è di sessione regolare
    (il modello è stato addestrato solo su ingressi a chiusura di candele regolari).
    """
    df = completed_bars(normalize_bars(df_bars), now_utc)
    if df is None or len(df) < TIMESTRAL_CONTEXT_LEN:
        return None
    ts_ny = df.index.tz_convert(NY_TZ)
    is_regular = regular_session_mask(ts_ny)
    i = len(df) - 1
    if not is_regular[i]:
        return None
    date_strs = np.asarray(ts_ny.strftime("%Y-%m-%d"))
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    stats = session_stats(date_strs, is_regular, opens, highs, lows, i)
    if stats is None or stats["day_open"] <= 0:
        return None
    feats = bar_features(closes, highs, lows, ema_series(closes), i, **stats)
    feats.update({
        "timestamp": df.index[i],
        "date_str": date_strs[i],
        "hour_ny": int(ts_ny[i].hour),
        "day_of_week": int(ts_ny[i].weekday()),
        "context": closes[-TIMESTRAL_CONTEXT_LEN:].astype(np.float32),
        "bars": df,
    })
    return feats


# ---------------------------------------------------------------------------
# Feature giornaliere (solo giorni chiusi)
# ---------------------------------------------------------------------------
def daily_raw_frame(df_daily_sym: pd.DataFrame) -> pd.DataFrame:
    """
    Metriche giornaliere a fine giornata (non traslate), indicizzate per data 'YYYY-MM-DD'.
    Accetta una colonna 'timestamp' oppure un indice temporale.
    """
    g = df_daily_sym.copy()
    if "timestamp" in g.columns:
        ts = pd.to_datetime(g["timestamp"])
    else:
        ts = pd.to_datetime(g.index)
        g = g.reset_index(drop=True)
    g["date_str"] = pd.DatetimeIndex(ts).strftime("%Y-%m-%d")
    g = g.sort_values("date_str").reset_index(drop=True)
    g["sma20"] = g["close"].rolling(20).mean()
    g["ret5"] = g["close"].pct_change(5) * 100.0
    tr = np.maximum(
        g["high"] - g["low"],
        np.maximum(np.abs(g["high"] - g["close"].shift(1)), np.abs(g["low"] - g["close"].shift(1))),
    )
    g["atr14"] = tr.rolling(14).mean()
    return g.set_index("date_str")[["close", "high", "low", "sma20", "ret5", "atr14"]]


def _quality_rs(rs: float, atr14_prev: float, close_prev: float) -> float:
    norm_atr = (atr14_prev / close_prev) * 100.0
    return rs / max(norm_atr, 0.5)


def prepare_daily_context(df_daily: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Versione vettoriale per il training: per ogni data d usa i valori di fine giornata
    del giorno di borsa precedente (shift 1). Colonne: sma20_prev, rs_5d, quality_rs.
    """
    qqq_raw = daily_raw_frame(df_daily[df_daily["symbol"] == "QQQ"])
    qqq_ret5_prev = qqq_raw["ret5"].shift(1)

    ctx = {}
    for sym, grp in df_daily.groupby("symbol"):
        raw = daily_raw_frame(grp)
        g = pd.DataFrame(index=raw.index)
        g["sma20_prev"] = raw["sma20"].shift(1)
        g["ret5_prev"] = raw["ret5"].shift(1)
        g["atr14_prev"] = raw["atr14"].shift(1)
        g["close_prev"] = raw["close"].shift(1)
        g["qqq_ret5_prev"] = g.index.map(qqq_ret5_prev)
        g["rs_5d"] = g["ret5_prev"] - g["qqq_ret5_prev"]
        norm_atr = (g["atr14_prev"] / g["close_prev"]) * 100.0
        g["quality_rs"] = g["rs_5d"] / np.maximum(norm_atr, 0.5)
        ctx[sym] = g
    return ctx


def _clean(v: Any, default: Optional[float]) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if np.isnan(f) else f


def daily_features_asof(df_daily_sym: pd.DataFrame, df_daily_qqq: pd.DataFrame, as_of_date: str) -> Dict[str, Optional[float]]:
    """
    Versione live: feature giornaliere per la data `as_of_date` usando solo i giorni
    chiusi precedenti (stessa semantica di prepare_daily_context).
    """
    out = {"sma20_prev": None, "rs_5d": 0.0, "quality_rs": 0.0}
    if df_daily_sym is None or df_daily_sym.empty:
        return out
    raw = daily_raw_frame(df_daily_sym)
    raw = raw[raw.index < as_of_date]
    if raw.empty:
        return out
    last = raw.iloc[-1]
    out["sma20_prev"] = _clean(last["sma20"], None)

    qqq_ret5 = np.nan
    if df_daily_qqq is not None and not df_daily_qqq.empty:
        q_raw = daily_raw_frame(df_daily_qqq)
        q_raw = q_raw[q_raw.index < as_of_date]
        if not q_raw.empty:
            qqq_ret5 = q_raw["ret5"].iloc[-1]
    rs = float(last["ret5"]) - float(qqq_ret5)
    out["rs_5d"] = _clean(rs, 0.0)
    q_rs = _quality_rs(rs, float(last["atr14"]), float(last["close"])) if last["close"] else np.nan
    out["quality_rs"] = _clean(q_rs, 0.0)
    return out


# ---------------------------------------------------------------------------
# Contesto QQQ orario
# ---------------------------------------------------------------------------
def prepare_qqq_hourly_context(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Contesto QQQ per ogni candela regolare (indice = timestamp):
    qqq_intraday_pct, dist_ema20_pct, qqq_bounce_pct.
    Accetta il formato del dataset (colonne symbol/timestamp) oppure le candele del solo QQQ
    con indice temporale.
    """
    if "symbol" in df_hourly.columns:
        q = df_hourly[df_hourly["symbol"] == "QQQ"].sort_values("timestamp").copy()
        q["timestamp"] = pd.to_datetime(q["timestamp"], utc=True)
    else:
        q = normalize_bars(df_hourly).copy()
        q["timestamp"] = q.index
        q = q.reset_index(drop=True)
    q["ts_ny"] = pd.to_datetime(q["timestamp"]).dt.tz_convert(NY_TZ)
    q["date_str"] = q["ts_ny"].dt.strftime("%Y-%m-%d")
    q["ema20"] = q["close"].ewm(span=EMA_SPAN, adjust=False).mean()
    q["dist_ema20_pct"] = ((q["close"] - q["ema20"]) / q["ema20"]) * 100.0
    q["is_regular_session"] = regular_session_mask(q["ts_ny"])

    reg = q[q["is_regular_session"]].copy()
    day_opens = reg.groupby("date_str")["open"].first()
    reg["day_open"] = reg["date_str"].map(day_opens)
    reg["session_low"] = reg.groupby("date_str")["low"].cummin()
    reg["qqq_intraday_pct"] = ((reg["close"] - reg["day_open"]) / reg["day_open"]) * 100.0
    reg["qqq_bounce_pct"] = ((reg["close"] - reg["session_low"]) / reg["session_low"]) * 100.0
    return reg.set_index("timestamp")[["qqq_intraday_pct", "dist_ema20_pct", "qqq_bounce_pct"]]


def qqq_features_at(qqq_ctx: pd.DataFrame, ts: pd.Timestamp) -> Optional[Dict[str, float]]:
    """Riga di contesto QQQ alla stessa candela del titolo (None se assente)."""
    if qqq_ctx is None or qqq_ctx.empty or ts not in qqq_ctx.index:
        return None
    row = qqq_ctx.loc[ts]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return {
        "qqq_intraday_pct": float(row["qqq_intraday_pct"]),
        "qqq_dist_ema20_pct": float(row["dist_ema20_pct"]),
        "qqq_bounce_pct": float(row["qqq_bounce_pct"]),
    }


# ---------------------------------------------------------------------------
# Stop iniziale e riga feature per il Meta-Judge
# ---------------------------------------------------------------------------
def initial_stop(curr_price: float, atr: float, t_res: Dict[str, Any], side: str,
                 min_stop_pct: float = TRAINING_MIN_STOP_PCT,
                 atr_multiplier: float = TRAINING_ATR_MULTIPLIER) -> Dict[str, float]:
    """Stop iniziale: il più largo tra il quantile Timestral e il cuscinetto ATR."""
    cushion = max(curr_price * (min_stop_pct / 100.0), atr_multiplier * atr)
    if side == "long":
        stop = round(min(t_res["dynamic_stop_loss"], curr_price - cushion), 2)
        dist = curr_price - stop
    else:
        stop = round(max(t_res["dynamic_stop_loss_short"], curr_price + cushion), 2)
        dist = stop - curr_price
    return {
        "stop_price": stop,
        "risk_distance": dist,
        "stop_dist_pct": (dist / curr_price) * 100.0 if curr_price > 0 else 0.0,
        "cushion": cushion,
    }


def build_base_features(bar: Dict[str, Any], daily: Dict[str, Any], qqq: Dict[str, float],
                        t_res: Dict[str, Any], hour_ny: int, day_of_week: int) -> Dict[str, Any]:
    """Riga di feature base (stessi nomi e arrotondamenti del dataset di training)."""
    curr_price = bar["curr_price"]
    sma20_d = daily.get("sma20_prev")
    if sma20_d is None or (isinstance(sma20_d, float) and np.isnan(sma20_d)):
        dist_sma20_pct = 0.0
    else:
        dist_sma20_pct = ((curr_price - sma20_d) / sma20_d) * 100.0 if sma20_d > 0 else 0.0
    return {
        "hour_ny": int(hour_ny),
        "day_of_week": int(day_of_week),
        "intraday_pct": round(bar["intraday_pct"], 3),
        "dist_sma20_pct": round(dist_sma20_pct, 3),
        "dist_ema20_h_pct": round(bar["dist_ema20_h_pct"], 3),
        "atr_pct": round(bar["atr_pct"], 3),
        "extension_in_atr": round(bar["extension_in_atr"], 3),
        "dist_day_high_pct": round(bar["dist_day_high_pct"], 3),
        "dist_day_low_pct": round(bar["dist_day_low_pct"], 3),
        "rs_5d": round(float(daily.get("rs_5d") or 0.0), 3),
        "quality_rs": round(float(daily.get("quality_rs") or 0.0), 3),
        "qqq_intraday_pct": round(float(qqq["qqq_intraday_pct"]), 3),
        "qqq_dist_ema20_pct": round(float(qqq["qqq_dist_ema20_pct"]), 3),
        "qqq_bounce_pct": round(float(qqq["qqq_bounce_pct"]), 3),
        "tim_exp_ret_pct": float(t_res["expected_return_pct"]),
        "tim_skew_ratio": float(t_res["skewness_ratio"]),
        "tim_early_drop_pct": float(t_res["early_drop_pct"]),
        "tim_early_spike_pct": float(t_res["early_spike_pct"]),
        "tim_path_long": int(t_res["path_consistent_long"]),
        "tim_path_short": int(t_res["path_consistent_short"]),
    }


def add_directional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge le feature di interazione direzione x trend (usate in training e live)."""
    side_num = np.where(df["side"].astype(str).str.lower() == "long", 1.0, -1.0)
    df["side_num"] = side_num
    for new_col, src in DIRECTIONAL_FEATURES.items():
        df[new_col] = df[src].astype(float) * side_num
    return df
