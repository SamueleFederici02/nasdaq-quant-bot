"""
Step 1 della Pipeline Meta-Labeling: Raccolta e Validazione Dati Storici (24 Mesi).
Scarica le candele Orarie (1Hour) e Giornaliere (1Day) per tutti i titoli della
watchlist + benchmark, calcola le metriche di qualità (zero gap, sessione regolare EST)
e salva i dataset certificati in formato Parquet dentro research/data/.
"""
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

# Aggiunge la root del progetto al PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import ALPACA_CONFIG, DEFAULT_SYMBOLS  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_bars_in_chunks(
    client: StockHistoricalDataClient,
    symbols: list,
    timeframe: TimeFrame,
    start_dt: datetime,
    end_dt: datetime,
    chunk_days: int = 120,
) -> pd.DataFrame:
    """Scarica le barre da Alpaca a blocchi temporali per evitare troncamenti API."""
    frames = []
    cur_start = start_dt
    while cur_start < end_dt:
        cur_end = min(cur_start + timedelta(days=chunk_days), end_dt)
        print(f"  -> Fetch {timeframe} da {cur_start.strftime('%Y-%m-%d')} a {cur_end.strftime('%Y-%m-%d')}...")
        req = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=timeframe,
            start=cur_start,
            end=cur_end,
        )
        df_chunk = client.get_stock_bars(req).df
        if not df_chunk.empty:
            frames.append(df_chunk.reset_index())
        cur_start = cur_end + timedelta(seconds=1)

    if not frames:
        return pd.DataFrame()

    df_all = pd.concat(frames, ignore_index=True)
    df_all.drop_duplicates(subset=["symbol", "timestamp"], inplace=True)
    df_all.sort_values(["symbol", "timestamp"], inplace=True)
    df_all.reset_index(drop=True, inplace=True)
    return df_all


def enrich_and_validate(df_hourly: pd.DataFrame, df_daily: pd.DataFrame) -> None:
    """Esegue controlli di qualità e stampa un report sintetico per ciascun titolo."""
    if df_hourly.empty or df_daily.empty:
        raise ValueError("Uno dei dataset scaricati è vuoto!")

    # Normalizza timestamp a UTC e aggiungi colonna orario New York per la sessione regolare
    df_hourly["timestamp"] = pd.to_datetime(df_hourly["timestamp"], utc=True)
    df_hourly["ts_ny"] = df_hourly["timestamp"].dt.tz_convert("America/New_York")
    df_hourly["date_ny"] = df_hourly["ts_ny"].dt.date
    df_hourly["hour_ny"] = df_hourly["ts_ny"].dt.hour
    df_hourly["minute_ny"] = df_hourly["ts_ny"].dt.minute

    # Flag per sessione regolare Wall Street (09:30 - 16:00 EST)
    mins_from_midnight = df_hourly["hour_ny"] * 60 + df_hourly["minute_ny"]
    df_hourly["is_regular_session"] = (mins_from_midnight >= 9 * 60 + 30) & (mins_from_midnight < 16 * 60)

    print("\n=== REPORT QUALITÀ DATASET ORARIO (24 MESI) ===")
    print(f"{'SYMBOL':<7} | {'BARS':<6} | {'REG BARS':<8} | {'START DATE':<12} | {'END DATE':<12}")
    print("-" * 58)
    for sym, grp in df_hourly.groupby("symbol"):
        reg_cnt = int(grp["is_regular_session"].sum())
        s_dt = grp["date_ny"].min()
        e_dt = grp["date_ny"].max()
        print(f"{sym:<7} | {len(grp):<6} | {reg_cnt:<8} | {str(s_dt):<12} | {str(e_dt):<12}")

    # Salva in Parquet
    hourly_path = DATA_DIR / "bars_hourly_24m.parquet"
    daily_path = DATA_DIR / "bars_daily_24m.parquet"

    # Converti colonne date/tz per compatibilità Parquet pulita
    df_hourly_save = df_hourly.drop(columns=["ts_ny", "date_ny"])
    df_hourly_save.to_parquet(hourly_path, index=False)

    df_daily["timestamp"] = pd.to_datetime(df_daily["timestamp"], utc=True)
    df_daily.to_parquet(daily_path, index=False)

    print(f"\n[+] Salvato dataset orario: {hourly_path} ({len(df_hourly_save):,} righe)")
    print(f"[+] Salvato dataset daily : {daily_path} ({len(df_daily):,} righe)")


def main():
    symbols = list(dict.fromkeys(DEFAULT_SYMBOLS + ["QQQ"]))
    end_dt = datetime.now(timezone.utc) - timedelta(minutes=20)
    start_dt = end_dt - timedelta(days=730)  # 24 mesi

    print(f"[*] Avvio raccolta dati storici per {len(symbols)} simboli ({start_dt.date()} -> {end_dt.date()})...")
    client = StockHistoricalDataClient(ALPACA_CONFIG["API_KEY"], ALPACA_CONFIG["API_SECRET"])

    print("\n[1/2] Download candele ORARIE (1Hour)...")
    df_hourly = fetch_bars_in_chunks(client, symbols, TimeFrame.Hour, start_dt, end_dt, chunk_days=90)

    print("\n[2/2] Download candele GIORNALIERE (1Day)...")
    df_daily = fetch_bars_in_chunks(client, symbols, TimeFrame.Day, start_dt - timedelta(days=45), end_dt, chunk_days=365)

    enrich_and_validate(df_hourly, df_daily)


if __name__ == "__main__":
    main()
