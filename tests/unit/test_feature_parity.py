"""
Test di parità training/live: per ogni riga del dataset di training, il bot live (con i dati
che avrebbe avuto in quel momento) deve calcolare esattamente le stesse feature.
"""
import numpy as np
import pandas as pd
import pytest

import features as F

TOL = 1e-9


@pytest.fixture(scope="module")
def training_rows(synthetic_market, tmp_path_factory, fake_engine_module):
    import build_meta_dataset as bmd

    df_h, df_d = synthetic_market
    bmd.CKPT_DIR = tmp_path_factory.mktemp("ckpt")
    engine = fake_engine_module
    daily_ctx = F.prepare_daily_context(df_d)
    qqq_ctx = F.prepare_qqq_hourly_context(df_h)
    rows = bmd.process_symbol("NVDA", df_h[df_h["symbol"] == "NVDA"], daily_ctx["NVDA"], qqq_ctx, engine)
    assert len(rows) > 50, "il dataset sintetico deve produrre abbastanza candidati"
    return rows


@pytest.fixture(scope="module")
def fake_engine_module():
    from conftest import FakeForecaster
    from timestral_engine import TimestralEngine

    engine = object.__new__(TimestralEngine)
    engine.device = "cpu"
    engine.forecaster = FakeForecaster()
    return engine


def _live_view(df: pd.DataFrame, symbol: str, now: pd.Timestamp, days: int) -> pd.DataFrame:
    """Quello che Alpaca restituirebbe al bot: candele degli ultimi `days` giorni fino ad adesso."""
    sub = df[(df["symbol"] == symbol) & (df["timestamp"] >= now - pd.Timedelta(days=days)) & (df["timestamp"] <= now)]
    return sub.set_index("timestamp")[["open", "high", "low", "close", "volume"]]


def test_live_features_match_training_dataset(synthetic_market, training_rows, fake_engine_module):
    df_h, df_d = synthetic_market
    sample = training_rows.sample(n=min(40, len(training_rows)), random_state=0)

    for _, row in sample.iterrows():
        ts = pd.Timestamp(row["timestamp"])
        # Il bot gira qualche minuto dopo la chiusura della candela: la candela successiva è in formazione
        now = ts + pd.Timedelta(minutes=67)

        snap = F.hourly_snapshot(_live_view(df_h, "NVDA", now, 28), now_utc=now.to_pydatetime())
        assert snap is not None
        assert snap["timestamp"] == ts, "il bot deve decidere sull'ultima candela COMPLETATA"

        daily_view = df_d[df_d["timestamp"] <= now].set_index("timestamp")
        daily = F.daily_features_asof(daily_view[daily_view["symbol"] == "NVDA"],
                                      daily_view[daily_view["symbol"] == "QQQ"], snap["date_str"])
        qqq_ctx = F.prepare_qqq_hourly_context(F.completed_bars(_live_view(df_h, "QQQ", now, 28), now.to_pydatetime()))
        qqq = F.qqq_features_at(qqq_ctx, ts)
        assert qqq is not None

        t_res = fake_engine_module.predict_quantiles(list(snap["context"]), prediction_length=6)
        live = F.build_base_features(snap, daily, qqq, t_res, snap["hour_ny"], snap["day_of_week"])

        for key in F.BASE_FEATURE_KEYS:
            assert live[key] == pytest.approx(row[key], abs=TOL), f"{key} diverso alle {ts}: live={live[key]} training={row[key]}"

        stop = F.initial_stop(snap["curr_price"], snap["atr"], t_res, row["side"])
        assert round(stop["stop_dist_pct"], 3) == pytest.approx(row["stop_dist_pct"], abs=TOL)


def test_incomplete_bar_is_ignored(synthetic_market):
    df_h, _ = synthetic_market
    nvda = df_h[df_h["symbol"] == "NVDA"].set_index("timestamp")
    bar_start = nvda.index[405]  # candela a metà giornata (non la prima dopo il weekend)
    now = bar_start + pd.Timedelta(minutes=30)  # candela delle bar_start ancora aperta
    done = F.completed_bars(nvda[nvda.index <= now], now.to_pydatetime())
    assert done.index[-1] == bar_start - pd.Timedelta(hours=1)


def test_no_snapshot_before_first_regular_bar_completes(synthetic_market):
    df_h, _ = synthetic_market
    nvda = df_h[df_h["symbol"] == "NVDA"].set_index("timestamp")
    day = pd.Timestamp("2026-03-10 09:45", tz="America/New_York").tz_convert("UTC")
    snap = F.hourly_snapshot(nvda[nvda.index <= day], now_utc=day.to_pydatetime())
    assert snap is None  # la prima candela regolare (10:00) non è ancora chiusa


def test_atr_has_no_floor():
    highs = np.full(20, 100.2)
    lows = np.full(20, 99.8)
    closes = np.full(20, 100.0)
    assert F.hourly_atr(highs, lows, closes) == pytest.approx(0.4)


def test_directional_features():
    df = pd.DataFrame([{"side": "short", "intraday_pct": 1.0, "qqq_intraday_pct": -0.5, "dist_sma20_pct": 2.0,
                        "dist_ema20_h_pct": 0.3, "rs_5d": -1.0, "tim_exp_ret_pct": -0.8}])
    out = F.add_directional_features(df)
    assert out.loc[0, "dir_intraday_align"] == -1.0
    assert out.loc[0, "dir_tim_align"] == pytest.approx(0.8)
