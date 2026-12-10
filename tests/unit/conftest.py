"""
Fixture per i test unitari offline (nessuna API, nessun modello reale).

Timestral e torch vengono sostituiti da stub deterministici così si può verificare che
dataset di training e bot live producano esattamente le stesse feature.
Eseguire con:  python -m pytest tests/unit
"""
import contextlib
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))


# ---------------------------------------------------------------------------
# Stub torch / timestral
# ---------------------------------------------------------------------------
class FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def reshape(self, *shape):
        return FakeTensor(self.arr.reshape(*shape))

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.arr, dim))

    def squeeze(self):
        return FakeTensor(self.arr.squeeze())

    def to(self, _device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class FakeForecast:
    def __init__(self, ctx: np.ndarray, horizon: int):
        last = ctx[..., -1:]
        drift = (ctx[..., -1:] - ctx[..., -20:-19]) / ctx[..., -20:-19]
        steps = np.arange(1, horizon + 1, dtype=np.float32)
        self._q50 = last * (1.0 + drift * 0.15 * steps)
        self._width = last * 0.006 * np.sqrt(steps)

    @property
    def median(self):
        return FakeTensor(self._q50)

    def quantile(self, q):
        z = {0.05: -1.0, 0.95: 1.25}[q]
        return FakeTensor(self._q50 + z * self._width)


class FakeForecaster:
    def forecast(self, context, prediction_length):
        return FakeForecast(context.arr, prediction_length)


def _install_stubs():
    if "torch" not in sys.modules:
        torch = types.ModuleType("torch")
        torch.from_numpy = lambda a: FakeTensor(a)
        torch.no_grad = contextlib.nullcontext
        torch.Tensor = FakeTensor
        sys.modules["torch"] = torch
    if "timestral" not in sys.modules:
        timestral = types.ModuleType("timestral")
        timestral.TimestralForecaster = type("TimestralForecaster", (), {})
        sys.modules["timestral"] = timestral


_install_stubs()


@pytest.fixture
def fake_engine():
    from timestral_engine import TimestralEngine

    engine = object.__new__(TimestralEngine)
    engine.model_id = "fake"
    engine.device = "cpu"
    engine.forecaster = FakeForecaster()
    return engine


# ---------------------------------------------------------------------------
# Dati sintetici nel formato del dataset (research/collect_historical_data.py)
# ---------------------------------------------------------------------------
def _make_hourly(symbol: str, days: pd.DatetimeIndex, seed: int, base: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    price = base
    for d in days:
        for hour in range(4, 20):  # 04:00-19:00 NY: pre-market, regolare, after-hours
            ts_ny = pd.Timestamp(d.date()).tz_localize("America/New_York") + pd.Timedelta(hours=hour)
            vol = 0.004 if 10 <= hour <= 15 else 0.0015
            o = price
            c = o * (1 + rng.normal(0.0002, vol))
            h = max(o, c) * (1 + abs(rng.normal(0, vol / 2)))
            low = min(o, c) * (1 - abs(rng.normal(0, vol / 2)))
            rows.append((symbol, ts_ny.tz_convert("UTC"), o, h, low, c, 1000))
            price = c
    df = pd.DataFrame(rows, columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    ts_ny = df["timestamp"].dt.tz_convert("America/New_York")
    df["hour_ny"] = ts_ny.dt.hour
    df["minute_ny"] = ts_ny.dt.minute
    mins = df["hour_ny"] * 60 + df["minute_ny"]
    df["is_regular_session"] = (mins >= 570) & (mins < 960)
    return df


def _daily_from_hourly(df_h: pd.DataFrame) -> pd.DataFrame:
    reg = df_h[df_h["is_regular_session"]].copy()
    reg["d"] = reg["timestamp"].dt.tz_convert("America/New_York").dt.normalize()
    g = reg.groupby(["symbol", "d"])
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(),
        "low": g["low"].min(), "close": g["close"].last(), "volume": g["volume"].sum(),
    }).reset_index()
    out["timestamp"] = out["d"].dt.tz_convert("UTC")  # come Alpaca: mezzanotte NY in UTC
    return out.drop(columns=["d"])


@pytest.fixture(scope="session")
def synthetic_market():
    days = pd.bdate_range("2026-01-05", periods=70)
    df_h = pd.concat([
        _make_hourly("QQQ", days, seed=1, base=500.0),
        _make_hourly("NVDA", days, seed=2, base=180.0),
    ], ignore_index=True)
    return df_h, _daily_from_hourly(df_h)
