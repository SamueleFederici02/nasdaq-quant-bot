from datetime import date, datetime, time, timedelta

import pytest

from market_clock import NY, MarketClock, MarketSession
from state_store import StateStore, prune_closed_positions


def _session(day, close_hm=(16, 0)):
    return MarketSession(day, datetime.combine(day, time(9, 30), tzinfo=NY),
                         datetime.combine(day, time(*close_hm), tzinfo=NY), "test")


def test_early_close_day_moves_sweep_and_cutoff():
    black_friday = date(2026, 11, 27)
    clock = MarketClock(lambda d: _session(d, (13, 0)))
    at = lambda h, m: datetime.combine(black_friday, time(h, m), tzinfo=NY)

    assert clock.today(at(12, 0)).is_early_close
    assert not clock.is_eod_sweep_window(10, at(12, 49))
    assert clock.is_eod_sweep_window(10, at(12, 50))
    assert clock.is_entry_cutoff(15, at(12, 45))
    assert not clock.is_entry_cutoff(15, at(12, 44))
    # Con l'orario fisso 15:50 questa seduta sarebbe finita senza sweep
    assert clock.is_eod_sweep_window(10, at(15, 0))


def test_regular_day_windows():
    day = date(2026, 12, 9)
    clock = MarketClock(lambda d: _session(d))
    at = lambda h, m: datetime.combine(day, time(h, m), tzinfo=NY)
    assert clock.is_open_buffer(10, at(9, 35))
    assert not clock.is_open_buffer(10, at(9, 40))
    assert not clock.is_eod_sweep_window(10, at(15, 49))
    assert clock.is_eod_sweep_window(10, at(15, 50))


def test_holiday_blocks_entries_and_no_sweep():
    clock = MarketClock(lambda d: None)
    now = datetime(2026, 12, 25, 11, 0, tzinfo=NY)
    assert clock.today(now) is None
    assert clock.is_entry_cutoff(15, now)
    assert not clock.is_eod_sweep_window(10, now)


def test_fetcher_failure_falls_back_and_retries():
    calls = {"n": 0}

    def flaky(d):
        calls["n"] += 1
        raise RuntimeError("API down")

    clock = MarketClock(flaky, retry_seconds=300)
    now = datetime(2026, 12, 9, 11, 0, tzinfo=NY)
    s = clock.today(now)
    assert s is not None and s.open.time() == time(9, 30)
    clock.today(now + timedelta(seconds=10))
    assert calls["n"] == 1  # nessun nuovo tentativo prima di retry_seconds
    clock.today(now + timedelta(seconds=301))
    assert calls["n"] == 2


def test_state_roundtrip_and_prune(tmp_path):
    store = StateStore(tmp_path / "state.json")
    state = store.load()
    state["active_stops"]["NVDA"] = 171.25
    state["entry_prices"]["NVDA"] = 180.0
    state["position_sides"]["NVDA"] = "long"
    state["active_stops"]["AMD"] = 99.0
    state["ticker_cooldowns"]["TSLA"] = datetime(2026, 12, 9, 15, 0)
    state["stopped_trade_info"]["TSLA"] = {"side": "short", "price": 400.0, "date": date(2026, 12, 9)}
    assert store.save(state)
    assert not store.save(state)  # nessuna scrittura se invariato

    loaded = StateStore(tmp_path / "state.json").load()
    assert loaded["active_stops"]["NVDA"] == 171.25
    assert loaded["ticker_cooldowns"]["TSLA"] == datetime(2026, 12, 9, 15, 0)
    assert loaded["stopped_trade_info"]["TSLA"]["date"] == date(2026, 12, 9)

    removed = prune_closed_positions(loaded, ["NVDA"])
    assert removed == ["AMD"]
    assert "AMD" not in loaded["active_stops"] and "NVDA" in loaded["active_stops"]
    assert "TSLA" in loaded["ticker_cooldowns"]  # i cooldown non dipendono dalle posizioni
