"""
Test della gestione stop lato server e delle chiusure sicure in strategy.py,
con un broker finto (nessuna connessione ad Alpaca).
"""
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

pytest.importorskip("lumibot")
pytest.importorskip("alpaca")
pytest.importorskip("finnhub")


class FakeOrder:
    _ids = 0

    def __init__(self, symbol, quantity, side, stop_price=None):
        FakeOrder._ids += 1
        self.identifier = f"o{FakeOrder._ids}"
        self.symbol, self.quantity, self.side, self.stop_price = symbol, quantity, side, stop_price
        self.active = True

    def is_active(self):
        return self.active


def make_strategy(positions=None):
    from state_store import StateStore
    from strategy import NasdaqTimestralStrategy

    s = object.__new__(NasdaqTimestralStrategy)
    s._orders, s.submitted, s.modified, s.cancelled = [], [], [], []
    s._positions = dict(positions or {})
    s._parameters_store = dict(NasdaqTimestralStrategy.parameters)
    s.active_stops, s.entry_prices, s.last_stop_update = {}, {}, {}
    s.pending_order_times, s.ticker_cooldowns = {}, {}
    s.peak_profits, s.max_adverse_excursions = {}, {}
    s.notified_tiers, s.notified_tenaglia, s.stopped_trade_info = {}, {}, {}
    s.position_sides = {}
    s.learner = SimpleNamespace(record_trade_result=lambda **k: s.__dict__.setdefault("learned", []).append(k),
                                clear_peak_price=lambda sym: None, clear_adverse_price=lambda sym: None,
                                get_meta_params=lambda: {})
    s.state_store = StateStore.__new__(StateStore)

    s.get_orders = lambda: [o for o in s._orders if o.active]
    s.create_order = lambda symbol, quantity, side, stop_price=None, time_in_force=None: FakeOrder(symbol, quantity, side, stop_price)

    def submit(o):
        s._orders.append(o)
        s.submitted.append(o)
    s.submit_order = submit

    def cancel(o):
        o.active = False
        s.cancelled.append(o)
    s.cancel_order = cancel

    def modify(o, stop_price=None):
        o.stop_price = stop_price
        s.modified.append((o, stop_price))
    s.modify_order = modify

    s.get_position = lambda sym: (SimpleNamespace(symbol=sym, quantity=s._positions[sym]) if sym in s._positions else None)
    s.get_last_price = lambda sym: 100.0
    return s


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    import strategy
    monkeypatch.setattr(strategy.time, "sleep", lambda *_: None)
    monkeypatch.setattr(strategy, "send_notification", lambda *_a, **_k: None)


def test_server_stop_created_then_only_tightened():
    s = make_strategy({"NVDA": 10})
    s._sync_server_stop("NVDA", 10, False, 95.0)
    assert len(s.submitted) == 1 and s.submitted[0].stop_price == 95.0 and s.submitted[0].side == "sell"

    s._sync_server_stop("NVDA", 10, False, 94.0)      # più largo: ignorato
    assert s.modified == []
    s._sync_server_stop("NVDA", 10, False, 97.5)      # più stretto: aggiornato
    assert s.modified[-1][1] == 97.5
    assert len(s.submitted) == 1


def test_short_server_stop_is_buy_and_tightens_downward():
    s = make_strategy({"AMD": -5})
    s._sync_server_stop("AMD", 5, True, 105.0)
    assert s.submitted[0].side == "buy"
    s._sync_server_stop("AMD", 5, True, 106.0)
    assert s.modified == []
    s._sync_server_stop("AMD", 5, True, 103.0)
    assert s.modified[-1][1] == 103.0


def test_quantity_change_recreates_stop():
    s = make_strategy({"NVDA": 10})
    s._sync_server_stop("NVDA", 10, False, 95.0)
    s._sync_server_stop("NVDA", 7, False, 95.0)
    assert len(s.cancelled) == 1 and s.submitted[-1].quantity == 7


def test_close_skips_when_server_stop_already_filled():
    s = make_strategy({})  # posizione già chiusa dallo stop Alpaca
    s._orders.append(FakeOrder("NVDA", 10, "sell", stop_price=95.0))
    assert s._close_position("NVDA", False, 10) is False
    assert all(o.stop_price is not None for o in s.submitted)  # nessun ordine a mercato inviato


def test_close_cancels_stop_and_sells_remaining_qty():
    s = make_strategy({"NVDA": 6})
    stop = FakeOrder("NVDA", 6, "sell", stop_price=95.0)
    s._orders.append(stop)
    assert s._close_position("NVDA", False, 10) is True
    assert stop in s.cancelled
    assert s.submitted[-1].side == "sell" and s.submitted[-1].quantity == 6


def test_reconcile_records_server_stop_exit_and_cooldown():
    s = make_strategy({})
    s.entry_prices["NVDA"] = 105.0
    s.active_stops["NVDA"] = 100.0
    s.position_sides["NVDA"] = "long"
    s._reconcile_closed_positions([], set())
    assert "NVDA" not in s.entry_prices and "NVDA" not in s.active_stops
    assert s.learned[0]["exit_reason"] == "stop_loss"
    assert s.ticker_cooldowns["NVDA"] > datetime.now() + timedelta(minutes=70)


def test_reconcile_ignores_entry_never_filled():
    s = make_strategy({})
    s.entry_prices["AMD"] = 100.0
    s.active_stops["AMD"] = 97.0
    s._reconcile_closed_positions([], set())
    assert "AMD" not in s.entry_prices
    assert not s.__dict__.get("learned")
    assert "AMD" not in s.ticker_cooldowns
