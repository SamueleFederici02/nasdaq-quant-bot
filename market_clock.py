"""
Orologio di Mercato: orari reali di apertura/chiusura della seduta di oggi.

Usa il calendario ufficiale di Alpaca, che conosce festività e sedute ridotte
(es. 13:00 NY il giorno dopo il Ringraziamento e la vigilia di Natale). Tutte le finestre
operative del bot (sweep di fine giornata, stop nuovi ingressi, buffer di apertura) sono
espresse in minuti rispetto a questi orari, non più come orari fissi 09:30/15:50.

Ordine di fallback se il calendario Alpaca non risponde:
1. pandas_market_calendars (NYSE), se installato (dipendenza di Lumibot);
2. orario standard 09:30-16:00 nei giorni feriali (con avviso nei log).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Callable, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger("MarketClock")

NY = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class MarketSession:
    day: date
    open: datetime   # timezone-aware (New York)
    close: datetime  # timezone-aware (New York)
    source: str

    @property
    def is_early_close(self) -> bool:
        return self.close.timetz().replace(tzinfo=None) < time(16, 0)


def _alpaca_fetcher(api_key: str, api_secret: str, paper: bool) -> Callable[[date], Optional[MarketSession]]:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetCalendarRequest

    client = TradingClient(api_key, api_secret, paper=paper)

    def fetch(day: date) -> Optional[MarketSession]:
        cal = client.get_calendar(GetCalendarRequest(start=day, end=day))
        for c in cal or []:
            if c.date == day:
                return MarketSession(day, c.open.replace(tzinfo=NY), c.close.replace(tzinfo=NY), "alpaca")
        return None  # nessuna seduta (festivo / weekend)

    return fetch


def _pmc_session(day: date) -> Optional[MarketSession]:
    import pandas_market_calendars as mcal

    sched = mcal.get_calendar("NYSE").schedule(start_date=day, end_date=day)
    if sched.empty:
        return None
    row = sched.iloc[0]
    return MarketSession(
        day,
        row["market_open"].to_pydatetime().astimezone(NY),
        row["market_close"].to_pydatetime().astimezone(NY),
        "pandas_market_calendars",
    )


def _standard_session(day: date) -> Optional[MarketSession]:
    if day.weekday() >= 5:
        return None
    return MarketSession(
        day,
        datetime.combine(day, time(9, 30), tzinfo=NY),
        datetime.combine(day, time(16, 0), tzinfo=NY),
        "standard_fallback",
    )


class MarketClock:
    def __init__(self, fetcher: Optional[Callable[[date], Optional[MarketSession]]] = None,
                 retry_seconds: int = 300):
        self._fetcher = fetcher
        self._cache: dict = {}
        self._fallback_until: dict = {}
        self._retry = timedelta(seconds=retry_seconds)

    @classmethod
    def from_alpaca(cls, api_key: str, api_secret: str, paper: bool = True) -> "MarketClock":
        try:
            return cls(_alpaca_fetcher(api_key, api_secret, paper))
        except Exception as e:
            logger.warning(f"[MARKET CLOCK] Client calendario Alpaca non disponibile ({e}). Uso fallback locale.")
            return cls(None)

    @staticmethod
    def now_ny() -> datetime:
        return datetime.now(NY)

    def session_for(self, day: date, now: Optional[datetime] = None) -> Optional[MarketSession]:
        """Seduta del giorno indicato (None se il mercato è chiuso tutto il giorno)."""
        if day in self._cache:
            return self._cache[day]
        now = now or self.now_ny()
        if day in self._fallback_until and now < self._fallback_until[day]:
            return self._fallback(day)

        if self._fetcher is not None:
            try:
                session = self._fetcher(day)
                self._cache[day] = session
                if session is not None and session.is_early_close:
                    logger.warning(f"[MARKET CLOCK] Seduta RIDOTTA oggi {day}: chiusura alle {session.close.strftime('%H:%M')} NY.")
                return session
            except Exception as e:
                logger.warning(f"[MARKET CLOCK] Calendario Alpaca non raggiungibile ({e}). Fallback temporaneo.")
                self._fallback_until[day] = now + self._retry
        return self._fallback(day)

    def _fallback(self, day: date) -> Optional[MarketSession]:
        try:
            return _pmc_session(day)
        except Exception:
            logger.warning("[MARKET CLOCK] Uso orario standard 09:30-16:00 (festività e sedute ridotte NON riconosciute).")
            return _standard_session(day)

    def today(self, now: Optional[datetime] = None) -> Optional[MarketSession]:
        now = now or self.now_ny()
        return self.session_for(now.astimezone(NY).date(), now)

    def minutes_to_close(self, now: Optional[datetime] = None) -> Optional[float]:
        """Minuti alla chiusura di oggi (negativi se già chiuso). None se oggi non c'è seduta."""
        now = now or self.now_ny()
        s = self.today(now)
        return None if s is None else (s.close - now).total_seconds() / 60.0

    def minutes_since_open(self, now: Optional[datetime] = None) -> Optional[float]:
        """Minuti dall'apertura di oggi (negativi prima dell'apertura). None se oggi non c'è seduta."""
        now = now or self.now_ny()
        s = self.today(now)
        return None if s is None else (now - s.open).total_seconds() / 60.0

    def is_eod_sweep_window(self, minutes_before_close: float, now: Optional[datetime] = None) -> bool:
        """True dagli N minuti prima della chiusura in poi (anche dopo la chiusura)."""
        mtc = self.minutes_to_close(now)
        return mtc is not None and mtc <= minutes_before_close

    def is_entry_cutoff(self, minutes_before_close: float, now: Optional[datetime] = None) -> bool:
        """True se non si possono più aprire nuove posizioni oggi (o se oggi non c'è seduta)."""
        mtc = self.minutes_to_close(now)
        return mtc is None or mtc <= minutes_before_close

    def is_open_buffer(self, buffer_minutes: float, now: Optional[datetime] = None) -> bool:
        """True nei primi N minuti dopo l'apertura (o prima dell'apertura)."""
        mso = self.minutes_since_open(now)
        return mso is not None and mso < buffer_minutes
