"""
Strategia Quantitativa Nasdaq-100: Timestral-209M + Scudo News + Money Management (Regola 1%).
Implementata su framework Lumibot per esecuzione pulita e robusta su Alpaca Paper.
"""
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any
import pandas as pd
import numpy as np

from lumibot.strategies.strategy import Strategy
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from config import ALPACA_CONFIG, RISK_CONFIG, DEFAULT_SYMBOLS, get_symbol_cluster
from timestral_engine import TimestralEngine
from news_guardian import NewsGuardian
from notifier import send_notification
from adaptive_learner import AdaptiveLearner, compute_infinite_profit_lock
from meta_judge import MetaJudge
from features import (
    TIMESTRAL_CONTEXT_LEN,
    build_base_features,
    completed_bars,
    daily_features_asof,
    hourly_snapshot,
    initial_stop,
    normalize_bars,
    prepare_qqq_hourly_context,
    qqq_features_at,
)
from market_clock import MarketClock
from state_store import StateStore, prune_closed_positions

logger = logging.getLogger("NasdaqTimestralStrategy")

def compute_atr(df_sym, period: int = 14, default_pct: float = 0.018) -> float:
    """
    ATR orario CON pavimento percentuale (max(ATR, prezzo * default_pct)).
    Usato solo per la gestione delle uscite e per il filtro anti-esaurimento, le cui soglie
    sono state tarate su questo valore. Le feature del Meta-Judge e lo stop iniziale usano
    invece l'ATR vero di features.py (come nel dataset di training).
    """
    try:
        highs = df_sym["high"].tolist()
        lows = df_sym["low"].tolist()
        closes = df_sym["close"].tolist()
        curr_price = float(closes[-1])
        tr_list = []
        n = min(period + 1, len(closes))
        for i in range(1, n):
            h = float(highs[-i])
            l = float(lows[-i])
            prev_c = float(closes[-i - 1])
            tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
            tr_list.append(tr)
        if tr_list:
            atr = sum(tr_list) / len(tr_list)
            return max(atr, curr_price * default_pct)
        return curr_price * default_pct
    except Exception:
        closes = df_sym["close"].tolist() if "close" in df_sym else [100.0]
        return float(closes[-1]) * default_pct

def extract_regular_market_open(df: pd.DataFrame) -> float:
    """
    Estrae il prezzo di apertura della sessione regolare di Wall Street (09:30 EST)
    per la giornata odierna, evitando distorsioni dovute al gap pre-market delle 04:00 AM.
    """
    if df is None or df.empty:
        return 100.0
    try:
        idx_ny = df.index.tz_convert('America/New_York') if df.index.tz is not None else df.index
        today_mask = (idx_ny.date == idx_ny[-1].date())
        reg_mask = today_mask & (idx_ny.hour >= 9)
        df_reg = df[reg_mask]
        if not df_reg.empty:
            return float(df_reg["open"].iloc[0])
        elif today_mask.any():
            return float(df[today_mask]["open"].iloc[0])
    except Exception:
        pass
    return float(df["open"].iloc[-min(7, len(df))])

class NasdaqTimestralStrategy(Strategy):
    parameters = {
        "symbols": DEFAULT_SYMBOLS,
        "sleeptime": "30S",                                  # Frequenza del ciclo di monitoraggio
        "risk_pct": RISK_CONFIG["MAX_RISK_PER_TRADE"],       # 1% capitale a rischio Long
        "short_risk_pct": RISK_CONFIG["MAX_RISK_PER_SHORT"], # 0.5% capitale a rischio Short
        "max_cap": RISK_CONFIG["MAX_POSITION_CAP"],          # Cap 20% su singolo titolo Long
        "short_max_cap": RISK_CONFIG["MAX_SHORT_CAP"],       # Cap 10% su singolo titolo Short
        "cash_buffer": RISK_CONFIG["MIN_CASH_BUFFER"],       # Almeno 30% in cash
        "max_positions": RISK_CONFIG["MAX_OPEN_POSITIONS"],  # Massimo 4 titoli contemporanei
        "max_portfolio_var_pct": RISK_CONFIG.get("MAX_PORTFOLIO_VAR_PCT", 0.025), # 2.5% VaR 95% 1-day budget
        "max_cluster_positions": RISK_CONFIG.get("MAX_CLUSTER_POSITIONS", 2),     # max 2 posizioni per cluster di settore
        "correlation_threshold": RISK_CONFIG.get("CORRELATION_THRESHOLD", 0.65),  # soglia correlazione elevata (taglio 40% size)
        "close_positions_at_eod": RISK_CONFIG.get("CLOSE_POSITIONS_AT_EOD", True), # Flat cash overnight anti-gap
        "eod_close_minutes_before_close": RISK_CONFIG.get("EOD_CLOSE_MINUTES_BEFORE_CLOSE", 10),   # Sweep N min prima della chiusura reale
        "eod_no_new_minutes_before_close": RISK_CONFIG.get("EOD_NO_NEW_MINUTES_BEFORE_CLOSE", 15), # Blocco ingressi N min prima della chiusura reale
        "server_stop_time_in_force": RISK_CONFIG.get("SERVER_STOP_TIME_IN_FORCE", "gtc"),           # Stop lato server Alpaca
        "bars_cache_seconds": RISK_CONFIG.get("BARS_CACHE_SECONDS", 180),                            # Cache candele orarie
        "profit_reentry_cooldown_min": RISK_CONFIG.get("PROFIT_REENTRY_COOLDOWN_MIN", 15), # Minuti di pausa post gain/BE
        "crypto_size_multiplier": RISK_CONFIG.get("CRYPTO_SIZE_MULTIPLIER", 0.70),          # Riduzione size crypto/high beta
        "anti_exhaustion_atr_limit": RISK_CONFIG.get("ANTI_EXHAUSTION_ATR_LIMIT", 3.2),    # Limite max estensione da open
        "market_open_calm_buffer_min": RISK_CONFIG.get("MARKET_OPEN_CALM_BUFFER_MIN", 10), # Buffer di calma nei primi 10 min di campana (15:30-15:40 CET)
        "accelerated_tenaglia_r_mult": RISK_CONFIG.get("ACCELERATED_TENAGLIA_R_MULT", 2.0), # Trigger >2R per Tenaglia Accelerata (lock 85% picco)
        "timestral_lookback_days": RISK_CONFIG.get("TIMESTRAL_LOOKBACK_DAYS", 28),         # Lookback storico candele orarie (28 giorni = 1 mese di borsa per contesto strutturale)
        "max_skew_ratio_long": RISK_CONFIG.get("MAX_SKEW_RATIO_LONG", 2.0),               # Max Downside/Upside ratio per LONG
        "min_skew_ratio_short": RISK_CONFIG.get("MIN_SKEW_RATIO_SHORT", 0.75),             # Min Downside/Upside ratio per SHORT
        "v_recovery_bounce_pct": RISK_CONFIG.get("V_RECOVERY_BOUNCE_PCT", 0.90),           # Rimbalzo minimo dai minimi intraday di QQQ (+0.90%) per V-Shape Recovery
        "short_max_qqq_intraday_pct": RISK_CONFIG.get("SHORT_MAX_QQQ_INTRADAY_PCT", 0.10), # Max intraday QQQ (+0.10%) per autorizzare short
        "short_min_stock_intraday_pct": RISK_CONFIG.get("SHORT_MIN_STOCK_INTRADAY_PCT", -0.50), # Min ribasso intraday (-0.50%) per shortare un titolo
        "long_only_symbols": RISK_CONFIG.get("LONG_ONLY_SYMBOLS", ["TSLA"]),               # Titoli vincolati esclusivamente a posizioni LONG (No Short)
        "max_stop_loss_pct": RISK_CONFIG.get("MAX_STOP_LOSS_PCT", 8.5),                    # Tetto massimo distanza stop loss (8.5%)
        "meta_judge_enabled": RISK_CONFIG.get("META_JUDGE_ENABLED", True),                 # Giudice Finale LightGBM (Meta-Labeling)
        "meta_judge_min_prob": RISK_CONFIG.get("META_JUDGE_MIN_PROB", 0.54),               # Soglia minima P(win) per entrare
        "meta_judge_high_prob": RISK_CONFIG.get("META_JUDGE_HIGH_PROB", 0.60),             # Soglia alta confidenza per boost 1.20x
    }

    def initialize(self):
        """Inizializzazione una tantum: carica IA, scudo news e client dati."""
        logger.info("[*] Inizializzazione strategia Nasdaq-100 Quant...")
        self.sleeptime = self.parameters["sleeptime"]
        
        # 1. Carica il motore predittivo Timestral-209M su CPU
        self.timestral = TimestralEngine(model_id="mistralai/Timestral-209M")
        
        # 2. Carica lo scudo news (Calendario Trimestrali + Gemini Flash-Lite)
        self.news_guardian = NewsGuardian()

        # 2-bis. Carica il Giudice Finale LightGBM (Meta-Labeling)
        self.meta_judge = MetaJudge()
        
        # 3. Client Alpaca per recupero candele storiche
        self.alpaca_data = StockHistoricalDataClient(
            ALPACA_CONFIG["API_KEY"],
            ALPACA_CONFIG["API_SECRET"]
        )
        
        # Dizionario per tracciare stop loss dinamici, prezzi di carico e orari aggiornamento
        self.active_stops: Dict[str, float] = {}
        self.entry_prices: Dict[str, float] = {}
        self.last_stop_update: Dict[str, datetime] = {}
        self.pending_order_times: Dict[str, datetime] = {}
        self.ticker_cooldowns: Dict[str, datetime] = {}
        self.peak_profits: Dict[str, float] = {}
        self.max_adverse_excursions: Dict[str, float] = {}
        self.notified_tiers: Dict[str, int] = {}
        self.notified_tenaglia: Dict[str, bool] = {}
        self.stopped_trade_info: Dict[str, Dict[str, Any]] = {}
        self.position_sides: Dict[str, str] = {}

        # Spunto 1: Macro Regime Switch QQQ con Isteresi & Debounce & V-Shape Recovery
        self.last_macro_regime: str = "NEUTRAL"
        self.last_macro_regime_change: datetime = datetime.now() - timedelta(minutes=60)
        self.last_macro_check: datetime = datetime.min
        self.current_macro_info: Dict[str, Any] = {"regime": "NEUTRAL", "allow_long": True, "allow_short": True, "qqq_intraday_pct": 0.0}
        self.qqq_session_low: float = float("inf")
        self.qqq_session_high: float = 0.0
        self.last_qqq_session_date = None

        # Batch Market Trends & Portfolio Risk Metrics (Covariance & Quality Momentum)
        self.daily_sma20: Dict[str, float] = {}
        self.rs_scores: Dict[str, float] = {}
        self.quality_rs_scores: Dict[str, float] = {}
        self.daily_returns_df: pd.DataFrame = pd.DataFrame()
        self.corr_matrix: pd.DataFrame = pd.DataFrame()
        self.cov_matrix: pd.DataFrame = pd.DataFrame()
        self.last_batch_trend_update: datetime = datetime.min

        # Modulo Adaptive Learner (Contextual Bandits + Self-Tuning Parametri)
        self.learner = AdaptiveLearner()

        # Orologio di mercato (calendario Alpaca: festività e sedute ridotte)
        self.market_clock = MarketClock.from_alpaca(
            ALPACA_CONFIG["API_KEY"], ALPACA_CONFIG["API_SECRET"], ALPACA_CONFIG.get("PAPER", True)
        )

        # Feature giornaliere condivise con il training (solo giorni chiusi)
        self.daily_features: Dict[str, Dict[str, Any]] = {}

        # Cache candele orarie e previsioni Timestral (una previsione per candela completata)
        self._bars_cache: Dict[str, tuple] = {}
        self._timestral_cache: Dict[str, tuple] = {}
        self._qqq_ctx_cache: tuple = (None, None)

        # Persistenza stato operativo (stop, prezzi di carico, picchi, cooldown)
        self.state_store = StateStore()
        saved = self.state_store.load()
        self.active_stops.update({k: float(v) for k, v in saved["active_stops"].items()})
        self.entry_prices.update({k: float(v) for k, v in saved["entry_prices"].items()})
        self.peak_profits.update(saved["peak_profits"])
        self.max_adverse_excursions.update(saved["max_adverse_excursions"])
        self.notified_tiers.update(saved["notified_tiers"])
        self.notified_tenaglia.update(saved["notified_tenaglia"])
        self.ticker_cooldowns.update({k: v for k, v in saved["ticker_cooldowns"].items() if isinstance(v, datetime)})
        self.stopped_trade_info.update(saved["stopped_trade_info"])
        self.position_sides.update(saved["position_sides"])
        logger.info("[+] Strategia inizializzata e pronta per il monitoraggio!")

    # ------------------------------------------------------------------
    # Persistenza stato
    # ------------------------------------------------------------------
    def _state_snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {
            "active_stops": self.active_stops,
            "entry_prices": self.entry_prices,
            "peak_profits": self.peak_profits,
            "max_adverse_excursions": self.max_adverse_excursions,
            "notified_tiers": self.notified_tiers,
            "notified_tenaglia": self.notified_tenaglia,
            "ticker_cooldowns": self.ticker_cooldowns,
            "stopped_trade_info": self.stopped_trade_info,
            "position_sides": self.position_sides,
        }

    def _save_state(self):
        self.state_store.save(self._state_snapshot())

    # ------------------------------------------------------------------
    # Dati di mercato condivisi (cache) e feature allineate al training
    # ------------------------------------------------------------------
    def _get_hourly_bars(self, symbol: str) -> pd.DataFrame:
        """Candele orarie (28 giorni) con cache: le candele completate cambiano solo una volta l'ora."""
        now = datetime.now()
        ttl = self.parameters.get("bars_cache_seconds", 180)
        cached = self._bars_cache.get(symbol)
        if cached and (now - cached[0]).total_seconds() < ttl:
            return cached[1]
        lookback_days = self.parameters.get("timestral_lookback_days", 28)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Hour,
            start=now - timedelta(days=lookback_days),
        )
        df = normalize_bars(self.alpaca_data.get_stock_bars(req).df, symbol)
        self._bars_cache[symbol] = (now, df)
        return df

    def _timestral_on_closes(self, symbol: str, cache_key, closes) -> Dict[str, Any]:
        """Previsione Timestral sugli ultimi TIMESTRAL_CONTEXT_LEN close (cache per candela)."""
        cached = self._timestral_cache.get(symbol)
        if cached and cached[0] == cache_key:
            return cached[1]
        t_res = self.timestral.predict_quantiles(
            list(closes[-TIMESTRAL_CONTEXT_LEN:]),
            prediction_length=6,
            max_skew_ratio_long=self.parameters.get("max_skew_ratio_long", 2.0),
            min_skew_ratio_short=self.parameters.get("min_skew_ratio_short", 0.75),
        )
        self._timestral_cache[symbol] = (cache_key, t_res)
        return t_res

    def _exit_model_inputs(self, symbol: str):
        """Candele completate + previsione Timestral per la gestione delle posizioni aperte."""
        df = completed_bars(self._get_hourly_bars(symbol))
        if df is None or len(df) < 30:
            raise ValueError(f"Storico orario insufficiente per {symbol}")
        closes = df["close"].tolist()
        t_eval = self._timestral_on_closes(symbol, df.index[-1], closes)
        return df, t_eval

    def _get_qqq_context(self) -> pd.DataFrame:
        df_q = completed_bars(self._get_hourly_bars("QQQ"))
        if df_q is None or df_q.empty:
            return pd.DataFrame()
        last_ts = df_q.index[-1]
        if self._qqq_ctx_cache[0] == last_ts:
            return self._qqq_ctx_cache[1]
        ctx = prepare_qqq_hourly_context(df_q)
        self._qqq_ctx_cache = (last_ts, ctx)
        return ctx

    # ------------------------------------------------------------------
    # Ordini: stop lato server e chiusure sicure
    # ------------------------------------------------------------------
    def _active_orders_for(self, symbol: str) -> list:
        try:
            return [o for o in self.get_orders()
                    if getattr(o, "symbol", "") == symbol and hasattr(o, "is_active") and o.is_active()]
        except Exception:
            return []

    def _sync_server_stop(self, symbol: str, qty: float, is_short: bool, stop_price: float):
        """
        Mantiene su Alpaca un ordine STOP allineato allo stop dinamico del bot.
        Lo stop lato server può solo stringersi (come il cricchetto) e protegge la posizione
        anche se il bot si blocca o il container si riavvia.
        """
        if not stop_price or stop_price <= 0 or qty <= 0:
            return
        target = round(float(stop_price), 2)
        side = "buy" if is_short else "sell"
        stop_orders = [o for o in self._active_orders_for(symbol) if getattr(o, "stop_price", None) is not None]

        # Elimina eventuali stop duplicati
        for extra in stop_orders[1:]:
            try:
                self.cancel_order(extra)
            except Exception:
                pass
        current = stop_orders[0] if stop_orders else None

        if current is not None:
            try:
                curr_qty = abs(float(getattr(current, "quantity", qty)))
            except Exception:
                curr_qty = qty
            if abs(curr_qty - qty) > 1e-9:
                # Quantità cambiata: annulla e ricrea
                try:
                    self.cancel_order(current)
                except Exception:
                    pass
                current = None
            else:
                curr_stop = float(current.stop_price)
                is_tighter = (target < curr_stop) if is_short else (target > curr_stop)
                if not is_tighter or abs(target - curr_stop) < 0.01:
                    return
                try:
                    self.modify_order(current, stop_price=target)
                    logger.info(f"[SERVER STOP] {symbol}: stop Alpaca aggiornato ${curr_stop:.2f} -> ${target:.2f}")
                    return
                except Exception as e:
                    logger.warning(f"[SERVER STOP] modify_order fallito per {symbol} ({e}): annullo e ricreo lo stop.")
                    try:
                        self.cancel_order(current)
                        time.sleep(0.5)
                    except Exception:
                        pass
                    current = None

        try:
            order = self.create_order(
                symbol, quantity=qty, side=side, stop_price=target,
                time_in_force=self.parameters.get("server_stop_time_in_force", "gtc"),
            )
            self.submit_order(order)
            logger.info(f"[SERVER STOP] {symbol}: inserito stop Alpaca {side.upper()} {qty} @ ${target:.2f}")
        except Exception as e:
            logger.error(f"[SERVER STOP] Impossibile inserire lo stop Alpaca per {symbol}: {e}")

    def _close_position(self, symbol: str, is_short: bool, fallback_qty: float) -> bool:
        """
        Annulla gli ordini attivi del simbolo (incluso lo stop lato server) e chiude a mercato
        la quantità ANCORA in portafoglio. Se lo stop lato server è già stato eseguito non
        invia nulla, evitando di aprire per errore una posizione nel verso opposto.
        """
        active = self._active_orders_for(symbol)
        for o in active:
            try:
                self.cancel_order(o)
            except Exception:
                pass
        if active:
            time.sleep(1.0)

        qty = fallback_qty
        try:
            pos = self.get_position(symbol)
            if pos is None or float(pos.quantity) == 0:
                logger.info(f"[CLOSE] {symbol}: posizione già chiusa (stop lato server eseguito). Nessun ordine inviato.")
                return False
            if (float(pos.quantity) < 0) != is_short:
                logger.warning(f"[CLOSE] {symbol}: verso della posizione cambiato, nessun ordine inviato.")
                return False
            qty = abs(float(pos.quantity))
        except Exception as e:
            logger.debug(f"[CLOSE] get_position fallito per {symbol}: {e}. Uso quantità nota {fallback_qty}.")

        close_order = self.create_order(symbol, quantity=qty, side="buy" if is_short else "sell")
        self.submit_order(close_order)
        return True

    def _clear_position_state(self, symbol: str):
        self.active_stops.pop(symbol, None)
        self.entry_prices.pop(symbol, None)
        self.last_stop_update.pop(symbol, None)
        self.notified_tiers.pop(symbol, None)
        self.notified_tenaglia.pop(symbol, None)
        self.position_sides.pop(symbol, None)
        try:
            self.learner.clear_peak_price(symbol)
            self.learner.clear_adverse_price(symbol)
        except Exception:
            pass

    def _reconcile_closed_positions(self, pos_symbols: List[str], tracked_open: set):
        """
        Rileva le posizioni chiuse fuori dal ciclo del bot (stop lato server eseguito su Alpaca),
        registra l'esito nell'Adaptive Learner e applica il cooldown.
        """
        for symbol in list(self.entry_prices.keys()):
            if symbol in pos_symbols or symbol in self.pending_order_times or symbol in tracked_open:
                continue
            side = self.position_sides.get(symbol)
            if side is None:
                # La posizione non è mai stata vista in portafoglio: ordine di ingresso non eseguito/annullato
                logger.info(f"[STATE] {symbol}: ordine di ingresso mai eseguito, rimuovo lo stato pendente.")
                self._clear_position_state(symbol)
                continue
            entry = float(self.entry_prices.get(symbol, 0.0))
            stop = float(self.active_stops.get(symbol, 0.0))
            # Uscita stimata al prezzo dello stop (eseguito su Alpaca); in mancanza, ultimo prezzo
            exit_price = stop if stop > 0 else (self.get_last_price(symbol) or entry)
            is_short = (side == "short")
            if entry > 0 and exit_price:
                pnl_pct = ((entry - exit_price) / entry * 100) if is_short else ((exit_price - entry) / entry * 100)
            else:
                pnl_pct = 0.0
            logger.warning(f"[SERVER STOP ESEGUITO] {symbol} non è più in portafoglio: chiusa da stop Alpaca (~{pnl_pct:+.2f}%).")
            try:
                send_notification(
                    f"🛑 <b>STOP LATO SERVER ESEGUITO (ALPACA)</b>\n\n"
                    f"• Titolo: <b>{symbol}</b> ({'SHORT' if is_short else 'LONG'})\n"
                    f"• Prezzo Carico: ${entry:.2f} | Stop: ${stop:.2f}\n"
                    f"• Risultato stimato: <b>{pnl_pct:+.2f}%</b>"
                )
            except Exception:
                pass
            try:
                self.learner.record_trade_result(
                    symbol=symbol, side="short" if is_short else "long",
                    pnl_pct=pnl_pct, pnl_dollars=0.0,
                    exit_reason="stop_loss" if pnl_pct < 0 else "trailing_stop",
                    peak_profit_pct=self.peak_profits.pop(symbol, 0.0),
                    mae_pct=self.max_adverse_excursions.pop(symbol, 0.0),
                )
            except Exception as l_err:
                logger.warning(f"Errore learner in riconciliazione: {l_err}")
            if pnl_pct < 0:
                self.ticker_cooldowns[symbol] = datetime.now() + timedelta(minutes=75)
                self.stopped_trade_info[symbol] = {"side": "short" if is_short else "long",
                                                   "price": exit_price, "date": datetime.now().date()}
            else:
                self.ticker_cooldowns[symbol] = datetime.now() + timedelta(
                    minutes=self.parameters.get("profit_reentry_cooldown_min", 15))
            self._clear_position_state(symbol)

        # Pulisce eventuale stato residuo di simboli non più in portafoglio
        keep = set(pos_symbols) | set(self.pending_order_times) | set(tracked_open)
        removed = prune_closed_positions(self._state_snapshot(), keep)
        if removed:
            logger.info(f"[STATE] Rimosso stato residuo per posizioni non più aperte: {removed}")

    def evaluate_macro_regime(self) -> Dict[str, Any]:
        """
        Macro Regime Switch su QQQ (Nasdaq-100 ETF) con Isteresi (Deadband), Debounce Temporale
        e V-Shape Recovery Circuit Breaker.
        Evita il continuo flickering/whipsaw tra LONG e SHORT:
        - Per entrare in BULLISH: QQQ >= +0.70% e sopra EMA20 (oppure >= +1.2%).
        - Per USCIRE da BULLISH a NEUTRAL: QQQ deve scendere sotto +0.20% oppure sotto EMA20 con <= +0.35%.
        - Per entrare in BEARISH: QQQ <= -0.80% e sotto EMA20 (oppure <= -1.2%).
        - Per USCIRE da BEARISH a NEUTRAL: QQQ deve salire sopra -0.20% oppure sopra EMA20 con >= -0.35%.
        - Cooldown minimo tra cambi di regime: 15 minuti (salvo flash-crash <= -1.8% o V-Recovery).
        - V-Shape Recovery Breaker: se in BEARISH QQQ rimbalza >= +0.90% dal minimo o supera +0.10% intraday,
          il regime ribassista viene revocato istantaneamente e gli short bloccati.
        """
        now = datetime.now()
        if (now - self.last_macro_check).total_seconds() < 120 and self.current_macro_info:
            return self.current_macro_info

        try:
            req_qqq = StockBarsRequest(
                symbol_or_symbols="QQQ",
                timeframe=TimeFrame.Hour,
                start=now - timedelta(days=6)
            )
            df_q_raw = self.alpaca_data.get_stock_bars(req_qqq).df
            df_q = df_q_raw.loc["QQQ"] if "QQQ" in df_q_raw.index else df_q_raw
            if len(df_q) >= 20:
                q_closes = df_q["close"].tolist()
                ema20 = float(pd.Series(q_closes).ewm(span=20, adjust=False).mean().iloc[-1])
                curr_q = float(q_closes[-1])
                dist_ema = ((curr_q - ema20) / ema20) * 100
                day_open = extract_regular_market_open(df_q)
                intraday_pct = ((curr_q - day_open) / day_open) * 100

                # Tracciamento minimi e massimi di seduta per QQQ
                today_date = now.date()
                if self.last_qqq_session_date != today_date:
                    self.last_qqq_session_date = today_date
                    self.qqq_session_low = curr_q
                    self.qqq_session_high = curr_q
                else:
                    self.qqq_session_low = min(self.qqq_session_low, curr_q)
                    self.qqq_session_high = max(self.qqq_session_high, curr_q)

                bounce_from_low_pct = 0.0
                if self.qqq_session_low > 0 and self.qqq_session_low < float("inf"):
                    bounce_from_low_pct = ((curr_q - self.qqq_session_low) / self.qqq_session_low) * 100

                v_bounce_thresh = self.parameters.get("v_recovery_bounce_pct", 0.90)
                short_max_qqq_pct = self.parameters.get("short_max_qqq_intraday_pct", 0.10)

                curr_regime = self.last_macro_regime
                candidate_regime = curr_regime

                # Rilevazione V-Shape Recovery Circuit Breaker
                is_v_recovery = (curr_regime == "RISK_OFF_BEARISH" and (bounce_from_low_pct >= v_bounce_thresh or intraday_pct >= short_max_qqq_pct))

                if is_v_recovery:
                    candidate_regime = "RISK_ON_BULLISH" if (intraday_pct >= 0.70 and curr_q > ema20) else "NEUTRAL"
                    logger.warning(
                        f"⚡ [CIRCUIT BREAKER V-RECOVERY] Rilevato rimbalzo QQQ di +{bounce_from_low_pct:.2f}% dai minimi (${self.qqq_session_low:.2f} -> ${curr_q:.2f}, Intraday: {intraday_pct:+.2f}%). "
                        f"Revoca immediata del regime RISK_OFF_BEARISH -> {candidate_regime}!"
                    )
                else:
                    # 1. Logica di Isteresi (Banda Morta / Deadband)
                    if curr_regime == "RISK_ON_BULLISH":
                        if intraday_pct <= -0.80 and curr_q < ema20:
                            candidate_regime = "RISK_OFF_BEARISH"
                        elif intraday_pct < 0.20 or (curr_q < ema20 and intraday_pct < 0.35):
                            candidate_regime = "NEUTRAL"
                        else:
                            candidate_regime = "RISK_ON_BULLISH"
                    elif curr_regime == "RISK_OFF_BEARISH":
                        if intraday_pct >= 0.70 and curr_q > ema20:
                            candidate_regime = "RISK_ON_BULLISH"
                        elif intraday_pct > -0.20 or (curr_q > ema20 and intraday_pct > -0.35):
                            candidate_regime = "NEUTRAL"
                        else:
                            candidate_regime = "RISK_OFF_BEARISH"
                    else: # NEUTRAL
                        if intraday_pct <= -1.2 or (curr_q < ema20 and intraday_pct <= -0.80):
                            candidate_regime = "RISK_OFF_BEARISH"
                        elif intraday_pct >= +1.2 or (curr_q > ema20 and intraday_pct >= +0.70):
                            candidate_regime = "RISK_ON_BULLISH"
                        else:
                            candidate_regime = "NEUTRAL"

                # 2. Debounce / Cooldown temporale (almeno 15 minuti tra cambi, salvo flash crash <= -1.8% o V-Recovery)
                time_since_switch = (now - self.last_macro_regime_change).total_seconds()
                is_emergency_crash = (intraday_pct <= -1.8)

                target_regime = curr_regime
                if candidate_regime != curr_regime:
                    if time_since_switch >= 900 or is_emergency_crash or is_v_recovery:
                        target_regime = candidate_regime
                    else:
                        rem_m = int((900 - time_since_switch) / 60)
                        logger.info(f"[*] Macro Regime: cambio candidato {curr_regime} -> {candidate_regime} in attesa di conferma debounce ({rem_m}m rimanenti)")
                        target_regime = curr_regime

                allow_long = (target_regime != "RISK_OFF_BEARISH")
                # Vietato shortare se target_regime è RISK_ON_BULLISH oppure se QQQ intraday supera la soglia massima (es. +0.10%)
                allow_short = (target_regime != "RISK_ON_BULLISH") and (intraday_pct <= short_max_qqq_pct)

                macro_info = {
                    "regime": target_regime,
                    "allow_long": allow_long,
                    "allow_short": allow_short,
                    "qqq_curr": round(curr_q, 2),
                    "qqq_ema20": round(ema20, 2),
                    "qqq_dist_ema_pct": round(dist_ema, 2),
                    "qqq_intraday_pct": round(intraday_pct, 2),
                    "is_v_recovery": is_v_recovery,
                    "qqq_session_low": round(self.qqq_session_low, 2),
                    "bounce_from_low_pct": round(bounce_from_low_pct, 2)
                }

                if target_regime != self.last_macro_regime:
                    logger.warning(f"[CAMBIO REGIME MACRO CONFERMATO] Passaggio da {self.last_macro_regime} a {target_regime} (QQQ: ${curr_q:.2f}, Intraday: {intraday_pct:+.2f}%, vs EMA20: {dist_ema:+.2f}%)")
                    regime_icon = "⚡" if is_v_recovery else ("🔴" if target_regime == "RISK_OFF_BEARISH" else ("🟢" if target_regime == "RISK_ON_BULLISH" else "⚪"))
                    perm_str = "SOLO SHORT autorizzati (LONG bloccati)" if target_regime == "RISK_OFF_BEARISH" else ("SOLO LONG autorizzati (SHORT bloccati)" if target_regime == "RISK_ON_BULLISH" else "Bidirezionale (LONG & SHORT)")
                    if not allow_short:
                        perm_str += f" | SHORT BLOCCATI (QQQ > +{short_max_qqq_pct:.2f}%)"
                    try:
                        extra_v = f"\n• ⚡ <b>V-Shape Recovery: rimbalzo +{bounce_from_low_pct:.2f}% dal minimo!</b>" if is_v_recovery else ""
                        send_notification(
                            f"{regime_icon} <b>CAMBIO REGIME MACRO NASDAQ ({target_regime})</b>\n\n"
                            f"• Indice QQQ: <b>${curr_q:.2f}</b> ({intraday_pct:+.2f}% intraday)\n"
                            f"• Minimo di Seduta: <b>${self.qqq_session_low:.2f}</b>{extra_v}\n"
                            f"• Distanza da EMA20 oraria: <b>{dist_ema:+.2f}%</b>\n"
                            f"• Politica Operativa: <b>{perm_str}</b>\n"
                            f"• <i>Stabilità garantita da filtro isteresi, debounce & V-recovery circuit breaker</i>"
                        )
                    except Exception:
                        pass
                    self.last_macro_regime = target_regime
                    self.last_macro_regime_change = now

                self.current_macro_info = macro_info
                self.last_macro_check = now
                return macro_info
        except Exception as ex:
            logger.warning(f"Impossibile valutare Macro Regime QQQ: {ex}")

        return self.current_macro_info

    def update_batch_market_data(self, symbols: List[str]):
        """
        Recupera in un'unica chiamata batch le candele Daily e calcola:
        1. SMA20 Daily per ciascun titolo (Trend Alignment).
        2. Matrice di Correlazione e Covarianza a 30 giorni per il Portfolio VaR.
        3. Quality Momentum normalizzato per ATR (Alpha Zoo Volatility-Adjusted Momentum).
        Aggiornato al massimo una volta ogni 30 minuti per minimizzare overhead di rete.
        """
        now = datetime.now()
        if (now - self.last_batch_trend_update).total_seconds() < 1800 and self.daily_sma20:
            return

        if not symbols:
            return

        try:
            req_symbols = list(set(symbols + ["QQQ"]))
            req_daily = StockBarsRequest(
                symbol_or_symbols=req_symbols,
                timeframe=TimeFrame.Day,
                start=now - timedelta(days=45)
            )
            df_daily = self.alpaca_data.get_stock_bars(req_daily).df
            if df_daily.empty:
                return

            # Costruzione DataFrame dei rendimenti per Matrice di Covarianza & Correlazione
            try:
                pivoted = df_daily.reset_index().pivot(index='timestamp', columns='symbol', values='close')
                self.daily_returns_df = pivoted.pct_change().dropna()
                if not self.daily_returns_df.empty:
                    self.corr_matrix = self.daily_returns_df.corr()
                    self.cov_matrix = self.daily_returns_df.cov()
            except Exception as e_cov:
                logger.debug(f"Errore calcolo matrici di rischio: {e_cov}")

            # Feature giornaliere calcolate SOLO su giorni chiusi (fino a ieri) con le stesse
            # funzioni del dataset di training (features.daily_features_asof)
            as_of = self.market_clock.now_ny().strftime("%Y-%m-%d")
            q_daily = df_daily.loc["QQQ"] if "QQQ" in df_daily.index.get_level_values(0) else None
            for s in symbols:
                if s in df_daily.index.get_level_values(0):
                    feats = daily_features_asof(df_daily.loc[s], q_daily, as_of)
                    self.daily_features[s] = feats
                    if feats["sma20_prev"] is not None:
                        self.daily_sma20[s] = feats["sma20_prev"]
                    else:
                        self.daily_sma20.pop(s, None)
                    self.rs_scores[s] = feats["rs_5d"]
                    self.quality_rs_scores[s] = feats["quality_rs"]

            self.last_batch_trend_update = now
            logger.info(f"[*] Aggiornato trend macro e matrici di rischio su {len(self.daily_sma20)} titoli (SMA20, Quality RS, Covarianza)")
        except Exception as e:
            logger.warning(f"Errore aggiornamento batch market data: {e}")

    def estimate_portfolio_var(self, weights_dict: Dict[str, float], portfolio_val: float) -> tuple:
        """
        Calcola il Value at Risk parametrico 1-Day 95% del portafoglio dato un dizionario {symbol: dollar_value}.
        Restituisce (var_pct, var_dollars).
        """
        if not weights_dict or self.cov_matrix.empty:
            total_gross = sum(abs(v) for v in weights_dict.values())
            var_dollars = total_gross * 0.025
            return ((var_dollars / portfolio_val * 100 if portfolio_val > 0 else 2.5), var_dollars)

        valid_symbols = [s for s in weights_dict.keys() if s in self.cov_matrix.columns]
        if not valid_symbols:
            total_gross = sum(abs(v) for v in weights_dict.values())
            var_dollars = total_gross * 0.025
            return ((var_dollars / portfolio_val * 100 if portfolio_val > 0 else 2.5), var_dollars)

        w_vec = np.array([weights_dict[s] for s in valid_symbols], dtype=float)
        cov_sub = self.cov_matrix.loc[valid_symbols, valid_symbols].values

        portfolio_var_dollar_sq = float(np.dot(w_vec, np.dot(cov_sub, w_vec)))
        if portfolio_var_dollar_sq < 0:
            portfolio_var_dollar_sq = 0.0
        portfolio_std_dollars = np.sqrt(portfolio_var_dollar_sq)

        # 95% One-tailed Normal Z = 1.645
        var_dollars = 1.645 * portfolio_std_dollars
        var_pct = (var_dollars / portfolio_val) * 100 if portfolio_val > 0 else 0.0
        return (var_pct, var_dollars)

    def rank_candidates_by_relative_strength(self, symbols: List[str], is_bearish_regime: bool) -> List[str]:
        """
        Classifica di Forza Relativa Cross-Sectional e Volatility-Adjusted Momentum vs QQQ.
        - Se regime BEARISH: ordina i candidati dal più debole (quality_rs più basso) al più forte.
        - Se regime BULLISH/NEUTRALE: ordina dal più forte (quality_rs più alto) al più debole.
        """
        if not symbols:
            return []

        try:
            self.update_batch_market_data(symbols)
            sorted_symbols = sorted(symbols, key=lambda s: self.quality_rs_scores.get(s, self.rs_scores.get(s, 0.0)), reverse=(not is_bearish_regime))
            top_sym = sorted_symbols[0]
            top_q = self.quality_rs_scores.get(top_sym, 0.0)
            top_raw = self.rs_scores.get(top_sym, 0.0)
            bot_sym = sorted_symbols[-1]
            bot_q = self.quality_rs_scores.get(bot_sym, 0.0)
            bot_raw = self.rs_scores.get(bot_sym, 0.0)
            logger.info(f"[*] Ranking Quality Momentum: {len(symbols)} titoli (Top: {top_sym} [Q-Score: {top_q:+.2f}, RS: {top_raw:+.2f}%], Bottom: {bot_sym} [Q-Score: {bot_q:+.2f}, RS: {bot_raw:+.2f}%])")
            return sorted_symbols
        except Exception as e:
            logger.warning(f"Errore calcolo ranking forza relativa: {e}. Uso ordine predefinito.")
            return symbols

    def on_trading_iteration(self):
        """
        Ciclo principale eseguito in automatico ogni 'sleeptime' secondi.
        Lo stato operativo viene salvato su disco al termine di ogni ciclo.
        """
        try:
            self._trading_iteration()
        finally:
            self._save_state()

    def _trading_iteration(self):
        logger.info("\n--- [CICLO SENTINELLA NASDAQ-100] ---")
        portfolio_val = self.get_portfolio_value()
        cash = self.get_cash()
        positions = self.get_positions()
        pos_symbols = [p.symbol for p in positions] if positions else []

        logger.info(f"Portafoglio: ${portfolio_val:,.2f} | Liquidita': ${cash:,.2f} | Posizioni Aperte: {len(pos_symbols)} {pos_symbols}")

        # Riconciliazione: posizioni chiuse da uno stop lato server mentre il bot non guardava
        now_ts_rec = datetime.now()
        self.pending_order_times = {s_: t for s_, t in self.pending_order_times.items() if (now_ts_rec - t).total_seconds() < 600}
        open_order_symbols = {getattr(o, "symbol", "") for o in self.get_orders()
                              if hasattr(o, "is_active") and o.is_active() and getattr(o, "stop_price", None) is None}
        self._reconcile_closed_positions(pos_symbols, open_order_symbols)

        # ---------------------------------------------------------------------
        # 0. CONTROLLO END-OF-DAY CASH SWEEP (FLAT OVERNIGHT ANTI-GAP)
        # ---------------------------------------------------------------------
        close_eod_enabled = self.parameters.get("close_positions_at_eod", True)
        if close_eod_enabled:
            now_ny = self.market_clock.now_ny()
            session = self.market_clock.today(now_ny)
            sweep_min_before = self.parameters.get("eod_close_minutes_before_close", 10)
            is_eod_sweep_active = self.market_clock.is_eod_sweep_window(sweep_min_before, now_ny)
            close_str = session.close.strftime('%H:%M') if session else "n/d"

            if is_eod_sweep_active:
                if positions:
                    logger.warning(
                        f"🌙 [END-OF-DAY CASH SWEEP] Orario NY: {now_ny.strftime('%H:%M:%S')} "
                        f"(chiusura reale oggi: {close_str}, sweep {sweep_min_before} min prima). Avvio liquidazione forzata di tutte le "
                        f"posizioni aperte ({len(positions)}) per azzerare il rischio overnight!"
                    )
                    for pos in positions:
                        symbol = pos.symbol
                        qty = abs(pos.quantity)
                        is_short = pos.quantity < 0
                        curr_price = self.get_last_price(symbol) or float(getattr(pos, "current_price", getattr(pos, "avg_entry_price", 0.0)))
                        entry_price = self.entry_prices.get(symbol, float(getattr(pos, "avg_entry_price", curr_price)))

                        # 1-2. Annulla ordini attivi (stop lato server incluso) e chiude a mercato la quantità residua
                        close_side = "buy" if is_short else "sell"
                        try:
                            if not self._close_position(symbol, is_short, qty):
                                self._clear_position_state(symbol)
                                continue
                            logger.info(f"[EOD SWEEP ORDER] Inviato ordine di chiusura {close_side.upper()} per {qty} azioni di {symbol}")
                        except Exception as close_err:
                            logger.error(f"[EOD SWEEP ERROR] Errore chiusura {symbol}: {close_err}")
                            continue

                        # 3. Calcolo PnL ed emissione notifica Telegram
                        if is_short:
                            pnl_dollars = (entry_price - curr_price) * qty
                            pnl_pct = ((entry_price - curr_price) / entry_price) * 100 if entry_price > 0 else 0.0
                        else:
                            pnl_dollars = (curr_price - entry_price) * qty
                            pnl_pct = ((curr_price - entry_price) / entry_price) * 100 if entry_price > 0 else 0.0

                        pnl_icon = "🟢" if pnl_dollars >= 0 else "🔴"
                        pnl_sign = "+" if pnl_dollars >= 0 else ""
                        liq_val = qty * curr_price

                        try:
                            send_notification(
                                f"🌙 <b>END-OF-DAY CASH SWEEP (FLAT OVERNIGHT)</b>\n\n"
                                f"• Titolo: <b>{symbol}</b> ({'SHORT (Buy to cover)' if is_short else 'LONG (Vendita)'})\n"
                                f"• Azioni liquidate: <b>{qty}</b>\n"
                                f"• Prezzo Carico: <b>${entry_price:.2f}</b>\n"
                                f"• Prezzo Uscita: <b>${curr_price:.2f}</b>\n"
                                f"• Controvalore Liquidato: <b>${liq_val:,.2f}</b>\n"
                                f"• Risultato Trade: {pnl_icon} <b>{pnl_sign}${pnl_dollars:,.2f} ({pnl_pct:+.2f}%)</b>\n"
                                f"• Orario New York: <b>{now_ny.strftime('%H:%M:%S')}</b> (chiusura reale: {close_str})\n"
                                f"• <i>Liquidazione automatica di fine seduta per azzerare al 100% il rischio gap notturno (Portafoglio 100% Cash overnight).</i>"
                            )
                        except Exception:
                            pass

                        # 4. Aggiorna Adaptive Learner e pulisci stato in memoria
                        peak_fav = self.peak_profits.pop(symbol, 0.0)
                        mae_adv = self.max_adverse_excursions.pop(symbol, 0.0)
                        try:
                            self.learner.record_trade_result(
                                symbol=symbol,
                                side="short" if is_short else "long",
                                pnl_pct=pnl_pct,
                                pnl_dollars=pnl_dollars,
                                exit_reason="eod_cash_sweep",
                                peak_profit_pct=peak_fav,
                                mae_pct=mae_adv
                            )
                        except Exception as l_err:
                            logger.warning(f"Errore learner in EOD sweep: {l_err}")

                        self.active_stops.pop(symbol, None)
                        self.entry_prices.pop(symbol, None)
                        self.last_stop_update.pop(symbol, None)
                        self.notified_tiers.pop(symbol, None)
                        self.notified_tenaglia.pop(symbol, None)
                        try:
                            self.learner.clear_peak_price(symbol)
                            self.learner.clear_adverse_price(symbol)
                        except Exception:
                            pass

                    logger.info("🌙 [END-OF-DAY CASH SWEEP] Tutte le posizioni sono state liquidate. Portafoglio flat al 100%.")
                    return
                else:
                    logger.info(f"🌙 [END-OF-DAY CASH SWEEP] Orario NY: {now_ny.strftime('%H:%M:%S')} (chiusura reale: {close_str}). Portafoglio già 100% flat (nessuna posizione aperta). Nessuna nuova operazione.")
                    return

        # ---------------------------------------------------------------------
        # 0-BIS. VALUTAZIONE REGIME MACRO & CIRCUIT BREAKER V-SHAPE RECOVERY
        # ---------------------------------------------------------------------
        macro = self.evaluate_macro_regime()
        regime = macro.get("regime", "NEUTRAL")
        allow_long = macro.get("allow_long", True)
        allow_short = macro.get("allow_short", True)
        qqq_intraday = macro.get("qqq_intraday_pct", 0.0)
        is_v_recovery = macro.get("is_v_recovery", False)

        # Se QQQ registra un rimbalzo violento dai minimi (is_v_recovery) o torna ampiamente
        # positivo (>= +0.20%), chiudi istantaneamente a mercato qualsiasi posizione SHORT aperta
        # per neutralizzare al 100% il rischio di short-squeeze da trend-reversal.
        if positions and (is_v_recovery or qqq_intraday >= 0.20):
            short_positions = [p for p in positions if p.quantity < 0]
            if short_positions:
                bounce_val = macro.get("bounce_from_low_pct", 0.0)
                logger.warning(
                    f"⚡ [CIRCUIT BREAKER V-RECOVERY] Rilevato rimbalzo QQQ (+{bounce_val:.2f}% dai minimi o intraday {qqq_intraday:+.2f}%). "
                    f"Avvio liquidazione d'emergenza immediata di {len(short_positions)} posizioni SHORT!"
                )
                for pos in short_positions:
                    symbol = pos.symbol
                    qty = abs(pos.quantity)
                    curr_price = self.get_last_price(symbol) or float(getattr(pos, "current_price", getattr(pos, "avg_entry_price", 0.0)))
                    entry_price = self.entry_prices.get(symbol, float(getattr(pos, "avg_entry_price", curr_price)))

                    # 1-2. Annulla ordini attivi (stop lato server incluso) e invia BUY TO COVER sulla quantità residua
                    try:
                        if not self._close_position(symbol, True, qty):
                            self._clear_position_state(symbol)
                            continue
                        logger.info(f"[V-RECOVERY FLUSH] Inviato ordine BUY TO COVER per {qty} azioni di {symbol}")
                    except Exception as err:
                        logger.error(f"[V-RECOVERY ERROR] Errore liquidazione short {symbol}: {err}")
                        continue

                    pnl_dollars = (entry_price - curr_price) * qty
                    pnl_pct = ((entry_price - curr_price) / entry_price) * 100 if entry_price > 0 else 0.0
                    pnl_icon = "🟢" if pnl_dollars >= 0 else "🔴"
                    pnl_sign = "+" if pnl_dollars >= 0 else ""

                    try:
                        send_notification(
                            f"⚡ <b>CIRCUIT BREAKER: V-SHAPE RECOVERY SHORT FLUSH</b>\n\n"
                            f"• Titolo: <b>{symbol}</b> (SHORT chiuso d'emergenza)\n"
                            f"• Azioni coperte: <b>{qty}</b>\n"
                            f"• Prezzo Carico: <b>${entry_price:.2f}</b>\n"
                            f"• Prezzo Uscita: <b>${curr_price:.2f}</b>\n"
                            f"• Risultato Trade: {pnl_icon} <b>{pnl_sign}${pnl_dollars:,.2f} ({pnl_pct:+.2f}%)</b>\n"
                            f"• Rimbalzo QQQ da Minimo: <b>+{bounce_val:.2f}%</b> (Intraday: {qqq_intraday:+.2f}%)\n"
                            f"• <i>Chiusura tempestiva automatica per evitare squeeze da trend-reversal violento!</i>"
                        )
                    except Exception:
                        pass

                    peak_fav = self.peak_profits.pop(symbol, 0.0)
                    mae_adv = self.max_adverse_excursions.pop(symbol, 0.0)
                    try:
                        self.learner.record_trade_result(
                            symbol=symbol,
                            side="short",
                            pnl_pct=pnl_pct,
                            pnl_dollars=pnl_dollars,
                            exit_reason="v_recovery_breaker",
                            peak_profit_pct=peak_fav,
                            mae_pct=mae_adv
                        )
                    except Exception:
                        pass

                    self.active_stops.pop(symbol, None)
                    self.entry_prices.pop(symbol, None)
                    self.last_stop_update.pop(symbol, None)
                    self.notified_tiers.pop(symbol, None)
                    self.notified_tenaglia.pop(symbol, None)

                    # Cooldown e tracciamento stop per evitare re-ingresso
                    self.stopped_trade_info[symbol] = {
                        "side": "short",
                        "price": curr_price,
                        "date": datetime.now().date()
                    }
                    cooldown_until = datetime.now() + timedelta(minutes=75)
                    self.ticker_cooldowns[symbol] = cooldown_until

                # Ricarica posizioni aggiornate post-liquidazione
                positions = self.get_positions()
                pos_symbols = [p.symbol for p in positions] if positions else []

        # ---------------------------------------------------------------------
        # 1. WATCHDOG POSIZIONI APERTE (Cricchetto Long & Short / Ratchet)
        # ---------------------------------------------------------------------
        for pos in positions:
            symbol = pos.symbol
            curr_price = self.get_last_price(symbol)
            if not curr_price:
                continue

            is_short = pos.quantity < 0
            qty = abs(pos.quantity)
            self.position_sides[symbol] = "short" if is_short else "long"
            self.pending_order_times.pop(symbol, None)  # ordine di ingresso eseguito: non più pendente

            # Recupero o stima del prezzo di carico
            entry_price = self.entry_prices.get(symbol, 0.0)
            if entry_price == 0.0:
                entry_price = float(getattr(pos, "avg_entry_price", getattr(pos, "holdings_cost", curr_price)))
                self.entry_prices[symbol] = entry_price

            # Traccia MFE e prezzo di picco persistente
            peak_price = self.learner.update_peak_price(symbol, curr_price, is_short=is_short)
            fav_pct = ((entry_price - curr_price) / entry_price) * 100 if is_short else ((curr_price - entry_price) / entry_price) * 100
            self.peak_profits[symbol] = max(self.peak_profits.get(symbol, fav_pct), fav_pct)

            # Traccia MAE e prezzo avverso persistente
            self.learner.update_adverse_price(symbol, curr_price, is_short=is_short)
            self.max_adverse_excursions[symbol] = min(self.max_adverse_excursions.get(symbol, fav_pct), fav_pct)

            stop_price = float(self.active_stops.get(symbol, 0.0))

            # Auto-Recovery se assente (es. riavvio senza stato salvato):
            # 1) adotta lo stop già presente su Alpaca; 2) altrimenti ricalcola, ma mai più largo
            #    di MAX_STOP_LOSS_PCT dal prezzo di carico (il rischio non si allarga dopo un riavvio).
            if stop_price == 0.0:
                server_stops = [o for o in self._active_orders_for(symbol) if getattr(o, "stop_price", None) is not None]
                if server_stops:
                    stop_price = float(server_stops[0].stop_price)
                    self.active_stops[symbol] = stop_price
                    self.last_stop_update[symbol] = datetime.now()
                    logger.info(f"[+] Stop di {symbol} ripristinato dall'ordine stop già attivo su Alpaca: ${stop_price:.2f}")
            if stop_price == 0.0:
                max_stop_frac = self.parameters.get("max_stop_loss_pct", 8.5) / 100.0
                try:
                    df_sym_b, t_eval = self._exit_model_inputs(symbol)
                    atr = compute_atr(df_sym_b, period=14, default_pct=0.018)
                    cushion = max(curr_price * 0.018, 1.5 * atr)

                    if is_short:
                        raw_stop = t_eval["dynamic_stop_loss_short"]
                        stop_price = max(raw_stop, curr_price + cushion)
                        if entry_price > 0:
                            stop_price = min(stop_price, entry_price * (1.0 + max_stop_frac))
                    else:
                        raw_stop = t_eval["dynamic_stop_loss"]
                        stop_price = min(raw_stop, curr_price - cushion)
                        if entry_price > 0:
                            stop_price = max(stop_price, entry_price * (1.0 - max_stop_frac))
                    stop_price = round(stop_price, 2)
                    dist_pct = abs(curr_price - stop_price) / curr_price * 100
                    logger.info(f"[+] Stop Dinamico con RESPIRO ripristinato per {symbol} ({'SHORT' if is_short else 'LONG'}): ${stop_price:.2f} (Distanza: {dist_pct:.2f}%, Cushion: ${cushion:.2f})")
                except Exception as ex:
                    # Ultima difesa: stop catastrofico a -4.5% dal carico, così la posizione non resta mai senza stop
                    if entry_price > 0:
                        stop_price = round(entry_price * 1.045 if is_short else entry_price * 0.955, 2)
                    logger.warning(f"Impossibile ricalcolare stop per {symbol}: {ex}. Uso stop catastrofico ${stop_price:.2f}")
                if stop_price > 0:
                    self.active_stops[symbol] = stop_price
                    self.last_stop_update[symbol] = datetime.now()

            # Cricchetto Profit-Lock a Scaglioni Infiniti (+1%, +2%, +3%, +4%, ... +N% all'infinito)
            meta_p = self.learner.get_meta_params()
            be_min_trigger = meta_p.get("break_even_pct", 1.0)
            lock_eval = compute_infinite_profit_lock(
                entry_price=entry_price,
                peak_price=peak_price,
                is_short=is_short,
                min_trigger_pct=be_min_trigger
            )

            if lock_eval["active"]:
                new_lock_stop = lock_eval["stop_price"]
                tier = lock_eval["tier"]
                lock_pct = lock_eval["lock_pct"]

                is_tighter = (new_lock_stop < stop_price) if is_short else (new_lock_stop > stop_price)
                if stop_price == 0.0 or is_tighter:
                    old_stop = stop_price
                    stop_price = new_lock_stop
                    self.active_stops[symbol] = stop_price

                    last_notified_tier = self.notified_tiers.get(symbol, 0)
                    if tier > last_notified_tier:
                        self.notified_tiers[symbol] = tier
                        locked_dollars = abs(new_lock_stop - entry_price) * qty
                        pnl_sign = "+" if lock_pct >= 0 else ""
                        try:
                            if is_short:
                                label_peak = "Prezzo Minimo Raggiunto"
                                label_stop = "Nuovo Tetto Blindato"
                                ratchet_msg = "Il cricchetto abbassa il tetto protettivo blindando profitti crescenti!"
                            else:
                                label_peak = "Prezzo Massimo Raggiunto"
                                label_stop = "Nuovo Pavimento Blindato"
                                ratchet_msg = "Il cricchetto alza il pavimento protettivo blindando profitti crescenti!"

                            send_notification(
                                f"🛡️ <b>PROFIT-LOCK SCAGLIONE #{tier} (+{lock_eval['gain_pct']:.2f}%)</b>\n\n"
                                f"• Titolo: <b>{symbol}</b> ({'SHORT' if is_short else 'LONG'})\n"
                                f"• Prezzo Carico: ${entry_price:.2f}\n"
                                f"• {label_peak}: <b>${peak_price:.2f}</b> (+{lock_eval['gain_pct']:.2f}%)\n"
                                f"• {label_stop}: <b>${new_lock_stop:.2f}</b> (Blindato: {pnl_sign}{lock_pct:.2f}%)\n"
                                f"• Guadagno Minimo Blindato: <b>+${locked_dollars:,.2f}</b>\n"
                                f"• <i>{ratchet_msg}</i>"
                            )
                        except Exception:
                            pass
                    logger.info(f"[PROFIT-LOCK INFINITO] {symbol} Scaglione #{tier} (+{lock_eval['gain_pct']:.2f}%): Stop fissato a ${stop_price:.2f} (Lock: +{lock_pct}%)")

            # Spunto: Tenaglia Accelerata sui Super-Gain (> 2R / Max Capture Ratio)
            initial_risk_pct = meta_p.get("min_stop_pct", 2.5)
            r_threshold = initial_risk_pct * self.parameters.get("accelerated_tenaglia_r_mult", 2.0)
            if fav_pct >= r_threshold and entry_price > 0:
                tenaglia_lock_pct = round(fav_pct * 0.85, 2)
                tenaglia_stop = round(entry_price * (1.0 - tenaglia_lock_pct / 100.0) if is_short else entry_price * (1.0 + tenaglia_lock_pct / 100.0), 2)
                is_tenaglia_tighter = (tenaglia_stop < stop_price) if is_short else (tenaglia_stop > stop_price)
                if stop_price == 0.0 or is_tenaglia_tighter:
                    stop_price = tenaglia_stop
                    self.active_stops[symbol] = stop_price
                    if not self.notified_tenaglia.get(symbol, False):
                        self.notified_tenaglia[symbol] = True
                        locked_dollars = abs(tenaglia_stop - entry_price) * qty
                        try:
                            send_notification(
                                f"⚡ <b>TENAGLIA ACCELERATA ATTIVATA (&gt;{self.parameters.get('accelerated_tenaglia_r_mult', 2.0):.1f}R SUPER-GAIN)</b>\n\n"
                                f"• Titolo: <b>{symbol}</b> ({'SHORT' if is_short else 'LONG'})\n"
                                f"• Guadagno di Picco: <b>+{fav_pct:.2f}%</b> (&gt;{fav_pct/initial_risk_pct:.1f}R)\n"
                                f"• Nuovo Stop a Tenaglia: <b>${tenaglia_stop:.2f}</b> (Blindato: <b>+{tenaglia_lock_pct:.2f}%</b>)\n"
                                f"• Profitto Minimo Blindato: <b>+${locked_dollars:,.2f}</b>\n"
                                f"• <i>La tenaglia si stringe blindando l'85% del picco massimo per massimizzare il Capture Ratio!</i>"
                            )
                        except Exception:
                            pass
                    logger.info(f"[TENAGLIA ACCELERATA] {symbol} supera {r_threshold:.1f}% (+{fav_pct:.2f}%): Stop a ${stop_price:.2f} (Lock: +{tenaglia_lock_pct}%)")

            # Cricchetto Ratchet (ogni 5 minuti)
            now = datetime.now()
            last_update = self.last_stop_update.get(symbol, datetime.min)
            if (now - last_update).total_seconds() >= 300:
                try:
                    df_sym_b, t_eval = self._exit_model_inputs(symbol)
                    self.last_stop_update[symbol] = now
                    atr = compute_atr(df_sym_b, period=14, default_pct=0.018)
                    min_cushion = max(curr_price * 0.012, 1.0 * atr)

                    meta_p = self.learner.get_meta_params()
                    be_trigger = meta_p.get("break_even_pct", 1.0) / 100.0
                    be_protect = meta_p.get("break_even_protect_pct", 0.2) / 100.0

                    if is_short:
                        # SHORT: lo stop è un tetto, può solo SCENDERE
                        new_roof = t_eval["dynamic_stop_loss_short"]
                        if new_roof < stop_price and (new_roof - curr_price) >= min_cushion:
                            logger.info(f"[CRICCHETTO SHORT] Abbassato Stop per {symbol}: da ${stop_price:.2f} a ${new_roof:.2f} (Prezzo: ${curr_price:.2f})")
                            stop_price = new_roof
                            self.active_stops[symbol] = stop_price

                        # Break-Even Short adattivo
                        if entry_price > 0 and curr_price <= entry_price * (1.0 - be_trigger):
                            be_stop = round(entry_price * (1.0 - be_protect), 2)
                            if be_stop < stop_price:
                                logger.info(f"[BREAK-EVEN SHORT] Blindato profitto short {symbol}: Stop a ${be_stop:.2f} (Entry: ${entry_price:.2f})")
                                stop_price = be_stop
                                self.active_stops[symbol] = stop_price
                                try:
                                    send_notification(
                                        f"🛡️ <b>BREAK-EVEN ATTIVATO (SHORT)</b>\n\n"
                                        f"• Titolo: <b>{symbol}</b>\n"
                                        f"• Prezzo Attuale: <b>${curr_price:.2f}</b> (+{be_trigger*100:.1f}% di profitto)\n"
                                        f"• Prezzo di Vendita: ${entry_price:.2f}\n"
                                        f"• Nuovo Stop Protettivo: <b>${be_stop:.2f}</b>\n"
                                        f"• <i>Rischio trade azzerato al 100%!</i>"
                                    )
                                except Exception:
                                    pass
                    else:
                        # LONG: lo stop è un pavimento, può solo SALIRE
                        new_floor = t_eval["dynamic_stop_loss"]
                        if new_floor > stop_price and (curr_price - new_floor) >= min_cushion:
                            logger.info(f"[CRICCHETTO LONG] Alzato Stop per {symbol}: da ${stop_price:.2f} a ${new_floor:.2f} (Prezzo: ${curr_price:.2f})")
                            stop_price = new_floor
                            self.active_stops[symbol] = stop_price

                        # Break-Even Long adattivo
                        if entry_price > 0 and curr_price >= entry_price * (1.0 + be_trigger):
                            be_stop = round(entry_price * (1.0 + be_protect), 2)
                            if be_stop > stop_price:
                                logger.info(f"[BREAK-EVEN LONG] Blindato trade {symbol}: Stop a ${be_stop:.2f} (Entry: ${entry_price:.2f})")
                                stop_price = be_stop
                                self.active_stops[symbol] = stop_price
                                try:
                                    send_notification(
                                        f"🛡️ <b>BREAK-EVEN ATTIVATO (LONG)</b>\n\n"
                                        f"• Titolo: <b>{symbol}</b>\n"
                                        f"• Prezzo Attuale: <b>${curr_price:.2f}</b> (+{be_trigger*100:.1f}% di profitto)\n"
                                        f"• Prezzo di Carico: ${entry_price:.2f}\n"
                                        f"• Nuovo Stop Protettivo: <b>${be_stop:.2f}</b>\n"
                                        f"• <i>Rischio trade azzerato al 100%!</i>"
                                    )
                                except Exception:
                                    pass
                except Exception as ex:
                    logger.warning(f"Errore aggiornamento cricchetto per {symbol}: {ex}")

            # Controllo violazione Stop Dinamico
            stop_hit = False
            if is_short and stop_price > 0 and curr_price >= stop_price:
                stop_hit = True
                logger.warning(f"[!] STOP LOSS COLPITO (SHORT) per {symbol}: Prezzo ${curr_price:.2f} >= Stop ${stop_price:.2f}")
                # Annulla lo stop lato server e copre a mercato solo se la posizione è ancora aperta
                self._close_position(symbol, True, qty)
            elif not is_short and stop_price > 0 and curr_price <= stop_price:
                stop_hit = True
                logger.warning(f"[!] STOP LOSS COLPITO (LONG) per {symbol}: Prezzo ${curr_price:.2f} <= Stop ${stop_price:.2f}")
                self._close_position(symbol, False, qty)

            if stop_hit:
                side_str = "SHORT (Buy to cover)" if is_short else "LONG (Vendita)"
                entry = self.entry_prices.get(symbol, curr_price)
                if is_short:
                    pnl_dollars = (entry - curr_price) * qty
                    pnl_pct = ((entry - curr_price) / entry) * 100 if entry > 0 else 0.0
                else:
                    pnl_dollars = (curr_price - entry) * qty
                    pnl_pct = ((curr_price - entry) / entry) * 100 if entry > 0 else 0.0

                pnl_icon = "🟢" if pnl_dollars >= 0 else "🔴"
                pnl_sign = "+" if pnl_dollars >= 0 else ""
                liq_value = qty * curr_price
                header_title = "🛡️ <b>BREAK-EVEN / TRAILING STOP PRESO (PROFITTO)</b>" if pnl_dollars >= 0 else "🛑 <b>STOP LOSS COLPITO (DIFESA CAPITALE)</b>"

                try:
                    send_notification(
                        f"{header_title}\n\n"
                        f"• Titolo: <b>{symbol}</b> ({side_str})\n"
                        f"• Azioni liquidate: <b>{qty}</b>\n"
                        f"• Prezzo Carico: <b>${entry:.2f}</b>\n"
                        f"• Prezzo Uscita: <b>${curr_price:.2f}</b>\n"
                        f"• Controvalore Liquidato: <b>${liq_value:,.2f}</b>\n"
                        f"• Risultato Trade: {pnl_icon} <b>{pnl_sign}${pnl_dollars:,.2f} ({pnl_pct:+.2f}%)</b>"
                    )
                except Exception:
                    pass

                peak_fav = self.peak_profits.pop(symbol, 0.0)
                mae_adv = self.max_adverse_excursions.pop(symbol, 0.0)
                try:
                    self.learner.record_trade_result(
                        symbol=symbol,
                        side="short" if is_short else "long",
                        pnl_pct=pnl_pct,
                        pnl_dollars=pnl_dollars,
                        exit_reason="stop_loss" if pnl_dollars < 0 else "trailing_stop",
                        peak_profit_pct=peak_fav,
                        mae_pct=mae_adv
                    )
                except Exception as l_err:
                    logger.warning(f"Errore aggiornamento adaptive learner: {l_err}")

                self.active_stops.pop(symbol, None)
                self.entry_prices.pop(symbol, None)
                self.last_stop_update.pop(symbol, None)
                self.notified_tiers.pop(symbol, None)
                self.notified_tenaglia.pop(symbol, None)
                try:
                    self.learner.clear_peak_price(symbol)
                    self.learner.clear_adverse_price(symbol)
                except Exception:
                    pass

                if pnl_dollars < 0:
                    cooldown_until = datetime.now() + timedelta(minutes=75)
                    self.ticker_cooldowns[symbol] = cooldown_until
                    self.stopped_trade_info[symbol] = {
                        "side": "short" if is_short else "long",
                        "price": curr_price,
                        "date": datetime.now().date()
                    }
                    logger.info(f"[COOLDOWN STOP LOSS] {symbol} messo in pausa per 75 minuti fino alle {cooldown_until.strftime('%H:%M:%S')} (anti-whipsaw, stop registrato a ${curr_price:.2f})")
                else:
                    cooldown_min = self.parameters.get("profit_reentry_cooldown_min", 15)
                    cooldown_until = datetime.now() + timedelta(minutes=cooldown_min)
                    self.ticker_cooldowns[symbol] = cooldown_until
                    logger.info(f"[COOLDOWN PROFIT/BE] {symbol} chiuso in profitto/BE. Pausa di {cooldown_min} minuti fino alle {cooldown_until.strftime('%H:%M:%S')} (anti-flicker)")

                continue

            # Stop lato server su Alpaca allineato allo stop dinamico (protegge anche se il bot si ferma)
            self._sync_server_stop(symbol, qty, is_short, stop_price)

            # Controllo Hard Exit Pre-Trimestrale: se la trimestrale è oggi (AMC) o domani mattina (BMO), liquidare per azzerare rischio overnight
            hard_exit = self.news_guardian.check_hard_exit_pre_earnings(symbol)
            if hard_exit.get("must_exit", False):
                logger.warning(f"[!] HARD EXIT PRE-EARNINGS per {symbol}: {hard_exit['reason']}")
                # Annulla lo stop lato server e chiude a mercato solo se la posizione è ancora aperta
                self._close_position(symbol, is_short, qty)

                entry = self.entry_prices.get(symbol, curr_price)
                if is_short:
                    pnl_dollars = (entry - curr_price) * qty
                    pnl_pct = ((entry - curr_price) / entry) * 100 if entry > 0 else 0.0
                else:
                    pnl_dollars = (curr_price - entry) * qty
                    pnl_pct = ((curr_price - entry) / entry) * 100 if entry > 0 else 0.0

                pnl_icon = "🟢" if pnl_dollars >= 0 else "🔴"
                pnl_sign = "+" if pnl_dollars >= 0 else ""

                try:
                    send_notification(
                        f"🚨 <b>HARD EXIT PRE-TRIMESTRALE ESEGUITO</b>\n\n"
                        f"• Titolo: <b>{symbol}</b>\n"
                        f"• Azioni liquidate: <b>{qty}</b>\n"
                        f"• Prezzo Carico: <b>${entry:.2f}</b>\n"
                        f"• Prezzo Uscita: <b>${curr_price:.2f}</b>\n"
                        f"• Risultato Trade: {pnl_icon} <b>{pnl_sign}${pnl_dollars:,.2f} ({pnl_pct:+.2f}%)</b>\n"
                        f"• Motivo: {hard_exit['reason']}\n"
                        f"• <i>Liquidato per azzerare il rischio da gap notturno!</i>"
                    )
                except Exception:
                    pass

                peak_fav = self.peak_profits.pop(symbol, 0.0)
                mae_adv = self.max_adverse_excursions.pop(symbol, 0.0)
                try:
                    self.learner.record_trade_result(
                        symbol=symbol,
                        side="short" if is_short else "long",
                        pnl_pct=pnl_pct,
                        pnl_dollars=pnl_dollars,
                        exit_reason="hard_exit",
                        peak_profit_pct=peak_fav,
                        mae_pct=mae_adv
                    )
                except Exception:
                    pass

                self.active_stops.pop(symbol, None)
                self.entry_prices.pop(symbol, None)
                self.last_stop_update.pop(symbol, None)
                self.notified_tiers.pop(symbol, None)
                self.notified_tenaglia.pop(symbol, None)
                try:
                    self.learner.clear_peak_price(symbol)
                    self.learner.clear_adverse_price(symbol)
                except Exception:
                    pass

                if pnl_dollars < 0:
                    cooldown_until = datetime.now() + timedelta(minutes=75)
                    self.ticker_cooldowns[symbol] = cooldown_until
                    self.stopped_trade_info[symbol] = {
                        "side": "short" if is_short else "long",
                        "price": curr_price,
                        "date": datetime.now().date()
                    }
                    logger.info(f"[COOLDOWN EARNINGS EXIT] {symbol} chiuso pre-trimestrale in perdita. Pausa di 75 minuti fino alle {cooldown_until.strftime('%H:%M:%S')} (anti-whipsaw)")
                else:
                    cooldown_min = self.parameters.get("profit_reentry_cooldown_min", 15)
                    cooldown_until = datetime.now() + timedelta(minutes=cooldown_min)
                    self.ticker_cooldowns[symbol] = cooldown_until
                    logger.info(f"[COOLDOWN EARNINGS EXIT] {symbol} chiuso pre-trimestrale in gain/BE. Pausa di {cooldown_min} minuti fino alle {cooldown_until.strftime('%H:%M:%S')}")

                continue

            # Controllo News Guardian durante la detenzione
            news_eval = self.news_guardian.evaluate_symbol_safety(symbol, side="short" if is_short else "long")
            if news_eval.get("emergency_exit_required", False):
                logger.warning(f"[!] VETO D'EMERGENZA NEWS per {symbol} ({'SHORT' if is_short else 'LONG'}): {news_eval['reason']}")
                # Annulla lo stop lato server e chiude a mercato solo se la posizione è ancora aperta
                self._close_position(symbol, is_short, qty)

                entry = self.entry_prices.get(symbol, curr_price)
                if is_short:
                    pnl_dollars = (entry - curr_price) * qty
                    pnl_pct = ((entry - curr_price) / entry) * 100 if entry > 0 else 0.0
                else:
                    pnl_dollars = (curr_price - entry) * qty
                    pnl_pct = ((curr_price - entry) / entry) * 100 if entry > 0 else 0.0

                pnl_icon = "🟢" if pnl_dollars >= 0 else "🔴"
                pnl_sign = "+" if pnl_dollars >= 0 else ""

                try:
                    send_notification(
                        f"⚠️ <b>USCITA D'EMERGENZA NEWS GUARDIAN</b>\n\n"
                        f"• Titolo: <b>{symbol}</b>\n"
                        f"• Azioni liquidate: <b>{qty}</b>\n"
                        f"• Prezzo Carico: <b>${entry:.2f}</b>\n"
                        f"• Prezzo Uscita: <b>${curr_price:.2f}</b>\n"
                        f"• Risultato Trade: {pnl_icon} <b>{pnl_sign}${pnl_dollars:,.2f} ({pnl_pct:+.2f}%)</b>\n"
                        f"• Motivo: {news_eval['reason']}"
                    )
                except Exception:
                    pass
                peak_fav = self.peak_profits.pop(symbol, 0.0)
                mae_adv = self.max_adverse_excursions.pop(symbol, 0.0)
                try:
                    self.learner.record_trade_result(
                        symbol=symbol,
                        side="short" if is_short else "long",
                        pnl_pct=pnl_pct,
                        pnl_dollars=pnl_dollars,
                        exit_reason="news_veto",
                        peak_profit_pct=peak_fav,
                        mae_pct=mae_adv
                    )
                except Exception:
                    pass
                self.active_stops.pop(symbol, None)
                self.entry_prices.pop(symbol, None)
                self.last_stop_update.pop(symbol, None)
                self.notified_tiers.pop(symbol, None)
                self.notified_tenaglia.pop(symbol, None)
                try:
                    self.learner.clear_peak_price(symbol)
                    self.learner.clear_adverse_price(symbol)
                except Exception:
                    pass

                if pnl_dollars < 0:
                    cooldown_until = datetime.now() + timedelta(minutes=75)
                    self.ticker_cooldowns[symbol] = cooldown_until
                    self.stopped_trade_info[symbol] = {
                        "side": "short" if is_short else "long",
                        "price": curr_price,
                        "date": datetime.now().date()
                    }
                    logger.info(f"[COOLDOWN NEWS VETO] {symbol} messo in pausa per 75 minuti fino alle {cooldown_until.strftime('%H:%M:%S')} (anti-whipsaw)")
                else:
                    cooldown_min = self.parameters.get("profit_reentry_cooldown_min", 15)
                    cooldown_until = datetime.now() + timedelta(minutes=cooldown_min)
                    self.ticker_cooldowns[symbol] = cooldown_until
                    logger.info(f"[COOLDOWN NEWS VETO] {symbol} chiuso per veto in gain/BE. Pausa di {cooldown_min} minuti fino alle {cooldown_until.strftime('%H:%M:%S')}")

        # ---------------------------------------------------------------------
        # 2. CONTROLLO LIMITI PORTAFOGLIO
        # ---------------------------------------------------------------------
        if len(positions) >= self.parameters["max_positions"]:
            logger.info("[*] Raggiunto il limite massimo di posizioni contemporanee. Nessun nuovo acquisto.")
            return

        min_required_cash = portfolio_val * self.parameters["cash_buffer"]
        if cash < min_required_cash:
            logger.info(f"[*] Riserva di liquidita' attiva (richiesti ${min_required_cash:,.2f}, disponibili ${cash:,.2f}). Nessun nuovo acquisto.")
            return

        # Controllo finestra pre-chiusura: nessuna nuova operazione negli ultimi N minuti prima della chiusura REALE
        now_ny = self.market_clock.now_ny()
        no_new_min_before = self.parameters.get("eod_no_new_minutes_before_close", 15)
        if self.market_clock.is_entry_cutoff(no_new_min_before, now_ny):
            mtc = self.market_clock.minutes_to_close(now_ny)
            mtc_str = f"{mtc:.0f} min alla chiusura" if mtc is not None else "nessuna seduta oggi"
            logger.info(f"[*] Finestra pre-chiusura seduta attiva ({now_ny.strftime('%H:%M:%S')} NY, {mtc_str}). Nessun nuovo acquisto/short.")
            return

        # Buffer di calma nei primi N minuti dall'apertura REALE (aste caotiche e falsi breakout)
        open_calm_min = self.parameters.get("market_open_calm_buffer_min", 10)
        if self.market_clock.is_open_buffer(open_calm_min, now_ny):
            logger.info(f"[*] BUFFER CALMA APERTURA: primi {open_calm_min} minuti di seduta ({now_ny.strftime('%H:%M:%S')} NY). Nessun nuovo ingresso per evitare il caos di campana.")
            return

        # ---------------------------------------------------------------------
        # 3. SCANNER CANDIDATI BIDIREZIONALE: TIMESTRAL (LONG & SHORT)
        # ---------------------------------------------------------------------
        now_ts = datetime.now()
        # Cooldown di 10 minuti per ordini recentemente inviati (anti race-condition / triplo acquisto)
        self.pending_order_times = {s: t for s, t in self.pending_order_times.items() if (now_ts - t).total_seconds() < 600}
        # Pulizia ticker in cooldown post-stop loss (anti-whipsaw / revenge trading)
        self.ticker_cooldowns = {s: t for s, t in self.ticker_cooldowns.items() if now_ts < t}

        # Recupera eventuali ordini aperti / pendenti non ancora eseguiti
        tracked_open = set()
        try:
            for o in self.get_orders():
                if hasattr(o, "is_active") and o.is_active():
                    tracked_open.add(o.symbol)
        except Exception:
            pass

        symbols_to_scan = [
            s for s in self.parameters["symbols"] 
            if s not in pos_symbols 
            and s not in tracked_open 
            and s not in self.pending_order_times
            and s not in self.ticker_cooldowns
        ]

        # Spunto 1: Macro Regime Switch QQQ
        macro = self.evaluate_macro_regime()
        regime = macro.get("regime", "NEUTRAL")
        allow_long = macro.get("allow_long", True)
        allow_short = macro.get("allow_short", True)
        logger.info(f"[*] Macro Regime: {regime} (QQQ: ${macro.get('qqq_curr', 0):.2f}, Intraday: {macro.get('qqq_intraday_pct', 0):+.2f}%, Long: {allow_long}, Short: {allow_short})")

        # Spunto 2: Ordinamento Cross-Sectional per Forza Relativa vs QQQ
        symbols_to_scan = self.rank_candidates_by_relative_strength(
            symbols_to_scan,
            is_bearish_regime=(regime == "RISK_OFF_BEARISH")
        )

        for symbol in symbols_to_scan:
            try:
                # A. Snapshot alla chiusura dell'ultima candela oraria COMPLETATA (features.py):
                #    stesse definizioni del dataset di training del Meta-Judge (apertura = prima candela
                #    regolare, massimo/minimo di seduta, ATR vero, EMA20 oraria, contesto Timestral 196 candele).
                snap = hourly_snapshot(self._get_hourly_bars(symbol))
                if snap is None:
                    logger.debug(f"[*] {symbol}: nessuna candela regolare completata oggi o storico insufficiente. Salto.")
                    continue

                curr_price = snap["curr_price"]        # prezzo di decisione = close della candela (come in training)
                day_open = snap["day_open"]
                intraday_pct = snap["intraday_pct"]
                ema20_h = snap["ema20_h"]
                atr_true = snap["atr"]

                daily_sma20 = self.daily_sma20.get(symbol)
                rs_val = self.rs_scores.get(symbol, 0.0)

                # Spunto 3: Anti-Exhaustion Guard (Filtro Rubber-Band con Elasticità sui Breakout)
                # Le soglie 4.8x/5.8x sono state tarate sull'ATR con pavimento all'1.8% del prezzo:
                # il filtro mantiene quel comportamento (la feature del modello usa invece l'ATR vero).
                exhaustion_atr = max(atr_true, curr_price * 0.018)
                exhaustion_ext = abs(curr_price - day_open) / exhaustion_atr if exhaustion_atr > 0 else 0.0
                max_extension_limit = self.parameters.get("anti_exhaustion_atr_limit", 4.8)
                # Breakout Elasticity: se il titolo è un leader con forza relativa eccezionale (RS >= +4.0%) e sopra open, concedi fino a 5.8x ATR
                if rs_val >= 4.0 and curr_price > day_open:
                    max_extension_limit = max(max_extension_limit, 5.8)

                if exhaustion_ext > max_extension_limit:
                    logger.info(f"[*] ANTI-EXHAUSTION GUARD: Bloccato ingresso su {symbol} (Estensione da Open: {exhaustion_ext:.1f}x ATR > {max_extension_limit:.1f}x, {intraday_pct:+.2f}%). Rischio rimbalzo tecnico / squeeze. Salto trade.")
                    continue

                # B. Filtro 1: Predizione Serie Temporali Bidirezionale con Timestral-209M
                # (Include Path Consistency Check anti-fossa e Skewness Asimmetrico anti fat-tail)
                # Una sola previsione per candela completata (cache), sugli stessi 196 close del training.
                t_res = self._timestral_on_closes(symbol, snap["timestamp"], snap["context"])

                trade_side = None
                trigger_reason = "TIMESTRAL_AI"
                if t_res["is_bullish"]:
                    trade_side = "long"
                elif t_res["is_bearish"]:
                    trade_side = "short"
                rs_val = self.rs_scores.get(symbol, 0.0)

                # -----------------------------------------------------------------
                # REGIME-FORCED SHORT RIMOSSO (ANTI-SHORT SQUEEZE):
                # Uno SHORT è ammesso esclusivamente se Timestral-209M ha previsto un
                # ribasso effettivo (t_res["is_bearish"] == True), OPPURE nel caso di un
                # crollo isolato eccezionale (OUTLIER_BREAKDOWN_MOMENTUM) con debolezza conclamata.
                # -----------------------------------------------------------------
                if trade_side != "short" and intraday_pct <= -3.0 and rs_val <= -3.0:
                    if not t_res.get("is_bullish", False) and t_res.get("path_consistent_short", True):
                        trade_side = "short"
                        trigger_reason = "OUTLIER_BREAKDOWN_MOMENTUM"
                        logger.info(f"[+] OUTLIER BREAKDOWN SHORT autorizzato per {symbol}! (Intraday: {intraday_pct:+.2f}%, RS: {rs_val:+.2f}%).")
                elif trade_side != "long" and regime != "RISK_OFF_BEARISH" and intraday_pct >= 2.5 and rs_val >= 2.0:
                    above_daily = (curr_price > daily_sma20) if daily_sma20 else True
                    if (
                        above_daily
                        and curr_price > ema20_h
                        and not t_res.get("is_bearish", False)
                        and not t_res.get("is_falling_knife", False)
                        and t_res.get("expected_return_pct", 0.0) >= -0.20
                        and t_res.get("path_consistent_long", True)
                    ):
                        trade_side = "long"
                        trigger_reason = "OUTLIER_BREAKOUT_MOMENTUM"
                        logger.info(f"[+] OUTLIER BREAKOUT LONG autorizzato per {symbol}! (Intraday: {intraday_pct:+.2f}%, RS: {rs_val:+.2f}%, Timestral: {t_res.get('expected_return_pct', 0.0):+.2f}%).")

                if not trade_side:
                    # Logging diagnostico se scartato dai filtri qualitativi di traiettoria o skewness
                    exp_ret = t_res.get("expected_return_pct", 0.0)
                    if exp_ret > 0.5 and not t_res.get("is_falling_knife", False):
                        if not t_res.get("path_consistent_long", True):
                            logger.info(f"[*] PATH FILTER: Scartato segnale LONG su {symbol} (previsto {exp_ret:+.2f}%, ma dip iniziale q50 del {t_res.get('early_drop_pct')}%)")
                        elif not t_res.get("skew_ok_long", True):
                            logger.info(f"[*] SKEW FILTER: Scartato segnale LONG su {symbol} per coda ribassista eccessiva (Skew D/U: {t_res.get('skewness_ratio')} > {self.parameters.get('max_skew_ratio_long', 2.0)})")
                    elif exp_ret < -0.5 and not t_res.get("is_short_squeeze", False):
                        if not t_res.get("path_consistent_short", True):
                            logger.info(f"[*] PATH FILTER: Scartato segnale SHORT su {symbol} per spike iniziale anomalo (+{t_res.get('early_spike_pct')}%)")
                        elif not t_res.get("skew_ok_short", True):
                            logger.info(f"[*] SKEW FILTER: Scartato segnale SHORT su {symbol} per potenziale ribassista asimmetrico debole (Skew D/U: {t_res.get('skewness_ratio')} < {self.parameters.get('min_skew_ratio_short', 0.75)})")
                    continue

                # -----------------------------------------------------------------
                # VETO INTRADAY TREND & ANTI-REVENGE PER OPERAZIONI SHORT
                # -----------------------------------------------------------------
                if trade_side == "short":
                    # 0. Veto Titoli Vincolati a Long-Only (es. TSLA contro retail short-squeeze)
                    long_only_list = self.parameters.get("long_only_symbols", ["TSLA"])
                    if symbol in long_only_list:
                        logger.info(f"[*] LONG-ONLY RULE: Bloccato SHORT su {symbol} (titolo vincolato a Long-Only anti-squeeze). Operazione scartata.")
                        continue

                    # 1. Veto Mercato Rialzista: vietato shortare se QQQ intraday supera la soglia (+0.10%)
                    short_max_qqq = self.parameters.get("short_max_qqq_intraday_pct", 0.10)
                    qqq_intra = macro.get("qqq_intraday_pct", 0.0)
                    if qqq_intra > short_max_qqq:
                        logger.info(f"[*] SHORT VETO: Bloccato short su {symbol} (QQQ {qqq_intra:+.2f}% > +{short_max_qqq:.2f}%). Vietato shortare con mercato rialzista!")
                        continue

                    # 2. Veto Titolo Forte/Verde: vietato shortare titoli verdi o piatti (richiesto almeno -0.50%)
                    short_min_stock = self.parameters.get("short_min_stock_intraday_pct", -0.50)
                    if intraday_pct > short_min_stock:
                        logger.info(f"[*] SHORT VETO: Bloccato short su {symbol} (Intraday {intraday_pct:+.2f}% > {short_min_stock:+.2f}%). Vietato shortare titoli verdi o resilienti!")
                        continue

                    # 3. Veto Ridosso Massimi: vietato shortare se il prezzo scambia a meno dello 0.8% dai massimi di giornata
                    day_high = snap["day_high"]  # massimo della seduta regolare di oggi
                    if day_high > 0 and curr_price >= (day_high * 0.992):
                        dist_high_pct = ((day_high - curr_price) / day_high) * 100
                        logger.info(f"[*] SHORT VETO: Bloccato short su {symbol} a ridosso dei massimi (${curr_price:.2f} vs High ${day_high:.2f}, distanza -{dist_high_pct:.2f}% < 0.8%). Rischio squeeze!")
                        continue

                    # 4. Veto Anti-Revenge Trading: vietato re-shortare lo stesso giorno a prezzo uguale o superiore allo stop preso
                    stopped_info = self.stopped_trade_info.get(symbol)
                    if stopped_info and stopped_info.get("date") == datetime.now().date() and stopped_info.get("side") == "short":
                        last_stop_p = stopped_info.get("price", 0.0)
                        if curr_price >= (last_stop_p * 0.995):
                            logger.info(f"[*] SHORT ANTI-REVENGE VETO: Bloccato short su {symbol} (già stoppato oggi a ${last_stop_p:.2f}, prezzo attuale ${curr_price:.2f} >= ${last_stop_p * 0.995:.2f}). Evitato revenge trading!")
                            continue

                # Spunto 1 & Miglioramento C: Controllo direzionale Macro Regime QQQ + Permesso Outlier
                if trade_side == "long" and not allow_long:
                    logger.info(f"[*] Macro Regime {regime}: bloccato acquisto LONG per {symbol} (QQQ {macro.get('qqq_intraday_pct', 0):+.2f}%). Salto trade.")
                    continue
                if trade_side == "short" and not allow_short:
                    # Permesso Eccezionale Outlier: se il titolo sta crollando da solo (RS <= -3.0% vs QQQ) con Timestral o crollo intraday
                    if rs_val <= -3.0 and (t_res.get("expected_return_pct", 0) <= -1.2 or intraday_pct <= -2.0):
                        logger.info(f"[+] SHORT OUTLIER AUTORIZZATO per {symbol} in regime {regime}! (Debolezza estrema: RS {rs_val:+.2f}% vs QQQ, Intraday: {intraday_pct:+.2f}%)")
                    else:
                        logger.info(f"[*] Macro Regime {regime}: bloccata vendita SHORT per {symbol} (QQQ {macro.get('qqq_intraday_pct', 0):+.2f}%, RS: {rs_val:+.2f}%). Salto trade.")
                        continue

                # Miglioramento B: Trend Alignment con SMA-20 Daily & Rebound Momentum Convalidato
                if daily_sma20:
                    if trade_side == "long" and curr_price < daily_sma20:
                        dist_sma_pct = ((curr_price - daily_sma20) / daily_sma20) * 100
                        # Verifica se è un rimbalzo intraday convalidato su base oraria (Rebound Momentum)
                        is_hourly_rebound = (
                            curr_price > ema20_h 
                            and intraday_pct > 0.30 
                            and t_res.get("expected_return_pct", 0.0) >= 0.70 
                            and t_res.get("path_consistent_long", True)
                            and regime != "RISK_OFF_BEARISH"
                        )
                        if is_hourly_rebound:
                            logger.info(f"[+] REBOUND LONG CONFERMATO per {symbol}: prezzo ${curr_price:.2f} < SMA20 Daily ${daily_sma20:.2f} ({dist_sma_pct:+.2f}%), ma sopra EMA20 oraria (${ema20_h:.2f}) con previsto Timestral {t_res.get('expected_return_pct', 0.0):+.2f}% e intraday {intraday_pct:+.2f}%. Operazione autorizzata!")
                        else:
                            logger.info(f"[*] TREND ALIGNMENT: Bloccato LONG su {symbol} (${curr_price:.2f} < SMA20 Daily ${daily_sma20:.2f}, {dist_sma_pct:+.2f}%). Evitato coltello che cade!")
                            continue
                    if trade_side == "short" and curr_price > daily_sma20:
                        # Se il titolo è sopra la SMA20 Daily, short ammesso SOLO se è un Outlier con RS <= -3.0% o breakdown intraday in Bearish Regime
                        is_bearish_breakdown = (regime == "RISK_OFF_BEARISH" and intraday_pct <= -1.5)
                        if rs_val > -3.0 and not is_bearish_breakdown:
                            dist_sma_pct = ((curr_price - daily_sma20) / daily_sma20) * 100
                            logger.info(f"[*] TREND ALIGNMENT: Bloccato SHORT su {symbol} (${curr_price:.2f} > SMA20 Daily ${daily_sma20:.2f}, {dist_sma_pct:+.2f}%). Trend primario rialzista intatto!")
                            continue

                # Controllo Anti-Concentrazione Cluster di Settore (Max 2 posizioni per cluster)
                cand_cluster = get_symbol_cluster(symbol)
                cluster_count = sum(1 for p in positions if get_symbol_cluster(p.symbol) == cand_cluster)
                if cluster_count >= self.parameters.get("max_cluster_positions", 2):
                    logger.info(f"[*] CLUSTER LIMIT: Bloccato {symbol} ({cand_cluster}) - gia' presenti {cluster_count} posizioni nel settore! Salto trade.")
                    continue

                # Spunto 2: Filtro Anti-Rumore per Cluster CRYPTO_FINTECH (MSTR, COIN, HOOD)
                # Richiede un breakdown/breakout orario marcato (<= -1.5% o RS <= -1.5% per short, >= +1.5% per long)
                # per eliminare falsi segnali dovuti al noise speculativo retail da 5 minuti.
                if cand_cluster == "CRYPTO_FINTECH":
                    if trade_side == "short" and intraday_pct > -1.5 and rs_val > -1.5:
                        logger.info(f"[*] ANTI-RUMORE CRYPTO: Bloccato SHORT su {symbol} (Intraday: {intraday_pct:+.2f}%, RS: {rs_val:+.2f}%). Rumore non confermato da breakdown orario solido.")
                        continue
                    if trade_side == "long" and intraday_pct < 1.5 and rs_val < 1.5:
                        logger.info(f"[*] ANTI-RUMORE CRYPTO: Bloccato LONG su {symbol} (Intraday: {intraday_pct:+.2f}%, RS: {rs_val:+.2f}%). Breakout debole non confermato.")
                        continue

                # C. Filtro 2: Scudo News & Trimestrali con Gemini Flash-Lite
                news_res = self.news_guardian.evaluate_symbol_safety(symbol, side=trade_side)
                if not news_res["safe_to_enter"]:
                    logger.warning(f"[-] VETO NEWS/TRIMESTRALE per {symbol} ({trade_side.upper()}): {news_res['reason']}")
                    continue

                # D. Money Management Matematico con Adaptive Sizing & Respiro (Punti B & C)
                meta_p = self.learner.get_meta_params()
                q_mult = self.learner.get_ticker_multiplier(symbol)

                # Esecuzione al prezzo live; stop iniziale con la stessa formula del training
                # (features.initial_stop: quantile Timestral vs cuscinetto con ATR vero),
                # con i parametri di respiro auto-calibrati dall'Adaptive Learner.
                exec_price = float(self.get_last_price(symbol) or curr_price)
                exec_stop = initial_stop(
                    exec_price, atr_true, t_res, trade_side,
                    min_stop_pct=meta_p.get("min_stop_pct", 1.8),
                    atr_multiplier=meta_p.get("atr_multiplier", 1.5),
                )
                dynamic_stop = exec_stop["stop_price"]
                risk_distance = exec_stop["risk_distance"]
                atr_mult = meta_p.get("atr_multiplier", 1.5)
                if trade_side == "long":
                    risk_pct = self.parameters["risk_pct"]
                    cap_pct = self.parameters["max_cap"]
                else:  # Short
                    risk_pct = self.parameters["short_risk_pct"]
                    cap_pct = self.parameters["short_max_cap"]

                # Controllo coerenza dello stop (distanza minima basata su meta_p, massima configurabile es. 8.5%)
                stop_dist_pct = exec_stop["stop_dist_pct"]
                max_stop_pct = self.parameters.get("max_stop_loss_pct", 8.5)
                if risk_distance <= 0 or stop_dist_pct < (meta_p.get("min_stop_pct", 1.8) * 0.8):
                    logger.info(f"[*] Stop Loss per {symbol} ({trade_side.upper()}) troppo compresso ({stop_dist_pct:.2f}%). Salto trade.")
                    continue
                if stop_dist_pct > max_stop_pct:
                    logger.info(f"[*] Volatilità eccessiva per {symbol} ({trade_side.upper()}): Stop richiesto {stop_dist_pct:.2f}% > {max_stop_pct:.1f}%. Salto trade.")
                    continue

                # D-bis. Giudice Finale LightGBM (Meta-Labeling + Dynamic Confidence Sizing)
                # Riga di feature costruita con features.build_base_features: identica al dataset di training.
                meta_mult = 1.0
                mj_prob = 0.57
                mj_tier = "DISABLED"
                if self.parameters.get("meta_judge_enabled", True):
                    qqq_feats = qqq_features_at(self._get_qqq_context(), snap["timestamp"])
                    if qqq_feats is None:
                        logger.info(f"[*] [META-JUDGE] Contesto QQQ non disponibile per la candela {snap['timestamp']}: salto {symbol}.")
                        continue
                    daily_feats = self.daily_features.get(symbol, {"sma20_prev": None, "rs_5d": 0.0, "quality_rs": 0.0})
                    base_feats = build_base_features(
                        snap, daily_feats, qqq_feats, t_res,
                        hour_ny=snap["hour_ny"], day_of_week=snap["day_of_week"],
                    )
                    # stop_dist_pct del modello: stessa formula e stessi parametri del simulatore di training
                    feat_stop = initial_stop(curr_price, atr_true, t_res, trade_side)
                    mj_res = self.meta_judge.evaluate_features(
                        base_feats,
                        side=trade_side,
                        cluster=cand_cluster,
                        stop_dist_pct=round(feat_stop["stop_dist_pct"], 3),
                        min_prob=self.parameters.get("meta_judge_min_prob", 0.54),
                        high_prob=self.parameters.get("meta_judge_high_prob", 0.60),
                    )
                    mj_prob = mj_res["prob"]
                    mj_tier = mj_res["tier"]
                    meta_mult = mj_res["size_multiplier"]
                    if not mj_res["approved"]:
                        logger.info(f"[*] [META-JUDGE] Scartato {symbol} ({trade_side.upper()}): P(win) = {mj_prob*100:.1f}% < {self.parameters.get('meta_judge_min_prob', 0.54)*100:.1f}%.")
                        continue
                    logger.info(f"[+] [META-JUDGE] Approvato {symbol} ({trade_side.upper()}): P(win) = {mj_prob*100:.1f}% [{mj_tier}] -> Size Multiplier: {meta_mult:.2f}x")

                # Controllo Correlazione con Posizioni Aperte (Marginal Risk Sizing)
                max_corr = 0.0
                corr_sym = None
                if not self.corr_matrix.empty and symbol in self.corr_matrix.columns:
                    for p in positions:
                        if p.symbol in self.corr_matrix.columns:
                            c_val = float(self.corr_matrix.loc[symbol, p.symbol])
                            if c_val > max_corr:
                                max_corr = c_val
                                corr_sym = p.symbol

                corr_mult = 1.0
                if max_corr >= self.parameters.get("correlation_threshold", 0.65):
                    corr_mult = 0.60  # Taglio prudenziale del 40% se elevata correlazione con posizioni aperte
                    logger.info(f"[*] CORRELATION PENALTY: {symbol} ha alta correlazione (+{max_corr:.2f}) con {corr_sym}. Size ridotta del 40% (moltiplicatore: 0.60x).")

                # Taglio size prudenziale per cluster CRYPTO_FINTECH ad alto beta
                crypto_mult = self.parameters.get("crypto_size_multiplier", 0.70) if cand_cluster == "CRYPTO_FINTECH" else 1.0
                if crypto_mult < 1.0:
                    logger.info(f"[*] CRYPTO VOLATILITY SIZING: {symbol} appartiene a {cand_cluster}. Size ridotta al {crypto_mult*100:.0f}% (moltiplicatore: {crypto_mult:.2f}x).")

                # Formula: Quantità = Rischio Max * Bandit Q * Correlazione * Crypto * Meta-Judge / Distanza Stop
                max_risk_dollars = portfolio_val * risk_pct * q_mult * corr_mult * crypto_mult * meta_mult
                qty = int(max_risk_dollars / risk_distance)

                # Cap Massimo per singolo titolo
                max_shares_cap = int((portfolio_val * cap_pct) / exec_price)
                qty = min(qty, max_shares_cap)

                # Controllo Portfolio VaR 95% Pre-Trade Guard (Risk Budgeting)
                cand_dollar = qty * exec_price if trade_side == "long" else -qty * exec_price
                test_weights = {}
                for p in positions:
                    p_price = self.get_last_price(p.symbol) or float(getattr(p, "avg_entry_price", 0.0))
                    test_weights[p.symbol] = p.quantity * p_price
                test_weights[symbol] = cand_dollar

                var_pct, var_dollars = self.estimate_portfolio_var(test_weights, portfolio_val)
                max_var_pct = self.parameters.get("max_portfolio_var_pct", 0.025) * 100

                if var_pct > max_var_pct:
                    scale_factor = max_var_pct / var_pct
                    new_qty = int(qty * scale_factor)
                    if new_qty <= 0:
                        logger.info(f"[*] PORTFOLIO VaR BUDGET: Ordine {symbol} bloccato. VaR previsto ({var_pct:.2f}%) eccede il budget massimo del {max_var_pct:.2f}%.")
                        continue
                    logger.info(f"[*] PORTFOLIO VaR RESIZE: Quantita' {symbol} ridotta da {qty} a {new_qty} azioni per contenere VaR ({var_pct:.2f}% -> {max_var_pct:.2f}%).")
                    qty = new_qty
                    var_pct, var_dollars = max_var_pct, (portfolio_val * max_var_pct / 100.0)

                # Verifica disponibilità liquidità
                costo_totale = qty * exec_price
                if costo_totale > (cash - min_required_cash) or qty <= 0:
                    logger.info(f"[*] Liquidita' insufficiente per {trade_side.upper()} {qty} azioni di {symbol}.")
                    continue

                # E. Esecuzione Ordine (Buy per Long, Sell per Short)
                logger.info(f"[+] SEGNALE {trade_side.upper()} VALIDATO per {symbol}! (Bandit Q={q_mult:.2f}x | MetaJudge={mj_prob*100:.1f}% [{meta_mult:.2f}x] | Corr={corr_mult:.2f}x | VaR={var_pct:.2f}%)")
                logger.info(f"    Prezzo: ${exec_price:.2f} | Stop Dinamico: ${dynamic_stop:.2f} | Quantita': {qty} azioni")
                logger.info(f"    Rendimento atteso: {t_res['expected_return_pct']:+.2f}% | Score News: {news_res['sentiment_score']:+.2f}")

                order_side = "buy" if trade_side == "long" else "sell"
                order = self.create_order(symbol, quantity=qty, side=order_side)
                self.submit_order(order)
                self.pending_order_times[symbol] = datetime.now()
                self.active_stops[symbol] = dynamic_stop
                self.entry_prices[symbol] = exec_price
                self.last_stop_update[symbol] = datetime.now()

                # Notifica istantanea via n8n -> Telegram
                try:
                    icon = "🟢" if trade_side == "long" else "🔴"
                    crypto_str = f" | Crypto: <b>{crypto_mult:.2f}x</b>" if crypto_mult < 1.0 else ""
                    send_notification(
                        f"{icon} <b>NUOVO ORDINE INVIATO ({trade_side.upper()})</b>\n\n"
                        f"• Titolo: <b>{symbol}</b> ({cand_cluster})\n"
                        f"• Modello Trigger: <b>{trigger_reason}</b>\n"
                        f"• Meta-Judge LightGBM: <b>{mj_prob*100:.1f}%</b> ({mj_tier} | Size: <b>{meta_mult:.2f}x</b>)\n"
                        f"• Azioni: <b>{qty}</b> (Rating Bandit: <b>{q_mult:.2f}x</b> | Corr: <b>{corr_mult:.2f}x</b>{crypto_str})\n"
                        f"• Prezzo: <b>${exec_price:.2f}</b> (Controvalore: ${costo_totale:,.2f})\n"
                        f"• Stop Dinamico: <b>${dynamic_stop:.2f}</b> (Respiro: {atr_mult:.1f}x ATR)\n"
                        f"• Portfolio VaR 95%: <b>{var_pct:.2f}%</b> (${var_dollars:,.2f})\n"
                        f"• Rendimento atteso Timestral: <b>{t_res['expected_return_pct']:+.2f}%</b>\n"
                        f"• Score News Guardian: {news_res['sentiment_score']:+.2f}"
                    )
                except Exception as n_err:
                    logger.debug(f"Errore notifica: {n_err}")

                # Gestiamo un'operazione per ciclo
                break

            except Exception as e:
                logger.error(f"Errore durante l'analisi di {symbol}: {e}")
