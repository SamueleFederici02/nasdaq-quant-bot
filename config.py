import os
from pathlib import Path
from dotenv import load_dotenv

# Carica le variabili d'ambiente dal file .env se presente
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Credenziali Alpaca Markets (Paper Trading)
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_API_SECRET") or os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_PAPER = os.getenv("ALPACA_PAPER", "True").lower() in ("true", "1", "yes")
ALPACA_ENDPOINT = os.getenv("ALPACA_ENDPOINT", "https://paper-api.alpaca.markets/v2")

ALPACA_CONFIG = {
    "API_KEY": ALPACA_API_KEY,
    "API_SECRET": ALPACA_SECRET_KEY,
    "PAPER": ALPACA_PAPER,
    "ENDPOINT": ALPACA_ENDPOINT
}

# Credenziali Google Gemini (AI Studio)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Credenziali Finnhub
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "")

# Parametri di Gestione del Rischio (Money Management & Portfolio Risk)
RISK_CONFIG = {
    "MAX_RISK_PER_TRADE": 0.01,       # 1% del capitale a rischio per operazione Long
    "MAX_RISK_PER_SHORT": 0.005,      # 0.5% del capitale a rischio per operazione Short (dimezzato)
    "MAX_POSITION_CAP": 0.20,         # Massimo 20% del capitale allocato su un singolo titolo Long
    "MAX_SHORT_CAP": 0.10,            # Massimo 10% del capitale allocato su un singolo titolo Short
    "MIN_CASH_BUFFER": 0.30,          # Almeno il 30% del portafoglio mantenuto in liquidità
    "MAX_OPEN_POSITIONS": 4,          # Massimo 4 posizioni aperte contemporaneamente
    "MAX_PORTFOLIO_VAR_PCT": 0.025,   # Massimo 2.5% del capitale di VaR 95% a 1 giorno per l'intero portafoglio
    "MAX_CLUSTER_POSITIONS": 2,       # Massimo 2 posizioni aperte contemporaneamente sullo stesso cluster di settore
    "CORRELATION_THRESHOLD": 0.65,    # Soglia correlazione elevata che attiva il ridimensionamento prudenziale (40% cut)
    "CLOSE_POSITIONS_AT_EOD": True,          # Chiudi tutte le posizioni speculative prima della fine della seduta per azzerare il rischio overnight (Flat overnight)
    "EOD_CLOSE_MINUTES_BEFORE_CLOSE": 10,    # Sweep di fine giornata N minuti prima della chiusura REALE (calendario Alpaca: 15:50 nei giorni normali, 12:50 nelle sedute ridotte)
    "EOD_NO_NEW_MINUTES_BEFORE_CLOSE": 15,   # Nessuna nuova operazione negli ultimi N minuti prima della chiusura reale (15:45 nei giorni normali)
    "PROFIT_REENTRY_COOLDOWN_MIN": 15,       # Minuti di attesa prima di rientrare sullo stesso titolo dopo uscita in profitto/break-even (anti-flicker)
    "CRYPTO_SIZE_MULTIPLIER": 0.70,          # Riduzione prudenziale del 30% sulla size dei titoli crypto-fintech (MSTR, COIN, HOOD) ad altissimo beta
    "ANTI_EXHAUSTION_ATR_LIMIT": 4.8,        # Limite max estensione da open (4.8x ATR, estendibile a 5.8x per breakout con RS >= +4.0%)
    "MARKET_OPEN_CALM_BUFFER_MIN": 10,       # Minuti di attesa dall'apertura reale di Wall Street (calendario Alpaca) prima di aprire nuovi trade (filtro anti-whipsaw di campana)
    "SERVER_STOP_TIME_IN_FORCE": "gtc",      # Stop loss lato server su Alpaca: GTC, resta attivo anche se il bot si ferma
    "BARS_CACHE_SECONDS": 180,               # Cache delle candele orarie per simbolo (le candele completate cambiano solo una volta l'ora)
    "ACCELERATED_TENAGLIA_R_MULT": 2.0,      # Moltiplicatore R di profitto oltre il quale scatta la Tenaglia Accelerata (stringe il trailing stop per blindare l'85% del picco)
    "TIMESTRAL_LOOKBACK_DAYS": 28,           # Lookback storico candele orarie (28 giorni = 1 mese di borsa per contesto strutturale)
    "MAX_SKEW_RATIO_LONG": 2.0,              # Massimo rapporto Downside/Upside (D/U <= 2.0) per autorizzare ingressi LONG
    "MIN_SKEW_RATIO_SHORT": 0.75,            # Minimo rapporto Downside/Upside (D/U >= 0.75) per autorizzare ingressi SHORT
    "V_RECOVERY_BOUNCE_PCT": 0.90,           # Rimbalzo minimo dai minimi intraday di QQQ (+0.90%) per attivare il V-Shape Recovery Circuit Breaker
    "SHORT_MAX_QQQ_INTRADAY_PCT": 0.10,      # Massimo intraday di QQQ (+0.10%) oltre il quale qualsiasi operazione SHORT viene categoricamente vietata
    "SHORT_MIN_STOCK_INTRADAY_PCT": -0.50,   # Minimo ribasso intraday del titolo (-0.50%) richiesto per autorizzare uno SHORT (vietato shortare titoli verdi o piatti)
    "LONG_ONLY_SYMBOLS": ["TSLA"],           # Titoli ad altissimo rischio squeeze retail: vietato shortare, ammessi SOLO ingressi LONG
    "MAX_STOP_LOSS_PCT": 8.5,                # Tetto massimo distanza stop loss (8.5% per non bloccare titoli high-beta; il rischio in $ resta invariato)
    "NEWS_VETO_LONG_MIN_SENTIMENT": -0.50,   # Soglia minima sentiment Gemini per bloccare un LONG (solo notizie nettamente negative)
    "NEWS_VETO_SHORT_MAX_SENTIMENT": 0.55,   # Soglia massima sentiment Gemini per bloccare uno SHORT (solo catalizzatori fortemente positivi)
    "META_JUDGE_ENABLED": True,              # Attiva il Giudice Finale LightGBM (Meta-Labeling + Dynamic Confidence Sizing)
    "META_JUDGE_MIN_PROB": 0.54,             # Probabilità minima P(win) richiesta per autorizzare un trade
    "META_JUDGE_HIGH_PROB": 0.60,            # Soglia alta confidenza P(win) per boost size a 1.20x
}

# Mappatura Cluster Settoriali per Anti-Concentrazione
SECTOR_CLUSTERS = {
    "SEMICONDUCTORS": ["NVDA", "AMD", "AVGO", "TSM", "ARM", "ASML", "SMH"],
    "BIG_TECH_SOFTWARE": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "ORCL", "NFLX", "PLTR", "SNOW", "CRWD", "PANW", "APP"],
    "CRYPTO_FINTECH": ["MSTR", "HOOD", "PYPL"],
    "CONSUMER_DIVERSIFIED": ["TSLA", "COST", "LLY", "JPM", "SPY", "QQQ"]
}

def get_symbol_cluster(symbol: str) -> str:
    """Restituisce il cluster settoriale di appartenenza per un dato ticker."""
    for cluster, symbols in SECTOR_CLUSTERS.items():
        if symbol in symbols:
            return cluster
    return "OTHER"

# Panieri Operativi per lo Scanner del Bot (Esclusi i titoli tossici a 0% win rate: UBER, COIN, DDOG, QCOM)
WATCHLIST_CONFIG = {
    # 1. Benchmark e Macro ETF (Sentiment Generale & Chipmakers)
    "BENCHMARKS": ["QQQ", "SPY", "SMH"],

    # 2. Titani della Tecnologia & Monopoli Semiconduttori (Mega-Caps)
    "TECH_TITANS": [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", 
        "TSLA", "AVGO", "TSM", "AMD", "ASML", "ORCL", "NFLX"
    ],

    # 3. Stabilizzatori Non-Tech (Diversificazione solida & Difensivi)
    "STABILIZERS": ["COST", "LLY", "JPM"],

    # 4. Hyper-Growth & Nuove Promesse AI/Fintech/Cyber (Alta Volatilita')
    "GROWTH_STARS": [
        "PLTR", "ARM", "CRWD", "PANW", 
        "APP", "SNOW", "HOOD", "MSTR"
    ]
}

# Unione complessiva per lo scanner di trading (~31 titoli ultra-liquidi)
DEFAULT_SYMBOLS = (
    WATCHLIST_CONFIG["BENCHMARKS"] +
    WATCHLIST_CONFIG["TECH_TITANS"] +
    WATCHLIST_CONFIG["STABILIZERS"] +
    WATCHLIST_CONFIG["GROWTH_STARS"]
)
