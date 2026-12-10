# AlphaStream: Autonomous Quantitative Trading Engine

AlphaStream is an autonomous, production-grade algorithmic trading system tailored for **27 high-liquidity US equities** (Nasdaq-100 constituents & sector leaders). Built on top of **LumiBot**, it combines a **two-stage Machine Learning pipeline** — **Mistral's `Timestral-209M` Foundation Model** for probabilistic trajectory forecasting and a **LightGBM Meta-Judge** for meta-labeling & dynamic confidence sizing — with multi-layered statistical risk management, anti-short-squeeze circuit breakers, and dynamic trade lifecycle control.

---

## Architecture Overview

![System Architecture Slide](assets/slide_architecture_overview.png)

---

## Live Performance Showcase: +$1,100.33 Session (Friday, Nov 20, 2026)

During the Friday, Nov 20, 2026 trading session, AlphaStream generated **+$1,100.33 net profit (+1.12% single-day return)** on a $98,159.46 starting account, closing **100% flat in cash** ($99,259.79 NAV) at the 15:50 EST sweep with zero overnight exposure:

![Live Performance Friday Nov 20](assets/live_session_performance.png)

### Session Trade Breakdown & Capital Allocation

| Symbol | Sector Cluster | Max Capital Exposure | Net Realized PnL | Return on Capital | Key Driver / Exit Mechanism |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NVDA** | Semiconductors | $9,817.92 | **+$587.68** | **+2.51%** | Accelerated Tenaglia (>2R lock @ +3.8R peak) |
| **META** | Big Tech | $8,608.65 | **+$260.51** | **+1.26%** | Dynamic 5-Min Ratchet Trailing Stop |
| **QQQ** | Benchmark ETF | $5,585.14 | **+$119.77** | **+2.24%** | Trend Continuation Momentum |
| **SMH** | Chipmakers ETF | $9,073.62 | **+$102.65** | **+0.84%** | Sector Momentum Rider |
| **ASML** | Semiconductors | $7,889.52 | **+$72.80** | **+0.80%** | Structural Support Bounce ($q_{05}$) |
| **HOOD** | Crypto / Fintech | $7,576.06 | **+$58.42** | **+0.70%** | Volatility-sized Breakout Sizing |
| **TSM** | Semiconductors | $8,197.60 | **+$45.22** | **+0.44%** | Quantile Median Target Reached |
| **JPM / MSTR / ORCL** | Diversified / Mixed | ~$8,500 each | **-$30.78** (comb.) | -0.06% | Controlled Break-Even Stop Loss |
| **DDOG / COIN** | Cloud / Crypto | ~$6,200 each | **-$115.94** (comb.) | -0.74% | Strict Dynamic Tail Stop ($q_{05}$) |
| **TOTAL SESSION** | **100% Cash at 15:50 EST** | **Peak: ~$38k Concurrent** | **+$1,100.33** | **+1.12% NAV** | **Zero Overnight Gap Risk Sweep** |

#### Session Takeaways
- **Disciplined Exposure**: Individual position exposure never exceeded the 10% risk cap ($10,000 max capital per single ticker).
- **Asymmetric Risk/Reward**: Total gains from winners (**+$1,247.05**) outweighed total controlled losses (**-$146.72**) by more than $8.5:1$.
- **Zero Overnight Shock**: All positions were systematically swept at 15:50 EST, freeing all capital to cash ahead of the weekend.

---

## Key Highlights

- **Two-Stage ML Engine (`Timestral-209M` + `LightGBM Meta-Judge`)**: Pairs 21-quantile probabilistic forecasting with a gradient-boosted meta-model trained on 30,897 simulated trades (24 months) to filter out low-probability setups (`P(win) < 54%`) and scale position sizing (`0.75x` to `1.20x`).
- **V-Shape Recovery Circuit Breaker & Short Vetoes**: Immediately revokes bearish macro regimes and market-covers open short positions if `QQQ` bounces `>= +0.90%` from intraday lows; enforces strict intraday short vetoes (no shorting when `QQQ > +0.10%`, no shorting green stocks or near session highs, no same-day revenge shorts, and `TSLA` Long-Only).
- **Outlier Momentum & Breakout Elasticity**: Captures isolated high-momentum leaders (`Outlier Breakout` / `Breakdown`) with adaptive `ANTI-EXHAUSTION` limits (`4.8x ATR`, extending to `5.8x ATR` on `RS >= +4.0%` breakouts) and hourly `EMA20` rebound validation.
- **Path Consistency & Skewness Guards**: Validates early forecast trajectories ($t+1, t+2, t+3$) and Downside-to-Upside tail dispersion ($D/U$) to eliminate trap entries.
- **Dynamic Structural Stops**: Adaptive volatility cushions ($ATR$ + quantile boundary $q_{05}/q_{95}$) up to `8.5%` max stop cap (with constant fixed-dollar risk sizing) and server-side catastrophic emergency stops.
- **Tenaglia Accelerated Profit Lock**: Ratchet mechanics lock up to 85% of peak gains once a trade exceeds $+2R$ favorable excursion.
- **Flat-Overnight EOD Sweep**: Automatically liquidates speculative positions 10 minutes before the *actual* close from Alpaca's market calendar (15:50 ET on normal days, 12:50 ET on early-close sessions), eliminating overnight gap exposure.
- **Multi-Factor Risk Engine**: Curated 27-ticker watchlist, sector cluster caps, cross-asset correlation penalties, contextual bandit parameter tuning, and Finnhub/Gemini earnings & news shields (`-0.50` / `+0.55` thresholds).

---

## Timestral-209M Probabilistic Forecasting

Rather than relying on noisy single-point predictions, AlphaStream evaluates the full probability distribution of future price steps across 21 quantiles:

![Timestral Quantile Fan Chart](assets/timestral_forecast_example.png)

- **Statistical Boundaries**: $q_{05}$ serves as the floor stop for Long entries, while $q_{95}$ bounds Short positions.
- **Trajectory Validation**: Before opening any position, the engine verifies that the immediate steps do not violate risk buffers before reaching target median $q_{50}$.

---

## Two-Stage ML: LightGBM Meta-Judge & Walk-Forward Validation

While `Timestral-209M` excels at univariate price-series forecasting, it does not observe cross-asset context (`QQQ` intraday direction, relative strength `RS`, time of day, or distance from `SMA20`/`EMA20`). To bridge this gap, AlphaStream runs a **Meta-Labeling** model (`meta_judge.py`) trained on **30,897 historical trade simulations** across 24 months (`2024-12` to `2026-12`) with strict zero-look-ahead alignment and identical ratchet/Tenaglia/EOD exit mechanics.

### Blind Out-of-Sample Performance (Last 6 Months Unseen: `2026-06` $\rightarrow$ `2026-12`)

| Confidence Filter | Trades Selected | Win Rate | Avg Win | Avg Loss | Profit Factor | Mean PnL / Trade |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Unfiltered)** | 8,775 | 53.5% | +0.793% | -0.955% | **0.95** | -0.020% |
| `LightGBM P(win) >= 0.55` | 1,869 | **64.0%** | +1.060% | -1.458% | **1.29** | +0.153% |
| `LightGBM P(win) >= 0.57` | 803 | **68.2%** | **+1.145%** | -1.635% | **1.51** | **+0.262%** |
| `LightGBM P(win) >= 0.60` | 332 | **71.4%** | **+1.282%** | -1.405% | **2.28** | **+0.513%** |

### Dynamic Confidence Sizing in Production
- `P(win) < 54.0%`: **Rejected** (`0.00x` — noise & low-probability trades filtered out).
- `54.0% – 56.9%`: **Cautious** (`0.75x` risk allocation).
- `57.0% – 59.9%`: **Standard** (`1.00x` risk allocation).
- `P(win) >= 60.0%`: **High Conviction** (`1.20x` risk allocation, capped by portfolio & VaR limits).

---

## Dynamic Profit Protection & Lifecycle

Positions are dynamically managed throughout the trading session to lock in gains and prevent round-trips:

![Accelerated Tenaglia Slide](assets/slide_tenaglia_lifecycle.png)

- **Market Open Buffer**: 10-minute quiet period (9:30–9:40 EST) to avoid opening-bell whipsaws.
- **Accelerated Tenaglia**: When favorable excursion exceeds $+2R$, trailing stops instantly lock **85% of maximum peak profits**.
- **EOD Sweep (10 min before the real close)**: Closes 100% of open positions flat before the closing bell, including half-day sessions, to ensure zero overnight holding risk.

---

## Trade Decision Sequence & Logic Flow

AlphaStream operates in an orderly, highly deterministic sequence during every 30-second cycle:

```mermaid
sequenceDiagram
    autonumber
    participant Scanner as Market Scanner
    participant AI as Timestral Engine
    participant Risk as Risk & V-Recovery Filter
    participant Judge as LightGBM Meta-Judge
    participant Broker as Alpaca Execution
    participant Trailing as Ratchet / Tenaglia

    Scanner->>AI: Fetch 28-day hourly history
    AI->>AI: Compute q05, q50, q95 quantiles
    AI->>AI: Check Path Consistency & Asymmetric Skew (D/U)
    AI-->>Risk: Send candidate direction & dynamic stops
    Risk->>Risk: Check QQQ Macro Regime, V-Recovery & Short Vetoes
    Risk->>Risk: Check 20-day SMA, Sector Cluster & Gemini News
    Risk-->>Judge: Pass 29 contextual & AI features
    Judge->>Judge: Predict P(win) & Confidence Tier (<1ms)
    Judge->>Broker: Submit entry (0.75x-1.20x size) + server stop
    Broker-->>Trailing: Register active position
    loop Every Cycle
        Trailing->>Trailing: Check V-Recovery Flush & >2R Tenaglia (85% lock)
        Trailing->>Broker: Tighten dynamic stop (ratchet forward only)
    end
    Trailing->>Broker: 15:50 EST EOD Sweep -> Close all positions flat
```

```mermaid
flowchart TD
    A[Alpaca Market Data API] --> B[28-Day Hourly Context Window]
    B --> C[Timestral-209M Inference + Outlier Momentum]
    C --> D[Path Consistency & Asymmetric Skew Verification]
    D --> E[QQQ Regime, V-Recovery Breaker & Short Vetoes]
    E --> F[SMA20/EMA20, Cluster Caps & Gemini News Shield]
    F --> G[LightGBM Meta-Judge P-Win & Confidence Sizing]
    G --> H[Order Submission via Alpaca API]
    H --> I[Ratchet & Accelerated Tenaglia Lock]
    I --> J[15:50 EST Flat-Overnight Cash Sweep]
```

---

## Core Modules

| Module | Primary Responsibility |
| :--- | :--- |
| `timestral_engine.py` | Runs CPU-optimized quantile forecasting with `Timestral-209M`. Extracts median expectations, structural stops, and tail risk asymmetries. |
| `meta_judge.py` | Loads the `LightGBM` meta-labeling model (`data/meta_model_lgbm.pkl`) to evaluate trade win probability `P(win)` and apply dynamic confidence sizing (`0.75x–1.20x`). |
| `strategy.py` | Orchestrates order flow, macro regime & V-Shape Recovery circuit breaker, short vetoes, sector limits, correlation adjustments, and dynamic profit locking. |
| `config.py` | Centralized repository of risk constants, 27-ticker curated watchlist (`TSLA` Long-Only), sector clusters, and operational schedules. |
| `news_guardian.py` | Pre-trade news vetting and earnings blackout enforcement using Finnhub calendars and Google Gemini Flash-Lite. |
| `adaptive_learner.py` | Contextual multi-armed bandit tuning parameters such as stop distances, break-even thresholds, and ticker weights based on real trade feedback. |
| `features.py` | **Single source of truth for Meta-Judge features.** Used by both the research pipeline and the live bot, so the model sees in production exactly the features it was trained on (completed hourly bars only, true hourly ATR, regular-session day open/high/low, closed-day daily features). |
| `market_clock.py` | Real session open/close from Alpaca's calendar (holidays and early closes); drives the EOD sweep, entry cut-off and open buffer. |
| `state_store.py` | Atomic JSON persistence of stops, entry prices, peaks and cooldowns in `data/strategy_state.json`, so a restart never loosens a stop. |
| `notifier.py` | Sends structured HTML telemetry and trade alerts to Telegram via webhook integration. |
| `research/` | Offline ML research pipeline: `collect_historical_data.py` (24-month Alpaca bars), `build_meta_dataset.py` (batch Timestral + trade simulator), and `train_meta_model.py` (walk-forward LightGBM). |

---

## Operational Safety

- **Server-side stops**: every open position has a GTC stop order on Alpaca that mirrors the bot's dynamic stop and is only ever tightened (via order replace). Positions stay protected if the bot or the container stops.
- **Safe exits**: before any market exit the bot cancels the server stop and re-reads the position; if the stop already filled, nothing is sent (no accidental reverse position).
- **Reconciliation**: positions closed by a server stop while the bot was not looking are detected, logged to the Adaptive Learner and put on cooldown.
- **Decision timing**: entries are evaluated at the close of the last *completed* regular-session hourly bar, exactly like the training simulator. The first such bar (10:00 ET) completes at 11:00 ET, so new entries are taken between 11:00 ET and 15 minutes before the close.

## Tests

Offline unit tests (no API keys, no model download; Timestral is stubbed):

```bash
pip install pytest
python -m pytest tests/unit
```

`tests/unit/test_feature_parity.py` rebuilds the training dataset on synthetic data and checks that the live bot computes identical Meta-Judge features for every sampled row.

---

## Getting Started

### Prerequisites

- Python 3.10+
- Alpaca Markets Account (Paper Trading credentials)
- Google Gemini API Key (optional for news sentiment veto)
- Finnhub API Key (for earnings calendar checks)

### Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/SamueleFederici02/nasdaq-quant-bot.git
   cd nasdaq-quant-bot
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Fill in your API keys in `.env`.

3. **Install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

4. **Run the bot:**
   ```bash
   python main.py
   ```

---

## Docker Deployment (Headless Server / OMV)

The system includes a production-ready `Dockerfile` and `docker-compose.yml` configured with memory constraints (`mem_limit: 1500m`) for running safely on low-resource Debian/OpenMediaVault servers.

```bash
docker compose up -d --build
```
