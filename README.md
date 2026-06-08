# OptionBot — NSE Options Trading Bot

An automated **premium-selling** options trading bot for the Indian market (NIFTY / BANKNIFTY). It fetches option chain data via Zerodha Kite Connect, analyses market regime with rule-based logic and optional Azure OpenAI, selects from 17 credit strategies, and logs paper trades to SQLite.

**Current phase: Phase 1 — Paper Trading.** No real orders are placed.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Supported Strategies](#supported-strategies)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Database Schema](#database-schema)
- [Module Reference](#module-reference)
- [Phase 1 Limitations](#phase-1-limitations)
- [Roadmap](#roadmap)
- [Adding a New Strategy](#adding-a-new-strategy)
- [Disclaimer](#disclaimer)

---

## Overview

OptionBot runs a single trading session per invocation:

1. **Fetch** live (or mock) option chain data for NIFTY or BANKNIFTY
2. **Analyse** market regime — IV rank, PCR, max pain, trend direction
3. **Select** the best applicable premium-selling strategy
4. **Pick strikes** and build a concrete multi-leg trade setup
5. **Validate** risk (entry window, loss limits, liquidity)
6. **Execute** as a paper trade (logged to SQLite, no broker orders)
7. **Monitor** position P&L against profit target / stop loss / hard exit time

The decision engine is a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine. Azure OpenAI (GPT-4o) is used optionally for regime narrative and strategy arbitration; without API keys the bot falls back to deterministic rules.

---

## Features

| Area | Details |
|------|---------|
| **Instruments** | NIFTY, BANKNIFTY |
| **Data source** | Zerodha Kite Connect (live) or synthetic mock chain |
| **Strategies** | 17 net-credit (premium selling) strategies |
| **AI layer** | Azure OpenAI for regime + strategy selection (optional) |
| **Risk controls** | Entry time window, daily loss cap, OI/spread checks |
| **Persistence** | SQLite paper trade DB + structured event log |
| **Scheduling** | Built-in 9:30 AM IST daily scheduler (or use cron) |
| **Backtesting** | Multi-session mock runs for strategy validation |

---

## Architecture

```mermaid
flowchart TD
    CLI[main.py CLI] --> AGENT[LangGraph Trading Agent]

    subgraph agent [Trading Agent Graph]
        A[fetch_data] --> B[analyse_regime]
        B --> C[select_strategy]
        C --> D[pick_strikes]
        D --> E[validate_risk]
        E --> F[paper_execute]
        F --> G[monitor_position]
    end

    AGENT --> A

    A --> PIPE[KiteDataPipeline]
    PIPE --> KITE[(Kite Connect API)]
    PIPE --> MOCK[(Mock Chain)]

    B --> LLM{Azure OpenAI}
    C --> LLM
    B --> RULES[Rule-based fallback]
    C --> RULES

    D --> STRAT[strategies/definitions.py]
    F --> DB[(paper_trades.db)]
    G --> DB
```

### Data flow

```
Kite Connect / Mock
       │
       ▼
KiteDataPipeline ──► OptionChainSnapshot + MarketContext
       │                        │
       │                        ▼
       │              analyse_regime (LLM or rules)
       │                        │
       │                        ▼
       │              select_strategy (filter + LLM pick)
       │                        │
       │                        ▼
       └──────────────► pick_strikes → TradeSetup
                                  │
                                  ▼
                         validate_risk → paper_execute → monitor_position
```

---

## Project Structure

```
optionBot/
├── main.py                    # CLI entry point (run / schedule / status / backtest)
├── requirements.txt           # Python dependencies
├── .env                       # Secrets and config (not committed)
├── paper_trades.db            # SQLite DB (created at runtime)
├── logs/
│   └── bot.log                # Session logs
│
├── config/
│   ├── __init__.py            # Exports CONFIG
│   └── settings.py            # Kite, Azure, trading parameters
│
├── data/
│   ├── __init__.py            # Exports pipeline models
│   └── kite_pipeline.py       # Kite Connect wrapper + mock data + Greeks
│
├── agents/
│   ├── __init__.py            # Exports TRADING_AGENT
│   └── trading_agent.py       # LangGraph state machine + paper trade DB
│
└── strategies/
    ├── __init__.py            # Exports ALL_STRATEGIES, TradeSetup
    └── definitions.py         # 17 strategy classes + strike selection logic
```

---

## How It Works

### 1. Data layer (`data/kite_pipeline.py`)

`KiteDataPipeline` wraps the Kite Connect SDK and returns structured objects:

- **`OptionContract`** — single CE/PE with price, OI, volume, IV, Greeks (delta, gamma, theta, vega)
- **`OptionChainSnapshot`** — full chain with computed metrics: ATM strike, ATM IV, IV rank, PCR (OI & volume), max pain
- **`MarketContext`** — aggregated view for strategy filtering: regime, trend, DTE, VIX

**Mock mode** activates automatically when `KITE_API_KEY` or `KITE_ACCESS_TOKEN` is missing. Mock data generates a realistic synthetic chain around NIFTY ~24,500 / BANKNIFTY ~52,300 with BSM Greeks.

**Live mode** fetches NFO instruments, batch-quotes up to 500 symbols per call, and computes IV via Newton-Raphson + BSM Greeks.

### 2. Regime analysis (`analyse_regime` node)

Feeds market context to Azure OpenAI and expects JSON:

```json
{
  "regime": "rangebound|trending_up|trending_down|high_volatility",
  "confidence": 75,
  "key_signals": ["..."],
  "risk_flags": ["..."],
  "narrative": "2-3 sentence summary"
}
```

If LLM is unavailable or confidence &lt; 50, the session may stop. Rule-based fallback uses IV rank bands and PCR heuristics.

### 3. Strategy selection (`select_strategy` node)

Every strategy in `ALL_STRATEGIES` is evaluated via `is_applicable(ctx)`. Strategies that pass filters are collected. If multiple qualify and LLM is configured, the model picks one; otherwise the first applicable strategy wins.

### 4. Strike picking (`pick_strikes` node)

The chosen strategy's `build_setup(ctx, chain)` method selects strikes (typically ~0.16 delta OTM) and returns a `TradeSetup` with legs, breakevens, max profit/loss, and rationale.

### 5. Risk validation (`validate_risk` node)

| Check | Default |
|-------|---------|
| Entry window | 09:30 – 11:00 IST |
| Daily loss limit | 2% of `CAPITAL_PER_TRADE` |
| Min open interest | 500 per leg |
| Max bid-ask spread | 5% |

In Phase 1, failed checks are **logged as risk flags** but the paper trade still proceeds (for learning).

### 6. Paper execution (`paper_execute` node)

Generates a trade ID (`PT-YYYYMMDD-HHMMSS-XXXXXX`), inserts into SQLite, and prints a trade summary. **No broker API calls.**

### 7. Position monitoring (`monitor_position` node)

Checks simulated P&L against:

- **Profit target:** 40% of net premium received
- **Stop loss:** 100% of premium (2× loss on credit trades)
- **Hard exit:** 15:15 IST

Phase 1 uses **random simulated P&L** for exit decisions. Real mark-to-market is planned for Phase 2.

---

## Supported Strategies

All strategies are **net-credit (premium selling)** plays.

### Naked / single-side

| Strategy | Description | Key filters |
|----------|-------------|-------------|
| Short Put | Sell OTM put | IV rank ≥ 40, bullish/neutral, DTE 3–21 |
| Short Call | Sell OTM call | IV rank ≥ 40, bearish/neutral, DTE 3–21 |
| Short Straddle | Sell ATM CE + PE | IV rank ≥ 65, neutral, DTE ≤ 10 |
| Short Strangle | Sell OTM CE + PE | IV rank ≥ 55, neutral, DTE 3–21 |
| Short Strip | Sell 2× PE + 1× CE | IV rank ≥ 60, bearish, DTE 3–14 |
| Short Strap | Sell 2× CE + 1× PE | IV rank ≥ 60, bullish, DTE 3–14 |

### Credit spreads

| Strategy | Description |
|----------|-------------|
| Bull Put Spread | Sell OTM put, buy further OTM put |
| Bear Call Spread | Sell OTM call, buy further OTM call |

### Multi-leg defined risk

| Strategy | Description |
|----------|-------------|
| Iron Condor | OTM call spread + OTM put spread |
| Iron Butterfly | ATM straddle + OTM wings |
| Jade Lizard | Short put + bear call spread (bullish) |
| Reverse Jade Lizard | Short call + bull put spread (bearish) |
| Broken Wing Butterfly | ATM straddle + asymmetric wings |

### Ratio spreads

| Strategy | Description |
|----------|-------------|
| Call Ratio Spread | Sell 1 lower CE, buy 2 higher CE |
| Put Ratio Spread | Sell 1 higher PE, buy 2 lower PE |

---

## Installation

### Prerequisites

- Python 3.9+
- pip
- (Optional) Zerodha Kite Connect API credentials
- (Optional) Azure OpenAI deployment

### Setup

```bash
# Clone / enter project directory
cd optionBot

# Install dependencies
pip3 install -r requirements.txt

# Create environment file
cp .env.example .env   # or create .env manually — see Configuration

# Verify imports
python3 -c "from agents.trading_agent import TRADING_AGENT; print('OK')"
```

---

## Configuration

Create a `.env` file in the project root:

```env
# ── Kite Connect (optional — mock mode if missing) ──
KITE_API_KEY=your_api_key
KITE_API_SECRET=your_api_secret
KITE_ACCESS_TOKEN=your_daily_access_token

# ── Paper trading (default: true) ──
PAPER_TRADE=true

# ── Azure OpenAI (optional — rule-based fallback if missing) ──
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your_key
AZURE_OPENAI_DEPLOYMENT=gpt-4o

# ── Trading parameters ──
CAPITAL_PER_TRADE=50000
MAX_POSITIONS=1
MAX_DAILY_LOSS_PCT=2.0
```

### Trading parameters (in `config/settings.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `capital_per_trade` | ₹50,000 | Capital allocated per trade |
| `max_positions` | 1 | Max simultaneous open positions |
| `max_daily_loss_pct` | 2.0% | Daily loss cap as % of capital |
| `entry_start_time` | 09:30 | Earliest entry (IST) |
| `entry_end_time` | 11:00 | Latest entry (IST) |
| `hard_exit_time` | 15:15 | Force exit time (IST) |
| `profit_target_pct` | 40% | Exit at this % of max profit |
| `stop_loss_pct` | 100% | Exit at this % of premium lost |
| `target_delta` | 0.16 | OTM strike selection (~1 SD) |
| `min_oi_threshold` | 500 | Minimum open interest per leg |

### Kite access token (daily login)

Zerodha only provides **API key** and **API secret** in the [Kite developer console](https://developers.kite.trade/apps). The **access token is not listed there** — you generate it yourself each trading day by logging in once.

**One-time setup:** In your Kite app settings, set a **Redirect URL** (e.g. `http://127.0.0.1/`).

**Each morning before market open:**

```bash
python3 kite_login.py
```

1. The script prints a login URL (and opens it in your browser).
2. Log in with your Zerodha credentials.
3. After login, the browser redirects to your redirect URL with `?request_token=...`.
4. Copy the **full redirect URL** from the address bar and paste it into the terminal.
5. The script exchanges it for an access token and saves `KITE_ACCESS_TOKEN` to `.env`.

Tokens expire at approximately **6:00 AM IST** the next day — repeat daily.

---

## Usage

All commands are run from the project root.

### Run one session now

```bash
python3 main.py run --symbol NIFTY
python3 main.py run --symbol BANKNIFTY
```

### View paper trade history

```bash
python3 main.py status
```

Shows the last 10 trades and today's realised P&L.

### Backtest (mock sessions)

```bash
python3 main.py backtest --symbol NIFTY --days 10
```

Runs N consecutive sessions using mock data and prints a win/loss summary.

### Schedule daily runs

```bash
python3 main.py schedule --symbol NIFTY
```

Polls every 30 seconds and triggers at **9:30 AM IST** on weekdays. For production, prefer system cron or APScheduler.

### Example cron entry

```cron
30 9 * * 1-5 cd /path/to/optionBot && /usr/bin/python3 main.py run --symbol NIFTY >> logs/cron.log 2>&1
```

---

## Database Schema

SQLite database: `paper_trades.db` (auto-created on first run).

### `paper_trades`

| Column | Type | Description |
|--------|------|-------------|
| `id` | TEXT | Trade ID (e.g. `PT-20250608-093045-A1B2C3`) |
| `symbol` | TEXT | NIFTY / BANKNIFTY |
| `strategy` | TEXT | Strategy name |
| `regime` | TEXT | Market regime at entry |
| `entry_time` | TEXT | ISO timestamp (IST) |
| `expiry` | TEXT | Option expiry date |
| `legs_json` | TEXT | JSON array of leg details |
| `net_premium` | REAL | Net credit received |
| `max_profit` | REAL | Maximum profit |
| `max_loss` | REAL | Maximum loss |
| `breakeven_upper` | REAL | Upper breakeven |
| `breakeven_lower` | REAL | Lower breakeven |
| `status` | TEXT | `open` / `closed` |
| `exit_time` | TEXT | ISO timestamp |
| `exit_reason` | TEXT | Why the trade was closed |
| `realized_pnl` | REAL | Final P&L in INR |
| `rationale` | TEXT | Entry rationale |

### `trade_log`

| Column | Type | Description |
|--------|------|-------------|
| `id` | INTEGER | Auto-increment |
| `trade_id` | TEXT | FK to paper_trades |
| `timestamp` | TEXT | Event time |
| `event` | TEXT | `ENTRY` / `EXIT` |
| `details` | TEXT | JSON event payload |

---

## Module Reference

### `main.py`

CLI orchestrator. Sets up logging to `logs/bot.log` and stdout, then dispatches to `run`, `schedule`, `status`, or `backtest`.

### `config/settings.py`

Central `CONFIG` object with nested dataclasses: `KiteConfig`, `AzureOpenAIConfig`, `TradingConfig`, `AppConfig`.

### `data/kite_pipeline.py`

| Class / Method | Purpose |
|----------------|---------|
| `KiteDataPipeline` | Main data client |
| `get_option_chain()` | Full chain for symbol + expiry |
| `get_market_context()` | Chain + regime signals |
| `get_nearest_expiry()` | Next weekly expiry |
| `get_vix()` | India VIX |
| `update_iv_history()` | Append ATM IV for IV rank (not yet persisted) |

### `agents/trading_agent.py`

| Export | Purpose |
|--------|---------|
| `TRADING_AGENT` | Compiled LangGraph graph |
| `AgentState` | TypedDict for graph state |
| `PaperTradeDB` | SQLite persistence layer |

### `strategies/definitions.py`

| Export | Purpose |
|--------|---------|
| `BaseStrategy` | Abstract base — `is_applicable()`, `build_setup()` |
| `TradeSetup` | Complete trade plan with legs and risk params |
| `Leg` | Single option leg (BUY/SELL, qty, price) |
| `ALL_STRATEGIES` | Registry of all 17 strategy classes |

---

## Phase 1 Limitations

| Area | Current behaviour | Planned |
|------|-------------------|---------|
| Order execution | Paper only — no Kite orders | Phase 2 live execution |
| P&L monitoring | Random simulated P&L | Live mark-to-market from quotes |
| IV rank history | In-memory only; falls back to VIX estimate | Persistent 52-week IV store |
| Technical indicators | EMA/RSI fields exist but unused | Spot candle fetch + computation |
| Risk validation | Logs flags, does not block | Hard block before live trading |
| Position monitoring | Single snapshot per session | Intraday polling loop |
| Kite token refresh | Manual daily token in `.env` | OAuth login script |
| Scheduler | Simple polling loop | APScheduler / cron |

---

## Roadmap

### Phase 2 — Live trading readiness

- [ ] Real mark-to-market in `monitor_position`
- [ ] Persistent IV rank history (SQLite or JSON)
- [ ] NIFTY/BANKNIFTY spot candles → EMA-9, EMA-21, RSI-14
- [x] Kite OAuth login helper (`kite_login.py`)
- [ ] Intraday monitoring loop (every N minutes until 15:15 IST)
- [ ] Hard-block risk validation before live orders

### Phase 3 — Production

- [ ] Live order placement via Kite Connect
- [ ] Telegram / Slack trade alerts
- [ ] APScheduler or systemd timer integration
- [ ] Historical backtest with real option chain data
- [ ] Performance dashboard

---

## Adding a New Strategy

1. Create a class inheriting `BaseStrategy` in `strategies/definitions.py`
2. Implement `is_applicable(ctx) -> tuple[bool, str]`
3. Implement `build_setup(ctx, chain) -> Optional[TradeSetup]`
4. Register the class in `ALL_STRATEGIES`

```python
class MyStrategy(BaseStrategy):
    name = "My Strategy"
    description = "One-line description."

    def is_applicable(self, ctx: MarketContext) -> tuple[bool, str]:
        if ctx.iv_rank < 50:
            return False, "IV too low"
        return True, "Conditions met"

    def build_setup(self, ctx, chain) -> Optional[TradeSetup]:
        # Select strikes, build legs, return TradeSetup
        ...
```

---

## Disclaimer

This software is for **educational and research purposes only**. Options trading involves substantial risk of loss. Paper trading results do not guarantee live performance. The authors are not responsible for any financial losses incurred from using this bot. Always test thoroughly in paper mode before considering live capital.

---

## License

Private / personal use. Add a license file if you plan to open-source this project.
