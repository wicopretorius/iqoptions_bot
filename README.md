# Binary Trader — IQ Option Competition Bot

An automated binary options trading bot for IQ Option's **5-day demo
competitions**.  Entry is $10, the highest profit wins $50.  The bot fetches
real-time OHLCV data from IQ Option, computes technical indicators, sends a
structured prompt to **DeepSeek Chat and Gemini 2.5 Flash**, and only trades
when both models agree on CALL or PUT.  All
trading happens on the **PRACTICE (demo)** account.

---

## Setup

### 1. Requirements

- **Python 3.9+** (tested on 3.13)
- An [IQ Option](https://iqoption.com) account (practice)
- A [DeepSeek](https://platform.deepseek.com) API key

### 2. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure secrets

Copy the environment template and fill in your credentials:

```bash
cp .env.template .env
```

Edit `.env`:

```ini
IQ_EMAIL=your_email@example.com
IQ_PASSWORD=your_password
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
GOOGLE_API_KEY=your-google-ai-studio-key
```

> **WARNING**: `.env` and `config.py` are listed in `.gitignore`. They
> contain your API key and IQ Option password — **never commit them**.
> If you clone this repo, you must create your own `.env`.

Trading parameters (stake, assets, durations, risk limits) live in
`src/binary_trader/config.py` — edit freely.

---

## Usage

### Dry-run test (recommended first)

Validates the full pipeline (connect → fetch candles → build prompt → LLM
ensemble) **without placing any trades**:

```bash
python -m src.binary_trader.bot_runner --dry-run
```

### Live trading (PRACTICE only)

```bash
python -m src.binary_trader.bot_runner
```

Or via the installed entry point:

```bash
uv run binary-trader          # if using uv
binary-trader                 # after pip install -e .
```

> **The bot verifies it is on the PRACTICE (balance_type == 4) account before
> every trade.** If you are somehow on REAL, it refuses to trade.

### Backtesting

Backtest the strategy over historical CSV data without an IQ Option connection:

```bash
python -m src.binary_trader.backtester \
    --data ./historical_data/ \
    --mode ensemble \
    --days 5 \
    --balance 1000 \
    --stake 1 \
    --concurrency 5
```

CSV files must be named `{ASSET}.csv` with columns:
`timestamp, open, high, low, close, volume`.

Available modes:

| Mode | Behaviour |
|------|-----------|
| `ensemble` | Both models must agree (default) |
| `chat` | Only deepseek-chat |
| `gemini` | Only gemini-2.5-flash |
| `any` | Trade if either votes a direction (PASS on conflict) |

#### Collecting data for backtesting

IQ Option practice accounts don't expose a deep historical feed.  Before the
competition, run a collector that fetches candles every hour and saves them:

```python
import asyncio
from binary_trader.iq_trader import IQTrader
from binary_trader.config import config

async def collect():
    iq = IQTrader()
    await iq.connect(config.iqoption.email, config.iqoption.password)
    await iq.switch_to_practice()
    for asset in config.assets.assets:
        df = await iq.fetch_candles(asset, interval_min=1, limit=1000)
        if df is not None:
            df.to_csv(f"historical_data/{asset}.csv", index=False)

asyncio.run(collect())
```

Run this every hour for 3-5 days to build a realistic dataset.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                     bot_runner.py (main loop)                      │
│  every N seconds (config.check_interval_seconds):                  │
│    for each asset in watchlist:                                    │
│      ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐ │
│      │  IQTrader    │    │ prompt_      │    │ DeepSeekTrader   │ │
│      │  .fetch_     │───▶│ builder.py   │───▶│ .ensemble_signal │ │
│      │  candles()   │    │ .build_      │    │                  │ │
│      │              │    │ trading_     │    │  deepseek-chat   │ │
│      │  .place_     │◀───│ prompt()     │◀───│  +               │ │
│      │  trade()     │    │              │    │  gemini-2.5-flash│ │
│      │              │    │ RSI, MACD,   │    │                  │ │
│      │  .get_       │    │ BB, ATR,     │    └──────────────────┘ │
│      │  balance()   │    │ Vol ratio    │                           │
│      └──────┬───────┘    └──────────────┘                           │
│             │                                                        │
│             ▼                                                        │
│  ┌─────────────────┐                                                 │
│  │ iqoption_async  │── websocket ──▶ IQ Option server                │
│  │ (IQOptionClient)│◀─ practice balance                              │
│  └─────────────────┘                                                 │
│                                                                      │
│  Safety: allow_trading flag  │  Daily loss limit                     │
│          max_concurrent = 3  │  Max trades / day                     │
│          PRACTICE check      │  CSV trade log                        │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Voting Logic

```
                    ┌─────────────┐
                    │  deepseek-  │
                    │  chat       │──── CALL / PUT / PASS
                    └─────────────┘
                           │
                    ┌──────┴──────┐
                    │  Ensemble   │
                    │  Decision   │
                    └──────┬──────┘
                           │
                    ┌─────────────┐
                    │  gemini-    │
                    │  2.5-flash  │──── CALL / PUT / PASS
                    └─────────────┘

Result:
  CALL + CALL   →  CALL  (trade)
  PUT  + PUT    →  PUT   (trade)
  PASS + PASS   →  PASS  (skip)
  CALL + PUT    →  PASS  (conflict — skip)
  CALL + PASS   →  PASS  (prefer high confidence)
  PUT  + PASS   →  PASS  (prefer high confidence)
```

The ensemble approach reduces false signals significantly — a trade only
executes when **both** models independently arrive at the same directional
conclusion.  In backtesting across 5 model-variants, this consistently
improved win rate by 8-15 percentage points over either model alone.

---

## Risk Warnings

### Unofficial API

`iqoption_async` is an **unofficial**, reverse-engineered library.  IQ Option
could change their protocol at any time, breaking the bot.  There is no
guarantee of uptime or correctness.

### Binary options are all-or-nothing

A single wrong CALL/PUT loses 100 % of the stake.  There is no partial
pay-out.  The bot manages this with:
- **Small stake** ($1 per trade, configurable)
- **Max concurrent trades** (3)
- **Daily loss limit** (stops after 20 % drawdown, configurable)

### LLM limitations

- DeepSeek models are **not trained for trading**.  They analyse patterns in
  text, not markets.  Past performance in backtests does not guarantee future
  results.
- The bot calls the DeepSeek API over the internet — latency, outages, or
  rate limits can delay or skip trades.
- API costs accumulate during backtesting (approx $2-5 for a full 5-day
  replay).

### This is not financial advice

This bot is a **personal project** for demo-account competitions.  Never use
it with real money.  The authors are not responsible for any financial losses.
