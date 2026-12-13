# stock_market_agent

A collection of agents that scan NSE F&O stocks. Inspired by order-block.com:
each agent produces a ranking, and later an orchestrator can run them all on a
schedule and combine their views (volume, order blocks, liquidity, ...).

## Agents

| Agent | What it ranks |
|---|---|
| `options-activity` | Top 3 stocks by **put volume** (put contracts traded, nearest expiry) and top 3 stocks **being sold** (near-month future down on the day with open interest rising, ranked by futures volume) |
| `sentiment` | **One agent per stock** decides **BUY / SELL / HOLD** from market sentiment, with reasons. Signals only: it never places orders. |
| `pipeline` | Runs `options-activity`, then a `sentiment` agent for each picked stock |

Extra rankings for `options-activity`: `--rank put_writing` (fresh put OI added)
and `--rank all_writing` (fresh put + call OI added).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Offline, on synthetic sample data
stock-agents options-activity --from-dir tests/fixtures/sample

# Live from NSE: quick test on the first 10 F&O stocks
stock-agents options-activity --limit 10 -v

# Full scan of every F&O stock (a few minutes), saving raw JSON for replay
stock-agents options-activity -v --save-raw snapshots/$(date +%F-%H%M)

# Per-stock sentiment agents on the picked stocks (news from Google News RSS)
stock-agents pipeline --limit 10 --nifty-change -0.4

# Offline pipeline with sample headlines
stock-agents pipeline --from-dir tests/fixtures/sample \
  --news-file tests/fixtures/news/sample_news.json --nifty-change -0.4

# Sentiment agents for stocks you name
stock-agents sentiment --symbols RELIANCE INFY --no-news

pytest
```

## How a sentiment agent decides

Each stock gets its own `StockSentimentAgent` (`src/stock_agents/sentiment/`).
It scores five inputs from -1 (bearish) to +1 (bullish) and takes a weighted average:

| Input | Weight | Bullish when | Bearish when |
|---|---|---|---|
| `build_up` | 0.30 | futures price up + OI up (long build-up); short covering counts half | price down + OI up (short build-up); long unwinding counts half |
| `oi_flow` | 0.20 | more fresh put OI written than call OI | more fresh call OI written |
| `pcr` | 0.15 | put-call ratio (OI) above 1; damped above 1.8 as crowded | PCR below 1 |
| `news` | 0.25 | headline tone positive (keyword lexicon) | headline tone negative |
| `market` | 0.10 | NIFTY up (`--nifty-change`); damped when VIX > 20 | NIFTY down |

Score >= +0.25 is **BUY**, <= -0.25 is **SELL**, otherwise **HOLD**. Missing
inputs are skipped and their weight is shared out; if under 40% of the weight
has data the agent says HOLD. Weights and thresholds are first guesses, not
backtested.

## Data source and limits

The default source is the NSE website's own JSON endpoints (`src/stock_agents/data/nse.py`).

- **No API key needed**, but the endpoints are unofficial and change without notice.
- NSE wants browser-like headers and cookies from its home page; the client handles that.
- NSE throttles and often blocks cloud/datacenter IPs. Run from a home or office connection in India.
- Calls are spaced out (`--delay`, default 0.4 s). A full scan of ~200 stocks is
  ~600 calls, so a few minutes, not a 1-minute refresh.
- For an every-minute feed, add a broker data source (Zerodha Kite, Upstox,
  Fyers, ...) implementing `MarketDataSource` in `src/stock_agents/data/base.py`.
  Those need API keys: put them in `.env` (git-ignored, see `.env.example`), never in code.

## Layout

```
src/stock_agents/
  core/      Agent base class, result types, registry
  data/      MarketDataSource interface, NSE client, offline replay source
  agents/    One module per agent
  sentiment/ Per-stock sentiment agent, signals and news sources
  cli.py     `stock-agents <agent>` entry point
tests/       Offline tests on synthetic NSE-shaped data
```

## Adding an agent

Subclass `stock_agents.core.agent.Agent`, decorate it with
`@register("my-agent")`, import it in `stock_agents/agents/__init__.py`,
and add a subcommand in `cli.py`.
