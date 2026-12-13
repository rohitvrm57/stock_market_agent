# stock_market_agent

A collection of agents that scan NSE F&O stocks. Inspired by order-block.com:
each agent produces a ranking, and later an orchestrator can run them all on a
schedule and combine their views (volume, order blocks, liquidity, ...).

## Agents

| Agent | What it ranks |
|---|---|
| `options-activity` | Top 3 stocks by **put volume** (put contracts traded, nearest expiry) and top 3 stocks **being sold** (near-month future down on the day with open interest rising, ranked by futures volume) |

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

pytest
```

## Data source and limits

The default source is the NSE website's own JSON endpoints (`src/stock_agents/data/nse.py`).

- **No API key needed**, but the endpoints are unofficial and change without notice.
- Live check on 2026-12-14: the option chain (`option-chain-v3`) and F&O list
  (`master-quote`) work, but `quote-derivative` (futures) returns 404. Until a
  futures source is added, the **being sold** list comes back empty with a note;
  the put-volume list still works.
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
  cli.py     `stock-agents <agent>` entry point
tests/       Offline tests on synthetic NSE-shaped data
```

## Adding an agent

Subclass `stock_agents.core.agent.Agent`, decorate it with
`@register("my-agent")`, import it in `stock_agents/agents/__init__.py`,
and add a subcommand in `cli.py`.
