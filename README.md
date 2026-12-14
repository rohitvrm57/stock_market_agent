# stock_market_agent

A collection of agents that scan NSE F&O stocks. Inspired by order-block.com:
each agent produces a ranking, and later an orchestrator can run them all on a
schedule and combine their views (volume, order blocks, liquidity, ...).

## Agents

| Agent | What it ranks |
|---|---|
| `options-activity` | Top 3 stocks by **put volume** (put contracts traded, nearest expiry) and top 3 stocks **being sold** (options only: call writers dominate, i.e. more fresh call OI than put OI, ranked by call volume; a guess at "sold, not bought") |
| `sentiment` | **One agent per stock** reads options sentiment and calls **BUY CALL / BUY PUT / HOLD**, with reasons. Paper signals only: it never places orders. |
| `pipeline` | Runs `options-activity`, then a `sentiment` agent for each picked stock |
| `daily` | The pipeline plus a **paper-trade journal** of option buys: notes what worked or went wrong, and steps each signal's weight up or down |
| `journal` | Prints the current signal weights, lessons and open paper trades |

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
stock-agents pipeline --limit 10

# Offline pipeline with sample headlines
stock-agents pipeline --from-dir tests/fixtures/sample \
  --news-file tests/fixtures/news/sample_news.json --nifty-change -0.4

# Sentiment agents for stocks you name
stock-agents sentiment --symbols RELIANCE INFY --no-news

pytest
```

## How a sentiment agent decides (options only)

Each stock gets its own `StockSentimentAgent` (`src/stock_agents/sentiment/`).
It reads only the stock's option chain (nearest expiry), plus news and NIFTY/VIX.
It first marks the daily chart the way a trader would (see below), then scores the inputs from -1 (bearish) to +1 (bullish) and takes a weighted average:

| Input | Weight | Bullish when | Bearish when |
|---|---|---|---|
| `levels` | 0.35 | breakout above a marked level, price in a bullish order block or holding a rising trendline, more room to the next resistance than to the support behind it | breakdown below a level, bearish order block, stalling at a falling trendline, little room above |
| `opt_build_up` | 0.20 | fresh OI is mostly call buying (premium up) or put writing (premium down) | mostly call writing or put buying |
| `oi_flow` | 0.10 | more fresh put OI than call OI | more fresh call OI |
| `pcr` | 0.10 | put-call ratio (OI) above 1; damped above 1.8 as crowded | PCR below 1 |
| `trend` | 0.25 | stock's 5-day average above its 20-day average, 20-day return up | the reverse |
| `iv_skew` | 0 (off) | ATM call IV above put IV | put IV above call IV. Off: worst signal in both backtest periods |
| `news` | 0.20 | headline tone positive (keyword lexicon; quote pages, tips and headlines not about the stock dropped) | headline tone negative |
| `market` | 0.15 | NIFTY 50 up (fetched live); damped when India VIX > 20 | NIFTY down |

**Chart markers** (`sentiment/levels.py`), from the stock's daily candles (NSE
cash-market bhavcopy, last 60 sessions) and today's option chain: confirmed swing
highs/lows, next-day floor pivots (P, R1/R2, S1/S2), today's high/low, 40-day
high/low with 38.2/50/61.8% retracements, max call-OI and max put-OI strikes,
trendlines through the last two higher lows (rising support) or lower highs
(falling resistance) projected to today, and order blocks (last opposite candle
before a 1.5-ATR move, dropped once price closes through). The decision's
reason names the level it reacted to and the nearest support and resistance.
All thresholds are guesses for the backtest to judge.

**IV filter:** no option is bought when the stock's ATM implied volatility is in
the top 20% of its 20-day range (options expensive); the call becomes HOLD.
Candles, trend and IV history come from NSE's daily cash and F&O files of the last ~60 sessions
(downloaded once and cached in `snapshots/bhavcopy`; `--no-history` skips them).

Score >= +0.25 is **BUY CALL**, <= -0.25 is **BUY PUT**, otherwise **HOLD**.
Missing inputs are skipped and their weight is shared out; if under 40% of the
weight has data the agent says HOLD. Starting weights and thresholds are first
guesses, not backtested; the journal below adjusts the weights over time.

## Daily journal (learning which signals work)

`stock-agents daily` (or `scripts/daily.sh`) does one run:

1. `options-activity` picks the stocks. Each picked stock gets its own agent.
2. Each agent decides BUY CALL / BUY PUT / HOLD using the **current** weights.
3. Paper trades only: BUY CALL / BUY PUT buys one at-the-money option of the
   nearest expiry at its last premium. Later runs mark it to that contract's
   premium. It closes at +60% premium (`--take-profit`), -40% (`--stop-loss`),
   after 3 trading days (`--max-hold-days`), when the agent flips, or at expiry.
   These were the best exits in the backtests (still no proven edge).
4. **Swap-over:** the picks change as volume shifts. A stock that drops out keeps
   its open trade (its agent keeps running) until an exit, but takes no new
   entries. A stock that newly enters gets an agent. Weights are shared by all
   agents and carry over.
5. On close it notes **what worked** (signals that pointed the right way) or
   **what went wrong** (signals that misled, plus warnings that were outweighed).
6. Weights: each win a signal was part of moves its weight **one step up**, each
   loss one step down, counting only the **last 30 closed trades**. One step =
   3% of its starting weight, kept within
   0.25x..3x. Three wins = three steps up.
7. Writes `journal/JOURNAL.md` (readable: weights table, lessons, open trades)
   and `journal/journal.json` (state). `journal/` is git-ignored.

No schedule is switched on. `scripts/daily.sh` is ready for cron on a machine
in India (NSE blocks most cloud IPs, so GitHub Actions runners usually cannot
fetch NSE data). Example, every weekday at 3:00 PM IST:

```
0 15 * * 1-5  /path/to/stock_market_agent/scripts/daily.sh
```

## Live paper spreads (`stock-agents daily --strategy spread`)

`stock-agents daily --strategy spread --journal-dir journal_spread` runs the setup
that did best in the backtest: sell a credit spread (bull put for a bullish call,
bear call for a bearish one) only when |score| >= 0.5, 4 strikes wide, at the
chain's last prices, held to expiry with a stop at 2x the credit. Lot sizes come
from the latest F&O bhavcopy; costs are the guessed NSE charges. It keeps its own
journal, so it can run side by side with the option-buying journal.

## Intraday exits (`stock-agents monitor`)

The 4 PM `daily` run decides and opens paper trades. `monitor` runs during market
hours (09:15-15:30 IST), re-reads the journal every 5 minutes, fetches the live
option chain for each open bought option and closes it as soon as the latest
premium is past the take-profit or stop-loss (same 60%/40% as `daily`), or at
expiry. It never opens trades; flips and the 3-day time exit stay with the 4 PM
run. `scripts/monitor.sh` wraps it in `caffeinate -i` so the Mac stays awake
while it runs (the lid must stay open / the Mac on power). On macOS, a LaunchAgent
starting `scripts/monitor.sh` at 09:10 on weekdays runs it every market day.

## Backtest (replay past days, no lookahead)

```bash
stock-agents backtest --start 2026-12-07 --end 2026-12-11   # writes journal_backtest/BACKTEST.md
```

Rebuilds each past day's option chains from NSE's daily F&O bhavcopy (close
premium, premium change, OI, OI change, volume, underlying close) and NIFTY/VIX
from the daily index close file, then runs the scanner, one agent per stock,
the paper trades and the weight steps, one day at a time:

- Days load in order; the agents decide on day D's close using only day D's data
  and weights learned from trades already closed.
- **Daily review:** at each day's close the backtest reviews the trades closed that
  day (what worked / what went wrong), applies the weight steps, and logs the new
  weights; that evening's decisions use them. `weights_history.csv` and the
  "Weights over time" table show the weights after every day.
- Orders decided on day D are filled at day D+1's **opening** premium (entries and
  "agent flipped" exits), since end-of-day data is only out after the close.
- Targets and stops use each day's high/low premium (stop first if both were
  touched; at the open if the price gapped through). Options expiring within 7
  days are skipped for new trades (roll to next month), and options under Rs 2
  are skipped. News is off: past headlines can't be rebuilt.
- Uses a separate journal (`journal_backtest/`, wiped at the start of each run).

## Data source and limits

The default source is the NSE website's own JSON endpoints (`src/stock_agents/data/nse.py`).

- **No API key needed**, but the endpoints are unofficial and change without notice.
- Uses only options data: the F&O list (`master-quote`) and option chain
  (`option-chain-v3`, nearest expiry), both confirmed working live on 2026-12-14.
- NSE wants browser-like headers and cookies from its home page; the client handles that.
- NSE throttles and often blocks cloud/datacenter IPs. Run from a home or office connection in India.
- Calls are spaced out (`--delay`, default 0.4 s). A full scan of ~200 stocks is
  ~400 calls, so a few minutes, not a 1-minute refresh.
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
