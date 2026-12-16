"""Command line entry point: ``stock-agents <agent> [options]``."""

from __future__ import annotations

import argparse
import json
import sys

import stock_agents.agents  # noqa: F401  (registers agents)
from stock_agents.agents.options_activity import DEFAULT_RANKINGS, RANKINGS
from stock_agents.core.agent import AgentResult
from stock_agents.core.registry import get_agent

TITLES = {
    "put_volume": "Top by put volume (most put contracts traded)",
    "being_sold": "Top being sold (call writing dominates, by call volume)",
    "put_writing": "Top by put writing (fresh put OI added)",
    "all_writing": "Top by option writing (fresh put + call OI added)",
    "buy_call": "BUY CALL",
    "buy_put": "BUY PUT",
    "hold": "HOLD",
}


def make_source(args):
    if args.from_dir:
        from stock_agents.data.fixture import FixtureSource

        return FixtureSource(args.from_dir)
    from stock_agents.data.nse import NSEClient

    return NSEClient(delay=args.delay, save_dir=args.save_raw)


def add_source_args(sp) -> None:
    sp.add_argument("--from-dir", help="Replay saved raw NSE JSON instead of calling NSE")
    sp.add_argument("--save-raw", help="Save raw NSE JSON per symbol to this directory")
    sp.add_argument("--delay", type=float, default=0.4, help="Seconds between NSE calls")
    sp.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    sp.add_argument("-v", "--verbose", action="store_true")


def add_sentiment_args(sp) -> None:
    g = sp.add_mutually_exclusive_group()
    g.add_argument("--news-file", help='Headlines from a JSON file {"SYMBOL": ["headline", ...]}')
    g.add_argument("--no-news", action="store_true", help="Decide without news headlines")
    sp.add_argument("--nifty-change", type=float,
                    help="NIFTY 50 %% change today (default: fetched live from NSE)")
    sp.add_argument("--vix", type=float, help="India VIX level (default: fetched live with NIFTY)")
    sp.add_argument("--no-market", action="store_true", help="Skip the NIFTY/VIX market signal")
    sp.add_argument("--no-history", action="store_true",
                    help="Skip price trend / IV rank (they need ~20 past sessions of NSE daily files)")
    sp.add_argument("--cache-dir", default="snapshots/bhavcopy", help="Where downloaded NSE daily files are kept")
    sp.add_argument("--no-iv-filter", action="store_true",
                    help="Don't skip trades when options are expensive (IV rank high); better for selling spreads")


def make_sentiment_team(args, journal=None, source=None):
    from stock_agents.sentiment.models import MarketContext
    from stock_agents.sentiment.news import FixtureNews, GoogleNewsRSS, NoNews

    if args.no_news:
        news = NoNews()
    elif args.news_file:
        news = FixtureNews(args.news_file)
    else:
        news = GoogleNewsRSS()
    market = None
    if args.no_market:
        pass
    elif args.nifty_change is not None:
        market = MarketContext(args.nifty_change, args.vix)
    elif source is not None:
        from stock_agents.sentiment.market import fetch_market_context

        try:
            market = fetch_market_context(source)
        except Exception as e:  # the market signal is optional
            print(f"NIFTY/VIX unavailable: {e}", file=sys.stderr)
    history = None
    if source is not None and not args.no_history and not getattr(args, "from_dir", None):
        from datetime import date

        from stock_agents.data.bhavcopy import BhavcopyArchive
        from stock_agents.sentiment.history import history_from_archive

        history = history_from_archive(BhavcopyArchive(args.cache_dir), date.today(), verbose=args.verbose)
        if args.verbose:
            print(f"history: {history.days()} past sessions loaded", file=sys.stderr)
    return get_agent("sentiment", news=news, market=market, journal=journal, verbose=args.verbose,
                     history=history, iv_filter=not getattr(args, "no_iv_filter", False))


def print_decisions(team) -> None:
    print("\nPer-stock options sentiment agents (paper signals, no orders placed)")
    for d in team.decisions:
        print(d.explain())


def print_result(result: AgentResult) -> None:
    print(f"{result.agent} @ {result.generated_at:%Y-%m-%d %H:%M:%S} UTC")
    for name, rows in result.rankings.items():
        print(f"\n{TITLES.get(name, name)}")
        if not rows:
            print("  (no stocks matched)")
        for i, r in enumerate(rows, 1):
            print(f"  {i}. {r.symbol:<12} {r.reason}")
    for n in result.notes:
        print(f"\n{n}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stock-agents")
    sub = p.add_subparsers(dest="agent", required=True)

    oa = sub.add_parser("options-activity", help="Top stocks by put volume and by selling pressure")
    oa.add_argument("--top", type=int, default=3)
    oa.add_argument("--rank", nargs="+", choices=RANKINGS, default=list(DEFAULT_RANKINGS))
    oa.add_argument("--symbols", nargs="+", help="Only these symbols (default: all F&O stocks)")
    oa.add_argument("--limit", type=int, help="Only the first N F&O symbols (quick test)")
    add_source_args(oa)

    se = sub.add_parser("sentiment", help="One agent per stock decides BUY CALL / BUY PUT / HOLD")
    se.add_argument("--symbols", nargs="+", required=True, help="Stocks to run an agent for")
    add_source_args(se)
    add_sentiment_args(se)

    pl = sub.add_parser("pipeline", help="options-activity picks stocks, then one sentiment agent per pick")
    pl.add_argument("--top", type=int, default=3)
    pl.add_argument("--rank", nargs="+", choices=RANKINGS, default=list(DEFAULT_RANKINGS))
    pl.add_argument("--limit", type=int, help="Only the first N F&O symbols (quick test)")
    add_source_args(pl)
    add_sentiment_args(pl)

    dl = sub.add_parser("daily", help="Daily run: pick stocks, decide, settle paper trades, update the journal")
    dl.add_argument("--top", type=int, default=3)
    dl.add_argument("--rank", nargs="+", choices=RANKINGS, default=list(DEFAULT_RANKINGS))
    dl.add_argument("--limit", type=int, help="Only the first N F&O symbols (quick test)")
    dl.add_argument("--journal-dir", default="journal", help="Where journal.json and JOURNAL.md live")
    dl.add_argument("--take-profit", type=float, default=60.0, help="Close a paper option trade at this %% premium gain")
    dl.add_argument("--stop-loss", type=float, default=40.0, help="Close a paper option trade at this %% premium loss")
    dl.add_argument("--max-hold-days", type=int, default=3, help="Close a paper trade after N trading days")
    dl.add_argument("--no-entries", action="store_true",
                    help="Manage open trades to their exits only; open nothing new (e.g. after switching strategy)")
    dl.add_argument("--strategy", choices=("buy", "spread"), default="buy",
                    help="buy: buy the ATM option; spread: sell a credit spread, held to expiry "
                         "(use its own --journal-dir, e.g. journal_spread)")
    dl.add_argument("--min-entry-score", type=float, default=0.5, help="spread: only trade when |score| >= this")
    dl.add_argument("--spread-width", type=int, default=4, help="spread: strikes between sold and bought leg")
    dl.add_argument("--spread-sl", type=float, default=100.0, help="spread: stop at (1 + this%%) x the credit")
    add_source_args(dl)
    add_sentiment_args(dl)

    mo = sub.add_parser("monitor", help="Intraday: check open paper trades for target/stop during market hours")
    mo.add_argument("--journal-dir", default="journal")
    mo.add_argument("--take-profit", type=float, default=60.0)
    mo.add_argument("--stop-loss", type=float, default=40.0)
    mo.add_argument("--interval", type=float, default=5.0, help="Minutes between checks")
    mo.add_argument("--open", default="09:15", help="Market open, IST HH:MM")
    mo.add_argument("--close", default="15:30", help="Market close, IST HH:MM")
    mo.add_argument("--once", action="store_true", help="Check once now and exit")
    add_source_args(mo)

    jr = sub.add_parser("journal", help="Show signal weights, lessons and open paper trades")
    jr.add_argument("--journal-dir", default="journal")

    bt = sub.add_parser("backtest", help="Replay past days from NSE's F&O bhavcopy (separate journal)")
    bt.add_argument("--start", help="First day, YYYY-MM-DD (default: 7 days before --end)")
    bt.add_argument("--end", help="Last day, YYYY-MM-DD (default: yesterday)")
    bt.add_argument("--top", type=int, default=3)
    bt.add_argument("--rank", nargs="+", choices=RANKINGS, default=list(DEFAULT_RANKINGS))
    bt.add_argument("--journal-dir", default="journal_backtest", help="Backtest journal (wiped at start)")
    bt.add_argument("--cache-dir", default="snapshots/bhavcopy", help="Where downloaded bhavcopy files are kept")
    bt.add_argument("--take-profit", type=float, default=60.0)
    bt.add_argument("--stop-loss", type=float, default=40.0)
    bt.add_argument("--min-days-to-expiry", type=int, default=7, help="Roll new trades to next month inside this")
    bt.add_argument("--max-hold-days", type=int, default=3, help="Close at the close after N trading days (0 = off)")
    sig_names = ["levels", "opt_build_up", "oi_flow", "pcr", "trend", "iv_skew", "market"]
    bt.add_argument("--invert", nargs="+", default=[], choices=sig_names,
                    help="Experiment: read these signals the opposite way")
    bt.add_argument("--hold-to-expiry", action="store_true",
                    help="Spreads: no time exit, settle at expiry (worthless legs cost nothing)")
    bt.add_argument("--min-entry-score", type=float, default=0.0,
                    help="Only open a trade when |score| is at least this (fewer, stronger trades)")
    bt.add_argument("--disable", nargs="+", default=[], choices=sig_names + ["news"],
                    help="Experiment: switch these signals off (weight 0)")
    bt.add_argument("--no-iv-filter", action="store_true", help="Experiment: allow buying when IV rank is high")
    bt.add_argument("--strategy", choices=("buy", "spread"), default="buy",
                    help="buy: buy the ATM option; spread: sell a credit spread in the signal's direction")
    bt.add_argument("--costs", action="store_true", help="Include brokerage, STT, exchange fees, GST and slippage")
    bt.add_argument("--spread-width", type=int, default=2, help="Strikes between the sold and bought leg")
    bt.add_argument("--spread-tp", type=float, default=50.0, help="Close a spread after earning this %% of the credit (0 = never)")
    bt.add_argument("--spread-sl", type=float, default=100.0, help="Stop when the spread costs this %% more than the credit")
    bt.add_argument("-v", "--verbose", action="store_true")

    args = p.parse_args(argv)

    if args.agent == "backtest":
        from datetime import date, timedelta

        from stock_agents.data.bhavcopy import BhavcopyArchive
        from stock_agents.sentiment.backtest import run_backtest

        end = date.fromisoformat(args.end) if args.end else date.today() - timedelta(days=1)
        start = date.fromisoformat(args.start) if args.start else end - timedelta(days=7)
        journal, log = run_backtest(
            BhavcopyArchive(args.cache_dir), start, end, args.journal_dir, args.top, tuple(args.rank),
            args.take_profit, args.stop_loss, args.verbose, args.min_days_to_expiry,
            args.max_hold_days, frozenset(args.invert), disable=frozenset(args.disable),
            iv_filter=not args.no_iv_filter, strategy=args.strategy, with_costs=args.costs,
            spread_width=args.spread_width, spread_tp=args.spread_tp, spread_sl=args.spread_sl, hold_to_expiry=args.hold_to_expiry,
            min_entry_score=args.min_entry_score,
        )
        print("\n".join(log))
        from stock_agents.sentiment.backtest import period_table

        print("\n" + journal.report())
        print("\n" + period_table(journal.closed))
        print(f"\nWritten: {args.journal_dir}/BACKTEST.md")
        return 0

    if args.agent == "journal":
        from stock_agents.sentiment.journal import PaperJournal

        print(PaperJournal(f"{args.journal_dir}/journal.json").report())
        return 0

    source = make_source(args)

    if args.agent == "monitor":
        from stock_agents.sentiment.monitor import run_monitor

        return run_monitor(args, source)

    if args.agent == "daily":
        from pathlib import Path

        from stock_agents.sentiment.journal import PaperJournal
        from stock_agents.sentiment.stock_agent import DEFAULT_WEIGHTS

        jdir = Path(args.journal_dir)
        journal = PaperJournal(jdir / "journal.json", args.take_profit, args.stop_loss, args.max_hold_days)
        symbols = source.fo_symbols()[: args.limit] if args.limit else None
        picker = get_agent("options-activity", top=args.top, rankings=tuple(args.rank), verbose=args.verbose)
        picks = picker.run(source, symbols)
        chosen = list(dict.fromkeys(r.symbol for rows in picks.rankings.values() for r in rows))
        # Stocks that dropped out of the picks but hold an open paper trade keep an
        # agent, so the trade can be managed to an exit; they take no new entries.
        picked = set(chosen)
        chosen += [s for s in journal.open if s not in picked]
        team = make_sentiment_team(args, journal, source)
        result = team.run(source, chosen)
        if args.no_entries:
            picked = set()  # exits only: every stock is treated like one that dropped out of the picks
        if args.strategy == "spread":
            from datetime import date, datetime, timedelta, timezone

            from stock_agents.data.bhavcopy import BhavcopyArchive, lot_sizes
            from stock_agents.sentiment.live_spreads import update_spreads

            lots: dict[str, int] = {}
            arch, d = BhavcopyArchive(args.cache_dir), date.today()
            for _ in range(7):  # lot sizes from the latest published F&O bhavcopy
                d -= timedelta(days=1)
                text = arch.fo(d) if d.weekday() < 5 else None
                if text:
                    lots = lot_sizes(text)
                    break
            now = datetime.now(timezone(timedelta(hours=5, minutes=30))).isoformat(timespec="minutes")
            events = update_spreads(journal, team.decisions, team.chains, lots, now, date.today(), picked,
                                    args.spread_width, args.min_entry_score, args.spread_sl)
        else:
            events = journal.update(team.decisions, team.chains, entry_symbols=picked)
        journal.save()
        (jdir / "JOURNAL.md").write_text(journal.to_markdown(dict(DEFAULT_WEIGHTS), events))
        print_result(picks)
        print_decisions(team)
        for n in result.notes:
            print(f"\n{n}")
        print("\nPaper trades:")
        for e in events or ["no changes"]:
            print(f"  {e}")
        print(f"\nJournal updated: {jdir / 'JOURNAL.md'}")
        return 0

    if args.agent == "options-activity":
        symbols = args.symbols
        if not symbols and args.limit:
            symbols = source.fo_symbols()[: args.limit]
        agent = get_agent(args.agent, top=args.top, rankings=tuple(args.rank), verbose=args.verbose)
        result = agent.run(source, symbols)
        if args.json:
            json.dump(result.to_dict(), sys.stdout, indent=2)
            print()
        else:
            print_result(result)
        return 0

    if args.agent == "sentiment":
        team = make_sentiment_team(args, source=source)
        result = team.run(source, [s.upper() for s in args.symbols])
        if args.json:
            json.dump({**result.to_dict(), "decisions": [d.to_dict() for d in team.decisions]}, sys.stdout, indent=2)
            print()
        else:
            print_decisions(team)
            for n in result.notes:
                print(f"\n{n}")
        return 0

    # pipeline
    symbols = source.fo_symbols()[: args.limit] if args.limit else None
    picker = get_agent("options-activity", top=args.top, rankings=tuple(args.rank), verbose=args.verbose)
    picks = picker.run(source, symbols)
    chosen = list(dict.fromkeys(r.symbol for rows in picks.rankings.values() for r in rows))
    team = make_sentiment_team(args, source=source)
    result = team.run(source, chosen)
    if args.json:
        json.dump({"picks": picks.to_dict(), "sentiment": result.to_dict(),
                   "decisions": [d.to_dict() for d in team.decisions]}, sys.stdout, indent=2)
        print()
    else:
        print_result(picks)
        print_decisions(team)
        for n in result.notes:
            print(f"\n{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
