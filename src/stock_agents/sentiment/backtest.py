"""Replay past trading days from NSE's F&O bhavcopy, as if the daily run had
happened at each day's close: scanner picks, one agent per stock, paper option
trades, and the step-based weight updates.

No lookahead: days are loaded one at a time, in order. On each day the agents
see only that day's bhavcopy (and index close) and weights learned from trades
already closed; the next day's file is not even downloaded until the day's
decisions and trades are done. Later days only settle open trades.

Limits of end-of-day replay:
* news headlines can't be rebuilt for past days, so the news signal is off;
* entries and exits use closing premiums only (no intraday highs/lows), so a
  target or stop is only seen if the close crossed it.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from stock_agents.core.registry import get_agent
from stock_agents.data.bhavcopy import BhavcopyArchive, BhavcopyDaySource, parse_index_close, parse_option_bhavcopy
from stock_agents.sentiment.journal import PaperJournal
from stock_agents.sentiment.models import MarketContext
from stock_agents.sentiment.news import NoNews
from stock_agents.sentiment.stock_agent import DEFAULT_WEIGHTS

IST = timezone(timedelta(hours=5, minutes=30))


def trading_days(archive: BhavcopyArchive, start: date, end: date):
    """Yields (day, bhavcopy text) one day at a time, so later days are never loaded early."""
    d = start
    while d <= end:
        if d.weekday() < 5:
            text = archive.fo(d)
            if text:
                yield d, text
        d += timedelta(days=1)


def run_backtest(
    archive: BhavcopyArchive,
    start: date,
    end: date,
    journal_dir: str | Path,
    top: int = 3,
    rankings: tuple[str, ...] = ("put_volume", "being_sold"),
    take_profit: float = 30.0,
    stop_loss: float = 20.0,
    verbose: bool = False,
) -> tuple[PaperJournal, list[str]]:
    jdir = Path(journal_dir)
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "journal.json").unlink(missing_ok=True)  # a backtest always starts from a clean slate
    journal = PaperJournal(jdir / "journal.json", take_profit, stop_loss)
    log: list[str] = []

    days: list[date] = []
    for d, text in trading_days(archive, start, end):
        days.append(d)
        now = datetime.combine(d, time(15, 30), IST).isoformat(timespec="minutes")
        source = BhavcopyDaySource(parse_option_bhavcopy(text, d))
        market = None
        idx = archive.indices(d)
        if idx:
            nifty, vix = parse_index_close(idx)
            if nifty is not None:
                market = MarketContext(nifty, vix)

        picker = get_agent("options-activity", top=top, rankings=rankings)
        picks = picker.run(source)
        chosen = list(dict.fromkeys(r.symbol for rows in picks.rankings.values() for r in rows))
        picked = set(chosen)
        chosen += [s for s in journal.open if s not in picked]

        team = get_agent("sentiment", news=NoNews(), market=market, journal=journal)
        team.run(source, chosen)
        events = journal.update(team.decisions, team.chains, now=now, today=d, entry_symbols=picked)

        log.append(f"\n=== {d:%a %d %b %Y}"
                   + (f"  NIFTY {market.index_pct_change:+.2f}%" if market else "  (no NIFTY data)")
                   + f"  picks: {', '.join(sorted(picked)) or 'none'}")
        for dec in team.decisions:
            top_reasons = "; ".join(c.reason for c in sorted(dec.components, key=lambda c: -abs(c.score * c.weight))[:2])
            log.append(f"  {dec.symbol:<12} {dec.action.value:<8} {dec.score:+.2f}  {top_reasons}")
        log += [f"  {e}" for e in events]
        if verbose:
            print("\n".join(log[-(len(team.decisions) + len(events) + 1):]), file=sys.stderr)

    if not days:
        raise RuntimeError(f"No F&O bhavcopy found between {start} and {end}")
    journal.save()
    md = journal.to_markdown(dict(DEFAULT_WEIGHTS))
    md = md.replace("# Sentiment agents: paper options journal",
                    f"# Backtest {days[0]} to {days[-1]} ({len(days)} trading days)", 1)
    md += "\n## Day by day\n\n```" + "\n".join(log) + "\n```\n"
    md += ("\nNo lookahead: each day's decisions used only that day's close and earlier trades.\n"
           "Limits: news is off (no history); entries/exits use closing premiums only.\n")
    (jdir / "BACKTEST.md").write_text(md)
    return journal, log
