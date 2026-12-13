"""Replay past trading days from NSE's F&O bhavcopy, as if the daily run had
happened at each day's close: scanner picks, one agent per stock, paper option
trades, and the step-based weight updates.

No lookahead: days are loaded one at a time, in order. On each day the agents
see only that day's bhavcopy (and index close) and weights learned from trades
already closed; the next day's file is not even downloaded until the day's
decisions are made.

Fills are strict: end-of-day data is only out after the close, so a decision
made on day D's data is filled at the NEXT trading day's opening premium (both
new entries and "agent flipped" exits). Target, stop-loss and expiry exits are
checked against each day's closing premium.

Limits of end-of-day replay:
* news headlines can't be rebuilt for past days, so the news signal is off;
* entries and exits use closing premiums only (no intraday highs/lows), so a
  target or stop is only seen if the close crossed it.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import stock_agents.agents  # noqa: F401  (registers agents)
from stock_agents.core.registry import get_agent
from stock_agents.data.bhavcopy import (
    BhavcopyArchive,
    BhavcopyDaySource,
    parse_index_close,
    parse_open_premiums,
    parse_option_bhavcopy,
)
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
    pending: list[dict] = []  # orders decided on the previous day, filled at today's open
    history: list[dict] = []  # weights after each day's review
    for d, text in trading_days(archive, start, end):
        days.append(d)
        open_time = datetime.combine(d, time(9, 15), IST).isoformat(timespec="minutes")
        close_time = datetime.combine(d, time(15, 30), IST).isoformat(timespec="minutes")
        chains = parse_option_bhavcopy(text, d)
        source = BhavcopyDaySource(chains)
        market = None
        idx = archive.indices(d)
        if idx:
            nifty, vix = parse_index_close(idx)
            if nifty is not None:
                market = MarketContext(nifty, vix)
        log.append(f"\n=== {d:%a %d %b %Y}"
                   + (f"  NIFTY {market.index_pct_change:+.2f}%" if market else "  (no NIFTY data)")
                   + (f" VIX {market.india_vix:.2f}" if market and market.india_vix else ""))

        # 1. Fill yesterday's orders at today's opening premium.
        events: list[str] = []
        if pending:
            opens = parse_open_premiums(text)
            for o in pending:
                px = opens.get((o["symbol"], o["strike"], o["expiry"], o["side"]))
                if o["kind"] == "close":
                    if o["symbol"] in journal.open and px:
                        events.append(journal.close(o["symbol"], px, open_time, o["reason"] + ", filled at open"))
                    elif o["symbol"] in journal.open:
                        events.append(f"UNFILLED close {o['symbol']}: contract did not trade at the open")
                elif o["symbol"] not in journal.open:
                    if px:
                        ch = chains.get(o["symbol"])
                        events.append(journal.open_trade(o["decision"], o["strike"], o["expiry"], px,
                                                         ch.underlying_price if ch else 0.0, open_time)
                                      + " [filled at open]")
                    else:
                        events.append(f"UNFILLED {o['decision'].action.value} {o['symbol']} {o['strike']:g}: "
                                      "contract did not trade at the open")
            pending = []

        # 2. Targets, stops and expiry at today's close.
        events += journal.update([], chains, now=close_time, today=d)

        # 3. End-of-day review: what worked / went wrong in trades closed today, and the
        #    weights after applying today's steps. Tonight's decisions use these weights.
        closed_today = [t for t in journal.closed if t.exit_time[:10] == d.isoformat()]
        weights = journal.learned_weights(dict(DEFAULT_WEIGHTS))
        review = [f"  REVIEW {t.lesson}" for t in closed_today] or ["  REVIEW no trades closed today"]
        prev = history[-1]["weights"] if history else dict(DEFAULT_WEIGHTS)
        moved = [f"{k} {prev[k]:g}->{v:g}" for k, v in weights.items() if v != prev.get(k)]
        review.append("  WEIGHTS for the next decisions: " + ", ".join(f"{k} {v:g}" for k, v in weights.items())
                      + (f"  (changed: {'; '.join(moved)})" if moved else "  (unchanged)"))
        history.append({"date": d.isoformat(), "weights": weights, "closed": len(closed_today),
                        "wins": sum(t.outcome == "WIN" for t in closed_today)})

        # 4. Decide on today's close with the reviewed weights; orders go to tomorrow's open.
        picker = get_agent("options-activity", top=top, rankings=rankings)
        picks = picker.run(source)
        chosen = list(dict.fromkeys(r.symbol for rows in picks.rankings.values() for r in rows))
        picked = set(chosen)
        chosen += [s for s in journal.open if s not in picked]
        team = get_agent("sentiment", news=NoNews(), market=market, journal=journal)
        team.run(source, chosen)
        log[-1] += f"  picks: {', '.join(sorted(picked)) or 'none'}"
        for dec in team.decisions:
            top_reasons = "; ".join(c.reason for c in sorted(dec.components, key=lambda c: -abs(c.score * c.weight))[:2])
            log.append(f"  {dec.symbol:<12} {dec.action.value:<8} {dec.score:+.2f}  {top_reasons}")
        log += [f"  {e}" for e in events]
        log += review

        flipping = set()
        for pos, dec in journal.flips(team.decisions):
            pending.append({"kind": "close", "symbol": pos.symbol, "strike": pos.strike, "expiry": pos.expiry,
                            "side": pos.side, "reason": f"agent flipped to {dec.action.value}"})
            flipping.add(pos.symbol)
        for dec in team.decisions:
            if dec.symbol not in picked:
                continue  # dropped out of the picks: exits only
            if not (journal.wants_entry(dec, picked) or dec.symbol in flipping):
                continue
            pick = journal.entry_contract(dec, team.chains.get(dec.symbol))
            if pick:
                strike, expiry, _ = pick
                side = "CALL" if dec.action.name == "BUY_CALL" else "PUT"
                pending.append({"kind": "open", "symbol": dec.symbol, "strike": strike, "expiry": expiry,
                                "side": side, "decision": dec})
        for o in pending:
            what = o["reason"] if o["kind"] == "close" else o["decision"].action.value
            log.append(f"  ORDER {o['kind'].upper():<5} {o['symbol']} {o['strike']:g} {o['side'][0]}E "
                       f"({what}) -> next open")
        if verbose:
            print(f"{d} done", file=sys.stderr)

    if pending:
        log.append("\nOrders still waiting for the next session's open: "
                   + ", ".join(f"{o['kind']} {o['symbol']}" for o in pending))
    if not days:
        raise RuntimeError(f"No F&O bhavcopy found between {start} and {end}")
    journal.save()
    md = journal.to_markdown(dict(DEFAULT_WEIGHTS))
    md = md.replace("# Sentiment agents: paper options journal",
                    f"# Backtest {days[0]} to {days[-1]} ({len(days)} trading days)", 1)
    names = list(DEFAULT_WEIGHTS)
    md += "\n## Weights over time (after each day's review)\n\n"
    md += "| Date | Closed | Wins | " + " | ".join(names) + " |\n|---|---:|---:|" + "---:|" * len(names) + "\n"
    md += "".join(f"| {h['date']} | {h['closed']} | {h['wins']} | " + " | ".join(f"{h['weights'][n]:g}" for n in names)
                  + " |\n" for h in history)
    (jdir / "weights_history.csv").write_text(
        "date,closed,wins," + ",".join(names) + "\n"
        + "".join(f"{h['date']},{h['closed']},{h['wins']}," + ",".join(f"{h['weights'][n]:g}" for n in names) + "\n"
                  for h in history))
    md += "\n## Day by day\n\n```" + "\n".join(log) + "\n```\n"
    md += ("\nNo lookahead: each day's decisions used only that day's close and earlier trades,"
           " and were filled at the next day's opening premium.\n"
           "Limits: news is off (no history); targets/stops are checked on closing premiums only.\n")
    (jdir / "BACKTEST.md").write_text(md)
    return journal, log
