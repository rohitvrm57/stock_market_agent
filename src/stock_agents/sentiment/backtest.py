"""Replay past trading days from NSE's F&O bhavcopy, as if the daily run had
happened at each day's close: scanner picks, one agent per stock, paper option
trades, and the step-based weight updates.

No lookahead: days are loaded one at a time, in order. On each day the agents
see only that day's bhavcopy (and index close) and weights learned from trades
already closed; the next day's file is not even downloaded until the day's
decisions are made.

Fills are strict: end-of-day data is only out after the close, so a decision
made on day D's data is filled at the NEXT trading day's opening premium (both
new entries and "agent flipped" exits). Targets and stops use each day's high
and low premium: a stop triggers at the stop level when the low reaches it (at
the open if it gapped through), a target likewise on the high; if both levels
were touched on one day the stop is assumed first (conservative). New trades
skip options expiring within ``min_days_to_expiry`` days (roll to next month)
and options cheaper than the journal's minimum premium.

Limits of end-of-day replay:
* news headlines can't be rebuilt for past days, so the news signal is off;
* the day's high/low don't say which came first, so when both the stop and
  the target were touched the stop is assumed (conservative).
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
    parse_option_bhavcopy,
    parse_option_quotes,
    underlying_closes,
)
from stock_agents.sentiment.journal import PaperJournal, _expiry_date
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


def settle_day(journal: PaperJournal, quotes: dict, spots: dict[str, float], d: date,
               open_time: str, close_time: str, days_held: dict[str, int] | None = None,
               max_hold_days: int | None = None) -> list[str]:
    """``days_held``: trading days each open trade has been held, counting today as day 1."""
    events = []
    tp_pct, sl_pct = journal.take_profit_pct, journal.stop_loss_pct
    for sym, pos in list(journal.open.items()):
        q = quotes.get((sym, pos.strike, pos.expiry, pos.side))
        exp = _expiry_date(pos.expiry)
        stop = round(pos.entry_price * (1 - sl_pct / 100), 2)
        target = round(pos.entry_price * (1 + tp_pct / 100), 2)
        entered_today = pos.entry_time[:10] == d.isoformat()
        if q:
            o, h, lo, c = q
            if not entered_today and o <= stop:
                events.append(journal.close(sym, o, open_time, f"stop-loss {sl_pct:g}% (gapped, filled at open)"))
            elif not entered_today and o >= target:
                events.append(journal.close(sym, o, open_time, f"take-profit {tp_pct:g}% (gapped, filled at open)"))
            elif lo <= stop:
                events.append(journal.close(sym, stop, close_time, f"stop-loss {sl_pct:g}% hit intraday"))
            elif h >= target:
                events.append(journal.close(sym, target, close_time, f"take-profit {tp_pct:g}% hit intraday"))
            elif exp and d >= exp:
                events.append(journal.close(sym, c, close_time, "expiry, closing premium"))
            elif max_hold_days and days_held and days_held.get(sym, 0) >= max_hold_days:
                events.append(journal.close(sym, c, close_time, f"time exit after {max_hold_days} days"))
            else:
                pos.last_price, pos.last_marked = c, close_time
                events.append(f"MARK  {pos.contract} {pos.entry_price:g}->{c:g} "
                              f"({(c - pos.entry_price) / pos.entry_price * 100:+.1f}%)")
        elif exp and d >= exp and sym in spots:
            s_ = spots[sym]
            intrinsic = round(max(0.0, s_ - pos.strike) if pos.side == "CALL" else max(0.0, pos.strike - s_), 2)
            events.append(journal.close(sym, intrinsic, close_time, f"expired (spot {s_:g}), intrinsic value"))
        else:
            events.append(f"NOQUOTE {pos.contract}: did not trade today, kept open")
    return events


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
    min_days_to_expiry: int = 7,
    max_hold_days: int | None = None,
    invert: frozenset[str] = frozenset(),
    warmup_days: int = 40,
    disable: frozenset[str] = frozenset(),
    iv_filter: bool = True,
) -> tuple[PaperJournal, list[str]]:
    jdir = Path(journal_dir)
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "journal.json").unlink(missing_ok=True)  # a backtest always starts from a clean slate
    journal = PaperJournal(jdir / "journal.json", take_profit, stop_loss, max_hold_days=None)  # exits in settle_day
    log: list[str] = []

    # Warm-up: price/IV history from the sessions before the start (no trading).
    from stock_agents.sentiment.history import history_from_archive

    history = history_from_archive(archive, start, warmup_days, min_days_to_expiry)
    log.append(f"Warm-up history: {history.days()} sessions before {start}")
    days: list[date] = []
    pending: list[dict] = []  # orders decided on the previous day, filled at today's open
    weight_history: list[dict] = []  # weights after each day's review
    for d, text in trading_days(archive, start, end):
        days.append(d)
        open_time = datetime.combine(d, time(9, 15), IST).isoformat(timespec="minutes")
        close_time = datetime.combine(d, time(15, 30), IST).isoformat(timespec="minutes")
        chains = parse_option_bhavcopy(text, d, min_days_to_expiry)
        quotes = parse_option_quotes(text)
        spots = underlying_closes(text)
        history.add_day(d, spots, chains)  # today's close is known at decision time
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
        for o in pending:
            q = quotes.get((o["symbol"], o["strike"], o["expiry"], o["side"]))
            px = q[0] if q else None
            if o["kind"] == "close":
                if o["symbol"] in journal.open and px:
                    events.append(journal.close(o["symbol"], px, open_time, o["reason"] + ", filled at open"))
                elif o["symbol"] in journal.open:
                    events.append(f"UNFILLED close {o['symbol']}: contract did not trade today")
            elif o["symbol"] not in journal.open:
                if px:
                    events.append(journal.open_trade(o["decision"], o["strike"], o["expiry"], px,
                                                     spots.get(o["symbol"], 0.0), open_time) + " [filled at open]")
                else:
                    events.append(f"UNFILLED {o['decision'].action.value} {o['symbol']} {o['strike']:g}: "
                                  "contract did not trade today")
        pending = []

        # 2. Targets and stops on today's high/low, expiry at today's close, else mark at the close.
        held = {sym: sum(1 for x in days if x >= date.fromisoformat(p.entry_time[:10]))
                for sym, p in journal.open.items()}
        events += settle_day(journal, quotes, spots, d, open_time, close_time, held, max_hold_days)

        # 3. End-of-day review: what worked / went wrong in trades closed today, and the
        #    weights after applying today's steps. Tonight's decisions use these weights.
        closed_today = [t for t in journal.closed if t.exit_time[:10] == d.isoformat()]
        weights = journal.learned_weights(dict(DEFAULT_WEIGHTS))
        review = [f"  REVIEW {t.lesson}" for t in closed_today] or ["  REVIEW no trades closed today"]
        prev = weight_history[-1]["weights"] if weight_history else dict(DEFAULT_WEIGHTS)
        moved = [f"{k} {prev[k]:g}->{v:g}" for k, v in weights.items() if v != prev.get(k)]
        review.append("  WEIGHTS for the next decisions: " + ", ".join(f"{k} {v:g}" for k, v in weights.items())
                      + (f"  (changed: {'; '.join(moved)})" if moved else "  (unchanged)"))
        weight_history.append({"date": d.isoformat(), "weights": weights, "closed": len(closed_today),
                        "wins": sum(t.outcome == "WIN" for t in closed_today)})

        # 4. Decide on today's close with the reviewed weights; orders go to tomorrow's open.
        picker = get_agent("options-activity", top=top, rankings=rankings)
        picks = picker.run(source)
        chosen = list(dict.fromkeys(r.symbol for rows in picks.rankings.values() for r in rows))
        picked = set(chosen)
        chosen += [s for s in journal.open if s not in picked]
        team = get_agent("sentiment", news=NoNews(), market=market, journal=journal, invert=invert,
                         history=history, today=d,
                         weights={k: (0.0 if k in disable else v) for k, v in DEFAULT_WEIGHTS.items()},
                         iv_filter=iv_filter)
        team.run(source, chosen)
        log[-1] += f"  picks: {', '.join(sorted(picked)) or 'none'}"
        for dec in team.decisions:
            top_reasons = "; ".join(c.reason for c in sorted(dec.components, key=lambda c: -abs(c.score * c.weight))[:2])
            top_reasons += "".join(f"; {c.reason}" for c in dec.components if c.name == "iv_filter")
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
            if not pick:
                log.append(f"  SKIP  {dec.symbol} {dec.action.value}: no option >= Rs 2 with {min_days_to_expiry}+ days left")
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
                  + " |\n" for h in weight_history)
    (jdir / "weights_history.csv").write_text(
        "date,closed,wins," + ",".join(names) + "\n"
        + "".join(f"{h['date']},{h['closed']},{h['wins']}," + ",".join(f"{h['weights'][n]:g}" for n in names) + "\n"
                  for h in weight_history))
    md += "\n## Day by day\n\n```" + "\n".join(log) + "\n```\n"
    md += ("\nNo lookahead: each day's decisions used only that day's close and earlier trades,"
           " and were filled at the next day's opening premium.\n"
           "Limits: news is off (no history); if a day touched both stop and target, the stop is assumed.\n")
    (jdir / "BACKTEST.md").write_text(md)
    return journal, log
