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
    equity_bars,
    BhavcopyArchive,
    BhavcopyDaySource,
    parse_index_close,
    parse_option_bhavcopy,
    lot_sizes,
    parse_option_quotes,
    underlying_closes,
)
from stock_agents.sentiment.costs import leg_cost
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


MAX_CREDIT_SHARE = 0.6
CORP_ACTION_MOVE = 0.30  # GUESS: spot >30% away from entry at expiry = split/bonus, strikes not comparable


def _corporate_action(pos, spot: float) -> bool:
    ref = pos.underlying_at_entry
    return bool(ref) and abs(spot / ref - 1) > CORP_ACTION_MOVE


def _intrinsic(opt_side: str, strike: float, spot: float) -> float:
    return round(max(0.0, spot - strike) if opt_side == "CALL" else max(0.0, strike - spot), 2)


def _spread_legs(pos) -> tuple[str, float, float]:
    """(option type, short strike, long strike) of a credit spread position."""
    return ("PUT" if pos.side == "BULL" else "CALL"), pos.strike, pos.long_strike


def settlement_cost(short_intrinsic: float, long_intrinsic: float, lot: int) -> float:
    """GUESS: costs when a spread is left to expire. Worthless legs cost nothing; an
    in-the-money leg is settled by the exchange: STT 0.125% of its value on the exercised
    long leg, plus brokerage + GST per settled leg."""
    from stock_agents.sentiment.costs import BROKERAGE, GST

    cost = 0.00125 * long_intrinsic * lot
    cost += sum(BROKERAGE * (1 + GST) for v in (short_intrinsic, long_intrinsic) if v > 0)
    return round(cost, 2)


def spread_close_cost(short_px: float, long_px: float, lot: int, with_costs: bool) -> float:
    # buy back the short leg, sell the long leg
    return (leg_cost(short_px, lot, sell=False) + leg_cost(long_px, lot, sell=True)) if with_costs else 0.0


def settle_day(journal: PaperJournal, quotes: dict, spots: dict[str, float], d: date,
               open_time: str, close_time: str, days_held: dict[str, int] | None = None,
               max_hold_days: int | None = None, with_costs: bool = False,
               spread_tp: float = 50.0, spread_sl: float = 100.0, hold_to_expiry: bool = False) -> list[str]:
    """Exits for the day. ``days_held``: trading days held, counting today as day 1."""
    events = []
    tp_pct, sl_pct = journal.take_profit_pct, journal.stop_loss_pct
    for sym, pos in list(journal.open.items()):
        exp = _expiry_date(pos.expiry)
        held_long = bool(max_hold_days and days_held and days_held.get(sym, 0) >= max_hold_days)

        if pos.kind == "spread":
            typ, ks, kl = _spread_legs(pos)
            qs, ql = quotes.get((sym, ks, pos.expiry, typ)), quotes.get((sym, kl, pos.expiry, typ))
            credit = pos.entry_price
            if hold_to_expiry and exp and d >= exp and sym in spots:
                spot = spots[sym]
                if _corporate_action(pos, spot):
                    events.append(journal.close(sym, pos.last_price if pos.last_price is not None else credit,
                                                close_time, f"split/bonus suspected (spot {spot:g}): closed at last mark"))
                else:
                    vs, vl = _intrinsic(typ, ks, spot), _intrinsic(typ, kl, spot)
                    events.append(journal.close(sym, round(vs - vl, 2), close_time,
                                                f"held to expiry (spot {spot:g})",
                                                settlement_cost(vs, vl, pos.lot) if with_costs else 0.0))
            elif qs and ql:
                value = round(qs[3] - ql[3], 2)  # cost to close at today's close
                cost = spread_close_cost(qs[3], ql[3], pos.lot, with_costs)
                if spread_tp and value <= credit * (1 - spread_tp / 100):
                    events.append(journal.close(sym, value, close_time, f"took {spread_tp:g}% of the credit", cost))
                elif value >= credit * (1 + spread_sl / 100):
                    events.append(journal.close(sym, value, close_time,
                                                f"stop: spread at {1 + spread_sl / 100:g}x the credit", cost))
                elif not hold_to_expiry and exp and (exp - d).days <= 1:
                    events.append(journal.close(sym, value, close_time, "closed before expiry", cost))
                elif held_long and not hold_to_expiry:
                    events.append(journal.close(sym, value, close_time, f"time exit after {max_hold_days} days", cost))
                else:
                    pos.last_price, pos.last_marked = value, close_time
                    events.append(f"MARK  {pos.contract} credit {credit:g}, now {value:g} ({pos.pnl_pct:+.1f}% of risk)")
            elif exp and d >= exp and sym in spots and _corporate_action(pos, spots[sym]):
                events.append(journal.close(sym, pos.last_price if pos.last_price is not None else credit,
                                            close_time, f"split/bonus suspected (spot {spots[sym]:g}): "
                                            "closed at last mark"))
            elif exp and d >= exp and sym in spots:
                value = round(_intrinsic(typ, ks, spots[sym]) - _intrinsic(typ, kl, spots[sym]), 2)
                events.append(journal.close(sym, value, close_time, f"expired (spot {spots[sym]:g})"))
            elif exp and d > exp:  # past expiry with no price for the stock (renamed/demerged)
                events.append(journal.close(sym, pos.last_price if pos.last_price is not None else credit,
                                            close_time, "expired, no price for the stock (symbol change?): "
                                            "closed at last mark"))
            else:
                events.append(f"NOQUOTE {pos.contract}: a leg did not trade today, kept open")
            continue

        q = quotes.get((sym, pos.strike, pos.expiry, pos.side))
        stop = round(pos.entry_price * (1 - sl_pct / 100), 2)
        target = round(pos.entry_price * (1 + tp_pct / 100), 2)
        entered_today = pos.entry_time[:10] == d.isoformat()

        def close_at(px, when, why):
            return journal.close(sym, px, when, why, leg_cost(px, pos.lot, sell=True) if with_costs else 0.0)

        if q:
            o, h, lo, c = q
            if not entered_today and o <= stop:
                events.append(close_at(o, open_time, f"stop-loss {sl_pct:g}% (gapped, filled at open)"))
            elif not entered_today and o >= target:
                events.append(close_at(o, open_time, f"take-profit {tp_pct:g}% (gapped, filled at open)"))
            elif lo <= stop:
                events.append(close_at(stop, close_time, f"stop-loss {sl_pct:g}% hit intraday"))
            elif h >= target:
                events.append(close_at(target, close_time, f"take-profit {tp_pct:g}% hit intraday"))
            elif exp and d >= exp:
                events.append(close_at(c, close_time, "expiry, closing premium"))
            elif held_long:
                events.append(close_at(c, close_time, f"time exit after {max_hold_days} days"))
            else:
                pos.last_price, pos.last_marked = c, close_time
                events.append(f"MARK  {pos.contract} {pos.entry_price:g}->{c:g} ({pos.pnl_pct:+.1f}%)")
        elif exp and d >= exp and sym in spots and _corporate_action(pos, spots[sym]):
            events.append(journal.close(sym, pos.last_price if pos.last_price is not None else pos.entry_price,
                                        close_time, f"split/bonus suspected (spot {spots[sym]:g}): closed at last mark"))
        elif exp and d >= exp and sym in spots:
            events.append(journal.close(sym, _intrinsic(pos.side, pos.strike, spots[sym]), close_time,
                                        f"expired (spot {spots[sym]:g}), intrinsic value"))
        elif exp and d > exp:
            events.append(journal.close(sym, pos.last_price if pos.last_price is not None else pos.entry_price,
                                        close_time, "expired, no price for the stock (symbol change?): "
                                        "closed at last mark"))
        else:
            events.append(f"NOQUOTE {pos.contract}: did not trade today, kept open")
    return events


def spread_contract(dec, chain, width_steps: int = 2, min_premium: float = 2.0):
    """Credit spread for a decision: bull put spread for BUY CALL, bear call spread for BUY PUT.
    Sells the strike nearest the spot on the out-of-the-money side (or at the money) and buys
    the strike ``width_steps`` further out. Returns (option type, short strike, long strike, expiry)."""
    if not chain or not chain.strikes:
        return None
    bull = dec.action.name == "BUY_CALL"
    typ = "PUT" if bull else "CALL"
    expiry = min({st.expiry for st in chain.strikes}, key=lambda e: _expiry_date(e) or date.max)
    rows = sorted((st for st in chain.strikes if st.expiry == expiry), key=lambda st: st.strike)
    ks = [st.strike for st in rows]
    px = {st.strike: (st.put if bull else st.call).last_price for st in rows}
    spot = chain.underlying_price
    if bull:
        cands = [k for k in ks if k <= spot and px[k] >= min_premium]
        if not cands:
            return None
        short = max(cands)
        i = ks.index(short) - width_steps
        if i < 0:
            return None
    else:
        cands = [k for k in ks if k >= spot and px[k] >= min_premium]
        if not cands:
            return None
        short = min(cands)
        i = ks.index(short) + width_steps
        if i >= len(ks):
            return None
    return typ, short, ks[i], expiry


def period_table(closed) -> str:
    """Results by calendar quarter (walk-forward view: weights only ever learned from earlier trades)."""
    from collections import defaultdict

    groups = defaultdict(list)
    for t in closed:
        y, m = int(t.exit_time[:4]), int(t.exit_time[5:7])
        groups[f"{y} Q{(m - 1) // 3 + 1}"].append(t)
    lines = ["## Results by quarter (net of costs if enabled)", "",
             "| Quarter | Trades | Win rate | Avg % of risk | Sum Rs per lot | Costs Rs |",
             "|---|---:|---:|---:|---:|---:|"]
    for q in sorted(groups):
        ts = groups[q]
        wins = sum(t.outcome == "WIN" for t in ts)
        lines.append(f"| {q} | {len(ts)} | {wins / len(ts):.0%} | {sum(t.pnl_pct for t in ts) / len(ts):+.2f}% | "
                     f"{sum(t.pnl_rupees for t in ts):+,.0f} | {sum(t.costs for t in ts):,.0f} |")
    return "\n".join(lines) + "\n"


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
    warmup_days: int = 90,
    disable: frozenset[str] = frozenset(),
    iv_filter: bool = True,
    strategy: str = "buy",          # "buy" (buy ATM option) or "spread" (sell a credit spread)
    with_costs: bool = False,       # brokerage, STT, exchange, GST, slippage (see costs.py)
    spread_width: int = 2,          # strikes between the sold and bought leg
    spread_tp: float = 50.0,        # close a spread once this % of the credit is earned
    spread_sl: float = 100.0,       # close when the spread costs this % more than the credit
    hold_to_expiry: bool = False,   # spreads: no time exit or pre-expiry close; settle at expiry
    min_entry_score: float = 0.0,   # only open trades when |score| is at least this (high conviction)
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
        lots = lot_sizes(text)
        history.add_day(d, spots, chains)  # today's close is known at decision time
        cm = archive.cm(d) if hasattr(archive, "cm") else None
        if cm:
            history.add_bars(d, equity_bars(cm))  # today's candle, for the chart markers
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
            sym = o["symbol"]
            lot = lots.get(sym, 1)
            q = quotes.get((sym, o["strike"], o["expiry"], o["side"]))
            ql = quotes.get((sym, o["long_strike"], o["expiry"], o["side"])) if o.get("long_strike") else None
            if o["kind"] == "close":
                pos = journal.open.get(sym)
                if not pos:
                    continue
                if pos.kind == "spread":
                    if q and ql:
                        events.append(journal.close(sym, round(q[0] - ql[0], 2), open_time,
                                                    o["reason"] + ", filled at open",
                                                    spread_close_cost(q[0], ql[0], pos.lot, with_costs)))
                    else:
                        events.append(f"UNFILLED close {sym}: a leg did not trade today")
                elif q:
                    events.append(journal.close(sym, q[0], open_time, o["reason"] + ", filled at open",
                                                leg_cost(q[0], pos.lot, sell=True) if with_costs else 0.0))
                else:
                    events.append(f"UNFILLED close {sym}: contract did not trade today")
            elif sym not in journal.open:
                if o.get("long_strike") is not None:
                    # GUESS: a credit above 60% of the width means stale or deep in-the-money
                    # quotes at the open, not a tradeable spread
                    if q and ql and 0 < q[0] - ql[0] <= MAX_CREDIT_SHARE * abs(o["strike"] - o["long_strike"]):
                        cost = (leg_cost(q[0], lot, sell=True) + leg_cost(ql[0], lot, sell=False)) if with_costs else 0.0
                        events.append(journal.open_spread(o["decision"], o["strike"], o["long_strike"], o["expiry"],
                                                          q[0] - ql[0], spots.get(sym, 0.0), open_time, lot, cost)
                                      + " [filled at open]")
                    else:
                        events.append(f"UNFILLED spread {sym} {o['strike']:g}/{o['long_strike']:g}: "
                                      "a leg did not trade or no credit at the open")
                elif q:
                    events.append(journal.open_trade(o["decision"], o["strike"], o["expiry"], q[0],
                                                     spots.get(sym, 0.0), open_time, lot,
                                                     leg_cost(q[0], lot, sell=False) if with_costs else 0.0)
                                  + " [filled at open]")
                else:
                    events.append(f"UNFILLED {o['decision'].action.value} {sym} {o['strike']:g}: "
                                  "contract did not trade today")
        pending = []

        # 2. Targets and stops on today's high/low, expiry at today's close, else mark at the close.
        held = {sym: sum(1 for x in days if x >= date.fromisoformat(p.entry_time[:10]))
                for sym, p in journal.open.items()}
        events += settle_day(journal, quotes, spots, d, open_time, close_time, held, max_hold_days,
                             with_costs, spread_tp, spread_sl, hold_to_expiry)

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
            leg = ("PUT" if pos.side == "BULL" else "CALL") if pos.kind == "spread" else pos.side
            pending.append({"kind": "close", "symbol": pos.symbol, "strike": pos.strike, "expiry": pos.expiry,
                            "side": leg, "long_strike": pos.long_strike,
                            "reason": f"agent flipped to {dec.action.value}"})
            flipping.add(pos.symbol)
        for dec in team.decisions:
            if dec.symbol not in picked:
                continue  # dropped out of the picks: exits only
            if not (journal.wants_entry(dec, picked) or dec.symbol in flipping):
                continue
            if abs(dec.score) < min_entry_score:
                log.append(f"  SKIP  {dec.symbol} {dec.action.value}: score {dec.score:+.2f} below {min_entry_score:g}")
                continue
            if strategy == "spread":
                sp = spread_contract(dec, team.chains.get(dec.symbol), spread_width)
                if not sp:
                    log.append(f"  SKIP  {dec.symbol} {dec.action.value}: no spread with a sold leg >= Rs 2")
                    continue
                typ, short, long_, expiry = sp
                pending.append({"kind": "open", "symbol": dec.symbol, "strike": short, "long_strike": long_,
                                "expiry": expiry, "side": typ, "decision": dec})
                continue
            pick = journal.entry_contract(dec, team.chains.get(dec.symbol))
            if not pick:
                log.append(f"  SKIP  {dec.symbol} {dec.action.value}: no option >= Rs 2 with {min_days_to_expiry}+ days left")
                continue
            strike, expiry, _ = pick
            side = "CALL" if dec.action.name == "BUY_CALL" else "PUT"
            pending.append({"kind": "open", "symbol": dec.symbol, "strike": strike, "expiry": expiry,
                            "side": side, "decision": dec})
        for o in pending:
            what = o["reason"] if o["kind"] == "close" else o["decision"].action.value
            legs = f"{o['strike']:g}" + (f"/{o['long_strike']:g}" if o.get("long_strike") else "")
            verb = "SELL SPREAD" if o.get("long_strike") and o["kind"] == "open" else o["kind"].upper()
            log.append(f"  ORDER {verb} {o['symbol']} {legs} {o['side'][0]}E ({what}) -> next open")
        if verbose:
            print(f"{d} done", file=sys.stderr)

    if pending:
        log.append("\nOrders still waiting for the next session's open: "
                   + ", ".join(f"{o['kind']} {o['symbol']}" for o in pending))
    if not days:
        raise RuntimeError(f"No F&O bhavcopy found between {start} and {end}")
    # Trades still open on the last day are closed at their last mark so the totals include them.
    end_time = datetime.combine(days[-1], time(15, 30), IST).isoformat(timespec="minutes")
    for sym, pos in list(journal.open.items()):
        log.append("  " + journal.close(sym, pos.last_price if pos.last_price is not None else pos.entry_price,
                                        end_time, "end of backtest, closed at last mark"))
    journal.save()
    md = journal.to_markdown(dict(DEFAULT_WEIGHTS))
    md = md.replace("# Sentiment agents: paper options journal",
                    f"# Backtest {days[0]} to {days[-1]} ({len(days)} trading days)", 1)
    md += "\n" + period_table(journal.closed)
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
