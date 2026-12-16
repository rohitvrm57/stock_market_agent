"""Live paper credit spreads: the setup that did best in the backtest.

Each day after the close: open a bull put spread (bullish call) or bear call spread
(bearish call) when |score| >= min_score, ``width`` strikes wide, at the chain's last
prices; hold to expiry, with a stop when the spread costs (1 + stop%) x the credit to
close. Paper only. Uses the same journal format as the backtest (kind "spread").
"""

from __future__ import annotations

from datetime import date

from stock_agents.sentiment.costs import leg_cost
from stock_agents.sentiment.journal import PaperJournal, _expiry_date


def _leg_price(chain, strike: float, expiry: str, typ: str) -> float | None:
    for st in chain.strikes:
        if st.strike == strike and st.expiry == expiry:
            px = (st.call if typ == "CALL" else st.put).last_price
            return px if px > 0 else None
    return None


def _intrinsic(typ: str, k: float, spot: float) -> float:
    return max(0.0, spot - k) if typ == "CALL" else max(0.0, k - spot)


def update_spreads(journal: PaperJournal, decisions, chains, lots: dict[str, int], now: str, today: date,
                   entry_symbols: set[str] | None, width: int = 4, min_score: float = 0.5,
                   stop_pct: float = 100.0, min_days_to_expiry: int = 7, with_costs: bool = True) -> list[str]:
    from stock_agents.sentiment.backtest import (
        MAX_CREDIT_SHARE, _corporate_action, settlement_cost, spread_close_cost, spread_contract,
    )

    events: list[str] = []
    for sym, pos in list(journal.open.items()):
        if pos.kind != "spread":
            continue
        typ = "PUT" if pos.side == "BULL" else "CALL"
        chain = chains.get(sym)
        exp = _expiry_date(pos.expiry)
        if exp and today >= exp and chain:
            spot = chain.underlying_price
            if _corporate_action(pos, spot):
                events.append(journal.close(sym, pos.last_price if pos.last_price is not None else pos.entry_price,
                                            now, "split/bonus suspected: closed at last mark"))
                continue
            vs, vl = _intrinsic(typ, pos.strike, spot), _intrinsic(typ, pos.long_strike, spot)
            events.append(journal.close(sym, round(vs - vl, 2), now, f"held to expiry (spot {spot:g})",
                                        settlement_cost(vs, vl, pos.lot) if with_costs else 0.0))
            continue
        if not chain:
            continue
        ps, pl = _leg_price(chain, pos.strike, pos.expiry, typ), _leg_price(chain, pos.long_strike, pos.expiry, typ)
        if ps is None or pl is None:
            events.append(f"NOQUOTE {pos.contract}: a leg has no price, kept open")
            continue
        value = round(ps - pl, 2)
        if value >= pos.entry_price * (1 + stop_pct / 100):
            events.append(journal.close(sym, value, now, f"stop: spread at {1 + stop_pct / 100:g}x the credit",
                                        spread_close_cost(ps, pl, pos.lot, with_costs)))
        else:
            pos.last_price, pos.last_marked = value, now
            events.append(f"MARK  {pos.contract} credit {pos.entry_price:g}, now {value:g} "
                          f"({pos.pnl_pct:+.1f}% of risk)")

    for d in decisions:
        if not journal.wants_entry(d, entry_symbols):
            continue
        if abs(d.score) < min_score:
            events.append(f"SKIP  {d.symbol} {d.action.value}: score {d.score:+.2f} below {min_score:g}")
            continue
        chain = chains.get(d.symbol)
        sp = spread_contract(d, chain, width)
        if not sp:
            events.append(f"SKIP  {d.symbol} {d.action.value}: no spread with a sold leg >= Rs 2")
            continue
        typ, short, long_, expiry = sp
        exp = _expiry_date(expiry)
        if exp and (exp - today).days < min_days_to_expiry:
            events.append(f"SKIP  {d.symbol}: nearest expiry {expiry} is under {min_days_to_expiry} days away")
            continue
        ps, pl = _leg_price(chain, short, expiry, typ), _leg_price(chain, long_, expiry, typ)
        if ps is None or pl is None or not 0 < ps - pl <= MAX_CREDIT_SHARE * abs(short - long_):
            events.append(f"SKIP  {d.symbol}: no sensible credit for {short:g}/{long_:g}")
            continue
        lot = lots.get(d.symbol, 1)
        cost = (leg_cost(ps, lot, sell=True) + leg_cost(pl, lot, sell=False)) if with_costs else 0.0
        events.append(journal.open_spread(d, short, long_, expiry, ps - pl, chain.underlying_price, now, lot, cost))
    return events
