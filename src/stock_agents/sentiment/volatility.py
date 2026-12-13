"""Implied volatility from option premiums (Black-Scholes, European approximation).

NSE stock options are European-style and cash settled, so Black-Scholes is a
reasonable fit. Dividends are ignored. GUESS: risk-free rate 6.5%.
"""

from __future__ import annotations

import math
from datetime import date, datetime

from stock_agents.data.models import OptionChain

RISK_FREE = 0.065


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(spot: float, strike: float, t: float, vol: float, call: bool, r: float = RISK_FREE) -> float:
    if t <= 0 or vol <= 0:
        return max(0.0, spot - strike) if call else max(0.0, strike - spot)
    d1 = (math.log(spot / strike) + (r + 0.5 * vol * vol) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return spot * _ncdf(d1) - strike * math.exp(-r * t) * _ncdf(d2)
    return strike * math.exp(-r * t) * _ncdf(-d2) - spot * _ncdf(-d1)


def implied_vol(price: float, spot: float, strike: float, t: float, call: bool) -> float | None:
    """Volatility (annualised, e.g. 0.30 = 30%) that reproduces ``price``; None if impossible."""
    if price <= 0 or spot <= 0 or strike <= 0 or t <= 0:
        return None
    lo, hi = 1e-4, 5.0
    if price < bs_price(spot, strike, t, lo, call) - 1e-6:  # below the zero-volatility value
        return None
    if bs_price(spot, strike, t, hi, call) < price:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if bs_price(spot, strike, t, mid, call) > price:
            hi = mid
        else:
            lo = mid
    return round((lo + hi) / 2, 5)


def _expiry(s: str) -> date | None:
    for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def atm_ivs(chain: OptionChain | None, today: date) -> tuple[float | None, float | None]:
    """(call IV, put IV) at the strike nearest the spot, for the chain's nearest expiry."""
    if not chain or not chain.strikes or chain.underlying_price <= 0:
        return None, None
    exps = {st.expiry: _expiry(st.expiry) for st in chain.strikes}
    exps = {k: v for k, v in exps.items() if v and v >= today}
    if not exps:
        return None, None
    near = min(exps, key=exps.get)
    t = max((exps[near] - today).days, 1) / 365.0
    strikes = [st for st in chain.strikes if st.expiry == near]
    st = min(strikes, key=lambda x: abs(x.strike - chain.underlying_price))
    s = chain.underlying_price
    civ = implied_vol(st.call.last_price, s, st.strike, t, True) if st.call.last_price > 0 else None
    piv = implied_vol(st.put.last_price, s, st.strike, t, False) if st.put.last_price > 0 else None
    return civ, piv


def atm_iv(chain: OptionChain | None, today: date) -> float | None:
    c, p = atm_ivs(chain, today)
    vals = [v for v in (c, p) if v]
    return sum(vals) / len(vals) if vals else None
