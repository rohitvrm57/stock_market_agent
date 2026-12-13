"""Options-only sentiment signals. Each returns a SignalComponent with a score
in [-1, 1] (+1 fully bullish), or None when its input data is missing.

Everything here reads the stock's option chain (nearest expiry); no futures data.
The thresholds are common F&O rules of thumb, not tuned or backtested.
"""

from __future__ import annotations

import math

from stock_agents.data.models import StockSnapshot
from stock_agents.sentiment.models import MarketContext, NewsItem, SignalComponent
from stock_agents.sentiment.news import headline_score


def _clamp(x: float) -> float:
    return max(-1.0, min(1.0, x))


def option_totals(snap: StockSnapshot) -> dict[str, float] | None:
    if not snap.chain or not snap.chain.strikes:
        return None
    s = snap.chain.strikes
    return {
        "put_oi": sum(x.put.open_interest for x in s),
        "call_oi": sum(x.call.open_interest for x in s),
        "put_oi_change": sum(x.put.change_in_oi for x in s),
        "call_oi_change": sum(x.call.change_in_oi for x in s),
    }


def option_build_up(snap: StockSnapshot, weight: float) -> SignalComponent | None:
    """Who added fresh OI today, read from premium change vs OI change per leg.

    call premium up   + OI up = call buying  (bullish)
    call premium down + OI up = call writing (bearish)
    put premium up    + OI up = put buying   (bearish)
    put premium down  + OI up = put writing  (bullish)
    Each leg counts in proportion to the fresh OI it added.
    """
    if not snap.chain or not snap.chain.strikes:
        return None
    flows = {"call buying": 0.0, "call writing": 0.0, "put buying": 0.0, "put writing": 0.0}
    for st in snap.chain.strikes:
        for kind, leg in (("call", st.call), ("put", st.put)):
            chg = getattr(leg, "change", 0.0) or 0.0
            if leg.change_in_oi <= 0 or chg == 0:
                continue
            flows[f"{kind} {'buying' if chg > 0 else 'writing'}"] += leg.change_in_oi
    total = sum(flows.values())
    if total == 0:
        return None
    bull = flows["call buying"] + flows["put writing"]
    bear = flows["call writing"] + flows["put buying"]
    score = _clamp((bull - bear) / total)
    top = max(flows, key=flows.get)
    return SignalComponent(
        "opt_build_up", score, weight,
        f"mostly {top} ({flows[top] / total:.0%} of fresh OI); bullish {bull:,.0f} vs bearish {bear:,.0f}",
    )


def put_call_ratio(snap: StockSnapshot, weight: float) -> SignalComponent | None:
    """PCR on open interest. High PCR means put writers are supporting the stock.

    PCR 1.0 is neutral; each 0.5 away from 1 is a full-strength read.
    Above 1.8 is treated as crowded (overbought), so the bullish read is cut in half.
    """
    t = option_totals(snap)
    if not t or not t["call_oi"]:
        return None
    pcr = t["put_oi"] / t["call_oi"]
    score = _clamp((pcr - 1.0) / 0.5)
    note = ""
    if pcr > 1.8:
        score *= 0.5
        note = ", crowded"
    return SignalComponent("pcr", score, weight, f"PCR {pcr:.2f}{note}")


def option_writing_flow(snap: StockSnapshot, weight: float) -> SignalComponent | None:
    """Fresh put OI vs fresh call OI today.

    More put OI added than call OI means sellers expect support below (bullish);
    more call OI added means they expect resistance above (bearish).
    """
    t = option_totals(snap)
    if not t:
        return None
    put_chg, call_chg = t["put_oi_change"], t["call_oi_change"]
    total = abs(put_chg) + abs(call_chg)
    if total == 0:
        return None
    score = _clamp((put_chg - call_chg) / total)
    return SignalComponent("oi_flow", score, weight, f"put OI {put_chg:+,.0f} vs call OI {call_chg:+,.0f}")


def news_sentiment(news: list[NewsItem], weight: float) -> SignalComponent | None:
    scored = [(n, headline_score(n.headline)) for n in news]
    scored = [(n, s) for n, s in scored if s != 0]
    if not scored:
        return None
    score = _clamp(sum(s for _, s in scored) / len(scored))
    top = max(scored, key=lambda x: abs(x[1]))[0].headline
    return SignalComponent(
        "news", score, weight, f"{len(scored)} of {len(news)} headlines with a tone; e.g. \"{top[:70]}\""
    )


def market_trend(ctx: MarketContext | None, weight: float) -> SignalComponent | None:
    if ctx is None or ctx.index_pct_change is None:
        return None
    score = math.tanh(ctx.index_pct_change / 1.0)
    reason = f"NIFTY {ctx.index_pct_change:+.2f}%"
    if ctx.india_vix is not None:
        reason += f", VIX {ctx.india_vix:.2f}"
        if ctx.india_vix > 20:
            score *= 0.5
            reason += " (high, read damped)"
    return SignalComponent("market", score, weight, reason)


def price_trend(closes: list[float], weight: float) -> SignalComponent | None:
    """Stock's own trend from daily closes: 5-day vs 20-day average, plus the 20-day return.

    GUESS: a 2% gap between the averages, or a 6% 20-day move, is a full-strength read.
    """
    if len(closes) < 20:
        return None
    sma5, sma20 = sum(closes[-5:]) / 5, sum(closes[-20:]) / 20
    gap = (sma5 / sma20 - 1) * 100
    ret20 = (closes[-1] / closes[-20] - 1) * 100
    score = _clamp(0.6 * math.tanh(gap / 2.0) + 0.4 * math.tanh(ret20 / 6.0))
    label = "uptrend" if score > 0.1 else "downtrend" if score < -0.1 else "no clear trend"
    return SignalComponent("trend", score, weight, f"{label}: 5d avg {gap:+.1f}% vs 20d, 20d return {ret20:+.1f}%")


def chart_levels(bars, chain, weight: float) -> SignalComponent | None:
    """Where price sits against the levels a trader marks (see ``levels.py``)."""
    from stock_agents.sentiment.levels import mark_chart, read_markers

    m = mark_chart(bars or [], chain)
    if m is None:
        return None
    score, reason = read_markers(m)
    return SignalComponent("levels", score, weight, reason)


def iv_skew(snap: StockSnapshot, today, weight: float) -> SignalComponent | None:
    """ATM put IV vs call IV. Puts priced richer than calls = traders paying up for
    protection (bearish); calls richer = demand for upside (bullish).

    GUESS: a 5-point IV gap is a full-strength read.
    """
    from stock_agents.sentiment.volatility import atm_ivs

    civ, piv = atm_ivs(snap.chain, today)
    if not civ or not piv:
        return None
    gap = (piv - civ) * 100  # vol points
    score = _clamp(-gap / 5.0)
    return SignalComponent("iv_skew", score, weight, f"ATM IV call {civ:.0%} vs put {piv:.0%} ({gap:+.1f} pts put-call)")


def iv_rank(ivs: list[float]) -> float | None:
    """Where today's IV sits in its recent range: 0 = cheapest, 1 = most expensive."""
    if len(ivs) < 10:
        return None
    lo, hi = min(ivs), max(ivs)
    return 0.5 if hi == lo else (ivs[-1] - lo) / (hi - lo)
