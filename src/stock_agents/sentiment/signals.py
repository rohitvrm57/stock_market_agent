"""Sentiment signals. Each returns a SignalComponent with a score in [-1, 1], or
None when its input data is missing.

The thresholds are common F&O rules of thumb, not tuned or backtested.
"""

from __future__ import annotations

import math

from stock_agents.data.models import StockSnapshot
from stock_agents.sentiment.models import MarketContext, NewsItem, SignalComponent
from stock_agents.sentiment.news import headline_score


def _clamp(x: float) -> float:
    return max(-1.0, min(1.0, x))


# Kept here rather than imported from agents.options_activity, which would make
# stock_agents.agents and stock_agents.sentiment import each other.
def option_metrics(snap: StockSnapshot) -> dict[str, float] | None:
    if not snap.chain or not snap.chain.strikes:
        return None
    s = snap.chain.strikes
    return {
        "put_oi": sum(x.put.open_interest for x in s),
        "call_oi": sum(x.call.open_interest for x in s),
        "put_oi_change": sum(x.put.change_in_oi for x in s),
        "call_oi_change": sum(x.call.change_in_oi for x in s),
    }


def futures_metrics(snap: StockSnapshot) -> dict[str, float] | None:
    f = snap.future
    if not f:
        return None
    prev_oi = f.open_interest - f.change_in_oi
    return {
        "fut_pct_change": f.pct_change,
        "fut_oi_pct_change": 100 * f.change_in_oi / prev_oi if prev_oi > 0 else 0.0,
    }


def futures_build_up(snap: StockSnapshot, weight: float) -> SignalComponent | None:
    """Price change vs open interest change in the near-month future.

    price up + OI up   = long build-up    (bullish)
    price down + OI up = short build-up   (bearish)
    price up + OI down = short covering   (mildly bullish, shorts exiting)
    price down + OI down = long unwinding (mildly bearish, longs exiting)
    """
    fm = futures_metrics(snap)
    if not fm:
        return None
    pct, oi_pct = fm["fut_pct_change"], fm["fut_oi_pct_change"]
    strength = math.tanh(abs(pct) / 2.0)  # a 2% move is ~0.76 of full strength
    if pct == 0:
        return SignalComponent("build_up", 0.0, weight, "futures flat on the day")
    if oi_pct > 0:
        label = "long build-up" if pct > 0 else "short build-up"
        score = strength * (1.0 if pct > 0 else -1.0)
    else:
        label = "short covering" if pct > 0 else "long unwinding"
        score = 0.5 * strength * (1.0 if pct > 0 else -1.0)
    return SignalComponent("build_up", score, weight, f"{label}: fut {pct:+.2f}%, OI {oi_pct:+.1f}%")


def put_call_ratio(snap: StockSnapshot, weight: float) -> SignalComponent | None:
    """PCR on open interest. High PCR means put writers are supporting the stock.

    PCR 1.0 is neutral; each 0.5 away from 1 is a full-strength read.
    Above 1.8 is treated as crowded (overbought), so the bullish read is cut in half.
    """
    om = option_metrics(snap)
    if not om or not om["call_oi"]:
        return None
    pcr = om["put_oi"] / om["call_oi"]
    score = _clamp((pcr - 1.0) / 0.5)
    note = ""
    if pcr > 1.8:
        score *= 0.5
        note = ", crowded"
    return SignalComponent("pcr", score, weight, f"PCR {pcr:.2f}{note}")


def option_writing_flow(snap: StockSnapshot, weight: float) -> SignalComponent | None:
    """Fresh put OI vs fresh call OI today.

    More put writing than call writing means sellers expect support below (bullish);
    more call writing means they expect resistance above (bearish).
    """
    om = option_metrics(snap)
    if not om:
        return None
    put_chg, call_chg = om["put_oi_change"], om["call_oi_change"]
    total = abs(put_chg) + abs(call_chg)
    if total == 0:
        return None
    score = _clamp((put_chg - call_chg) / total)
    return SignalComponent(
        "oi_flow", score, weight, f"put OI {put_chg:+,.0f} vs call OI {call_chg:+,.0f}"
    )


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
    if ctx.india_vix is not None and ctx.india_vix > 20:
        score *= 0.5
        reason += f", VIX {ctx.india_vix:.1f} (high, read damped)"
    return SignalComponent("market", score, weight, reason)
