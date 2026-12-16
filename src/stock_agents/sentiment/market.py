"""NIFTY 50 and India VIX for the market signal, read live from NSE."""

from __future__ import annotations

from stock_agents.sentiment.models import MarketContext


def parse_all_indices(data: dict) -> MarketContext:
    ctx = MarketContext()
    for row in data.get("data") or []:
        name = str(row.get("index") or row.get("indexSymbol") or "").upper()
        if name == "NIFTY 50":
            ctx.index_pct_change = float(row.get("percentChange") or 0)
        elif name == "INDIA VIX":
            ctx.india_vix = float(row.get("last") or 0) or None
    return ctx


def fetch_market_context(source) -> MarketContext | None:
    """Uses the NSE client's session (cookies, throttling). None if the source can't reach NSE."""
    get = getattr(source, "_get", None)
    if get is None:
        return None
    ctx = parse_all_indices(get("/api/allIndices"))
    return ctx if ctx.index_pct_change is not None else None
