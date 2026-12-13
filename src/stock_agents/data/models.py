"""Plain data models, independent of where the data came from."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OptionLeg:
    open_interest: float = 0.0
    change_in_oi: float = 0.0
    volume: float = 0.0
    last_price: float = 0.0
    change: float = 0.0  # premium change on the day, in rupees


@dataclass
class OptionStrike:
    strike: float
    expiry: str
    call: OptionLeg = field(default_factory=OptionLeg)
    put: OptionLeg = field(default_factory=OptionLeg)


@dataclass
class OptionChain:
    symbol: str
    underlying_price: float
    timestamp: str
    strikes: list[OptionStrike] = field(default_factory=list)


@dataclass
class FuturesQuote:
    """Near-month stock future."""

    symbol: str
    expiry: str
    last_price: float
    pct_change: float
    open_interest: float
    change_in_oi: float
    volume: float = 0.0
    # Today's candle (optional; None when the source does not give it)
    open: float | None = None
    high: float | None = None
    low: float | None = None
    prev_close: float | None = None


@dataclass
class StockSnapshot:
    symbol: str
    chain: OptionChain | None = None
    future: FuturesQuote | None = None
