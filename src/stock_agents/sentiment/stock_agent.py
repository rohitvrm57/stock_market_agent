"""One agent per stock: combines sentiment signals into BUY, SELL or HOLD."""

from __future__ import annotations

from dataclasses import dataclass, field

from stock_agents.data.models import StockSnapshot
from stock_agents.sentiment import signals
from stock_agents.sentiment.models import Action, Decision, MarketContext, NewsItem

# GUESS: starting weights, to be tuned once there is history to backtest against.
DEFAULT_WEIGHTS: dict[str, float] = {
    "build_up": 0.25,  # futures price vs OI
    "candle": 0.20,    # today's candle pattern
    "oi_flow": 0.15,   # fresh put writing vs call writing
    "pcr": 0.10,       # put-call ratio on OI
    "news": 0.20,      # headline tone
    "market": 0.10,    # NIFTY direction
}


@dataclass
class StockSentimentAgent:
    """Decides BUY / SELL / HOLD for a single stock from market sentiment.

    It only produces a signal with reasons; it does not place orders.
    """

    symbol: str
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    buy_threshold: float = 0.25
    sell_threshold: float = -0.25
    min_coverage: float = 0.4  # HOLD when less than this share of the weight had data

    def decide(
        self,
        snap: StockSnapshot,
        news: list[NewsItem] | None = None,
        market: MarketContext | None = None,
    ) -> Decision:
        w = self.weights
        candidates = [
            signals.futures_build_up(snap, w.get("build_up", 0)),
            signals.candle_pattern(snap, w.get("candle", 0)),
            signals.option_writing_flow(snap, w.get("oi_flow", 0)),
            signals.put_call_ratio(snap, w.get("pcr", 0)),
            signals.news_sentiment(news or [], w.get("news", 0)),
            signals.market_trend(market, w.get("market", 0)),
        ]
        comps = [c for c in candidates if c is not None and c.weight > 0]
        total_weight = sum(v for v in w.values() if v > 0)
        used = sum(c.weight for c in comps)
        score = sum(c.score * c.weight for c in comps) / used if used else 0.0
        coverage = used / total_weight if total_weight else 0.0

        if coverage < self.min_coverage:
            action = Action.HOLD
        elif score >= self.buy_threshold:
            action = Action.BUY
        elif score <= self.sell_threshold:
            action = Action.SELL
        else:
            action = Action.HOLD
        return Decision(self.symbol, action, score, coverage, comps)
