"""One agent per stock: combines options sentiment into BUY CALL, BUY PUT or HOLD."""

from __future__ import annotations

from dataclasses import dataclass, field

from stock_agents.data.models import StockSnapshot
from stock_agents.sentiment import signals
from stock_agents.sentiment.models import Action, Decision, MarketContext, NewsItem

# GUESS: starting weights, to be tuned once there is history to backtest against.
DEFAULT_WEIGHTS: dict[str, float] = {
    "opt_build_up": 0.30,  # call/put buying vs writing (premium vs OI change)
    "oi_flow": 0.20,       # fresh put OI vs fresh call OI
    "pcr": 0.15,           # put-call ratio on OI
    "news": 0.20,          # headline tone
    "market": 0.15,        # NIFTY direction (damped when VIX is high)
}


@dataclass
class StockSentimentAgent:
    """Decides BUY CALL / BUY PUT / HOLD for a single stock from options sentiment.

    It only produces a signal with reasons; it does not place orders.
    """

    symbol: str
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    call_threshold: float = 0.25
    put_threshold: float = -0.25
    min_coverage: float = 0.4  # HOLD when less than this share of the weight had data
    invert: frozenset[str] = frozenset()  # experiment: read these signals the opposite way

    def decide(
        self,
        snap: StockSnapshot,
        news: list[NewsItem] | None = None,
        market: MarketContext | None = None,
    ) -> Decision:
        w = self.weights
        candidates = [
            signals.option_build_up(snap, w.get("opt_build_up", 0)),
            signals.option_writing_flow(snap, w.get("oi_flow", 0)),
            signals.put_call_ratio(snap, w.get("pcr", 0)),
            signals.news_sentiment(news or [], w.get("news", 0)),
            signals.market_trend(market, w.get("market", 0)),
        ]
        comps = [c for c in candidates if c is not None and c.weight > 0]
        for c in comps:
            if c.name in self.invert:
                c.score = -c.score
                c.reason += " [read inverted]"
        total_weight = sum(v for v in w.values() if v > 0)
        used = sum(c.weight for c in comps)
        score = sum(c.score * c.weight for c in comps) / used if used else 0.0
        coverage = used / total_weight if total_weight else 0.0

        if coverage < self.min_coverage:
            action = Action.HOLD
        elif score >= self.call_threshold:
            action = Action.BUY_CALL
        elif score <= self.put_threshold:
            action = Action.BUY_PUT
        else:
            action = Action.HOLD
        return Decision(self.symbol, action, score, coverage, comps)
