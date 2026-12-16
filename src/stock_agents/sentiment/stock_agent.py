"""One agent per stock: combines options sentiment into BUY CALL, BUY PUT or HOLD."""

from __future__ import annotations

from dataclasses import dataclass, field

from stock_agents.data.models import StockSnapshot
from stock_agents.sentiment import signals
from stock_agents.sentiment.models import Action, Decision, MarketContext, NewsItem

# GUESS: starting weights, to be tuned once there is history to backtest against.
DEFAULT_WEIGHTS: dict[str, float] = {
    "levels": 0.35,        # chart markers: S/R, pivots, trendlines, fib, max-OI strikes, order blocks
    "opt_build_up": 0.20,  # call/put buying vs writing (premium vs OI change)
    "oi_flow": 0.10,       # fresh put OI vs fresh call OI
    "pcr": 0.10,           # put-call ratio on OI
    "trend": 0.25,         # the stock's own 5/20-day price trend (best signal in backtests)
    "iv_skew": 0.0,        # ATM put vs call IV: OFF, it was the worst signal in both backtest periods
    "news": 0.20,          # headline tone
    "market": 0.15,        # NIFTY direction (damped when VIX is high)
}
MAX_IV_RANK = 0.8  # GUESS: don't buy options when IV is in the top 20% of its 20-day range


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
    max_iv_rank: float | None = MAX_IV_RANK

    def decide(
        self,
        snap: StockSnapshot,
        news: list[NewsItem] | None = None,
        market: MarketContext | None = None,
        history=None,  # stock_agents.sentiment.history.History, for trend and IV rank
        today=None,
    ) -> Decision:
        from datetime import date as _date

        today = today or _date.today()
        w = self.weights
        candidates = [
            # A trader marks the chart first: support/resistance, trendlines, order blocks.
            signals.chart_levels(history.bars(self.symbol, today, 60) if history else [], snap.chain,
                                 w.get("levels", 0)),
            signals.option_build_up(snap, w.get("opt_build_up", 0)),
            signals.option_writing_flow(snap, w.get("oi_flow", 0)),
            signals.put_call_ratio(snap, w.get("pcr", 0)),
            signals.news_sentiment(news or [], w.get("news", 0)),
            signals.market_trend(market, w.get("market", 0)),
            signals.price_trend(history.closes(self.symbol, today, 20) if history else [], w.get("trend", 0)),
            signals.iv_skew(snap, today, w.get("iv_skew", 0)),
        ]
        comps = [c for c in candidates if c is not None and c.weight > 0]
        for c in comps:
            if c.name in self.invert:
                c.score = -c.score
                c.reason += " [read inverted]"
        # Chart inputs need enough past sessions (none with --no-history, few in the first weeks
        # of a backtest). Too little history is not missing data, so don't count them against coverage.
        needs_history = {c for c in ("levels", "trend") if not any(x.name == c for x in comps)}
        total_weight = sum(v for k, v in w.items() if v > 0 and k not in needs_history)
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
        if action is not Action.HOLD and self.max_iv_rank is not None and history is not None:
            rank = signals.iv_rank(history.ivs(self.symbol, today, 20))
            if rank is not None and rank > self.max_iv_rank:
                comps.append(signals.SignalComponent(
                    "iv_filter", 0.0, 0.0,
                    f"IV rank {rank:.0%} of 20-day range: options expensive, {action.value} skipped"))
                action = Action.HOLD
        return Decision(self.symbol, action, score, coverage, comps)
