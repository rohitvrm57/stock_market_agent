"""Sentiment team: spins up one StockSentimentAgent per stock and collects their calls.

Usually fed the stocks picked by ``options-activity`` (see ``pipeline`` in the CLI).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

from stock_agents.core.agent import Agent, AgentResult, RankedStock
from stock_agents.core.registry import register
from stock_agents.data.base import MarketDataSource
from stock_agents.sentiment.journal import PaperJournal
from stock_agents.sentiment.models import Action, Decision, MarketContext
from stock_agents.sentiment.news import NewsSource, NoNews
from stock_agents.sentiment.stock_agent import DEFAULT_WEIGHTS, StockSentimentAgent


@register("sentiment")
class SentimentTeam(Agent):
    name = "sentiment"
    description = "One agent per stock decides BUY / SELL / HOLD from options, price and news sentiment."

    def __init__(
        self,
        news: NewsSource | None = None,
        market: MarketContext | None = None,
        weights: dict[str, float] | None = None,
        journal: PaperJournal | None = None,
        verbose: bool = False,
    ):
        self.news = news or NoNews()
        self.market = market
        self.journal = journal
        base = dict(weights or DEFAULT_WEIGHTS)
        # Lessons from past paper trades re-weight the inputs.
        self.weights = journal.learned_weights(base) if journal else base
        self.verbose = verbose
        self.decisions: list[Decision] = []
        self.prices: dict[str, float] = {}

    def make_agent(self, symbol: str) -> StockSentimentAgent:
        return StockSentimentAgent(symbol, weights=dict(self.weights))

    def run(self, source: MarketDataSource, symbols: list[str] | None = None) -> AgentResult:
        symbols = symbols or source.fo_symbols()
        self.decisions, self.prices, notes = [], {}, []
        for sym in symbols:
            if self.verbose:
                print(f"[sentiment] {sym}", file=sys.stderr)
            try:
                snap = source.snapshot(sym)
            except Exception as e:
                notes.append(f"{sym}: no market data ({e})")
                continue
            try:
                headlines = self.news.headlines(sym)
            except Exception as e:  # news is optional; decide without it
                headlines = []
                notes.append(f"{sym}: news unavailable ({e})")
            self.decisions.append(self.make_agent(sym).decide(snap, headlines, self.market))
            price = snap.future.last_price if snap.future else (snap.chain.underlying_price if snap.chain else None)
            if price:
                self.prices[sym] = price
            if self.journal and (lesson := self.journal.last_lesson(sym)):
                notes.append(f"Last lesson for {sym}: {lesson}")

        rankings: dict[str, list[RankedStock]] = {a.value.lower(): [] for a in Action}
        for d in self.decisions:
            rankings[d.action.value.lower()].append(RankedStock(
                d.symbol,
                round(d.score, 4),
                {c.name: round(c.score, 4) for c in d.components} | {"coverage": round(d.coverage, 4)},
                "; ".join(c.reason for c in sorted(d.components, key=lambda c: -abs(c.score * c.weight))[:3]),
            ))
        rankings["buy"].sort(key=lambda r: r.score, reverse=True)
        rankings["sell"].sort(key=lambda r: r.score)
        if self.journal:
            changed = {k: v for k, v in self.weights.items() if v != DEFAULT_WEIGHTS.get(k)}
            if changed:
                notes.append("Weights adjusted from past trades: "
                             + ", ".join(f"{k} {DEFAULT_WEIGHTS.get(k, 0):g}->{v:g}" for k, v in changed.items()))
        notes.append("Signals only, not investment advice. No orders are placed.")
        return AgentResult(self.name, datetime.now(timezone.utc), rankings, notes)
