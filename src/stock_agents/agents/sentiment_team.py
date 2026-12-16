"""Sentiment team: spins up one StockSentimentAgent per stock and collects their calls.

Usually fed the stocks picked by ``options-activity`` (see ``pipeline`` in the CLI).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

from stock_agents.core.agent import Agent, AgentResult, RankedStock
from stock_agents.core.registry import register
from stock_agents.data.base import MarketDataSource
from stock_agents.data.models import OptionChain
from stock_agents.sentiment.journal import PaperJournal
from stock_agents.sentiment.models import Action, Decision, MarketContext
from stock_agents.sentiment.news import NewsSource, NoNews
from stock_agents.sentiment.stock_agent import DEFAULT_WEIGHTS, StockSentimentAgent


@register("sentiment")
class SentimentTeam(Agent):
    name = "sentiment"
    description = "One agent per stock decides BUY CALL / BUY PUT / HOLD from options sentiment and news."

    def __init__(
        self,
        news: NewsSource | None = None,
        market: MarketContext | None = None,
        weights: dict[str, float] | None = None,
        journal: PaperJournal | None = None,
        verbose: bool = False,
        invert: frozenset[str] = frozenset(),
        history=None,  # stock_agents.sentiment.history.History
        today=None,
        iv_filter: bool = True,
    ):
        self.iv_filter = iv_filter
        from datetime import date

        self.invert = frozenset(invert)
        self.history = history
        self.today = today or date.today()
        self.news = news or NoNews()
        self.market = market
        self.journal = journal
        base = dict(weights or DEFAULT_WEIGHTS)
        # Lessons from past paper trades re-weight the inputs.
        self.weights = journal.learned_weights(base) if journal else base
        self.verbose = verbose
        self.decisions: list[Decision] = []
        self.chains: dict[str, OptionChain] = {}  # used by the journal to price option trades

    def make_agent(self, symbol: str) -> StockSentimentAgent:
        agent = StockSentimentAgent(symbol, weights=dict(self.weights), invert=self.invert)
        if not self.iv_filter:
            agent.max_iv_rank = None
        return agent

    def run(self, source: MarketDataSource, symbols: list[str] | None = None) -> AgentResult:
        symbols = symbols or source.fo_symbols()
        self.decisions, self.chains, notes = [], {}, []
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
            if self.history is not None and snap.chain:
                # Today's live close and IV join the stored history before deciding.
                from stock_agents.sentiment.volatility import atm_iv

                self.history.add_close(sym, self.today, snap.chain.underlying_price)
                iv = atm_iv(snap.chain, self.today)
                if iv:
                    self.history.add_iv(sym, self.today, iv)
            self.decisions.append(self.make_agent(sym).decide(
                snap, headlines, self.market, history=self.history, today=self.today))
            if snap.chain:
                self.chains[sym] = snap.chain
            if self.journal and (lesson := self.journal.last_lesson(sym)):
                notes.append(f"Last lesson for {sym}: {lesson}")

        rankings: dict[str, list[RankedStock]] = {a.key: [] for a in Action}
        for d in self.decisions:
            rankings[d.action.key].append(RankedStock(
                d.symbol,
                round(d.score, 4),
                {c.name: round(c.score, 4) for c in d.components} | {"coverage": round(d.coverage, 4)},
                "; ".join(c.reason for c in sorted(d.components, key=lambda c: -abs(c.score * c.weight))[:3]),
            ))
        rankings["buy_call"].sort(key=lambda r: r.score, reverse=True)
        rankings["buy_put"].sort(key=lambda r: r.score)
        if self.journal:
            changed = {k: v for k, v in self.weights.items() if v != DEFAULT_WEIGHTS.get(k)}
            if changed:
                notes.append("Weights adjusted from past trades: "
                             + ", ".join(f"{k} {DEFAULT_WEIGHTS.get(k, 0):g}->{v:g}" for k, v in changed.items()))
        notes.append("Paper signals only, not investment advice. No orders are placed.")
        return AgentResult(self.name, datetime.now(timezone.utc), rankings, notes)
