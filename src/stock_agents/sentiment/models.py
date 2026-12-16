"""Data types for the per-stock sentiment agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Action(str, Enum):
    """Options-only calls (paper): buy a call when bullish, buy a put when bearish."""

    BUY_CALL = "BUY CALL"
    BUY_PUT = "BUY PUT"
    HOLD = "HOLD"

    @property
    def key(self) -> str:
        return self.name.lower()


@dataclass
class MarketContext:
    """Broad-market inputs shared by every stock agent."""

    index_pct_change: float | None = None  # NIFTY 50 % change on the day
    india_vix: float | None = None


@dataclass
class NewsItem:
    headline: str
    source: str = ""
    published: str = ""


@dataclass
class SignalComponent:
    """One input's view of the stock. ``score`` is in [-1, 1]; +1 is fully bullish."""

    name: str
    score: float
    weight: float
    reason: str


@dataclass
class Decision:
    symbol: str
    action: Action
    score: float  # weighted average of component scores, in [-1, 1]
    coverage: float  # share of the configured weight that had data, 0..1
    components: list[SignalComponent] = field(default_factory=list)

    def explain(self) -> str:
        lines = [f"{self.symbol}: {self.action.value}  (score {self.score:+.2f}, data coverage {self.coverage:.0%})"]
        for c in sorted(self.components, key=lambda c: -abs(c.score * c.weight)):
            lines.append(f"    {c.name:<12} {c.score:+.2f}  {c.reason}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "action": self.action.value,
            "score": round(self.score, 4),
            "coverage": round(self.coverage, 4),
            "components": [
                {"name": c.name, "score": round(c.score, 4), "weight": c.weight, "reason": c.reason}
                for c in self.components
            ],
        }
