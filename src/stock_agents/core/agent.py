"""Base types shared by every agent.

Each agent takes market snapshots from a data source and returns an
AgentResult. Later agents (order blocks, liquidity, etc.) plug in the same
way, so an orchestrator can run them all every minute and combine results.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from stock_agents.data.base import MarketDataSource


@dataclass
class RankedStock:
    symbol: str
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    reason: str = ""


@dataclass
class AgentResult:
    agent: str
    generated_at: datetime
    rankings: dict[str, list[RankedStock]]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "generated_at": self.generated_at.isoformat(),
            "rankings": {
                name: [
                    {"symbol": r.symbol, "score": r.score, "metrics": r.metrics, "reason": r.reason}
                    for r in rows
                ]
                for name, rows in self.rankings.items()
            },
            "notes": self.notes,
        }


class Agent(ABC):
    name: str = "agent"
    description: str = ""

    @abstractmethod
    def run(self, source: MarketDataSource, symbols: list[str] | None = None) -> AgentResult:
        ...
