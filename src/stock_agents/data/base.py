"""Interface every market data source implements."""

from __future__ import annotations

from typing import Protocol

from stock_agents.data.models import StockSnapshot


class MarketDataSource(Protocol):
    def fo_symbols(self) -> list[str]:
        """All stocks in the F&O segment."""
        ...

    def snapshot(self, symbol: str) -> StockSnapshot:
        """Option chain plus near-month future for one stock."""
        ...
