"""Offline data source: replays raw NSE JSON saved with ``--save-raw``.

Expects a directory of ``<SYMBOL>.json`` files, each holding
``{"option_chain": <NSE option chain JSON>, "derivatives": <quote-derivative JSON>}``.
"""

from __future__ import annotations

import json
from pathlib import Path

from stock_agents.data.models import StockSnapshot
from stock_agents.data.nse import parse_near_future, parse_option_chain


class FixtureSource:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        if not self.dir.is_dir():
            raise FileNotFoundError(f"No snapshot directory at {self.dir}")

    def fo_symbols(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.json"))

    def snapshot(self, symbol: str) -> StockSnapshot:
        raw = json.loads((self.dir / f"{symbol}.json").read_text())
        return StockSnapshot(
            symbol=symbol,
            chain=parse_option_chain(symbol, raw.get("option_chain") or {}),
            future=parse_near_future(symbol, raw.get("derivatives") or {}),
        )
