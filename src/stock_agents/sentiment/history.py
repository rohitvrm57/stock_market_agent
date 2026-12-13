"""Per-stock daily history (underlying close and ATM implied volatility).

Built from NSE's daily F&O bhavcopy files, so the same history is available to
the live daily run (last N completed sessions) and to the backtest (rolling
forward day by day, never past the day being decided).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

from stock_agents.data.models import OptionChain
from stock_agents.sentiment.volatility import atm_iv


class History:
    def __init__(self) -> None:
        self._close: dict[str, dict[date, float]] = defaultdict(dict)
        self._iv: dict[str, dict[date, float]] = defaultdict(dict)

    def add_day(self, d: date, spots: dict[str, float], chains: dict[str, OptionChain]) -> None:
        for sym, px in spots.items():
            if px:
                self._close[sym][d] = px
        for sym, ch in chains.items():
            iv = atm_iv(ch, d)
            if iv:
                self._iv[sym][d] = iv

    def add_close(self, sym: str, d: date, px: float) -> None:
        self._close[sym][d] = px

    def add_iv(self, sym: str, d: date, iv: float) -> None:
        self._iv[sym][d] = iv

    def closes(self, sym: str, upto: date, n: int) -> list[float]:
        """Last ``n`` closes on or before ``upto``, oldest first."""
        return [v for k, v in sorted(self._close[sym].items()) if k <= upto][-n:]

    def ivs(self, sym: str, upto: date, n: int) -> list[float]:
        return [v for k, v in sorted(self._iv[sym].items()) if k <= upto][-n:]

    def days(self) -> int:
        return len({d for series in self._close.values() for d in series})


def history_from_archive(archive, upto: date, calendar_days: int = 40, min_days_to_expiry: int = 7,
                         verbose: bool = False) -> History:
    """History from the daily bhavcopy files of the sessions before ``upto`` (not including it)."""
    import sys
    from datetime import timedelta

    from stock_agents.data.bhavcopy import parse_option_bhavcopy, underlying_closes

    h = History()
    d = upto - timedelta(days=calendar_days)
    while d < upto:
        if d.weekday() < 5:
            try:
                text = archive.fo(d)
            except Exception as e:  # history is optional; trend/IV rank just get less data
                if verbose:
                    print(f"history: {d} unavailable ({e})", file=sys.stderr)
                text = None
            if text:
                h.add_day(d, underlying_closes(text), parse_option_bhavcopy(text, d, min_days_to_expiry))
        d += timedelta(days=1)
    return h
