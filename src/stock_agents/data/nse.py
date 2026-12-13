"""NSE India public website JSON endpoints.

No API key is needed, but note the limits:
- These are the endpoints the nseindia.com website itself calls. They are
  unofficial, undocumented, and NSE changes them without notice.
- NSE only serves them to a client that first loads the home page and keeps
  its cookies, and it blocks clients that call too fast. We pause between
  calls (``delay`` seconds). A full scan of ~200 F&O stocks makes ~400-600
  calls, so it takes a few minutes; it is not a one-minute refresh.
- NSE often blocks cloud/datacenter IPs. Run this from a home or office
  connection in India.
- For a reliable every-minute feed, use a broker API (Zerodha Kite, Upstox,
  Fyers, ...) via a separate data source; those need keys in a git-ignored
  .env file.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from stock_agents.data.models import (
    FuturesQuote,
    OptionChain,
    OptionLeg,
    OptionStrike,
    StockSnapshot,
)

BASE = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{BASE}/option-chain",
}


class NSEError(RuntimeError):
    pass


class NSEClient:
    def __init__(self, delay: float = 0.4, timeout: float = 10.0, save_dir: str | None = None):
        self.delay = delay
        self.timeout = timeout
        self.save_dir = Path(save_dir) if save_dir else None
        self._session: requests.Session | None = None
        self._last_call = 0.0

    # -- HTTP ---------------------------------------------------------------
    def _new_session(self) -> requests.Session:
        s = requests.Session()
        s.headers.update(HEADERS)
        # Loading the HTML pages sets the cookies the JSON API checks for.
        for page in ("/", "/option-chain"):
            s.get(BASE + page, timeout=self.timeout)
        return s

    def _get(self, path: str, params: dict[str, str] | None = None) -> Any:
        for attempt in range(3):
            if self._session is None:
                self._session = self._new_session()
            wait = self.delay - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                r = self._session.get(BASE + path, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                err: Exception = e
            else:
                if r.status_code == 200 and r.text.strip():
                    try:
                        return r.json()
                    except ValueError as e:
                        err = e
                elif r.status_code == 404:
                    # Endpoint removed by NSE: retrying will not help.
                    raise NSEError(f"HTTP 404 for {path} (endpoint gone)")
                else:
                    err = NSEError(f"HTTP {r.status_code} for {path}")
            # Cookies expired or we were throttled: start a fresh session.
            self._session = None
            time.sleep(1.5 * (attempt + 1))
        raise NSEError(f"NSE request failed for {path} {params or ''}: {err}")

    # -- MarketDataSource ---------------------------------------------------
    def fo_symbols(self) -> list[str]:
        # /api/master-quote lists every F&O underlying (218 stocks when checked
        # live on 2026-12-14). The older equity-stockIndices endpoint now 404s.
        data = self._get("/api/master-quote")
        if isinstance(data, dict):
            data = data.get("data") or data.get("symbols") or []
        return sorted({str(x.get("symbol") if isinstance(x, dict) else x) for x in data if x})

    def snapshot(self, symbol: str) -> StockSnapshot:
        raw_chain = self._raw_option_chain(symbol)
        # Futures are optional: /api/quote-derivative returned 404 on
        # 2026-12-14, so a missing future must not drop the stock's options data.
        try:
            raw_fut = self._get("/api/quote-derivative", {"symbol": symbol})
        except NSEError:
            raw_fut = {}
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            (self.save_dir / f"{symbol}.json").write_text(
                json.dumps({"option_chain": raw_chain, "derivatives": raw_fut})
            )
        return StockSnapshot(
            symbol=symbol,
            chain=parse_option_chain(symbol, raw_chain),
            future=parse_near_future(symbol, raw_fut),
        )

    def _raw_option_chain(self, symbol: str) -> dict:
        # option-chain-v3 needs an expiry; take the nearest one. Confirmed
        # working live on 2026-12-14 (the old option-chain-equities returns {}).
        info = self._get("/api/option-chain-contract-info", {"symbol": symbol})
        expiries = info.get("expiryDates") or []
        if not expiries:
            raise NSEError(f"No expiries for {symbol}")
        return self._get("/api/option-chain-v3", {"type": "Equity", "symbol": symbol, "expiry": expiries[0]})


# -- Parsing (pure functions, tested offline) --------------------------------

def _leg(d: dict | None) -> OptionLeg:
    d = d or {}
    return OptionLeg(
        open_interest=float(d.get("openInterest") or 0),
        change_in_oi=float(d.get("changeinOpenInterest") or 0),
        volume=float(d.get("totalTradedVolume") or 0),
        last_price=float(d.get("lastPrice") or 0),
    )


def parse_option_chain(symbol: str, raw: dict, nearest_expiry_only: bool = True) -> OptionChain:
    records = raw.get("records") or {}
    rows = records.get("data") or (raw.get("filtered") or {}).get("data") or []
    expiries = records.get("expiryDates") or []
    target = expiries[0] if (nearest_expiry_only and expiries) else None
    strikes = []
    for row in rows:
        expiry = row.get("expiryDate") or row.get("expiryDates") or ""
        if target and expiry and expiry != target:
            continue
        strikes.append(
            OptionStrike(
                strike=float(row.get("strikePrice") or 0),
                expiry=expiry,
                call=_leg(row.get("CE")),
                put=_leg(row.get("PE")),
            )
        )
    return OptionChain(
        symbol=symbol,
        underlying_price=float(records.get("underlyingValue") or 0),
        timestamp=str(records.get("timestamp") or ""),
        strikes=strikes,
    )


def _opt_float(v) -> float | None:
    try:
        return float(v) if v not in (None, "", "-") else None
    except (TypeError, ValueError):
        return None


def parse_near_future(symbol: str, raw: dict) -> FuturesQuote | None:
    futures = []
    for item in raw.get("stocks") or []:
        meta = item.get("metadata") or {}
        if "Futures" not in str(meta.get("instrumentType", "")):
            continue
        trade = (item.get("marketDeptOrderBook") or {}).get("tradeInfo") or {}
        futures.append(
            FuturesQuote(
                symbol=symbol,
                expiry=str(meta.get("expiryDate", "")),
                last_price=float(meta.get("lastPrice") or 0),
                pct_change=float(meta.get("pChange") or 0),
                open_interest=float(trade.get("openInterest") or 0),
                change_in_oi=float(trade.get("changeinOpenInterest") or 0),
                volume=float(meta.get("numberOfContractsTraded") or 0),
                open=_opt_float(meta.get("openPrice")),
                high=_opt_float(meta.get("highPrice")),
                low=_opt_float(meta.get("lowPrice")),
                prev_close=_opt_float(meta.get("prevClose")),
            )
        )
    if not futures:
        return None
    # NSE lists contracts nearest-expiry first.
    return futures[0]
