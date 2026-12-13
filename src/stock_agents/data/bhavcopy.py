"""Futures data from NSE's end-of-day F&O bhavcopy (free, no API key).

NSE removed the live ``/api/quote-derivative`` endpoint, so the near-month
future (price, % change, OI, change in OI, contracts traded, OHLC) now comes
from the daily bhavcopy file. It is published after market close (usually
by 6-7 PM IST), so this is a once-a-day source, not intraday.

The parser accepts both the UDiFF format (2024 onwards, columns such as
``TckrSymb``, ``FinInstrmTp``=STF, ``OpnIntrst``) and the older format
(``SYMBOL``, ``INSTRUMENT``=FUTSTK, ``OPEN_INT``).
"""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from stock_agents.data.base import MarketDataSource
from stock_agents.data.models import FuturesQuote, StockSnapshot

ARCHIVE = "https://nsearchives.nseindia.com"
UDIFF_URL = ARCHIVE + "/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
OLD_URL = ARCHIVE + "/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}
IST = timezone(timedelta(hours=5, minutes=30))

# Column aliases: UDiFF name first, then the old bhavcopy name.
COLS = {
    "symbol": ("TckrSymb", "SYMBOL"),
    "instrument": ("FinInstrmTp", "INSTRUMENT"),
    "expiry": ("XpryDt", "EXPIRY_DT"),
    "open": ("OpnPric", "OPEN"),
    "high": ("HghPric", "HIGH"),
    "low": ("LwPric", "LOW"),
    "close": ("ClsPric", "CLOSE"),
    "last": ("LastPric", "CLOSE"),
    "prev_close": ("PrvsClsgPric",),
    "oi": ("OpnIntrst", "OPEN_INT"),
    "oi_change": ("ChngInOpnIntrst", "CHG_IN_OI"),
    "volume": ("TtlTradgVol", "CONTRACTS"),
}
STOCK_FUTURES = {"STF", "FUTSTK"}


def _get(row: dict, key: str) -> str | None:
    for name in COLS[key]:
        if name in row and str(row[name]).strip() not in ("", "-"):
            return str(row[name]).strip()
    return None


def _num(row: dict, key: str) -> float | None:
    v = _get(row, key)
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def _expiry_key(s: str) -> date:
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return date.max


def parse_bhavcopy(text: str) -> dict[str, FuturesQuote]:
    """Near-month stock future per symbol from bhavcopy CSV text."""
    rows = csv.DictReader(io.StringIO(text))
    rows.fieldnames = [f.strip() for f in rows.fieldnames or []]
    best: dict[str, tuple[date, dict]] = {}
    for row in rows:
        if (_get(row, "instrument") or "").upper() not in STOCK_FUTURES:
            continue
        sym, exp = _get(row, "symbol"), _get(row, "expiry")
        if not sym or not exp:
            continue
        key = _expiry_key(exp)
        if sym not in best or key < best[sym][0]:
            best[sym] = (key, row)

    out: dict[str, FuturesQuote] = {}
    for sym, (_, row) in best.items():
        close = _num(row, "close") or _num(row, "last") or 0.0
        prev = _num(row, "prev_close")
        oi, d_oi = _num(row, "oi") or 0.0, _num(row, "oi_change") or 0.0
        out[sym] = FuturesQuote(
            symbol=sym,
            expiry=_get(row, "expiry") or "",
            last_price=close,
            pct_change=round((close - prev) / prev * 100, 4) if prev else 0.0,
            open_interest=oi,
            change_in_oi=d_oi,
            volume=_num(row, "volume") or 0.0,
            open=_num(row, "open"),
            high=_num(row, "high"),
            low=_num(row, "low"),
            prev_close=prev,
        )
    return out


def _read_zip_or_csv(content: bytes) -> str:
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            return z.read(name).decode("utf-8", errors="replace")
    return content.decode("utf-8", errors="replace")


class BhavcopyFutures:
    """Downloads the latest available F&O bhavcopy (walking back over holidays)."""

    def __init__(self, cache_dir: str | Path | None = None, timeout: float = 20.0, max_days_back: int = 7,
                 on_date: date | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.max_days_back = max_days_back
        self.on_date = on_date
        self.trade_date: date | None = None
        self._quotes: dict[str, FuturesQuote] | None = None

    def _download(self, d: date) -> str | None:
        if self.cache_dir:
            cached = self.cache_dir / f"fo_bhav_{d:%Y%m%d}.csv"
            if cached.exists():
                return cached.read_text()
        urls = [UDIFF_URL.format(d=d), OLD_URL.format(d=d, mon=d.strftime("%b").upper())]
        for url in urls:
            try:
                r = requests.get(url, headers=HEADERS, timeout=self.timeout)
            except requests.RequestException:
                continue
            if r.status_code == 200 and r.content:
                text = _read_zip_or_csv(r.content)
                if self.cache_dir:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    (self.cache_dir / f"fo_bhav_{d:%Y%m%d}.csv").write_text(text)
                return text
        return None

    def quotes(self) -> dict[str, FuturesQuote]:
        if self._quotes is None:
            start = self.on_date or datetime.now(IST).date()
            for back in range(self.max_days_back + 1):
                d = start - timedelta(days=back)
                if d.weekday() >= 5:
                    continue
                text = self._download(d)
                if text:
                    self._quotes, self.trade_date = parse_bhavcopy(text), d
                    break
            else:
                raise RuntimeError(f"No NSE F&O bhavcopy found in the {self.max_days_back} days before {start}")
        return self._quotes

    def future(self, symbol: str) -> FuturesQuote | None:
        return self.quotes().get(symbol)


class WithBhavcopyFutures:
    """Wraps a MarketDataSource and fills ``snapshot.future`` from the bhavcopy."""

    def __init__(self, inner: MarketDataSource, futures: BhavcopyFutures):
        self.inner = inner
        self.futures = futures

    def fo_symbols(self) -> list[str]:
        return self.inner.fo_symbols()

    def snapshot(self, symbol: str) -> StockSnapshot:
        snap = self.inner.snapshot(symbol)
        fut = self.futures.future(symbol)
        if fut is not None:
            snap.future = fut
        return snap
