"""Historical option chains from NSE's end-of-day F&O bhavcopy (free, no API key).

The live option chain has no history, so backtests rebuild each day's chain
from that day's bhavcopy: per strike close premium, OI, change in OI, contracts
traded and the underlying's close. Premium change = close - previous close.

Expects the UDiFF format NSE has published since mid-2024
(``BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip``). Column names are read by
header, so extra or reordered columns are fine.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import requests

from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike, StockSnapshot

ARCHIVE = "https://nsearchives.nseindia.com"
FO_URL = ARCHIVE + "/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
CM_URL = ARCHIVE + "/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
INDEX_URL = ARCHIVE + "/content/indices/ind_close_all_{d:%d%m%Y}.csv"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}
STOCK_OPTIONS = {"STO", "OPTSTK"}


def _f(row: dict, *names: str) -> float:
    for n in names:
        v = str(row.get(n, "") or "").strip()
        if v and v != "-":
            try:
                return float(v)
            except ValueError:
                pass
    return 0.0


def _s(row: dict, *names: str) -> str:
    for n in names:
        v = str(row.get(n, "") or "").strip()
        if v:
            return v
    return ""


def _date(s: str) -> date | None:
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def parse_option_bhavcopy(text: str, trade_date: date, min_days_to_expiry: int = 1) -> dict[str, OptionChain]:
    """Option chain per stock for the nearest expiry at least ``min_days_to_expiry`` calendar
    days after ``trade_date`` (so near expiry the chain has already rolled to next month)."""
    reader = csv.DictReader(io.StringIO(text))
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    by_sym: dict[str, list[dict]] = defaultdict(list)
    for row in reader:
        if _s(row, "FinInstrmTp", "INSTRUMENT").upper() in STOCK_OPTIONS:
            by_sym[_s(row, "TckrSymb", "SYMBOL")].append(row)

    chains: dict[str, OptionChain] = {}
    for sym, rows in by_sym.items():
        expiries = {}
        for r in rows:
            e = _s(r, "XpryDt", "EXPIRY_DT")
            d = _date(e)
            if d and (d - trade_date).days >= min_days_to_expiry:
                expiries[e] = d
        if not expiries:
            continue
        near = min(expiries, key=expiries.get)
        strikes: dict[float, OptionStrike] = {}
        underlying = 0.0
        for r in rows:
            if _s(r, "XpryDt", "EXPIRY_DT") != near:
                continue
            k = _f(r, "StrkPric", "STRIKE_PR")
            close = _f(r, "ClsPric", "CLOSE")
            prev = _f(r, "PrvsClsgPric")
            leg = OptionLeg(
                open_interest=_f(r, "OpnIntrst", "OPEN_INT"),
                change_in_oi=_f(r, "ChngInOpnIntrst", "CHG_IN_OI"),
                volume=_f(r, "TtlTradgVol", "CONTRACTS"),
                last_price=close,
                change=round(close - prev, 4) if prev else 0.0,
            )
            st = strikes.setdefault(k, OptionStrike(strike=k, expiry=_display_expiry(near)))
            if _s(r, "OptnTp", "OPTION_TYP").upper().startswith("C"):
                st.call = leg
            else:
                st.put = leg
            underlying = underlying or _f(r, "UndrlygPric")
        chains[sym] = OptionChain(sym, underlying, trade_date.isoformat(),
                                  [strikes[k] for k in sorted(strikes)])
    return chains


def parse_option_quotes(text: str) -> dict[tuple[str, float, str, str], tuple[float, float, float, float]]:
    """(open, high, low, close) premium per traded stock option contract, keyed like parse_open_premiums."""
    reader = csv.DictReader(io.StringIO(text))
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    out = {}
    for r in reader:
        if _s(r, "FinInstrmTp", "INSTRUMENT").upper() not in STOCK_OPTIONS:
            continue
        c = _f(r, "ClsPric", "CLOSE")
        if c <= 0:
            continue
        o, h, lo = _f(r, "OpnPric", "OPEN") or c, _f(r, "HghPric", "HIGH") or c, _f(r, "LwPric", "LOW") or c
        side = "CALL" if _s(r, "OptnTp", "OPTION_TYP").upper().startswith("C") else "PUT"
        out[(_s(r, "TckrSymb", "SYMBOL"), _f(r, "StrkPric", "STRIKE_PR"),
             _display_expiry(_s(r, "XpryDt", "EXPIRY_DT")), side)] = (o, h, lo, c)
    return out


def lot_sizes(text: str) -> dict[str, int]:
    reader = csv.DictReader(io.StringIO(text))
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    out: dict[str, int] = {}
    for r in reader:
        if _s(r, "FinInstrmTp", "INSTRUMENT").upper() in STOCK_OPTIONS:
            lot = int(_f(r, "NewBrdLotQty"))
            if lot:
                out.setdefault(_s(r, "TckrSymb", "SYMBOL"), lot)
    return out


def equity_bars(text: str) -> dict[str, tuple[float, float, float, float]]:
    """(open, high, low, close) per stock from the cash-market bhavcopy (EQ series only)."""
    reader = csv.DictReader(io.StringIO(text))
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    out: dict[str, tuple[float, float, float, float]] = {}
    for r in reader:
        if _s(r, "SctySrs", "SERIES").upper() != "EQ":
            continue
        c = _f(r, "ClsPric", "CLOSE")
        if c:
            out[_s(r, "TckrSymb", "SYMBOL")] = (_f(r, "OpnPric", "OPEN") or c, _f(r, "HghPric", "HIGH") or c,
                                               _f(r, "LwPric", "LOW") or c, c)
    return out


def underlying_closes(text: str) -> dict[str, float]:
    reader = csv.DictReader(io.StringIO(text))
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    out: dict[str, float] = {}
    for r in reader:
        px = _f(r, "UndrlygPric")
        if px:
            out.setdefault(_s(r, "TckrSymb", "SYMBOL"), px)
    return out


def parse_open_premiums(text: str) -> dict[tuple[str, float, str, str], float]:
    """Opening premium per stock option contract: (symbol, strike, expiry 'DD-Mon-YYYY', 'CALL'/'PUT')."""
    reader = csv.DictReader(io.StringIO(text))
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    out = {}
    for r in reader:
        if _s(r, "FinInstrmTp", "INSTRUMENT").upper() not in STOCK_OPTIONS:
            continue
        px = _f(r, "OpnPric", "OPEN")
        if px <= 0:
            continue  # contract did not trade
        side = "CALL" if _s(r, "OptnTp", "OPTION_TYP").upper().startswith("C") else "PUT"
        out[(_s(r, "TckrSymb", "SYMBOL"), _f(r, "StrkPric", "STRIKE_PR"),
             _display_expiry(_s(r, "XpryDt", "EXPIRY_DT")), side)] = px
    return out


def _display_expiry(s: str) -> str:
    d = _date(s)
    return d.strftime("%d-%b-%Y") if d else s


def parse_index_close(text: str) -> tuple[float | None, float | None]:
    """(NIFTY 50 % change, India VIX close) from NSE's daily index close file."""
    nifty = vix = None
    for row in csv.DictReader(io.StringIO(text)):
        row = {k.strip(): v for k, v in row.items() if k}
        name = (row.get("Index Name") or "").strip().upper()
        if name == "NIFTY 50":
            nifty = _f(row, "Change(%)")
        elif name == "INDIA VIX":
            vix = _f(row, "Closing Index Value") or None
    return nifty, vix


def _unzip(content: bytes) -> str:
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            return z.read(name).decode("utf-8", errors="replace")
    return content.decode("utf-8", errors="replace")


class BhavcopyArchive:
    """Downloads (and caches) daily files from NSE's archive. Returns None for holidays."""

    def __init__(self, cache_dir: str | Path, timeout: float = 30.0):
        self.cache = Path(cache_dir)
        self.timeout = timeout

    def _fetch(self, url: str, name: str) -> str | None:
        path = self.cache / name
        if path.exists():
            text = path.read_text()
            return text or None
        r = requests.get(url, headers=HEADERS, timeout=self.timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        text = _unzip(r.content)
        self.cache.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return text

    def fo(self, d: date) -> str | None:
        return self._fetch(FO_URL.format(d=d), f"fo_{d:%Y%m%d}.csv")

    def cm(self, d: date) -> str | None:
        """Cash-market (equity) bhavcopy: each stock's daily open/high/low/close."""
        try:
            return self._fetch(CM_URL.format(d=d), f"cm_{d:%Y%m%d}.csv")
        except requests.RequestException:
            return None

    def indices(self, d: date) -> str | None:
        try:
            return self._fetch(INDEX_URL.format(d=d), f"ind_{d:%Y%m%d}.csv")
        except requests.RequestException:
            return None


class BhavcopyDaySource:
    """MarketDataSource for one past trading day, built from that day's bhavcopy."""

    def __init__(self, chains: dict[str, OptionChain]):
        self.chains = chains

    def fo_symbols(self) -> list[str]:
        return sorted(self.chains)

    def snapshot(self, symbol: str) -> StockSnapshot:
        if symbol not in self.chains:
            raise KeyError(f"{symbol} has no options in this day's bhavcopy")
        return StockSnapshot(symbol, chain=self.chains[symbol])
