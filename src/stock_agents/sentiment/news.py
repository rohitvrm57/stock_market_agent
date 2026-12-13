"""News headlines and a simple headline tone scorer.

GUESS: a keyword lexicon is a first version. It can be swapped for an LLM or a
finance sentiment model (e.g. FinBERT) behind the same ``headline_score`` call.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Protocol
from urllib.parse import quote_plus

from stock_agents.sentiment.models import NewsItem

POSITIVE = {
    "surge", "surges", "soar", "soars", "jump", "jumps", "rally", "rallies", "gain", "gains",
    "beat", "beats", "record", "upgrade", "upgrades", "upgraded", "buy", "outperform",
    "profit", "growth", "strong", "bullish", "order", "orders", "wins", "win", "approval",
    "approves", "expansion", "dividend", "buyback", "rises", "rise", "higher", "boost",
}
NEGATIVE = {
    "fall", "falls", "plunge", "plunges", "slump", "slumps", "drop", "drops", "crash",
    "miss", "misses", "downgrade", "downgrades", "downgraded", "sell", "underperform",
    "loss", "losses", "weak", "bearish", "probe", "penalty", "fine", "fraud", "raid",
    "default", "lower", "cut", "cuts", "decline", "declines", "resigns", "ban", "slips",
}
NEGATORS = {"not", "no", "never", "without"}

_WORD = re.compile(r"[a-z]+")


def headline_score(text: str) -> float:
    """Tone of one headline in [-1, 1]; 0 when no keyword matched."""
    words = _WORD.findall(text.lower())
    pos = neg = 0
    for i, w in enumerate(words):
        flip = i > 0 and words[i - 1] in NEGATORS
        if w in POSITIVE:
            neg, pos = (neg + 1, pos) if flip else (neg, pos + 1)
        elif w in NEGATIVE:
            pos, neg = (pos + 1, neg) if flip else (pos, neg + 1)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


class NewsSource(Protocol):
    def headlines(self, symbol: str) -> list[NewsItem]:
        ...


class NoNews:
    def headlines(self, symbol: str) -> list[NewsItem]:
        return []


class FixtureNews:
    """Reads ``{"SYMBOL": ["headline", ...]}`` from a JSON file (offline tests and replays)."""

    def __init__(self, path: str | Path):
        self.data = json.loads(Path(path).read_text())

    def headlines(self, symbol: str) -> list[NewsItem]:
        return [NewsItem(h) if isinstance(h, str) else NewsItem(**h) for h in self.data.get(symbol, [])]


class GoogleNewsRSS:
    """Recent headlines from the public Google News RSS search feed. No API key.

    Checked live on 2026-12-14; quote pages, trading tips and off-topic headlines are dropped.
    """

    URL = "https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"

    def __init__(self, max_items: int = 15, timeout: float = 10.0):
        self.max_items = max_items
        self.timeout = timeout

    def headlines(self, symbol: str) -> list[NewsItem]:
        import requests

        q = quote_plus(f"{symbol} stock when:7d")  # GUESS: wider than 2 days; "NSE" term returned little
        resp = requests.get(self.URL.format(q=q), timeout=self.timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        items = [n for n in parse_rss(resp.text) if not is_quote_page(n) and is_relevant(n, symbol)]
        return items[: self.max_items]


# Google News also returns stock quote / chart pages. They carry no news, so drop them.
_QUOTE_PAGE = re.compile(
    r"(share|stock) price|price today|live (share|stock)|stock quote|\bquote\b|\bchart\b|"
    r"price target today|\bNSE:|share price live",
    re.I,
)
_QUOTE_SOURCES = {"scanx", "scanx.trade", "yahoo finance"}


def is_quote_page(item: NewsItem) -> bool:
    src = item.source.lower()
    return bool(_QUOTE_PAGE.search(item.headline)) or any(q == src or src.startswith(q) for q in _QUOTE_SOURCES)


_TIP = re.compile(r"\btgt\b|\bsl\b|stop ?loss|target price|\bbuy .* futures\b|gap-?up|gap-?down", re.I)

# Company names for common F&O symbols whose ticker isn't in their headlines.
# GUESS: extend as needed; other symbols match on their first 5 letters.
ALIASES = {
    "INFY": ["infosys"], "SBIN": ["sbi", "state bank"], "TCS": ["tcs", "tata consultancy"],
    "M&M": ["mahindra"], "LT": ["larsen", "l&t"], "ITC": ["itc"], "HUL": ["hindustan unilever"],
    "HINDUNILVR": ["hindustan unilever", "hul"], "BAJFINANCE": ["bajaj finance"], "MARUTI": ["maruti"],
    "BHARTIARTL": ["airtel", "bharti"], "KOTAKBANK": ["kotak"], "AXISBANK": ["axis bank"],
    "ICICIBANK": ["icici bank"], "ADANIENT": ["adani enterprises"], "ADANIPOWER": ["adani power"],
    "ADANIGREEN": ["adani green"], "ADANIPORTS": ["adani ports"], "TATASTEEL": ["tata steel"],
    "TATAMOTORS": ["tata motors"], "SUNPHARMA": ["sun pharma"], "ASIANPAINT": ["asian paints"],
    "POWERGRID": ["power grid"], "NTPC": ["ntpc"], "ONGC": ["ongc"], "WIPRO": ["wipro"],
    "HCLTECH": ["hcl tech", "hcltech"], "TECHM": ["tech mahindra"], "ULTRACEMCO": ["ultratech"],
}


def is_relevant(item: NewsItem, symbol: str) -> bool:
    """Headline is about this stock, and isn't a trading tip or a market-open note."""
    text = item.headline.lower()
    if _TIP.search(item.headline):
        return False
    names = ALIASES.get(symbol.upper())
    if names:
        return any(n in text for n in names)
    key = re.sub(r"[^a-z]", "", symbol.lower())[:5]
    return bool(key) and key in re.sub(r"[^a-z]", "", text)


def parse_rss(xml_text: str) -> list[NewsItem]:
    root = ET.fromstring(xml_text)
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        if title:
            items.append(NewsItem(title, (it.findtext("source") or "").strip(), (it.findtext("pubDate") or "").strip()))
    return items
