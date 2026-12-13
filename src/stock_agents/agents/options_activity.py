"""Options activity agent: where is the selling happening right now?

Two rankings, both by volume of trades (as Rohit asked):

1. ``put_volume``: stocks with the most put option contracts traded today
   (nearest expiry, all strikes). This is raw activity: volume alone does not
   say whether buyers or writers started the trades.
2. ``being_sold``: stocks being sold rather than bought, read from the
   near-month future. A stock counts as "being sold" when its futures price
   is down AND futures open interest is up (fresh shorts, "short build-up").
   Among those, rank by futures contracts traded. GUESS: this is the standard
   F&O proxy for selling; it may not be exactly what Rohit meant.

Extra ranking modes (not the default) are kept for comparison:
``put_writing`` ranks by fresh put OI added (put sellers), and
``all_writing`` by fresh put + call OI added.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

from stock_agents.core.agent import Agent, AgentResult, RankedStock
from stock_agents.core.registry import register
from stock_agents.data.base import MarketDataSource
from stock_agents.data.models import StockSnapshot

RANKINGS = ("put_volume", "being_sold", "put_writing", "all_writing")
DEFAULT_RANKINGS = ("put_volume", "being_sold")


def option_metrics(snap: StockSnapshot) -> dict[str, float] | None:
    if not snap.chain or not snap.chain.strikes:
        return None
    s = snap.chain.strikes
    put_oi = sum(x.put.open_interest for x in s)
    call_oi = sum(x.call.open_interest for x in s)
    return {
        "put_volume": sum(x.put.volume for x in s),
        "call_volume": sum(x.call.volume for x in s),
        "put_oi": put_oi,
        "call_oi": call_oi,
        "put_oi_change": sum(x.put.change_in_oi for x in s),
        "call_oi_change": sum(x.call.change_in_oi for x in s),
        "pcr_oi": round(put_oi / call_oi, 3) if call_oi else 0.0,
        "underlying": snap.chain.underlying_price,
    }


def futures_metrics(snap: StockSnapshot) -> dict[str, float] | None:
    f = snap.future
    if not f:
        return None
    prev_oi = f.open_interest - f.change_in_oi
    return {
        "fut_price": f.last_price,
        "fut_pct_change": f.pct_change,
        "fut_oi": f.open_interest,
        "fut_oi_change": f.change_in_oi,
        "fut_oi_pct_change": round(100 * f.change_in_oi / prev_oi, 2) if prev_oi > 0 else 0.0,
        "fut_volume": f.volume,
    }


def rank(snaps: list[StockSnapshot], ranking: str, top: int) -> list[RankedStock]:
    rows: list[RankedStock] = []
    for snap in snaps:
        om, fm = option_metrics(snap), futures_metrics(snap)
        if ranking == "put_volume" and om:
            rows.append(RankedStock(snap.symbol, om["put_volume"], om,
                                    f"{om['put_volume']:,.0f} put contracts traded"))
        elif ranking == "put_writing" and om and om["put_oi_change"] > 0:
            rows.append(RankedStock(snap.symbol, om["put_oi_change"], om,
                                    f"+{om['put_oi_change']:,.0f} put OI added"))
        elif ranking == "all_writing" and om:
            written = max(om["put_oi_change"], 0) + max(om["call_oi_change"], 0)
            if written > 0:
                rows.append(RankedStock(snap.symbol, written, om, f"+{written:,.0f} option OI added"))
        elif ranking == "being_sold" and fm:
            if fm["fut_pct_change"] < 0 and fm["fut_oi_change"] > 0:
                rows.append(RankedStock(
                    snap.symbol, fm["fut_volume"], fm,
                    f"fut {fm['fut_pct_change']:+.2f}%, OI +{fm['fut_oi_pct_change']:.1f}%, "
                    f"{fm['fut_volume']:,.0f} contracts",
                ))
    rows.sort(key=lambda r: r.score, reverse=True)
    return rows[:top]


@register("options-activity")
class OptionsActivityAgent(Agent):
    name = "options-activity"
    description = "Top stocks by put volume, and top stocks being sold (short build-up by volume)."

    def __init__(self, top: int = 3, rankings: tuple[str, ...] = DEFAULT_RANKINGS, verbose: bool = False):
        unknown = set(rankings) - set(RANKINGS)
        if unknown:
            raise ValueError(f"Unknown ranking(s): {', '.join(sorted(unknown))}")
        self.top = top
        self.rankings = rankings
        self.verbose = verbose

    def run(self, source: MarketDataSource, symbols: list[str] | None = None) -> AgentResult:
        symbols = symbols or source.fo_symbols()
        snaps, failed = [], []
        for i, sym in enumerate(symbols, 1):
            if self.verbose:
                print(f"[{i}/{len(symbols)}] {sym}", file=sys.stderr)
            try:
                snaps.append(source.snapshot(sym))
            except Exception as e:  # one bad symbol should not stop the scan
                failed.append(f"{sym}: {e}")
        notes = [f"Scanned {len(snaps)} of {len(symbols)} stocks."]
        if "being_sold" in self.rankings and snaps and not any(s.future for s in snaps):
            notes.append("No futures data from the source, so 'being sold' could not be ranked.")
        if failed:
            notes.append(f"{len(failed)} failed: " + "; ".join(failed[:5]) + (" ..." if len(failed) > 5 else ""))
        return AgentResult(
            agent=self.name,
            generated_at=datetime.now(timezone.utc),
            rankings={r: rank(snaps, r, self.top) for r in self.rankings},
            notes=notes,
        )
