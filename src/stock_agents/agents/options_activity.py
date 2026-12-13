"""Options activity agent: where is the selling happening right now?

Two rankings, both by volume of trades (as Rohit asked):

1. ``put_volume``: stocks with the most put option contracts traded today
   (nearest expiry, all strikes). This is raw activity: volume alone does not
   say whether buyers or writers started the trades.
2. ``being_sold``: stocks being sold rather than bought, from options data
   only (Rohit asked for options only, no futures). GUESS: a stock counts as
   "being sold" when call writers dominate: fresh call OI was added today and
   more of it than fresh put OI. Call writers bet the price will not rise.
   Among those, rank by call contracts traded.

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


def rank(snaps: list[StockSnapshot], ranking: str, top: int) -> list[RankedStock]:
    rows: list[RankedStock] = []
    for snap in snaps:
        om = option_metrics(snap)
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
        elif ranking == "being_sold" and om:
            if om["call_oi_change"] > 0 and om["call_oi_change"] > om["put_oi_change"]:
                rows.append(RankedStock(
                    snap.symbol, om["call_volume"], om,
                    f"{om['call_volume']:,.0f} call contracts traded, "
                    f"call OI +{om['call_oi_change']:,.0f} vs put OI {om['put_oi_change']:+,.0f}",
                ))
    rows.sort(key=lambda r: r.score, reverse=True)
    return rows[:top]


@register("options-activity")
class OptionsActivityAgent(Agent):
    name = "options-activity"
    description = "Top stocks by put volume, and top stocks being sold (call writing by volume)."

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
        if failed:
            notes.append(f"{len(failed)} failed: " + "; ".join(failed[:5]) + (" ..." if len(failed) > 5 else ""))
        return AgentResult(
            agent=self.name,
            generated_at=datetime.now(timezone.utc),
            rankings={r: rank(snaps, r, self.top) for r in self.rankings},
            notes=notes,
        )
