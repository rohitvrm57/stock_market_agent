"""Command line entry point: ``stock-agents <agent> [options]``."""

from __future__ import annotations

import argparse
import json
import sys

import stock_agents.agents  # noqa: F401  (registers agents)
from stock_agents.agents.options_activity import DEFAULT_RANKINGS, RANKINGS
from stock_agents.core.agent import AgentResult
from stock_agents.core.registry import get_agent

TITLES = {
    "put_volume": "Top by put volume (most put contracts traded)",
    "being_sold": "Top being sold (call writing dominates, by call volume)",
    "put_writing": "Top by put writing (fresh put OI added)",
    "all_writing": "Top by option writing (fresh put + call OI added)",
}


def print_result(result: AgentResult) -> None:
    print(f"{result.agent} @ {result.generated_at:%Y-%m-%d %H:%M:%S} UTC")
    for name, rows in result.rankings.items():
        print(f"\n{TITLES.get(name, name)}")
        if not rows:
            print("  (no stocks matched)")
        for i, r in enumerate(rows, 1):
            print(f"  {i}. {r.symbol:<12} {r.reason}")
    for n in result.notes:
        print(f"\n{n}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stock-agents")
    sub = p.add_subparsers(dest="agent", required=True)
    oa = sub.add_parser("options-activity", help="Top stocks by put volume and by selling pressure")
    oa.add_argument("--top", type=int, default=3)
    oa.add_argument("--rank", nargs="+", choices=RANKINGS, default=list(DEFAULT_RANKINGS))
    oa.add_argument("--symbols", nargs="+", help="Only these symbols (default: all F&O stocks)")
    oa.add_argument("--limit", type=int, help="Only the first N F&O symbols (quick test)")
    oa.add_argument("--from-dir", help="Replay saved raw NSE JSON instead of calling NSE")
    oa.add_argument("--save-raw", help="Save raw NSE JSON per symbol to this directory")
    oa.add_argument("--delay", type=float, default=0.4, help="Seconds between NSE calls")
    oa.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    oa.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.from_dir:
        from stock_agents.data.fixture import FixtureSource

        source = FixtureSource(args.from_dir)
    else:
        from stock_agents.data.nse import NSEClient

        source = NSEClient(delay=args.delay, save_dir=args.save_raw)

    symbols = args.symbols
    if not symbols and args.limit:
        symbols = source.fo_symbols()[: args.limit]

    agent = get_agent(args.agent, top=args.top, rankings=tuple(args.rank), verbose=args.verbose)
    result = agent.run(source, symbols)
    if args.json:
        json.dump(result.to_dict(), sys.stdout, indent=2)
        print()
    else:
        print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
