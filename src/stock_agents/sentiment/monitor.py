"""Intraday exit checks for open paper trades (live NSE option chain).

The 4 PM daily run decides and opens trades. This loop runs during market hours and
only closes bought options that reach the take-profit or stop-loss (or expiry) at the
latest traded premium, so exits don't wait for the next 4 PM run. Paper only.
"""

from __future__ import annotations

import sys
import time as _time
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))


def _hm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def check_once(journal, source, now: datetime, log) -> list[str]:
    chains = {}
    for sym, pos in journal.open.items():
        if pos.kind != "option":
            continue
        try:
            snap = source.snapshot(sym)
        except Exception as e:  # one bad fetch shouldn't stop the loop
            log(f"{sym}: no data ({e})")
            continue
        if snap.chain:
            chains[sym] = snap.chain
    return journal.check_exits(chains, now.isoformat(timespec="minutes"), now.date())


def run_monitor(args, source, clock=lambda: datetime.now(IST), sleep=_time.sleep) -> int:
    from stock_agents.sentiment.journal import PaperJournal
    from stock_agents.sentiment.stock_agent import DEFAULT_WEIGHTS

    jdir = Path(args.journal_dir)
    open_t, close_t = _hm(args.open), _hm(args.close)

    now: datetime | None = None

    def log(msg: str) -> None:
        print(f"{now:%H:%M} {msg}" if now else msg, flush=True)

    while True:
        now = clock()
        if now.weekday() >= 5 and not args.once:
            log("weekend, nothing to do")
            return 0
        if not args.once and now.time() < open_t:
            wait = (datetime.combine(now.date(), open_t, IST) - now).total_seconds()
            log(f"waiting {wait / 60:.0f} min for the open")
            sleep(max(wait, 1))
            continue
        if not args.once and now.time() > close_t:
            log("market closed, done")
            return 0
        # Re-read every time: the 4 PM daily run (or a manual run) may have changed the journal.
        journal = PaperJournal(jdir / "journal.json", args.take_profit, args.stop_loss, None)
        if not any(p.kind == "option" for p in journal.open.values()):
            log("no open paper trades")
        else:
            events = check_once(journal, source, now, log)
            for e in events:
                log(e)
            if any(not e.startswith("MARK") for e in events):
                journal.save()
                (jdir / "JOURNAL.md").write_text(journal.to_markdown(dict(DEFAULT_WEIGHTS), events))
            elif events:
                journal.save()  # latest marks
        if args.once:
            return 0
        sleep(args.interval * 60)
