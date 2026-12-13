"""Paper-trade journal: learns which sentiment inputs actually work.

Each agent's BUY/SELL call opens a *paper* position (no real orders). The
position closes on the take-profit or stop-loss level, or when the agent flips
to the opposite call. On close the journal writes down:

* for a WIN: which inputs pointed the right way ("what worked"),
* for a LOSS: which inputs misled the agent ("what went wrong") and which
  inputs had warned against the trade but were outweighed.

Each input's weight moves in steps (Rohit's rule): every WIN where the input
was part of the call (pointed the same way as the trade) moves it one step up;
every LOSS where it was part of the call moves it one step down. Three wins is
three steps up. ``learned_weights`` applies those steps, so later decisions
lean on what worked and away from what kept failing.

GUESS: one step = 10% of the input's starting weight; the weight stays between
0.25x and 3x of its starting value so no input is switched off or takes over.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from stock_agents.sentiment.models import Action, Decision

MIN_SIGNAL = 0.1  # component scores closer to 0 than this count as "no opinion"
STEP = 0.10        # GUESS: one step = 10% of the input's starting weight
FLOOR, CEILING = 0.25, 3.0  # GUESS: weight stays within 0.25x..3x of its start


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Position:
    symbol: str
    side: str  # "LONG" (after BUY) or "SHORT" (after SELL)
    entry_price: float
    entry_time: str
    entry_score: float
    entry_components: list[dict]

    @property
    def direction(self) -> int:
        return 1 if self.side == "LONG" else -1


@dataclass
class ClosedTrade:
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    entry_time: str
    exit_time: str
    exit_reason: str
    pnl_pct: float
    outcome: str  # "WIN" or "LOSS"
    entry_score: float
    entry_components: list[dict]
    worked: list[str] = field(default_factory=list)         # WIN: inputs that pointed the right way
    went_wrong: list[str] = field(default_factory=list)     # LOSS: inputs that misled
    ignored_warnings: list[str] = field(default_factory=list)  # LOSS: inputs that were right but outweighed
    lesson: str = ""


class PaperJournal:
    def __init__(
        self,
        path: str | Path,
        take_profit_pct: float = 3.0,
        stop_loss_pct: float = 2.0,
        step: float = STEP,
    ):
        self.path = Path(path)
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.step = step
        self.open: dict[str, Position] = {}
        self.closed: list[ClosedTrade] = []
        if self.path.exists():
            raw = json.loads(self.path.read_text())
            self.open = {s: Position(**p) for s, p in raw.get("open", {}).items()}
            self.closed = [ClosedTrade(**t) for t in raw.get("closed", [])]

    # ---- persistence -------------------------------------------------
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"open": {s: asdict(p) for s, p in self.open.items()}, "closed": [asdict(t) for t in self.closed]}
        self.path.write_text(json.dumps(data, indent=2) + "\n")

    # ---- trading -----------------------------------------------------
    def update(self, decisions: list[Decision], prices: dict[str, float], now: str | None = None) -> list[str]:
        """Check exits for open positions, then act on today's calls. Returns event lines."""
        now = now or _now()
        events: list[str] = []
        by_symbol = {d.symbol: d for d in decisions}

        for sym, pos in list(self.open.items()):
            price = prices.get(sym)
            if price is None:
                continue
            move = (price - pos.entry_price) / pos.entry_price * 100 * pos.direction
            d = by_symbol.get(sym)
            if move >= self.take_profit_pct:
                events.append(self._close(pos, price, now, f"take-profit {self.take_profit_pct:g}% hit"))
            elif move <= -self.stop_loss_pct:
                events.append(self._close(pos, price, now, f"stop-loss {self.stop_loss_pct:g}% hit"))
            elif d and ((pos.side == "LONG" and d.action is Action.SELL) or
                        (pos.side == "SHORT" and d.action is Action.BUY)):
                events.append(self._close(pos, price, now, f"agent flipped to {d.action.value}"))

        for d in decisions:
            price = prices.get(d.symbol)
            if price is None or d.symbol in self.open or d.action is Action.HOLD:
                continue
            side = "LONG" if d.action is Action.BUY else "SHORT"
            self.open[d.symbol] = Position(
                d.symbol, side, price, now, round(d.score, 4),
                [{"name": c.name, "score": round(c.score, 4), "reason": c.reason} for c in d.components],
            )
            events.append(f"OPEN  {d.symbol} {side} @ {price:g} (paper) on score {d.score:+.2f}")
        return events

    def _close(self, pos: Position, price: float, now: str, reason: str) -> str:
        pnl = (price - pos.entry_price) / pos.entry_price * 100 * pos.direction
        win = pnl > 0
        comps = [c for c in pos.entry_components if abs(c["score"]) >= MIN_SIGNAL]
        # Strongest first
        comps.sort(key=lambda c: -abs(c["score"]))
        agreed = [c["name"] for c in comps if c["score"] * pos.direction > 0]
        opposed = [c["name"] for c in comps if c["score"] * pos.direction < 0]
        trade = ClosedTrade(
            pos.symbol, pos.side, pos.entry_price, price, pos.entry_time, now, reason,
            round(pnl, 3), "WIN" if win else "LOSS", pos.entry_score, pos.entry_components,
        )
        what = f"{pos.symbol} {pos.side} {pnl:+.2f}% ({reason})"
        if win:
            trade.worked = agreed
            trade.lesson = f"WIN {what}: worked: {', '.join(agreed) or 'nothing clear'}."
        else:
            trade.went_wrong = agreed
            trade.ignored_warnings = opposed
            trade.lesson = (
                f"LOSS {what}: went wrong: {', '.join(agreed) or 'nothing clear'}"
                + (f"; warnings outweighed: {', '.join(opposed)}" if opposed else "")
                + "."
            )
        self.closed.append(trade)
        del self.open[pos.symbol]
        return "CLOSE " + trade.lesson

    # ---- learning ----------------------------------------------------
    def input_stats(self) -> dict[str, dict[str, float]]:
        """Per input: wins and losses of the trades it was part of, and its net steps."""
        stats: dict[str, dict[str, float]] = {}
        for t in self.closed:
            direction = 1 if t.side == "LONG" else -1
            for c in t.entry_components:
                if abs(c["score"]) < MIN_SIGNAL or c["score"] * direction <= 0:
                    continue  # only inputs that were part of the call
                s = stats.setdefault(c["name"], {"wins": 0, "losses": 0, "pnl": 0.0})
                s["wins" if t.outcome == "WIN" else "losses"] += 1
                s["pnl"] += t.pnl_pct
        for s in stats.values():
            n = s["wins"] + s["losses"]
            s["steps"] = s["wins"] - s["losses"]
            s["avg_pnl"] = s["pnl"] / n if n else 0.0
        return stats

    def multiplier(self, steps: float) -> float:
        return max(FLOOR, min(CEILING, 1.0 + self.step * steps))

    def learned_weights(self, base: dict[str, float]) -> dict[str, float]:
        """Each input's starting weight moved up one step per win and down one per loss."""
        stats = self.input_stats()
        return {
            name: round(w * self.multiplier(stats[name]["steps"]), 4) if name in stats else w
            for name, w in base.items()
        }

    def last_lesson(self, symbol: str) -> str | None:
        for t in reversed(self.closed):
            if t.symbol == symbol:
                return t.lesson
        return None

    def report(self) -> str:
        lines = []
        wins = [t for t in self.closed if t.outcome == "WIN"]
        if self.closed:
            avg = sum(t.pnl_pct for t in self.closed) / len(self.closed)
            lines.append(f"Closed paper trades: {len(self.closed)}  wins {len(wins)}  "
                         f"losses {len(self.closed) - len(wins)}  avg {avg:+.2f}%")
        else:
            lines.append("No closed paper trades yet.")
        stats = self.input_stats()
        if stats:
            lines.append("\nWeight steps per input (trades where it was part of the call):")
            for name, st in sorted(stats.items(), key=lambda kv: -kv[1]["steps"]):
                lines.append(f"  {name:<10} wins {st['wins']:.0f}  losses {st['losses']:.0f}  "
                             f"steps {st['steps']:+.0f}  weight x{self.multiplier(st['steps']):.2f}  "
                             f"avg P&L {st['avg_pnl']:+.2f}%")
        if self.closed:
            lines.append("\nRecent lessons:")
            lines += [f"  {t.exit_time[:10]} {t.lesson}" for t in self.closed[-10:]]
        if self.open:
            lines.append("\nOpen paper positions:")
            lines += [f"  {p.symbol} {p.side} @ {p.entry_price:g} since {p.entry_time[:10]}" for p in self.open.values()]
        return "\n".join(lines)

    def to_markdown(self, base: dict[str, float], run_events: list[str] | None = None) -> str:
        """Readable journal: current weight of every signal, lessons, open positions."""
        stats = self.input_stats()
        weights = self.learned_weights(base)
        lines = [
            "# Sentiment agents: paper-trade journal",
            "",
            f"Updated {_now()} UTC. Paper trades only; no real orders are placed.",
            f"Rule: +1 step per winning trade a signal was part of, -1 per losing one. "
            f"1 step = {self.step:.0%} of the starting weight, kept within {FLOOR:g}x..{CEILING:g}x.",
            "",
            "## Signal weights",
            "",
            "| Signal | Start weight | Wins | Losses | Steps | Current weight |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, w in base.items():
            st = stats.get(name, {"wins": 0, "losses": 0, "steps": 0})
            lines.append(f"| {name} | {w:g} | {st['wins']:.0f} | {st['losses']:.0f} | "
                         f"{st['steps']:+.0f} | {weights[name]:g} |")
        wins = sum(1 for t in self.closed if t.outcome == "WIN")
        lines += ["", "## Results", ""]
        if self.closed:
            avg = sum(t.pnl_pct for t in self.closed) / len(self.closed)
            lines.append(f"{len(self.closed)} closed trades: {wins} wins, {len(self.closed) - wins} losses, "
                         f"average {avg:+.2f}% per trade.")
        else:
            lines.append("No closed trades yet.")
        if run_events:
            lines += ["", "## Today's run", ""] + [f"- {e}" for e in run_events]
        if self.closed:
            lines += ["", "## Lessons (newest first)", ""]
            lines += [f"- {t.exit_time[:10]}: {t.lesson}" for t in reversed(self.closed[-30:])]
        lines += ["", "## Open paper positions", ""]
        if self.open:
            lines += ["| Stock | Side | Entry | Since | Entry score |", "|---|---|---:|---|---:|"]
            lines += [f"| {p.symbol} | {p.side} | {p.entry_price:g} | {p.entry_time[:10]} | {p.entry_score:+.2f} |"
                      for p in self.open.values()]
        else:
            lines.append("None.")
        return "\n".join(lines) + "\n"
