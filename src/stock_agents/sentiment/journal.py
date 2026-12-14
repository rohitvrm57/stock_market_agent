"""Paper-trade journal: learns which sentiment inputs actually work.

Options only. A BUY CALL or BUY PUT call opens a *paper* trade (no real orders):
buy one at-the-money option of the nearest expiry at its last traded premium.
The trade is marked to the same contract's premium on later runs, and closes
on the take-profit or stop-loss level (on premium), when the agent flips to
the opposite call, or at expiry (intrinsic value). On close the journal writes down:

* for a WIN: which inputs pointed the right way ("what worked"),
* for a LOSS: which inputs misled the agent ("what went wrong") and which
  inputs had warned against the trade but were outweighed.

Each input's weight moves in steps (Rohit's rule): every WIN where the input
was part of the call (pointed the same way as the trade) moves it one step up;
every LOSS where it was part of the call moves it one step down. Three wins is
three steps up. ``learned_weights`` applies those steps, so later decisions
lean on what worked and away from what kept failing.

Only the most recent ``WINDOW`` closed trades count (Rohit chose this after a
3-month backtest where 10% steps over all trades pinned every weight to the
floor within a week), so weights keep adjusting and can recover.
One step = 3% of the input's starting weight; the weight stays between 0.25x
and 3x of its starting value so no input is switched off or takes over.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from stock_agents.data.models import OptionChain
from stock_agents.sentiment.models import Action, Decision

MIN_PREMIUM = 2.0  # GUESS: skip options cheaper than Rs 2; their % moves are noise
MIN_SIGNAL = 0.1  # component scores closer to 0 than this count as "no opinion"
STEP = 0.03        # one step = 3% of the input's starting weight (Rohit, 2026-12-13)
WINDOW = 30        # only the last 30 closed trades count towards the steps
FLOOR, CEILING = 0.25, 3.0  # GUESS: weight stays within 0.25x..3x of its start


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _expiry_date(s: str):
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def _weekdays_held(entry_time: str, today=None) -> int:
    """Weekdays from the entry date to today, both included (holidays not excluded)."""
    from datetime import date, timedelta

    try:
        d = date.fromisoformat(entry_time[:10])
    except ValueError:
        return 0
    today = today or datetime.now(timezone.utc).date()
    n = 0
    while d <= today:
        n += d.weekday() < 5
        d += timedelta(days=1)
    return n


def _direction(side: str) -> int:
    return 1 if side in ("CALL", "BULL") else -1  # bought call / bull put spread are bullish


@dataclass
class Position:
    """A paper trade. ``kind`` "option": one bought option, ``entry_price`` = premium paid.
    ``kind`` "spread": a credit spread (side "BULL" = bull put spread, "BEAR" = bear call
    spread), ``strike`` = sold leg, ``long_strike`` = bought leg, ``entry_price`` = net credit
    per share. Prices passed to marks/closes are the spread's current value (cost to close)."""

    symbol: str
    side: str  # "CALL"/"PUT" for a bought option, "BULL"/"BEAR" for a credit spread
    strike: float
    expiry: str
    entry_price: float  # option premium paid
    underlying_at_entry: float
    entry_time: str
    entry_score: float
    entry_components: list[dict]
    last_price: float | None = None  # latest marked premium (or spread value)
    last_marked: str | None = None
    kind: str = "option"
    long_strike: float | None = None
    lot: int = 1
    costs: float = 0.0  # rupees per lot paid so far (entry legs); exit costs added on close

    @property
    def direction(self) -> int:
        return _direction(self.side)

    @property
    def max_risk(self) -> float:
        """Rupees at risk per lot: premium paid, or spread width minus credit."""
        if self.kind == "spread":
            width = abs(self.strike - self.long_strike)
            # floor at a quarter of the width so a near-full-width credit (stale quotes) can't
            # show a huge % on a tiny risk
            return max(width - self.entry_price, 0.25 * width, 1e-9) * self.lot
        return self.entry_price * self.lot

    def pnl_rupees_at(self, price: float, extra_cost: float = 0.0) -> float:
        """Net P&L in rupees per lot, after costs."""
        gross = (self.entry_price - price) if self.kind == "spread" else (price - self.entry_price)
        return gross * self.lot - self.costs - extra_cost

    def pnl_pct_at(self, price: float, extra_cost: float = 0.0) -> float:
        """Net P&L as % of the money at risk, after costs."""
        return self.pnl_rupees_at(price, extra_cost) / self.max_risk * 100

    @property
    def pnl_pct(self) -> float | None:
        return None if self.last_price is None else self.pnl_pct_at(self.last_price)

    @property
    def contract(self) -> str:
        if self.kind == "spread":
            leg = "PE" if self.side == "BULL" else "CE"
            name = "bull put" if self.side == "BULL" else "bear call"
            return f"{self.symbol} {self.strike:g}/{self.long_strike:g} {leg} {self.expiry} {name} spread"
        return f"{self.symbol} {self.strike:g} {self.side[0]}E {self.expiry}"


@dataclass
class ClosedTrade:
    symbol: str
    side: str
    strike: float
    expiry: str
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
    kind: str = "option"
    pnl_rupees: float = 0.0  # per lot, net of costs (lot size 1 in the live journal)
    costs: float = 0.0


class PaperJournal:
    def __init__(
        self,
        path: str | Path,
        take_profit_pct: float = 60.0,  # on option premium; 60/40 + 3-day hold did best in backtests
        stop_loss_pct: float = 40.0,
        max_hold_days: int | None = 3,  # trading days, counting the entry day
        step: float = STEP,
        window: int = WINDOW,
    ):
        self.path = Path(path)
        self.max_hold_days = max_hold_days
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.step = step
        self.window = window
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
    @staticmethod
    def mark(pos: Position, chain: OptionChain | None, today=None) -> tuple[float | None, str]:
        """Current premium of the position's contract, or its intrinsic value once expired."""
        if chain:
            for st in chain.strikes:
                if st.strike == pos.strike and st.expiry == pos.expiry:
                    leg = st.call if pos.side == "CALL" else st.put
                    if leg.last_price > 0:
                        return leg.last_price, ""
            exp = _expiry_date(pos.expiry)
            today = today or datetime.now(timezone.utc).date()
            if exp and today >= exp:  # contract gone from the chain on/after expiry: settle at intrinsic
                s = chain.underlying_price
                intrinsic = round(max(0.0, s - pos.strike) if pos.side == "CALL" else max(0.0, pos.strike - s), 2)
                return intrinsic, f"expired (spot {s:g})"
        return None, ""

    def update(self, decisions: list[Decision], chains: dict[str, OptionChain], now: str | None = None,
               today=None, entry_symbols: set[str] | None = None) -> list[str]:
        """Mark open trades, close what hit an exit, then open trades for today's calls.

        ``entry_symbols``: stocks allowed to open new trades (the scanner's current picks).
        A stock that dropped out of the picks keeps its open trade until an exit
        (target, stop, flip or expiry) but takes no new entries. None allows all.
        """
        now = now or _now()
        events: list[str] = []
        by_symbol = {d.symbol: d for d in decisions}

        for sym, pos in list(self.open.items()):
            price, expired = self.mark(pos, chains.get(sym), today)
            if price is None:
                continue
            pos.last_price, pos.last_marked = price, now
            move = (price - pos.entry_price) / pos.entry_price * 100
            d = by_symbol.get(sym)
            if expired:
                events.append(self._close(pos, price, now, expired))
            elif move >= self.take_profit_pct:
                events.append(self._close(pos, price, now, f"take-profit {self.take_profit_pct:g}% hit"))
            elif move <= -self.stop_loss_pct:
                events.append(self._close(pos, price, now, f"stop-loss {self.stop_loss_pct:g}% hit"))
            elif d and ((pos.side == "CALL" and d.action is Action.BUY_PUT) or
                        (pos.side == "PUT" and d.action is Action.BUY_CALL)):
                events.append(self._close(pos, price, now, f"agent flipped to {d.action.value}"))
            elif self.max_hold_days and _weekdays_held(pos.entry_time, today) >= self.max_hold_days:
                events.append(self._close(pos, price, now, f"time exit after {self.max_hold_days} days"))
            else:
                events.append(f"MARK  {pos.contract} {pos.entry_price:g}->{price:g} ({move:+.1f}%)")

        for d in decisions:
            if not self.wants_entry(d, entry_symbols):
                continue
            chain = chains.get(d.symbol)
            pick = self.entry_contract(d, chain)
            if pick is None:
                if chain and chain.strikes:
                    events.append(f"SKIP  {d.symbol} {d.action.value}: no traded premium")
                continue
            strike, expiry, premium = pick
            events.append(self.open_trade(d, strike, expiry, premium, chain.underlying_price, now))
        return events

    def check_exits(self, chains: dict[str, OptionChain], now: str | None = None, today=None) -> list[str]:
        """Intraday check: close bought options that hit the target, the stop or expiry at the
        current price. No entries, flips or time exits (those stay with the 4 PM daily run)."""
        now = now or _now()
        events: list[str] = []
        for sym, pos in list(self.open.items()):
            if pos.kind != "option" or sym not in chains:
                continue
            price, expired = self.mark(pos, chains.get(sym), today)
            if price is None:
                continue
            pos.last_price, pos.last_marked = price, now
            move = (price - pos.entry_price) / pos.entry_price * 100
            if expired:
                events.append(self._close(pos, price, now, expired))
            elif move >= self.take_profit_pct:
                events.append(self._close(pos, price, now, f"take-profit {self.take_profit_pct:g}% hit intraday"))
            elif move <= -self.stop_loss_pct:
                events.append(self._close(pos, price, now, f"stop-loss {self.stop_loss_pct:g}% hit intraday"))
            else:
                events.append(f"MARK  {pos.contract} {pos.entry_price:g}->{price:g} ({move:+.1f}%)")
        return events

    # ---- building blocks (also used by the backtest to fill at the next open) ----
    def wants_entry(self, d: Decision, entry_symbols: set[str] | None = None) -> bool:
        if d.action is Action.HOLD or d.symbol in self.open:
            return False
        return entry_symbols is None or d.symbol in entry_symbols  # dropped stocks: exits only

    def flips(self, decisions: list[Decision]) -> list[tuple[Position, Decision]]:
        """Open trades whose agent now makes the opposite call."""
        out = []
        for d in decisions:
            pos = self.open.get(d.symbol)
            if pos and ((pos.side == "CALL" and d.action is Action.BUY_PUT) or
                        (pos.side == "PUT" and d.action is Action.BUY_CALL)):
                out.append((pos, d))
        return out

    @staticmethod
    def entry_contract(d: Decision, chain: OptionChain | None,
                       min_premium: float = MIN_PREMIUM) -> tuple[float, str, float] | None:
        """At-the-money strike of the nearest expiry in the chain, premium at least ``min_premium``:
        (strike, expiry, premium)."""
        if not chain or not chain.strikes or d.action is Action.HOLD:
            return None
        side_call = d.action is Action.BUY_CALL
        expiry = min({st.expiry for st in chain.strikes}, key=lambda e: _expiry_date(e) or datetime.max.date())
        cands = [st for st in chain.strikes if st.expiry == expiry
                 and (st.call if side_call else st.put).last_price >= min_premium]
        if not cands:
            return None
        st = min(cands, key=lambda x: abs(x.strike - chain.underlying_price))
        return st.strike, st.expiry, (st.call if side_call else st.put).last_price

    def open_trade(self, d: Decision, strike: float, expiry: str, premium: float, underlying: float,
                   now: str, lot: int = 1, entry_cost: float = 0.0) -> str:
        side = "CALL" if d.action is Action.BUY_CALL else "PUT"
        pos = Position(
            d.symbol, side, strike, expiry, premium, underlying, now, round(d.score, 4),
            [{"name": c.name, "score": round(c.score, 4), "reason": c.reason} for c in d.components],
            lot=lot, costs=entry_cost,
        )
        self.open[d.symbol] = pos
        return f"OPEN  {d.action.value} {pos.contract} @ {premium:g} (paper) on score {d.score:+.2f}"

    def close(self, symbol: str, price: float, now: str, reason: str, exit_cost: float = 0.0) -> str:
        return self._close(self.open[symbol], price, now, reason, exit_cost)

    def open_spread(self, d: Decision, short_strike: float, long_strike: float, expiry: str, credit: float,
                    underlying: float, now: str, lot: int, entry_cost: float) -> str:
        side = "BULL" if d.action is Action.BUY_CALL else "BEAR"
        pos = Position(
            d.symbol, side, short_strike, expiry, round(credit, 2), underlying, now, round(d.score, 4),
            [{"name": c.name, "score": round(c.score, 4), "reason": c.reason} for c in d.components],
            kind="spread", long_strike=long_strike, lot=lot, costs=entry_cost,
        )
        self.open[d.symbol] = pos
        return (f"OPEN  SELL {pos.contract} credit {credit:g} (max risk Rs {pos.max_risk:,.0f}/lot, "
                f"costs Rs {entry_cost:,.0f}) on score {d.score:+.2f}")

    def _close(self, pos: Position, price: float, now: str, reason: str, exit_cost: float = 0.0) -> str:
        pos.costs += exit_cost
        pnl = pos.pnl_pct_at(price)  # % of money at risk, net of costs
        win = pnl > 0
        comps = [c for c in pos.entry_components if abs(c["score"]) >= MIN_SIGNAL]
        comps.sort(key=lambda c: -abs(c["score"]))  # strongest first
        agreed = [c["name"] for c in comps if c["score"] * pos.direction > 0]
        opposed = [c["name"] for c in comps if c["score"] * pos.direction < 0]
        trade = ClosedTrade(
            pos.symbol, pos.side, pos.strike, pos.expiry, pos.entry_price, price, pos.entry_time, now, reason,
            round(pnl, 3), "WIN" if win else "LOSS", pos.entry_score, pos.entry_components,
            kind=pos.kind, pnl_rupees=round(pos.pnl_rupees_at(price), 2), costs=round(pos.costs, 2),
        )
        what = f"{pos.contract} {pos.entry_price:g}->{price:g} {pnl:+.1f}% ({reason})"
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
        for t in self.closed[-self.window:]:
            direction = _direction(t.side)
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
            lines.append(f"\nWeight steps per input (last {self.window} closed trades where it was part of the call):")
            for name, st in sorted(stats.items(), key=lambda kv: -kv[1]["steps"]):
                lines.append(f"  {name:<10} wins {st['wins']:.0f}  losses {st['losses']:.0f}  "
                             f"steps {st['steps']:+.0f}  weight x{self.multiplier(st['steps']):.2f}  "
                             f"avg P&L {st['avg_pnl']:+.2f}%")
        if self.closed:
            lines.append("\nRecent lessons:")
            lines += [f"  {t.exit_time[:10]} {t.lesson}" for t in self.closed[-10:]]
        if self.open:
            lines.append("\nOpen paper positions:")
            lines += [f"  {p.contract} bought @ {p.entry_price:g} since {p.entry_time[:10]}"
                      + (f", now {p.last_price:g} ({p.pnl_pct:+.1f}%)" if p.last_price is not None else "")
                      for p in self.open.values()]
        return "\n".join(lines)

    def to_markdown(self, base: dict[str, float], run_events: list[str] | None = None) -> str:
        """Readable journal: current weight of every signal, lessons, open positions."""
        stats = self.input_stats()
        weights = self.learned_weights(base)
        lines = [
            "# Sentiment agents: paper options journal",
            "",
            f"Updated {_now()} UTC. Paper option buys only (ATM, nearest expiry); no real orders are placed.",
            f"Rule: +1 step per winning trade a signal was part of, -1 per losing one. "
            f"Counts the last {self.window} closed trades; 1 step = {self.step:.0%} of the starting weight, "
            f"kept within {FLOOR:g}x..{CEILING:g}x.",
            "",
            "## Signal weights",
            "",
            "| Signal | Start weight | Wins | Losses | Win rate | Steps | Current weight |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, w in base.items():
            st = stats.get(name, {"wins": 0, "losses": 0, "steps": 0})
            n = st["wins"] + st["losses"]
            rate = f"{st['wins'] / n:.0%}" if n else "-"
            lines.append(f"| {name} | {w:g} | {st['wins']:.0f} | {st['losses']:.0f} | {rate} | "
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
            lines += ["| Stock | Option | Strike | Expiry | Premium paid | Now | P&L | Since | Entry score |",
                      "|---|---|---:|---|---:|---:|---:|---|---:|"]
            lines += [f"| {p.symbol} | {p.side} | {p.strike:g} | {p.expiry} | {p.entry_price:g} | "
                      f"{'' if p.last_price is None else f'{p.last_price:g}'} | "
                      f"{'' if p.pnl_pct is None else f'{p.pnl_pct:+.1f}%'} | "
                      f"{p.entry_time[:10]} | {p.entry_score:+.2f} |" for p in self.open.values()]
        else:
            lines.append("None.")
        return "\n".join(lines) + "\n"
