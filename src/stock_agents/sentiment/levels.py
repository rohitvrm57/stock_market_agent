"""Chart markers, drawn the way a discretionary trader marks a daily chart before a trade.

From the stock's daily candles (cash-market bhavcopy) and today's option chain:

* swing highs / lows: a candle whose high (low) is the highest (lowest) of the 2 candles on
  each side. Only confirmed swings are used, so the last 2 candles can't be swings (no peeking).
* floor pivots for the next session from today's candle: P, R1/R2, S1/S2.
* today's high and low.
* Fibonacci retracements (38.2 / 50 / 61.8%) of the range of the last 40 sessions.
* option levels: the strike with the most call OI (resistance) and put OI (support).
* trendlines: a rising line through the last two higher swing lows (support) and a falling
  line through the last two lower swing highs (resistance), projected to today.
* order blocks: the last down candle before a strong up move (bullish zone) and the last up
  candle before a strong down move (bearish zone), dropped once price closes through them.

``read_markers`` turns these into one score from -1 (bearish) to +1 (bullish):
breakouts and breakdowns through a level, price sitting in an order block, bounces off a
trendline, and how much room there is to the next level above vs below ("projection":
the next level is the target, the one behind is the stop).

All thresholds are GUESSES, to be judged by the backtest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

SWING_K = 2         # candles each side for a swing point
LOOKBACK = 60       # sessions of candles used
FIB_LOOKBACK = 40
OB_MOVE_ATR = 1.5   # an order block needs a move of 1.5 ATR within 3 candles after it
NEAR_ATR = 0.5      # "at a level" = within half an ATR
BREAK_ATR = 0.2     # a close at least 0.2 ATR through a level counts as a break


@dataclass
class Bar:
    d: date
    o: float
    h: float
    l: float  # noqa: E741
    c: float


@dataclass
class Level:
    price: float
    source: str  # e.g. "swing low 12-Nov", "pivot S1", "max put OI 1200", "61.8% retracement"
    lo: float | None = None  # zones (order blocks) have a range
    hi: float | None = None


@dataclass
class Trendline:
    kind: str  # "support" (rising, through swing lows) or "resistance" (falling, through swing highs)
    i1: int
    p1: float
    i2: int
    p2: float

    def at(self, i: int) -> float:
        return self.p1 + (self.p2 - self.p1) * (i - self.i1) / (self.i2 - self.i1)


@dataclass
class Markers:
    close: float
    prev_close: float | None
    atr: float
    levels: list[Level] = field(default_factory=list)
    trendlines: list[Trendline] = field(default_factory=list)
    bull_blocks: list[Level] = field(default_factory=list)
    bear_blocks: list[Level] = field(default_factory=list)
    today_index: int = 0


def atr(bars: list[Bar], n: int = 14) -> float:
    trs = []
    for i in range(1, len(bars)):
        b, pc = bars[i], bars[i - 1].c
        trs.append(max(b.h - b.l, abs(b.h - pc), abs(b.l - pc)))
    trs = trs[-n:]
    a = sum(trs) / len(trs) if trs else 0.0
    if a <= 0 and bars:
        a = bars[-1].c * 0.015  # flat bars (closes only): GUESS 1.5% daily range
    return a


def swing_points(bars: list[Bar], k: int = SWING_K) -> tuple[list[int], list[int]]:
    highs, lows = [], []
    for i in range(k, len(bars) - k):
        left, right, b = bars[i - k:i], bars[i + 1:i + k + 1], bars[i]
        if b.h <= b.l:
            continue  # flat bar (close only): no real high/low
        # strictly beyond the candles before, at least equal to the ones after (one swing per tie)
        if all(b.h > x.h for x in left) and all(b.h >= x.h for x in right):
            highs.append(i)
        if all(b.l < x.l for x in left) and all(b.l <= x.l for x in right):
            lows.append(i)
    return highs, lows


def pivots(bar: Bar) -> list[Level]:
    p = (bar.h + bar.l + bar.c) / 3
    rng = bar.h - bar.l
    if rng <= 0:
        return []
    return [Level(p, "pivot P"), Level(2 * p - bar.l, "pivot R1"), Level(2 * p - bar.h, "pivot S1"),
            Level(p + rng, "pivot R2"), Level(p - rng, "pivot S2")]


def order_blocks(bars: list[Bar], a: float) -> tuple[list[Level], list[Level]]:
    """Unbroken order blocks, most recent first (at most 2 of each)."""
    bull, bear = [], []
    for i in range(len(bars) - 1):
        b = bars[i]
        after = bars[i + 1:i + 4]
        if not after:
            continue
        later = bars[i + 1:]
        if b.c < b.o and max(x.c for x in after) - b.h >= OB_MOVE_ATR * a:
            if all(x.c >= b.l for x in later):  # not closed through yet
                bull.append(Level((b.l + b.h) / 2, f"bullish order block {b.d:%d-%b}", b.l, b.h))
        if b.c > b.o and b.l - min(x.c for x in after) >= OB_MOVE_ATR * a:
            if all(x.c <= b.h for x in later):
                bear.append(Level((b.l + b.h) / 2, f"bearish order block {b.d:%d-%b}", b.l, b.h))
    return bull[::-1][:2], bear[::-1][:2]


def option_levels(chain) -> list[Level]:
    if not chain or not chain.strikes:
        return []
    from datetime import datetime

    def exp_key(e: str):
        try:
            return datetime.strptime(e, "%d-%b-%Y")
        except ValueError:
            return datetime.max

    nearest = min({st.expiry for st in chain.strikes}, key=exp_key)
    rows = [st for st in chain.strikes if st.expiry == nearest]
    out = []
    call = max(rows, key=lambda st: st.call.open_interest, default=None)
    put = max(rows, key=lambda st: st.put.open_interest, default=None)
    if call and call.call.open_interest > 0:
        out.append(Level(call.strike, f"max call OI {call.strike:g}"))
    if put and put.put.open_interest > 0:
        out.append(Level(put.strike, f"max put OI {put.strike:g}"))
    return out


def mark_chart(bars: list[Bar], chain=None) -> Markers | None:
    """Everything a trader would draw on the daily chart as of the last candle."""
    bars = bars[-LOOKBACK:]
    if len(bars) < 15:
        return None
    a = atr(bars)
    last = len(bars) - 1
    today = bars[-1]
    m = Markers(today.c, bars[-2].c, a, today_index=last)

    highs, lows = swing_points(bars)
    m.levels += [Level(bars[i].h, f"swing high {bars[i].d:%d-%b}") for i in highs]
    m.levels += [Level(bars[i].l, f"swing low {bars[i].d:%d-%b}") for i in lows]
    m.levels += pivots(today)
    m.levels += [Level(today.h, "today's high"), Level(today.l, "today's low")]
    fib = bars[-FIB_LOOKBACK:]
    hi, lo = max(b.h for b in fib), min(b.l for b in fib)
    if hi > lo:
        m.levels += [Level(hi, f"{len(fib)}-day high"), Level(lo, f"{len(fib)}-day low")]
        m.levels += [Level(hi - r * (hi - lo), f"{r * 100:g}% retracement") for r in (0.382, 0.5, 0.618)]
    m.levels += option_levels(chain)

    if len(lows) >= 2 and bars[lows[-1]].l > bars[lows[-2]].l:
        m.trendlines.append(Trendline("support", lows[-2], bars[lows[-2]].l, lows[-1], bars[lows[-1]].l))
    if len(highs) >= 2 and bars[highs[-1]].h < bars[highs[-2]].h:
        m.trendlines.append(Trendline("resistance", highs[-2], bars[highs[-2]].h, highs[-1], bars[highs[-1]].h))

    m.bull_blocks, m.bear_blocks = order_blocks(bars, a)
    return m


def _clamp(x: float) -> float:
    return max(-1.0, min(1.0, x))


def read_markers(m: Markers) -> tuple[float, str]:
    """Score where price sits relative to the markers, and a sentence saying why."""
    c, pc, a = m.close, m.prev_close, m.atr
    parts: list[tuple[float, str]] = []

    # 1. Breakouts / breakdowns: closed through a level today that it was on the other side of yesterday.
    plain = [lv for lv in m.levels if not lv.source.startswith(("pivot", "today's"))]
    ups = [lv for lv in plain if pc is not None and pc <= lv.price < c - BREAK_ATR * a]
    downs = [lv for lv in plain if pc is not None and pc >= lv.price > c + BREAK_ATR * a]
    if ups and not downs:
        lv = max(ups, key=lambda x: x.price)
        parts.append((0.6, f"closed above {lv.price:.1f} ({lv.source}), now support"))
    elif downs and not ups:
        lv = min(downs, key=lambda x: x.price)
        parts.append((-0.6, f"closed below {lv.price:.1f} ({lv.source}), now resistance"))

    # 2. Order blocks: price back inside a zone that launched a strong move.
    for z in m.bull_blocks:
        if z.lo - NEAR_ATR * a * 0.5 <= c <= z.hi + NEAR_ATR * a * 0.5:
            parts.append((0.5, f"in {z.source} {z.lo:.1f}-{z.hi:.1f}"))
            break
    for z in m.bear_blocks:
        if z.lo - NEAR_ATR * a * 0.5 <= c <= z.hi + NEAR_ATR * a * 0.5:
            parts.append((-0.5, f"in {z.source} {z.lo:.1f}-{z.hi:.1f}"))
            break

    # 3. Trendlines projected to today.
    for t in m.trendlines:
        v = t.at(m.today_index)
        if t.kind == "support":
            if c < v - BREAK_ATR * a:
                parts.append((-0.5, f"closed below rising trendline {v:.1f}"))
            elif c - v <= NEAR_ATR * a:
                parts.append((0.4, f"holding rising trendline {v:.1f}"))
        else:
            if c > v + BREAK_ATR * a:
                parts.append((0.5, f"closed above falling trendline {v:.1f}"))
            elif v - c <= NEAR_ATR * a:
                parts.append((-0.4, f"stalling at falling trendline {v:.1f}"))

    # 4. Room to the next level: target above vs stop below (risk/reward), in ATRs.
    above = [lv for lv in m.levels if lv.price > c + 0.1 * a]
    below = [lv for lv in m.levels if lv.price < c - 0.1 * a]
    r = min(above, key=lambda x: x.price) if above else None
    s = max(below, key=lambda x: x.price) if below else None
    room = ""
    if r and s:
        up, down = (r.price - c) / a, (c - s.price) / a
        parts.append((0.5 * math.tanh((up - down) / 1.5), ""))
        room = f"support {s.price:.1f} ({s.source}), resistance {r.price:.1f} ({r.source})"
    elif r is None and s:
        room = f"above all marked levels, support {s.price:.1f} ({s.source})"
    elif s is None and r:
        room = f"below all marked levels, resistance {r.price:.1f} ({r.source})"

    score = _clamp(sum(p for p, _ in parts))
    said = [t for _, t in parts if t]
    reason = "; ".join(said + ([room] if room else [])) or "no levels nearby"
    return score, reason
