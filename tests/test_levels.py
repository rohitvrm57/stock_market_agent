from datetime import date, timedelta

from stock_agents.data.bhavcopy import equity_bars
from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike
from stock_agents.sentiment.history import History
from stock_agents.sentiment.levels import Bar, mark_chart, order_blocks, read_markers, swing_points
from stock_agents.sentiment.models import Action
from stock_agents.sentiment.stock_agent import StockSentimentAgent


def bars_from(closes, spread=1.0):
    d0 = date(2026, 9, 1)
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        o = prev
        out.append(Bar(d0 + timedelta(days=i), o, max(o, c) + spread, min(o, c) - spread, c))
        prev = c
    return out


def test_swing_points_need_confirmation():
    b = bars_from([100, 102, 105, 103, 101, 99, 101, 104])
    highs, lows = swing_points(b)
    assert highs == [2] and lows == [5]
    # the last two candles can never be swings (they'd need future candles)
    assert all(i <= len(b) - 3 for i in highs + lows)


def test_bullish_order_block_until_broken():
    closes = [100] * 15 + [99, 104, 106, 107] + [105] * 3
    b = bars_from(closes, spread=0.5)
    b[15] = Bar(b[15].d, 100.5, 101, 98.5, 99)  # down candle before the rally
    bull, _ = order_blocks(b, a=2.0)
    assert bull and bull[0].lo == 98.5 and "bullish order block" in bull[0].source
    b.append(Bar(b[-1].d + timedelta(days=1), 99, 99, 97, 97.5))  # close below the block -> gone
    bull, _ = order_blocks(b, a=2.0)
    assert not any(z.lo == 98.5 for z in bull)


def test_breakout_above_swing_high_is_bullish():
    closes = [100, 101, 103, 106, 104, 102, 101, 102, 103, 104, 103, 104, 105, 105.5, 105.5, 109]
    m = mark_chart(bars_from(closes))
    score, reason = read_markers(m)
    assert score > 0 and "closed above" in reason


def test_breakdown_through_rising_trendline_is_bearish():
    # higher lows at 95 then 98 -> rising support; then a hard close well below it
    closes = [100, 97, 95, 97, 100, 102, 100, 98, 100, 102, 104, 103, 102, 101, 100, 92]
    m = mark_chart(bars_from(closes, spread=0.3))
    assert any(t.kind == "support" for t in m.trendlines)
    score, reason = read_markers(m)
    assert score < 0 and ("below rising trendline" in reason or "closed below" in reason)


def test_option_oi_levels_marked():
    chain = OptionChain("X", 100, "t", [
        OptionStrike(95, "29-Dec-2026", OptionLeg(open_interest=10), OptionLeg(open_interest=900)),
        OptionStrike(110, "29-Dec-2026", OptionLeg(open_interest=800), OptionLeg(open_interest=5)),
    ])
    m = mark_chart(bars_from([100] * 20), chain)
    sources = {lv.source for lv in m.levels}
    assert "max call OI 110" in sources and "max put OI 95" in sources


def test_agent_uses_levels_from_history_without_lookahead():
    h = History()
    closes = [100, 101, 103, 106, 104, 102, 101, 102, 103, 104, 103, 104, 105, 105.5, 105.5, 109]
    for b in bars_from(closes):
        h.add_bars(b.d, {"X": (b.o, b.h, b.l, b.c)})
    last = bars_from(closes)[-1].d
    agent = StockSentimentAgent("X", weights={"levels": 1.0}, max_iv_rank=None)
    from stock_agents.data.models import StockSnapshot

    d = agent.decide(StockSnapshot("X"), history=h, today=last)
    assert d.action is Action.BUY_CALL and d.components[0].name == "levels"
    # the day before the breakout must not see it
    d0 = agent.decide(StockSnapshot("X"), history=h, today=last - timedelta(days=1))
    assert "now support" not in d0.components[0].reason


def test_equity_bars_eq_series_only():
    text = ("TradDt,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric\n"
            "2026-12-08,AAA,EQ,10,12,9,11\n2026-12-08,AAA,BE,1,1,1,1\n")
    assert equity_bars(text) == {"AAA": (10.0, 12.0, 9.0, 11.0)}
