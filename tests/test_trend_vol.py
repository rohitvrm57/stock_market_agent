from datetime import date, timedelta

from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike, StockSnapshot
from stock_agents.sentiment import Action, StockSentimentAgent
from stock_agents.sentiment.history import History
from stock_agents.sentiment.signals import iv_rank, iv_skew, price_trend
from stock_agents.sentiment.volatility import atm_ivs, bs_price, implied_vol

TODAY = date(2026, 12, 1)
EXP = "29-Dec-2026"
T = 28 / 365


def chain(call_vol, put_vol, spot=100.0):
    c = bs_price(spot, 100, T, call_vol, True)
    p = bs_price(spot, 100, T, put_vol, False)
    return OptionChain("X", spot, "t", [OptionStrike(100, EXP, OptionLeg(1000, 0, 0, c), OptionLeg(1000, 0, 0, p))])


def test_implied_vol_round_trip():
    for vol in (0.15, 0.3, 0.6):
        for call in (True, False):
            px = bs_price(100, 105, T, vol, call)
            assert abs(implied_vol(px, 100, 105, T, call) - vol) < 1e-3
    assert implied_vol(0.01, 100, 80, T, True) is None  # below intrinsic


def test_atm_ivs_and_skew_sign():
    c, p = atm_ivs(chain(0.25, 0.35), TODAY)
    assert abs(c - 0.25) < 1e-3 and abs(p - 0.35) < 1e-3
    assert iv_skew(StockSnapshot("X", chain(0.25, 0.35)), TODAY, 1).score == -1.0  # puts richer: bearish
    assert iv_skew(StockSnapshot("X", chain(0.30, 0.28)), TODAY, 1).score > 0       # calls richer: bullish


def test_price_trend():
    up = [100 + i for i in range(20)]
    assert price_trend(up, 1).score > 0.5 and "uptrend" in price_trend(up, 1).reason
    assert price_trend(list(reversed(up)), 1).score < -0.5
    assert price_trend(up[:10], 1) is None


def test_iv_rank_filter_blocks_expensive_options():
    h = History()
    for i in range(19):
        h.add_iv("X", TODAY - timedelta(days=19 - i), 0.20 + 0.005 * i)
    h.add_iv("X", TODAY, 0.60)  # IV spiked today
    assert iv_rank(h.ivs("X", TODAY, 20)) == 1.0
    snap = StockSnapshot("X", OptionChain("X", 100, "t", [OptionStrike(
        100, EXP, OptionLeg(1000, 500, 0, 5, 1), OptionLeg(1600, 500, 0, 4, -1))]))
    free = StockSentimentAgent("X").decide(snap, today=TODAY)
    blocked = StockSentimentAgent("X").decide(snap, history=h, today=TODAY)
    assert free.action is Action.BUY_CALL and blocked.action is Action.HOLD
    assert any(c.name == "iv_filter" for c in blocked.components)


def test_history_only_returns_past():
    h = History()
    for i in range(30):
        h.add_close("X", TODAY + timedelta(days=i), 100 + i)
    assert h.closes("X", TODAY + timedelta(days=4), 20) == [100, 101, 102, 103, 104]
