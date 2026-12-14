from datetime import date

from stock_agents.data.bhavcopy import lot_sizes
from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike
from stock_agents.sentiment.backtest import period_table, settle_day, spread_contract
from stock_agents.sentiment.costs import leg_cost
from stock_agents.sentiment.journal import PaperJournal
from stock_agents.sentiment.models import Action, Decision

from test_backtest import day, row


def test_leg_cost_sell_side_pays_stt_buy_side_stamp():
    buy, sell = leg_cost(10, 500, sell=False), leg_cost(10, 500, sell=True)
    # turnover 5000: brokerage 20 + exch 1.775 + sebi 0.005, GST 18% -> 25.70; slippage 0.05*500 = 25
    assert buy == round(25.7004 + 0.15 + 25, 2)
    assert sell == round(25.7004 + 5.0 + 25, 2)
    assert leg_cost(100, 500, sell=False) > buy  # slippage scales with premium (0.5%)


def test_lot_sizes_from_bhavcopy():
    text = day("2026-12-08", 100, [row("2026-12-08", "AAA", "2026-12-29", 100, "CE", 5, 4, 101, 1, 1, 1)])
    assert lot_sizes(text) == {"AAA": 100}


def _chain():
    strikes = [OptionStrike(k, "29-Dec-2026", OptionLeg(last_price=max(1.0, 110 - k)),
                            OptionLeg(last_price=max(1.0, k - 90))) for k in (90, 95, 100, 105, 110)]
    return OptionChain("AAA", 101, "t", strikes)


def test_spread_contract_bull_put_and_bear_call():
    ch = _chain()
    assert spread_contract(Decision("AAA", Action.BUY_CALL, 0.5, 1, []), ch) == ("PUT", 100, 90, "29-Dec-2026")
    # bear call: short 105, two steps out would be 115 -> not listed -> None
    assert spread_contract(Decision("AAA", Action.BUY_PUT, -0.5, 1, []), ch) is None
    assert spread_contract(Decision("AAA", Action.BUY_PUT, -0.5, 1, []), ch, width_steps=1) == \
        ("CALL", 105, 110, "29-Dec-2026")


def _spread_journal(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    d = Decision("AAA", Action.BUY_CALL, 0.5, 1.0, [])
    j.open_spread(d, 100, 90, "29-Dec-2026", 4.0, 101, "2026-12-07T09:15", lot=100, entry_cost=50)
    return j


def test_spread_take_profit_and_rupee_pnl(tmp_path):
    j = _spread_journal(tmp_path)
    pos = j.open["AAA"]
    assert pos.max_risk == (10 - 4) * 100
    quotes = {("AAA", 100, "29-Dec-2026", "PUT"): (2, 2, 1.5, 1.8),
              ("AAA", 90, "29-Dec-2026", "PUT"): (0.2, 0.2, 0.1, 0.1)}
    settle_day(j, quotes, {}, date(2026, 12, 8), "o", "c", spread_tp=50)
    t = j.closed[0]
    assert t.exit_price == 1.7 and t.outcome == "WIN" and "took 50%" in t.exit_reason
    assert t.pnl_rupees == round((4 - 1.7) * 100 - 50, 2) and t.costs == 50


def test_spread_stop_with_costs(tmp_path):
    j = _spread_journal(tmp_path)
    quotes = {("AAA", 100, "29-Dec-2026", "PUT"): (9, 10, 8, 9.5),
              ("AAA", 90, "29-Dec-2026", "PUT"): (1.5, 2, 1, 1.4)}
    settle_day(j, quotes, {}, date(2026, 12, 8), "o", "c", with_costs=True, spread_sl=100)
    t = j.closed[0]
    exit_cost = leg_cost(9.5, 100, sell=False) + leg_cost(1.4, 100, sell=True)
    assert t.exit_price == 8.1 and "stop" in t.exit_reason and t.outcome == "LOSS"
    assert t.costs == round(50 + exit_cost, 2)
    assert t.pnl_rupees == round((4 - 8.1) * 100 - 50 - exit_cost, 2)


def test_spread_expires_at_intrinsic(tmp_path):
    j = _spread_journal(tmp_path)
    settle_day(j, {}, {"AAA": 95}, date(2026, 12, 29), "o", "c")
    assert j.closed[0].exit_price == 5  # put 100 worth 5, put 90 worth 0


def test_period_table_groups_by_quarter(tmp_path):
    j = _spread_journal(tmp_path)
    j.close("AAA", 1.0, "2026-12-10T15:30", "test")
    md = period_table(j.closed)
    assert "| 2026 Q4 | 1 | 100% |" in md and "+250" in md


def test_split_at_expiry_does_not_book_fake_profit(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    j.open_trade(Decision("H", Action.BUY_PUT, -0.5, 1.0, []), 1000, "30-Sep-2025", 29.35, 1950, "2025-09-20T09:15")
    j.open["H"].last_price = 25.0
    settle_day(j, {}, {"H": 951}, date(2025, 9, 30), "o", "c")  # stock halved by a bonus, strike not adjusted
    t = j.closed[0]
    assert t.exit_price == 25.0 and "split/bonus" in t.exit_reason


def test_spread_risk_floor():
    j = PaperJournal("/tmp/unused.json", 30, 20, None)
    j.open_spread(Decision("R", Action.BUY_CALL, 0.5, 1, []), 100, 80, "29-Dec-2026", 19.9, 101, "t", 1, 0)
    assert j.open["R"].max_risk == 5.0  # a quarter of the 20-point width, not 0.1


def test_hold_to_expiry_worthless_spread_pays_no_exit_cost(tmp_path):
    j = _spread_journal(tmp_path)
    quotes = {("AAA", 100, "29-Dec-2026", "PUT"): (0.5, 0.5, 0.1, 0.1),
              ("AAA", 90, "29-Dec-2026", "PUT"): (0.05, 0.05, 0.05, 0.05)}
    # day before expiry: normally "closed before expiry"; held instead (and TP off)
    settle_day(j, quotes, {"AAA": 110}, date(2026, 12, 28), "o", "c", with_costs=True, spread_tp=0,
               hold_to_expiry=True, max_hold_days=3, days_held={"AAA": 5})
    assert "AAA" in j.open
    settle_day(j, quotes, {"AAA": 110}, date(2026, 12, 29), "o", "c", with_costs=True, hold_to_expiry=True)
    t = j.closed[0]
    assert t.exit_price == 0 and "held to expiry" in t.exit_reason and t.costs == 50


def test_hold_to_expiry_itm_settlement_cost(tmp_path):
    from stock_agents.sentiment.backtest import settlement_cost

    j = _spread_journal(tmp_path)
    settle_day(j, {}, {"AAA": 95}, date(2026, 12, 29), "o", "c", with_costs=True, hold_to_expiry=True)
    t = j.closed[0]
    assert t.exit_price == 5 and t.costs == round(50 + settlement_cost(5, 0, 100), 2)


def test_expired_spread_with_no_stock_price_closes(tmp_path):
    j = _spread_journal(tmp_path)
    j.open["AAA"].last_price = 2.5
    settle_day(j, {}, {}, date(2026, 12, 28), "o", "c")  # before expiry: kept
    assert "AAA" in j.open
    settle_day(j, {}, {}, date(2026, 12, 30), "o", "c")  # after expiry, symbol gone (demerger)
    assert j.closed[0].exit_price == 2.5 and "symbol change" in j.closed[0].exit_reason
