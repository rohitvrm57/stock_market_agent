from datetime import date, timedelta

from stock_agents.data.bhavcopy import parse_index_close, parse_option_bhavcopy
from stock_agents.sentiment.backtest import run_backtest

HDR = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
       "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
       "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,"
       "Rsvd1,Rsvd2,Rsvd3,Rsvd4")


def row(d, sym, exp, k, typ, close, prev, spot, oi, doi, vol, inst="STO", opn=None):
    opn = close if opn is None else opn
    return (f"{d},{d},FO,NSE,{inst},1,,{sym},,{exp},{exp},{k},{typ},X,{opn},{close},{close},{close},"
            f"{close},{prev},{spot},{close},{oi},{doi},{vol},0,0,F1,100,,,,,")


def day(d, spot, rows):
    return "\n".join([HDR] + rows) + "\n"


def test_parse_option_bhavcopy_nearest_expiry_and_premium_change():
    text = day("2026-12-08", 100, [
        row("2026-12-08", "AAA", "2026-12-29", 100, "CE", 5, 4, 101, 1000, 200, 50),
        row("2026-12-08", "AAA", "2026-12-29", 100, "PE", 4, 5, 101, 900, -50, 40),
        row("2026-12-08", "AAA", "2027-01-26", 100, "CE", 9, 9, 101, 10, 1, 1),
        row("2026-12-08", "AAA", "2026-12-29", 0, "", 101, 100, 101, 5000, 10, 9, inst="STF"),
    ])
    ch = parse_option_bhavcopy(text, date(2026, 12, 8))["AAA"]
    assert ch.underlying_price == 101 and len(ch.strikes) == 1
    st = ch.strikes[0]
    assert st.expiry == "29-Dec-2026" and st.call.last_price == 5 and st.call.change == 1
    assert st.put.change == -1 and st.put.change_in_oi == -50


def test_parse_index_close():
    text = ("Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,"
            "Points Change,Change(%),Volume\nNifty 50,08-12-2026,1,1,1,25900,100,0.39,1\n"
            "India VIX,08-12-2026,1,1,1,14.2,0,1.1,0\n")
    assert parse_index_close(text) == (0.39, 14.2)


class FakeArchive:
    def __init__(self, files):
        self.files = files

    def fo(self, d):
        return self.files.get(d)

    def indices(self, d):
        return None


def test_backtest_fills_at_next_open_and_settles(tmp_path):
    # Day 1 close: AAA call buying (bullish) -> order BUY CALL 100 CE for the next open.
    # Day 2: opens at 5.5 (fill), high 7.7 -> +30% target 7.15 hit intraday.
    d1 = day("2026-12-07", 100, [
        row("2026-12-07", "AAA", "2026-12-29", 100, "CE", 5, 4, 100, 1000, 800, 5000),
        row("2026-12-07", "AAA", "2026-12-29", 100, "PE", 4, 4.5, 100, 2000, 100, 6000),
    ])
    d2 = day("2026-12-08", 103, [
        row("2026-12-08", "AAA", "2026-12-29", 100, "CE", 7.7, 5, 103, 1500, 500, 4000, opn=5.5),
        row("2026-12-08", "AAA", "2026-12-29", 100, "PE", 3, 4, 103, 2100, 100, 3000),
    ])
    arch = FakeArchive({date(2026, 12, 7): d1, date(2026, 12, 8): d2})
    journal, log = run_backtest(arch, date(2026, 12, 5), date(2026, 12, 9), tmp_path)
    text = "\n".join(log)
    assert "ORDER OPEN AAA 100 CE (BUY CALL) -> next open" in text
    assert "OPEN  BUY CALL AAA 100 CE 29-Dec-2026 @ 5.5 (paper)" in text  # not day 1's close of 5
    t = journal.closed[0]
    assert t.entry_price == 5.5 and t.exit_price == 7.15 and t.outcome == "WIN" and t.entry_time.startswith("2026-12-08T09:15")
    md = (tmp_path / "BACKTEST.md").read_text()
    assert "# Backtest 2026-12-07 to 2026-12-08 (2 trading days)" in md and "| opt_build_up |" in md


def test_no_lookahead(tmp_path):
    """Day 1's decisions must not change when day 2's prices change, and day 2 loads only after day 1."""
    d1 = day("2026-12-07", 100, [
        row("2026-12-07", "AAA", "2026-12-29", 100, "CE", 5, 4, 100, 1000, 800, 5000),
        row("2026-12-07", "AAA", "2026-12-29", 100, "PE", 4, 4.5, 100, 2000, 100, 6000),
    ])

    def d2(call_px):
        return day("2026-12-08", 100, [
            row("2026-12-08", "AAA", "2026-12-29", 100, "CE", call_px, 5, 100, 1500, 500, 4000),
            row("2026-12-08", "AAA", "2026-12-29", 100, "PE", 4, 4, 100, 2100, 100, 3000),
        ])

    class OrderedArchive(FakeArchive):
        loaded = []

        def fo(self, d):
            self.loaded.append(d)
            return super().fo(d)

    logs = []
    for px in (1, 9):  # day 2 crashes or soars
        arch = OrderedArchive({date(2026, 12, 7): d1, date(2026, 12, 8): d2(px)})
        OrderedArchive.loaded = []
        _, log = run_backtest(arch, date(2026, 12, 7), date(2026, 12, 8), tmp_path / str(px))
        logs.append(log[: log.index(next(line for line in log if "Tue 08 Dec" in line))])
        assert [x for x in OrderedArchive.loaded if x >= date(2026, 12, 7)] == [date(2026, 12, 7), date(2026, 12, 8)]
    assert logs[0] == logs[1]  # day 1 identical regardless of day 2


def test_flip_exits_and_reverses_at_next_open(tmp_path):
    bull = lambda dt, ce_open=None: [  # noqa: E731  call buying
        row(dt, "AAA", "2026-12-29", 100, "CE", 5, 4, 100, 1000, 800, 5000, opn=ce_open),
        row(dt, "AAA", "2026-12-29", 100, "PE", 4, 4.5, 100, 2000, 100, 6000),
    ]
    bear = [  # call writing + put buying, premiums barely moved vs entry
        row("2026-12-08", "AAA", "2026-12-29", 100, "CE", 4.9, 5, 100, 1000, 900, 5000, opn=5),
        row("2026-12-08", "AAA", "2026-12-29", 100, "PE", 4.2, 4, 100, 500, 900, 6000),
    ]
    d3 = [
        row("2026-12-09", "AAA", "2026-12-29", 100, "CE", 4.6, 4.9, 100, 1000, 10, 5000, opn=4.8),
        row("2026-12-09", "AAA", "2026-12-29", 100, "PE", 4.4, 4.2, 100, 500, 10, 6000, opn=4.3),
    ]
    arch = FakeArchive({date(2026, 12, 7): day("2026-12-07", 100, bull("2026-12-07")),
                        date(2026, 12, 8): day("2026-12-08", 100, bear),
                        date(2026, 12, 9): day("2026-12-09", 100, d3)})
    journal, log = run_backtest(arch, date(2026, 12, 7), date(2026, 12, 9), tmp_path)
    t = journal.closed[0]
    assert t.side == "CALL" and t.exit_price == 4.8 and "flipped to BUY PUT, filled at open" in t.exit_reason
    put = journal.closed[1]  # the reversed trade, still open on the last day: closed at its last mark
    assert put.side == "PUT" and put.entry_price == 4.3 and put.exit_reason == "end of backtest, closed at last mark"
    assert not journal.open


def test_daily_review_updates_weights_used_next_day(tmp_path):
    d1 = day("2026-12-07", 100, [
        row("2026-12-07", "AAA", "2026-12-29", 100, "CE", 5, 4, 100, 1000, 800, 5000),
        row("2026-12-07", "AAA", "2026-12-29", 100, "PE", 4, 4.5, 100, 2000, 100, 6000),
    ])
    d2 = day("2026-12-08", 103, [
        row("2026-12-08", "AAA", "2026-12-29", 100, "CE", 7.7, 5, 103, 1500, 500, 4000, opn=5.5),
        row("2026-12-08", "AAA", "2026-12-29", 100, "PE", 3, 4, 103, 2100, 100, 3000),
    ])
    journal, log = run_backtest(FakeArchive({date(2026, 12, 7): d1, date(2026, 12, 8): d2}),
                                date(2026, 12, 7), date(2026, 12, 8), tmp_path)
    text = "\n".join(log)
    assert "REVIEW no trades closed today" in text and "REVIEW WIN AAA 100 CE" in text
    assert "changed: opt_build_up 0.2->0.206" in text
    rows = (tmp_path / "weights_history.csv").read_text().splitlines()
    assert rows[0].startswith("date,closed,wins,levels,opt_build_up") and rows[2].startswith("2026-12-08,1,1,0.35,0.206")
    assert "## Weights over time" in (tmp_path / "BACKTEST.md").read_text()


def test_next_day_decisions_use_reviewed_weights(tmp_path, monkeypatch):
    """The sentiment team built on day 2 must see the weights after day 2's review."""
    from stock_agents.agents import sentiment_team

    seen = []
    orig = sentiment_team.SentimentTeam.__init__

    def spy(self, *a, **kw):
        orig(self, *a, **kw)
        seen.append(dict(self.weights))

    monkeypatch.setattr(sentiment_team.SentimentTeam, "__init__", spy)
    test_daily_review_updates_weights_used_next_day(tmp_path)
    assert seen[0]["opt_build_up"] == 0.2 and seen[1]["opt_build_up"] == 0.206


def test_expiry_day_rolls_new_trades_and_settles_old(tmp_path):
    text = day("2026-12-29", 100, [
        row("2026-12-29", "AAA", "2026-12-29", 100, "CE", 0.5, 1, 100, 10, 0, 1),
        row("2026-12-29", "AAA", "2027-01-26", 100, "CE", 6, 5, 100, 1000, 10, 50),
    ])
    ch = parse_option_bhavcopy(text, date(2026, 12, 29))["AAA"]
    assert {st.expiry for st in ch.strikes} == {"26-Jan-2027"}


def test_settle_day_intraday_stop_gap_and_expiry(tmp_path):
    from stock_agents.sentiment.backtest import settle_day
    from stock_agents.sentiment.journal import PaperJournal
    from stock_agents.sentiment.models import Action, Decision

    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    dec = Decision("A", Action.BUY_CALL, 0.5, 1.0, [])
    for sym in ("A", "B", "C"):
        j.open_trade(Decision(sym, Action.BUY_CALL, 0.5, 1.0, []), 100, "29-Dec-2026", 10, 100, "2026-12-07T09:15")
    quotes = {("A", 100, "29-Dec-2026", "CALL"): (10, 10.5, 7.5, 9),    # low 7.5 <= stop 8 -> exit at 8
              ("B", 100, "29-Dec-2026", "CALL"): (6, 7, 5, 6.5),        # gapped below stop -> exit at open 6
              ("C", 100, "29-Dec-2026", "CALL"): (10, 11, 9.5, 10.4)}   # no exit -> mark 10.4
    ev = settle_day(j, quotes, {}, date(2026, 12, 8), "o", "c")
    exits = {t.symbol: (t.exit_price, t.exit_reason) for t in j.closed}
    assert exits["A"] == (8.0, "stop-loss 20% hit intraday")
    assert exits["B"][0] == 6 and "gapped" in exits["B"][1]
    assert j.open["C"].last_price == 10.4 and any(e.startswith("MARK") for e in ev)
    del dec


def test_min_premium_and_near_expiry_roll():
    from stock_agents.sentiment.journal import PaperJournal
    from stock_agents.sentiment.models import Action, Decision

    text = day("2026-12-24", 100, [
        row("2026-12-24", "AAA", "2026-12-29", 100, "PE", 1.2, 1, 100, 10, 0, 1),  # 5 days left: skipped
        row("2026-12-24", "AAA", "2027-01-26", 100, "PE", 6, 5, 100, 1000, 10, 50),
        row("2026-12-24", "AAA", "2027-01-26", 90, "PE", 1.5, 1, 100, 1000, 10, 50),
    ])
    ch = parse_option_bhavcopy(text, date(2026, 12, 24), min_days_to_expiry=7)["AAA"]
    assert {st.expiry for st in ch.strikes} == {"26-Jan-2027"}
    dec = Decision("AAA", Action.BUY_PUT, -0.5, 1.0, [])
    assert PaperJournal.entry_contract(dec, ch) == (100, "26-Jan-2027", 6)
    ch.strikes = [st for st in ch.strikes if st.strike == 90]  # only a Rs 1.5 option left
    assert PaperJournal.entry_contract(dec, ch) is None


def test_weights_recover_with_recent_window(tmp_path):
    from stock_agents.sentiment.journal import PaperJournal
    from stock_agents.sentiment.models import Action, Decision, SignalComponent

    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    comps = [SignalComponent("news", 0.9, 0.2, "x")]

    def trade(i, win):
        j.open_trade(Decision(f"S{i}", Action.BUY_CALL, 0.5, 1.0, comps), 100, "29-Dec-2026", 10, 100, "t")
        j.close(f"S{i}", 14 if win else 7, "t", "x")

    for i in range(30):
        trade(i, False)
    assert j.learned_weights({"news": 0.2})["news"] == round(0.2 * 0.25, 4)  # 1 - 0.03*30 -> floor
    for i in range(30, 60):
        trade(i, True)  # the old losses roll out of the 30-trade window
    assert j.learned_weights({"news": 0.2})["news"] == round(0.2 * 1.9, 4)


def test_invert_flips_options_signals():
    from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike, StockSnapshot
    from stock_agents.sentiment import Action, StockSentimentAgent

    s = StockSnapshot("T", OptionChain("T", 100, "t", [OptionStrike(
        100, "29-Dec-2026", OptionLeg(1000, 500, 0, 10, -1), OptionLeg(600, 100, 0, 10, 1))]))
    assert StockSentimentAgent("T").decide(s).action is Action.BUY_PUT
    inv = StockSentimentAgent("T", invert=frozenset({"opt_build_up", "oi_flow", "pcr"})).decide(s)
    assert inv.action is Action.BUY_CALL and "[read inverted]" in inv.components[0].reason


def test_max_hold_days_time_exit(tmp_path):
    from stock_agents.sentiment.backtest import settle_day
    from stock_agents.sentiment.journal import PaperJournal
    from stock_agents.sentiment.models import Action, Decision

    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    j.open_trade(Decision("A", Action.BUY_CALL, 0.5, 1.0, []), 100, "29-Dec-2026", 10, 100, "2026-12-07T09:15")
    q = {("A", 100, "29-Dec-2026", "CALL"): (10, 11, 9, 10.5)}
    settle_day(j, q, {}, date(2026, 12, 8), "o", "c", {"A": 2}, max_hold_days=3)
    assert "A" in j.open
    settle_day(j, q, {}, date(2026, 12, 9), "o", "c", {"A": 3}, max_hold_days=3)
    assert j.closed[0].exit_reason == "time exit after 3 days" and j.closed[0].exit_price == 10.5


def test_warmup_history_comes_only_from_days_before_start(tmp_path):
    import stock_agents.sentiment.history as hist

    seen = []
    orig = hist.History.add_day

    def spy(self, d, spots, chains):
        seen.append(d)
        orig(self, d, spots, chains)

    hist.History.add_day = spy
    try:
        warm = {date(2026, 12, 1) + timedelta(days=i): day("x", 100, [
            row((date(2026, 12, 1) + timedelta(days=i)).isoformat(), "AAA", "2026-12-29", 100, "CE", 5, 5, 100 + i,
                10, 0, 1)]) for i in range(7)}
        run_backtest(FakeArchive(warm), date(2026, 12, 7), date(2026, 12, 7), tmp_path, warmup_days=6)
    finally:
        hist.History.add_day = orig
    assert seen and max(seen) <= date(2026, 12, 7) and all(s >= date(2026, 12, 1) for s in seen)
