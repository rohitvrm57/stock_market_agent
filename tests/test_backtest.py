from datetime import date

from stock_agents.data.bhavcopy import parse_index_close, parse_option_bhavcopy
from stock_agents.sentiment.backtest import run_backtest

HDR = ("TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
       "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
       "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,"
       "Rsvd1,Rsvd2,Rsvd3,Rsvd4")


def row(d, sym, exp, k, typ, close, prev, spot, oi, doi, vol, inst="STO"):
    return (f"{d},{d},FO,NSE,{inst},1,,{sym},,{exp},{exp},{k},{typ},X,{close},{close},{close},{close},"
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


def test_backtest_replays_days_and_trades(tmp_path):
    # Day 1: AAA call buying (bullish) -> BUY CALL 100 CE at 5. Day 2: premium 7 (+40%) -> target hit.
    d1 = day("2026-12-07", 100, [
        row("2026-12-07", "AAA", "2026-12-29", 100, "CE", 5, 4, 100, 1000, 800, 5000),
        row("2026-12-07", "AAA", "2026-12-29", 100, "PE", 4, 4.5, 100, 2000, 100, 6000),
    ])
    d2 = day("2026-12-08", 103, [
        row("2026-12-08", "AAA", "2026-12-29", 100, "CE", 7, 5, 103, 1500, 500, 4000),
        row("2026-12-08", "AAA", "2026-12-29", 100, "PE", 3, 4, 103, 2100, 100, 3000),
    ])
    arch = FakeArchive({date(2026, 12, 7): d1, date(2026, 12, 8): d2})
    journal, log = run_backtest(arch, date(2026, 12, 5), date(2026, 12, 9), tmp_path)
    text = "\n".join(log)
    assert "OPEN  BUY CALL AAA 100 CE 29-Dec-2026 @ 5" in text
    assert journal.closed and journal.closed[0].outcome == "WIN" and journal.closed[0].pnl_pct == 40.0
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
        assert OrderedArchive.loaded == [date(2026, 12, 7), date(2026, 12, 8)]
    assert logs[0] == logs[1]  # day 1 identical regardless of day 2
