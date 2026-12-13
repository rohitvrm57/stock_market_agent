import json
from pathlib import Path

from stock_agents.agents.sentiment_team import SentimentTeam
from stock_agents.cli import main
from stock_agents.data.fixture import FixtureSource
from stock_agents.data.models import FuturesQuote, OptionChain, OptionLeg, OptionStrike, StockSnapshot
from stock_agents.sentiment import Action, MarketContext, NewsItem, StockSentimentAgent
from stock_agents.sentiment.news import FixtureNews, headline_score, parse_rss
from stock_agents.sentiment.signals import futures_build_up

SAMPLE = Path(__file__).parent / "fixtures" / "sample"
NEWS = Path(__file__).parent / "fixtures" / "news" / "sample_news.json"


def snap(pct=0.0, oi_change=0.0, put_oi=1000, call_oi=1000, put_chg=0.0, call_chg=0.0):
    chain = OptionChain("TEST", 100.0, "t", [
        OptionStrike(100, "e", call=OptionLeg(call_oi, call_chg), put=OptionLeg(put_oi, put_chg)),
    ])
    fut = FuturesQuote("TEST", "e", 100.0, pct, 10_000 + oi_change, oi_change)
    return StockSnapshot("TEST", chain, fut)


def test_headline_score():
    assert headline_score("Infosys wins large deal") > 0
    assert headline_score("Shares plunge after weak results") < 0
    assert headline_score("Board meeting on Friday") == 0
    assert headline_score("Company does not miss estimates") > 0  # negation flips


def test_build_up_quadrants():
    assert "long build-up" in futures_build_up(snap(2, 500), 1).reason
    assert futures_build_up(snap(2, 500), 1).score > 0
    assert futures_build_up(snap(-2, 500), 1).score < 0  # short build-up
    cover = futures_build_up(snap(2, -500), 1)
    assert 0 < cover.score < futures_build_up(snap(2, 500), 1).score  # short covering is milder


def test_all_bullish_inputs_buy():
    s = snap(pct=2, oi_change=800, put_oi=1600, call_oi=1000, put_chg=500, call_chg=-100)
    d = StockSentimentAgent("TEST").decide(s, [NewsItem("TEST shares rally on record profit")], MarketContext(0.8))
    assert d.action is Action.BUY
    assert d.coverage == 0.8  # no candle data in this snapshot


def test_all_bearish_inputs_sell():
    s = snap(pct=-2, oi_change=800, put_oi=600, call_oi=1000, put_chg=-100, call_chg=500)
    d = StockSentimentAgent("TEST").decide(s, [NewsItem("TEST plunges after fraud probe")], MarketContext(-1.0))
    assert d.action is Action.SELL
    assert d.score < -0.5


def test_mixed_inputs_hold():
    s = snap(pct=-2, oi_change=800, put_oi=1600, call_oi=1000, put_chg=500, call_chg=-100)
    d = StockSentimentAgent("TEST").decide(s, [NewsItem("TEST board meets")])
    assert d.action is Action.HOLD


def test_too_little_data_holds():
    d = StockSentimentAgent("TEST").decide(StockSnapshot("TEST"), [NewsItem("TEST soars on record profit")])
    assert d.coverage < 0.4
    assert d.action is Action.HOLD


def test_one_agent_per_stock_on_sample():
    team = SentimentTeam(news=FixtureNews(NEWS), market=MarketContext(-0.4))
    res = team.run(FixtureSource(SAMPLE), ["TATASTEEL", "INFY", "HDFCBANK"])
    assert [d.symbol for d in team.decisions] == ["TATASTEEL", "INFY", "HDFCBANK"]
    actions = {d.symbol: d.action for d in team.decisions}
    assert actions == {"TATASTEEL": Action.SELL, "INFY": Action.BUY, "HDFCBANK": Action.BUY}
    assert [r.symbol for r in res.rankings["buy"]] == ["INFY", "HDFCBANK"]


def test_news_failure_does_not_stop_agent():
    class Broken:
        def headlines(self, symbol):
            raise RuntimeError("offline")

    team = SentimentTeam(news=Broken())
    res = team.run(FixtureSource(SAMPLE), ["SBIN"])
    assert len(team.decisions) == 1
    assert any("news unavailable" in n for n in res.notes)


def test_parse_rss():
    xml = """<rss><channel><item><title>SBI shares jump</title><source>ET</source>
    <pubDate>Fri, 11 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"""
    items = parse_rss(xml)
    assert items[0].headline == "SBI shares jump" and items[0].source == "ET"


def test_cli_pipeline(capsys):
    assert main(["pipeline", "--from-dir", str(SAMPLE), "--news-file", str(NEWS), "--nifty-change", "-0.4"]) == 0
    out = capsys.readouterr().out
    assert "TATASTEEL: SELL" in out and "INFY: BUY" in out


def test_cli_sentiment_json(capsys):
    assert main(["sentiment", "--from-dir", str(SAMPLE), "--no-news", "--symbols", "infy", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["decisions"][0]["symbol"] == "INFY"


# ---- candle pattern -------------------------------------------------------
from stock_agents.sentiment.journal import PaperJournal  # noqa: E402
from stock_agents.sentiment.models import Decision, SignalComponent  # noqa: E402
from stock_agents.sentiment.signals import candle_pattern  # noqa: E402


def candle(o, h, l, c):
    return StockSnapshot("TEST", None, FuturesQuote("TEST", "e", c, 0.0, 100, 0, 0, o, h, l, None))


def test_candle_patterns():
    assert "bullish marubozu" in candle_pattern(candle(100, 110.2, 99.8, 110), 1).reason
    assert candle_pattern(candle(110, 110.2, 99.8, 100), 1).score == -1.0
    assert "hammer" in candle_pattern(candle(109, 110, 100, 109.5), 1).reason
    assert "shooting star" in candle_pattern(candle(101, 110, 100, 100.5), 1).reason
    assert candle_pattern(StockSnapshot("TEST"), 1) is None


def test_fixture_has_candles():
    s = FixtureSource(SAMPLE).snapshot("TATASTEEL")
    assert s.future.high == 153.5 and "marubozu" in candle_pattern(s, 1).reason


# ---- journal ----------------------------------------------------------------
def decision(sym, action, **scores):
    comps = [SignalComponent(n, v, 0.2, n) for n, v in scores.items()]
    return Decision(sym, action, 0.5 if action is Action.BUY else -0.5, 1.0, comps)


def test_win_records_what_worked_and_steps_weight_up(tmp_path):
    j = PaperJournal(tmp_path / "j.json", take_profit_pct=3, stop_loss_pct=2)
    j.update([decision("A", Action.BUY, news=0.8, candle=0.6, pcr=-0.5)], {"A": 100})
    assert j.open["A"].side == "LONG"
    events = j.update([], {"A": 104})
    assert "WIN" in events[0]
    t = j.closed[0]
    assert t.worked == ["news", "candle"] and t.pnl_pct == 4.0
    w = j.learned_weights({"news": 0.2, "candle": 0.2, "pcr": 0.1})
    assert w["news"] == round(0.2 * 1.1, 4) and w["pcr"] == 0.1  # pcr was not part of the call


def test_loss_records_what_went_wrong(tmp_path):
    j = PaperJournal(tmp_path / "j.json")
    j.update([decision("B", Action.SELL, build_up=-0.9, oi_flow=0.7)], {"B": 100})
    j.update([], {"B": 102.5})  # short loses 2.5% -> stop-loss
    t = j.closed[0]
    assert t.outcome == "LOSS" and t.went_wrong == ["build_up"] and t.ignored_warnings == ["oi_flow"]
    assert "went wrong: build_up" in t.lesson


def test_three_wins_three_steps_up_and_bounds(tmp_path):
    j = PaperJournal(tmp_path / "j.json")
    for i in range(3):
        j.update([decision(f"S{i}", Action.BUY, news=0.9)], {f"S{i}": 100})
        j.update([], {f"S{i}": 105})
    assert j.input_stats()["news"]["steps"] == 3
    assert j.learned_weights({"news": 0.2})["news"] == round(0.2 * 1.3, 4)
    for i in range(40):  # many losses: weight floors at 0.25x, never zero
        j.update([decision(f"L{i}", Action.BUY, news=0.9)], {f"L{i}": 100})
        j.update([], {f"L{i}": 95})
    assert j.learned_weights({"news": 0.2})["news"] == 0.05


def test_flip_closes_and_journal_persists(tmp_path):
    path = tmp_path / "j.json"
    j = PaperJournal(path)
    j.update([decision("C", Action.BUY, news=0.9)], {"C": 100})
    j.save()
    j2 = PaperJournal(path)
    events = j2.update([decision("C", Action.SELL, news=-0.9)], {"C": 101})
    assert "flipped to SELL" in events[0] and j2.closed[0].outcome == "WIN"
    assert j2.open["C"].side == "SHORT"  # flip also opens the new side
    assert "| news | 0.2 | 1 | 0 |" in j2.to_markdown({"news": 0.2, "pcr": 0.1})


def test_cli_daily_writes_journal(tmp_path, capsys):
    args = ["daily", "--from-dir", str(SAMPLE), "--news-file", str(NEWS), "--journal-dir", str(tmp_path)]
    assert main(args) == 0
    assert "OPEN  TATASTEEL SHORT" in capsys.readouterr().out
    md = (tmp_path / "JOURNAL.md").read_text()
    assert "## Signal weights" in md and "TATASTEEL" in md
    assert main(["journal", "--journal-dir", str(tmp_path)]) == 0
    assert "Open paper positions" in capsys.readouterr().out


# ---- bhavcopy futures + news filter ------------------------------------------
from stock_agents.data.bhavcopy import BhavcopyFutures, WithBhavcopyFutures, parse_bhavcopy  # noqa: E402
from stock_agents.sentiment.news import is_quote_page  # noqa: E402

UDIFF = """TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4
2026-12-11,2026-12-11,FO,NSE,STF,1,,SBIN,,2027-01-27,2027-01-27,,,SBIN27JANFUT,1150,1160,1140,1155,1155,1145,1141,1155,5000,100,900,0,0,F1,750,,,,,
2026-12-11,2026-12-11,FO,NSE,STF,2,,SBIN,,2026-12-29,2026-12-29,,,SBIN29DECFUT,1145,1152,1130,1150,1150,1140,1141,1150,90000000,1500000,45000,0,0,F1,750,,,,,
2026-12-11,2026-12-11,FO,NSE,STO,3,,SBIN,,2026-12-29,2026-12-29,1100,PE,SBIN29DEC1100PE,5,6,4,5,5,6,1141,5,100,10,999999,0,0,F1,750,,,,,
2026-12-11,2026-12-11,FO,NSE,IDF,4,,NIFTY,,2026-12-29,2026-12-29,,,NIFTY29DECFUT,1,1,1,1,1,1,1,1,1,1,1,0,0,F1,75,,,,,
"""
OLD = """INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,
FUTSTK,INFY,29-Dec-2026,0,XX,1850,1860,1820,1830,1830,3000,0,200000,-5000,11-DEC-2026,
"""


def test_parse_udiff_bhavcopy_picks_near_month_stock_future():
    q = parse_bhavcopy(UDIFF)
    assert set(q) == {"SBIN"}
    f = q["SBIN"]
    assert f.expiry == "2026-12-29" and f.last_price == 1150 and f.open_interest == 90000000
    assert f.change_in_oi == 1500000 and f.volume == 45000 and (f.open, f.high, f.low) == (1145, 1152, 1130)
    assert round(f.pct_change, 3) == round((1150 - 1140) / 1140 * 100, 3)


def test_parse_old_bhavcopy():
    f = parse_bhavcopy(OLD)["INFY"]
    assert f.last_price == 1830 and f.change_in_oi == -5000 and f.pct_change == 0.0  # no prev close column


def test_bhavcopy_walks_back_over_holidays_and_fills_future(tmp_path):
    from datetime import date

    (tmp_path / "fo_bhav_20261211.csv").write_text(UDIFF)  # Friday
    bc = BhavcopyFutures(cache_dir=tmp_path, on_date=date(2026, 12, 13), max_days_back=0)
    bc._download = lambda d, orig=bc._download: orig(d) if d == date(2026, 12, 11) else None
    bc.max_days_back = 3
    src = WithBhavcopyFutures(FixtureSource(SAMPLE), bc)
    snap = src.snapshot("SBIN")
    assert bc.trade_date == date(2026, 12, 11)
    assert snap.future.open_interest == 90000000 and snap.chain is not None
    assert src.snapshot("INFY").future.last_price == 1850  # not in bhavcopy: keeps original


def test_quote_pages_filtered():
    assert is_quote_page(NewsItem("SBI Share Price Today Live Updates", "ET"))
    assert is_quote_page(NewsItem("State Bank of India (SBIN.NS)", "Yahoo Finance"))
    assert not is_quote_page(NewsItem("SBI raises Rs 10,000 crore via bonds", "Mint"))
