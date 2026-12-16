import json
from datetime import date
from pathlib import Path

from stock_agents.agents.sentiment_team import SentimentTeam
from stock_agents.cli import main
from stock_agents.data.fixture import FixtureSource
from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike, StockSnapshot
from stock_agents.sentiment import Action, MarketContext, NewsItem, StockSentimentAgent
from stock_agents.sentiment.journal import PaperJournal
from stock_agents.sentiment.market import parse_all_indices
from stock_agents.sentiment.models import Decision, SignalComponent
from stock_agents.sentiment.news import FixtureNews, headline_score, is_quote_page, parse_rss
from stock_agents.sentiment.signals import option_build_up

SAMPLE = Path(__file__).parent / "fixtures" / "sample"
NEWS = Path(__file__).parent / "fixtures" / "news" / "sample_news.json"
EXP = "29-Dec-2026"


def leg(oi=1000, doi=0.0, price=10.0, chg=0.0):
    return OptionLeg(open_interest=oi, change_in_oi=doi, volume=0, last_price=price, change=chg)


def snap(call=None, put=None, spot=100.0):
    return StockSnapshot("TEST", OptionChain("TEST", spot, "t", [OptionStrike(100, EXP, call or leg(), put or leg())]))


# ---- signals ----------------------------------------------------------------------
def test_headline_score():
    assert headline_score("Infosys wins large deal") > 0
    assert headline_score("Shares plunge after weak results") < 0
    assert headline_score("Board meeting on Friday") == 0
    assert headline_score("Company does not miss estimates") > 0  # negation flips


def test_option_build_up_quadrants():
    assert option_build_up(snap(call=leg(doi=500, chg=2)), 1).score == 1.0    # call buying: bullish
    assert option_build_up(snap(call=leg(doi=500, chg=-2)), 1).score == -1.0  # call writing: bearish
    assert option_build_up(snap(put=leg(doi=500, chg=2)), 1).score == -1.0    # put buying: bearish
    assert option_build_up(snap(put=leg(doi=500, chg=-2)), 1).score == 1.0    # put writing: bullish
    assert option_build_up(snap(), 1) is None


def test_all_bullish_inputs_buy_call():
    s = snap(call=leg(1000, 100, chg=1), put=leg(1600, 500, chg=-1))
    d = StockSentimentAgent("TEST").decide(s, [NewsItem("TEST shares rally on record profit")], MarketContext(0.8))
    assert d.action is Action.BUY_CALL and d.coverage == 1.0  # no price history: trend and levels not counted


def test_all_bearish_inputs_buy_put():
    s = snap(call=leg(1000, 500, chg=-1), put=leg(600, 100, chg=1))
    d = StockSentimentAgent("TEST").decide(s, [NewsItem("TEST plunges after fraud probe")], MarketContext(-1.0))
    assert d.action is Action.BUY_PUT and d.score < -0.5


def test_too_little_data_holds():
    d = StockSentimentAgent("TEST").decide(StockSnapshot("TEST"), [NewsItem("TEST soars on record profit")])
    assert d.coverage < 0.4 and d.action is Action.HOLD


def test_market_context_from_all_indices():
    ctx = parse_all_indices({"data": [{"index": "NIFTY 50", "percentChange": 0.79, "last": 25921.8},
                                      {"index": "INDIA VIX", "percentChange": 2.2, "last": 14.85}]})
    assert ctx.index_pct_change == 0.79 and ctx.india_vix == 14.85


def test_quote_pages_filtered():
    assert is_quote_page(NewsItem("SBI Share Price Today Live Updates", "ET"))
    assert is_quote_page(NewsItem("State Bank of India (SBIN.NS)", "Yahoo Finance"))
    assert not is_quote_page(NewsItem("SBI raises Rs 10,000 crore via bonds", "Mint"))


def test_parse_rss():
    xml = """<rss><channel><item><title>SBI shares jump</title><source>ET</source>
    <pubDate>Fri, 11 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"""
    items = parse_rss(xml)
    assert items[0].headline == "SBI shares jump" and items[0].source == "ET"


# ---- team on sample data --------------------------------------------------------------
def test_one_agent_per_stock_on_sample():
    team = SentimentTeam(news=FixtureNews(NEWS), market=MarketContext(-0.4))
    res = team.run(FixtureSource(SAMPLE), ["TATASTEEL", "HDFCBANK", "SBIN"])
    assert [d.symbol for d in team.decisions] == ["TATASTEEL", "HDFCBANK", "SBIN"]
    actions = {d.symbol: d.action for d in team.decisions}
    assert actions == {"TATASTEEL": Action.BUY_PUT, "HDFCBANK": Action.BUY_CALL, "SBIN": Action.HOLD}
    assert [r.symbol for r in res.rankings["buy_call"]] == ["HDFCBANK"]
    assert set(team.chains) == {"TATASTEEL", "HDFCBANK", "SBIN"}


def test_news_failure_does_not_stop_agent():
    class Broken:
        def headlines(self, symbol):
            raise RuntimeError("offline")

    team = SentimentTeam(news=Broken())
    res = team.run(FixtureSource(SAMPLE), ["SBIN"])
    assert len(team.decisions) == 1 and any("news unavailable" in n for n in res.notes)


# ---- journal (paper option buys) ------------------------------------------------------
def decision(sym, action, **scores):
    comps = [SignalComponent(n, v, 0.2, n) for n, v in scores.items()]
    return Decision(sym, action, 0.5 if action is Action.BUY_CALL else -0.5, 1.0, comps)


def chain(sym, spot, call_px, put_px, strikes=(90, 100, 110), expiry=EXP):
    return OptionChain(sym, spot, "t", [OptionStrike(k, expiry, leg(price=call_px), leg(price=put_px)) for k in strikes])


def test_buy_call_opens_atm_and_win_steps_weight_up(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    j.update([decision("A", Action.BUY_CALL, news=0.8, opt_build_up=0.6, pcr=-0.5)], {"A": chain("A", 101, 10, 9)})
    pos = j.open["A"]
    assert (pos.side, pos.strike, pos.entry_price) == ("CALL", 100, 10)
    events = j.update([], {"A": chain("A", 105, 14, 6)})  # premium +40% > 30% target
    t = j.closed[0]
    assert "WIN" in events[0] and t.worked == ["news", "opt_build_up"] and t.pnl_pct == 40.0
    w = j.learned_weights({"news": 0.2, "opt_build_up": 0.3, "pcr": 0.15})
    assert w["news"] == round(0.2 * 1.03, 4) and w["pcr"] == 0.15  # pcr was not part of the call


def test_buy_put_loss_records_what_went_wrong(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    j.update([decision("B", Action.BUY_PUT, opt_build_up=-0.9, oi_flow=0.7)], {"B": chain("B", 100, 10, 10)})
    j.update([], {"B": chain("B", 104, 13, 7.5)})  # put premium -25% -> stop-loss 20%
    t = j.closed[0]
    assert t.side == "PUT" and t.outcome == "LOSS"
    assert t.went_wrong == ["opt_build_up"] and t.ignored_warnings == ["oi_flow"]
    assert "went wrong: opt_build_up" in t.lesson


def test_three_wins_three_steps_up_and_floor(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    for i in range(3):
        j.update([decision(f"S{i}", Action.BUY_CALL, news=0.9)], {f"S{i}": chain(f"S{i}", 100, 10, 10)})
        j.update([], {f"S{i}": chain(f"S{i}", 104, 14, 6)})
    assert j.input_stats()["news"]["steps"] == 3
    assert j.learned_weights({"news": 0.2})["news"] == round(0.2 * 1.09, 4)
    for i in range(40):  # many losses: weight floors at 0.25x, never zero
        j.update([decision(f"L{i}", Action.BUY_CALL, news=0.9)], {f"L{i}": chain(f"L{i}", 100, 10, 10)})
        j.update([], {f"L{i}": chain(f"L{i}", 97, 7, 13)})
    assert j.learned_weights({"news": 0.2})["news"] == 0.05


def test_flip_closes_persists_and_reopens_other_side(tmp_path):
    path = tmp_path / "j.json"
    j = PaperJournal(path, 30, 20, None)
    j.update([decision("C", Action.BUY_CALL, news=0.9)], {"C": chain("C", 100, 10, 10)})
    j.save()
    j2 = PaperJournal(path, 30, 20, None)
    events = j2.update([decision("C", Action.BUY_PUT, news=-0.9)], {"C": chain("C", 100.5, 11, 9.5)})
    assert "flipped to BUY PUT" in events[0] and j2.closed[0].outcome == "WIN"
    assert j2.open["C"].side == "PUT"
    assert "| news | 0.2 | 1 | 0 |" in j2.to_markdown({"news": 0.2, "pcr": 0.1})


def test_expired_option_settles_at_intrinsic(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    j.update([decision("D", Action.BUY_CALL, news=0.9)], {"D": chain("D", 100, 4, 4)})
    later = chain("D", 103, 5, 5, expiry="26-Jan-2027")  # old expiry gone from the chain
    events = j.update([], {"D": later}, today=date(2026, 12, 30))
    t = j.closed[0]
    assert t.exit_price == 3 and t.exit_reason.startswith("expired") and t.outcome == "LOSS"
    assert "CLOSE" in events[0]


def test_dropped_stock_manages_exit_but_takes_no_new_entry(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    j.update([decision("E", Action.BUY_CALL, news=0.9)], {"E": chain("E", 100, 10, 10)}, entry_symbols={"E"})
    # E dropped out of the picks; F is not picked either. E's open trade still exits on target.
    events = j.update([decision("E", Action.BUY_CALL, news=0.9), decision("F", Action.BUY_CALL, news=0.9)],
                      {"E": chain("E", 105, 14, 6), "F": chain("F", 100, 10, 10)}, entry_symbols={"G"})
    assert any("CLOSE WIN" in e for e in events)
    assert "E" not in j.open and "F" not in j.open


# ---- CLI ----------------------------------------------------------------------------------
def test_cli_pipeline(capsys):
    assert main(["pipeline", "--from-dir", str(SAMPLE), "--news-file", str(NEWS), "--nifty-change", "-0.4"]) == 0
    out = capsys.readouterr().out
    assert "TATASTEEL: BUY PUT" in out and "HDFCBANK: BUY CALL" in out


def test_cli_sentiment_json(capsys):
    assert main(["sentiment", "--from-dir", str(SAMPLE), "--no-news", "--symbols", "sbin", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["decisions"][0]["symbol"] == "SBIN"


def test_cli_daily_writes_journal(tmp_path, capsys):
    args = ["daily", "--from-dir", str(SAMPLE), "--news-file", str(NEWS), "--journal-dir", str(tmp_path)]
    assert main(args) == 0
    assert "OPEN  BUY PUT TATASTEEL" in capsys.readouterr().out
    md = (tmp_path / "JOURNAL.md").read_text()
    assert "## Signal weights" in md and "| TATASTEEL | PUT |" in md
    assert main(["journal", "--journal-dir", str(tmp_path)]) == 0
    assert "Open paper positions" in capsys.readouterr().out


def test_open_trade_is_marked_with_pnl(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 30, 20, None)
    j.update([decision("M", Action.BUY_CALL, news=0.9)], {"M": chain("M", 100, 10, 10)})
    events = j.update([], {"M": chain("M", 101, 11, 9)})
    assert events == ["MARK  M 100 CE 29-Dec-2026 10->11 (+10.0%)"]
    assert "| 11 | +10.0% |" in j.to_markdown({"news": 0.2})


def test_market_reason_shows_vix():
    from stock_agents.sentiment.signals import market_trend

    assert "VIX 14.85" in market_trend(MarketContext(0.79, 14.85), 1).reason


def test_news_relevance_filter():
    from stock_agents.sentiment.news import is_relevant

    assert is_relevant(NewsItem("Infosys wins $1bn deal"), "INFY")
    assert is_relevant(NewsItem("Adani Green commissions 1 GW solar plant"), "ADANIGREEN")
    assert is_relevant(NewsItem("Dixon Technologies shares surge"), "DIXON")
    assert not is_relevant(NewsItem("Gift Nifty signals gap-up opening for Indian market"), "ADANIENT")
    assert not is_relevant(NewsItem("Buy Adani Power Futures: SL 183 Tgt 195"), "ADANIGREEN")
    assert not is_relevant(NewsItem("Sensex ends higher on bank rally"), "SWIGGY")


def test_live_journal_time_exit_after_three_days(tmp_path):
    j = PaperJournal(tmp_path / "j.json")  # live defaults: 60/40 exits, 3-day hold
    j.update([decision("T", Action.BUY_CALL, news=0.9)], {"T": chain("T", 100, 10, 10)},
             now="2026-12-07T15:30", today=date(2026, 12, 7))
    assert j.update([], {"T": chain("T", 100, 11, 9)}, today=date(2026, 12, 8))[0].startswith("MARK")
    ev = j.update([], {"T": chain("T", 100, 11, 9)}, today=date(2026, 12, 9))
    assert "time exit after 3 days" in ev[0] and j.closed[0].pnl_pct == 10.0
