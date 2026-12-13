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
