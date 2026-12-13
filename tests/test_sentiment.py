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
    assert d.coverage == 1.0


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
    assert actions == {"TATASTEEL": Action.SELL, "INFY": Action.BUY, "HDFCBANK": Action.HOLD}
    assert [r.symbol for r in res.rankings["buy"]] == ["INFY"]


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
