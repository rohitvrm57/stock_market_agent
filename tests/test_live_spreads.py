from datetime import date

from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike
from stock_agents.sentiment.journal import PaperJournal
from stock_agents.sentiment.live_spreads import update_spreads
from stock_agents.sentiment.models import Action, Decision


def chain(spot, put_px):
    return OptionChain("SUN", spot, "t", [OptionStrike(k, "29-Dec-2026", OptionLeg(last_price=1),
                                                       OptionLeg(last_price=put_px.get(k, 1)))
                                          for k in (1880, 1900, 1920, 1940, 1960, 1980, 2000)])


def test_live_spread_opens_on_strong_score_and_skips_weak(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 60, 40, None)
    ch = {"SUN": chain(1990, {1980: 28.15, 1900: 7.05})}
    weak = [Decision("SUN", Action.BUY_CALL, 0.3, 1, [])]
    ev = update_spreads(j, weak, ch, {"SUN": 350}, "2026-12-14T16:00", date(2026, 12, 14), {"SUN"})
    assert not j.open and "below 0.5" in ev[0]
    strong = [Decision("SUN", Action.BUY_CALL, 0.6, 1, [])]
    update_spreads(j, strong, ch, {"SUN": 350}, "2026-12-14T16:00", date(2026, 12, 14), {"SUN"})
    p = j.open["SUN"]
    assert (p.kind, p.side, p.strike, p.long_strike, p.lot) == ("spread", "BULL", 1980, 1900, 350)
    assert p.entry_price == 21.1 and p.costs > 0


def test_live_spread_stop_and_expiry(tmp_path):
    j = PaperJournal(tmp_path / "j.json", 60, 40, None)
    j.open_spread(Decision("SUN", Action.BUY_CALL, 0.6, 1, []), 1980, 1900, "29-Dec-2026", 21.1, 1990, "t", 350, 129)
    update_spreads(j, [], {"SUN": chain(1950, {1980: 40, 1900: 3})}, {}, "n", date(2026, 12, 20), None)
    assert "SUN" in j.open  # 37 < 2 x 21.1
    update_spreads(j, [], {"SUN": chain(1930, {1980: 50, 1900: 4})}, {}, "n", date(2026, 12, 21), None)
    assert "stop" in j.closed[0].exit_reason
    j.open_spread(Decision("SUN", Action.BUY_CALL, 0.6, 1, []), 1980, 1900, "29-Dec-2026", 21.1, 1990, "t", 350, 129)
    update_spreads(j, [], {"SUN": chain(2010, {})}, {}, "n", date(2026, 12, 29), None)
    t = j.closed[-1]
    assert t.exit_price == 0 and "held to expiry" in t.exit_reason and t.outcome == "WIN"
