from datetime import datetime
from types import SimpleNamespace

from stock_agents.data.models import OptionChain, OptionLeg, OptionStrike, StockSnapshot
from stock_agents.sentiment.journal import PaperJournal
from stock_agents.sentiment.models import Action, Decision
from stock_agents.sentiment.monitor import IST, run_monitor


class Src:
    def __init__(self, put_px):
        self.put_px = put_px

    def snapshot(self, sym):
        return StockSnapshot(sym, OptionChain(sym, 1270, "t", [
            OptionStrike(1280, "29-Dec-2026", OptionLeg(last_price=5), OptionLeg(last_price=self.put_px))]))


def _setup(tmp_path):
    j = PaperJournal(tmp_path / "journal.json", 60, 40, 3)
    j.open_trade(Decision("RELIANCE", Action.BUY_PUT, -0.7, 1, []), 1280, "29-Dec-2026", 21.8, 1283, "2026-12-14T16:00")
    j.save()


def args(tmp_path, once=True):
    return SimpleNamespace(journal_dir=str(tmp_path), take_profit=60, stop_loss=40, interval=5,
                           open="09:15", close="15:30", once=once)


def test_monitor_closes_on_target_intraday(tmp_path):
    _setup(tmp_path)
    run_monitor(args(tmp_path), Src(35.0), clock=lambda: datetime(2026, 12, 15, 11, 0, tzinfo=IST))
    j = PaperJournal(tmp_path / "journal.json")
    assert not j.open and "take-profit 60% hit intraday" in j.closed[0].exit_reason
    assert (tmp_path / "JOURNAL.md").exists()


def test_monitor_marks_only_inside_band(tmp_path):
    _setup(tmp_path)
    run_monitor(args(tmp_path), Src(20.0), clock=lambda: datetime(2026, 12, 15, 11, 0, tzinfo=IST))
    j = PaperJournal(tmp_path / "journal.json")
    assert j.open["RELIANCE"].last_price == 20.0 and not j.closed


def test_monitor_loop_waits_for_open_and_stops_after_close(tmp_path):
    _setup(tmp_path)
    times = iter([datetime(2026, 12, 15, 9, 0, tzinfo=IST), datetime(2026, 12, 15, 9, 15, tzinfo=IST),
                  datetime(2026, 12, 15, 15, 31, tzinfo=IST)])
    slept = []
    run_monitor(args(tmp_path, once=False), Src(12.0), clock=lambda: next(times), sleep=slept.append)
    j = PaperJournal(tmp_path / "journal.json")
    assert slept[0] == 15 * 60 and "stop-loss 40% hit intraday" in j.closed[0].exit_reason
