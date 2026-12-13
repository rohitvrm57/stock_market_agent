from pathlib import Path

from stock_agents.agents.options_activity import OptionsActivityAgent
from stock_agents.cli import main
from stock_agents.data.fixture import FixtureSource

SAMPLE = Path(__file__).parent / "fixtures" / "sample"


def run(rankings):
    return OptionsActivityAgent(top=3, rankings=rankings).run(FixtureSource(SAMPLE))


def symbols(result, name):
    return [r.symbol for r in result.rankings[name]]


def test_put_volume_uses_nearest_expiry_only():
    res = run(("put_volume",))
    assert symbols(res, "put_volume") == ["TATASTEEL", "HDFCBANK", "RELIANCE"]
    top = res.rankings["put_volume"][0]
    assert top.score == 15000 * 5  # 5 strikes, next-month rows excluded


def test_being_sold_needs_price_down_and_oi_up():
    res = run(("being_sold",))
    # HDFCBANK: price up; SBIN: OI down -> excluded.
    assert symbols(res, "being_sold") == ["TATASTEEL", "RELIANCE", "INFY"]
    assert res.rankings["being_sold"][0].metrics["fut_volume"] == 80000


def test_put_writing_excludes_put_unwinding():
    res = run(("put_writing",))
    assert "HDFCBANK" not in symbols(res, "put_writing")
    assert symbols(res, "put_writing")[0] == "TATASTEEL"


def test_cli_prints_top3(capsys):
    assert main(["options-activity", "--from-dir", str(SAMPLE)]) == 0
    out = capsys.readouterr().out
    assert "Top by put volume" in out and "Top being sold" in out
    assert "1. TATASTEEL" in out


def test_nse_client_survives_missing_futures(monkeypatch):
    import json

    from stock_agents.data.nse import NSEClient, NSEError

    raw = json.loads((SAMPLE / "SBIN.json").read_text())

    def fake_get(self, path, params=None):
        if path == "/api/master-quote":
            return ["SBIN", "RELIANCE", "SBIN"]
        if path == "/api/option-chain-contract-info":
            return {"expiryDates": ["30-Dec-2026"]}
        if path == "/api/option-chain-v3":
            return raw["option_chain"]
        raise NSEError(f"HTTP 404 for {path} (endpoint gone)")

    monkeypatch.setattr(NSEClient, "_get", fake_get)
    client = NSEClient()
    assert client.fo_symbols() == ["RELIANCE", "SBIN"]
    snap = client.snapshot("SBIN")
    assert snap.future is None and snap.chain.strikes

    res = OptionsActivityAgent(top=3).run(client, ["SBIN"])
    assert symbols(res, "put_volume") == ["SBIN"]
    assert res.rankings["being_sold"] == []
    assert any("No futures data" in n for n in res.notes)
