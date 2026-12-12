from types import SimpleNamespace

import pytest
from requests import HTTPError

from scripts import gate_check_balances


@pytest.mark.parametrize("spot_forbidden", [False, True])
def test_balance_check_uses_only_read_endpoints(monkeypatch, capsys, spot_forbidden):
    calls = []

    def request(method, path, *, params):
        calls.append((method, path, params))
        if spot_forbidden:
            raise HTTPError("403 Forbidden")
        return [{"currency": "USDT", "available": "4000.25"}]

    def make_api(cfg, *, session):
        assert cfg.gate_host == "https://api.gateio.ws"
        assert session.max_redirects == 0
        return SimpleNamespace(
            cfg=cfg,
            _private_request=request,
            get_futures_account=lambda: dict(total="1000.25", available="900", unrealised_pnl="-10"),
        )

    monkeypatch.setattr(gate_check_balances, "GateIoFuturesRestApi", make_api)
    assert gate_check_balances.main([]) == int(spot_forbidden)
    assert calls == [("GET", "/spot/accounts", {"currency": "USDT"})]
    output = capsys.readouterr()
    assert "990.25 USDT" in output.out
    if spot_forbidden:
        assert "Spot balance check failed: 403 Forbidden" in output.err
    else:
        assert "4000.25 USDT" in output.out
