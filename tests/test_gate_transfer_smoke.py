from types import SimpleNamespace

import pytest
from requests import Timeout

from scripts import gate_transfer_smoke


_ARGS = ["--direction", "spot-to-futures", "--amount", "1000", "--id", "chan-smoke-in-001"]


def test_preview_never_initializes_gate(monkeypatch, capsys):
    monkeypatch.setattr(gate_transfer_smoke, "GateIoFuturesRestApi", lambda _: pytest.fail("No Gate in preview"))
    assert gate_transfer_smoke.main(_ARGS) == 0
    assert "no request sent" in capsys.readouterr().out


@pytest.mark.parametrize(("flag", "direction", "source", "destination"), [
    ("--submit", "spot-to-futures", "spot", "futures"),
    ("--submit", "futures-to-spot", "futures", "spot"),
    ("--status", "spot-to-futures", "spot", "futures"),
])
def test_transfer_verifies_the_same_id(monkeypatch, flag, direction, source, destination):
    calls = []

    def request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return dict(status="success", tx_id="123", currency="USDT", amount="1000",
                    from_account=source, to_account=destination, settle="usdt")

    api = SimpleNamespace(_private_request=request, session=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(gate_transfer_smoke, "GateIoFuturesRestApi", lambda _: api)
    assert gate_transfer_smoke.main(["--direction", direction, *_ARGS[2:], flag]) == 0
    params = {"tx_id": "123"} if flag == "--submit" else {"client_order_id": "chan-smoke-in-001"}
    lookup = ("GET", "/wallet/order_status", {"params": params})
    submission = ("POST", "/wallet/transfers", {"json_body": {
        "currency": "USDT", "from": source, "to": destination, "amount": "1000",
        "settle": "usdt", "client_order_id": "chan-smoke-in-001",
    }})
    assert calls == ([submission, lookup] if flag == "--submit" else [lookup])


def test_lost_transfer_response_does_not_retry(monkeypatch, capsys):
    methods = []

    def request(method, path, **kwargs):
        methods.append(method)
        raise Timeout("Lost transfer response")

    api = SimpleNamespace(_private_request=request, session=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(gate_transfer_smoke, "GateIoFuturesRestApi", lambda _: api)
    assert gate_transfer_smoke.main([*_ARGS, "--submit"]) == 1
    assert methods == ["POST"]
    assert "--status and the same ID" in capsys.readouterr().err


def test_status_by_transaction_id_never_submits(monkeypatch):
    def request(method, path, *, params):
        assert (method, path, params) == ("GET", "/wallet/order_status", {"tx_id": "123"})
        return dict(status="success", tx_id="123", currency="USDT", amount="1000",
                    from_account="spot", to_account="futures", settle="usdt")

    api = SimpleNamespace(_private_request=request, session=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(gate_transfer_smoke, "GateIoFuturesRestApi", lambda _: api)
    assert gate_transfer_smoke.main([*_ARGS, "--status", "--tx-id", "123"]) == 0
