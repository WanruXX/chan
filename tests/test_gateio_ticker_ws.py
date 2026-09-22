from decimal import Decimal

from chan.config.settings import Config
from chan.gateio_api import GateIoFuturesRestApi


class ResponseStub:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class SessionStub:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        return ResponseStub(self.payload)


def test_gateio_ticker_uses_contract_query_and_returns_first_payload():
    session = SessionStub([
        {"contract": "ETH_USDT", "mark_price": "123.45", "last": "123.40"},
    ])
    cfg = Config(gate_contract="ETH_USDT")
    api = GateIoFuturesRestApi(cfg, session=session, api_key="key", api_secret="secret")

    ticker = api.get_futures_ticker()

    assert ticker["contract"] == "ETH_USDT"
    assert session.calls[0]["params"] == {"contract": "ETH_USDT"}


def test_mark_price_prefers_ticker_mark_price():
    session = SessionStub({"contract": "ETH_USDT", "mark_price": "123.45", "last": "120"})
    api = GateIoFuturesRestApi(Config(), session=session, api_key="key", api_secret="secret")

    assert api._get_mark_price() == Decimal("123.45")
