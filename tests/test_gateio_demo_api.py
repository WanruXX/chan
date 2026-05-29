import os
from decimal import Decimal

import pytest

from chan.config.settings import Config
from chan.gateio_api import GateIoFuturesRestApi, _load_dotenv_if_present


DEMO_HOST = "https://api-testnet.gateapi.io"
DEMO_KEY_ENV = "GATE_DEMO_API_KEY"
DEMO_SECRET_ENV = "GATE_DEMO_API_SECRET"


def _demo_cfg():
    return Config(
        gate_host=os.environ.get("GATE_DEMO_HOST", DEMO_HOST),
        gate_api_key_env=DEMO_KEY_ENV,
        gate_api_secret_env=DEMO_SECRET_ENV,
        gate_contract=os.environ.get("GATE_DEMO_CONTRACT", "ETH_USDT"),
        gate_kline_limit=3,
    )


@pytest.fixture(scope="module")
def demo_api():
    _load_dotenv_if_present()
    if not os.environ.get(DEMO_KEY_ENV) or not os.environ.get(DEMO_SECRET_ENV):
        pytest.skip(f"Set {DEMO_KEY_ENV} and {DEMO_SECRET_ENV} to run Gate.io demo API tests")
    cfg = _demo_cfg()
    return GateIoFuturesRestApi(cfg)


def test_demo_public_market_calls(demo_api):
    klines = demo_api.get_kline_data(limit=3)
    assert isinstance(klines, list)
    assert 1 <= len(klines) <= 3
    assert all({"t", "o", "h", "l", "c", "v"}.issubset(kline) for kline in klines)
    assert klines == sorted(klines, key=lambda entry: entry["t"])

    mark_price = demo_api._get_mark_price()
    assert isinstance(mark_price, Decimal)
    assert mark_price > 0

    contract_spec = demo_api._get_contract_spec()
    assert isinstance(contract_spec, dict)
    assert contract_spec.get("name") == demo_api.cfg.gate_contract


def test_demo_private_account_and_position_reads(demo_api):
    account = demo_api.get_futures_account()
    assert isinstance(account, dict)
    assert demo_api.cfg.gate_account_balance_field in account
    assert Decimal(str(account[demo_api.cfg.gate_account_balance_field])) >= 0

    position = demo_api.get_futures_position()
    if position is not None:
        assert isinstance(position, dict)
        assert position.get("contract") == demo_api.cfg.gate_contract
        assert "size" in position


def test_demo_leverage_write_call_is_explicitly_opted_in(demo_api):
    if os.environ.get("GATE_DEMO_ENABLE_WRITE_CALLS") != "1":
        pytest.skip("Set GATE_DEMO_ENABLE_WRITE_CALLS=1 to test demo write endpoints")

    result = demo_api._set_leverage()
    assert result is None or isinstance(result, dict)
