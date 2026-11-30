from decimal import Decimal
from dataclasses import replace

import pytest
import torch

from chan.config.settings import Config
from chan.gateio_api import GateIoFuturesRestApi
from chan.trading_executor import TradeDecision
from chan.utils.utilities import FEAT_NUM, FeatureCalculationResult, TradeStatus


class CapturingGateApi(GateIoFuturesRestApi):
    def __init__(self, cfg):
        super().__init__(cfg, session=None, api_key="key", api_secret="secret")
        self.requests = []

    def _private_request(self, method, path, params=None, json_body=None):
        self.requests.append({"method": method, "path": path, "params": params, "json_body": json_body})
        if path.endswith("/orders"):
            return {"id": "order-1"}
        return None

    def _get_mark_price(self):
        raise AssertionError("Maker entries must use the signal candle price, not a new ticker")

    def _get_contract_spec(self):
        return {"quanto_multiplier": "1", "order_size_min": 1}


def _decision():
    return TradeDecision(
        should_close=False,
        should_enter=True,
        trade_status=TradeStatus.LONG,
        transition_type="t3_t1",
        feature_result=FeatureCalculationResult(
            features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
            candidate_ids=torch.empty(0, dtype=torch.long),
        ),
        stop_loss_price=99.0,
        take_profit_price=101.0,
        entry_price=100.0,
        account_balance=Decimal("100"),
    )


def test_default_position_leverage_and_fee_rates_match_notebook():
    cfg = Config()

    assert cfg.gate_entry_balance_fraction == 0.10
    assert cfg.gate_leverage == 50
    assert cfg.gate_maker_fee_rate == 0.0002
    assert cfg.gate_taker_fee_rate == 0.0005


def test_gate_entry_order_uses_default_risk_and_sets_tp_sl_prices():
    cfg = Config(gate_contract="ETH_USDT")
    api = CapturingGateApi(cfg)

    api.enter_long(_decision())

    leverage_request = api.requests[0]
    order_request = api.requests[1]
    payload = order_request["json_body"]

    assert leverage_request["params"] == {"leverage": 50}
    assert payload["size"] == "5"
    assert payload["price"] == "100"
    assert payload["tif"] == "poc"
    assert "market_order_slip_ratio" not in payload
    assert payload["tpsl_sl_trigger_price"] == "98.61"
    assert payload["tpsl_tp_trigger_price"] == "101"


@pytest.mark.parametrize("is_long,expected", [(True, "98"), (False, "102")])
def test_each_entry_attaches_training_rate_stop_without_decision_stop(is_long, expected):
    api = CapturingGateApi(Config(stop_loss_rate=0.02))
    decision = replace(_decision(), stop_loss_price=None, take_profit_price=101 if is_long else 99)
    enter = api.enter_long if is_long else api.enter_short
    enter(decision)
    assert api.requests[-1]["json_body"]["tpsl_sl_trigger_price"] == expected
    enter(replace(decision, entry_price=200, take_profit_price=202 if is_long else 198))
    assert Decimal(api.requests[-1]["json_body"]["tpsl_sl_trigger_price"]) == Decimal(expected) * 2
    assert api.requests[-1]["json_body"]["price"] == "200"
    assert api.requests[-1]["json_body"]["size"] == ("2" if is_long else "-2")


@pytest.mark.parametrize("changes", [
    {"entry_price": None}, {"entry_price": 0}, {"entry_price": float("nan")},
    {"take_profit_price": None}, {"take_profit_price": 99},
])
def test_invalid_maker_prices_reject_before_private_requests(changes):
    api = CapturingGateApi(Config())
    with pytest.raises(ValueError):
        api.enter_long(replace(_decision(), **changes))
    assert not api.requests


@pytest.mark.parametrize("rate", [0, -0.1, 1, float("nan"), float("inf")])
def test_invalid_hard_stop_rate_rejects_before_private_requests(rate):
    api = CapturingGateApi(Config(stop_loss_rate=rate))
    with pytest.raises(ValueError, match="stop_loss_rate"):
        api.enter_long(_decision())
    assert not api.requests


def test_cancel_maker_order_uses_delete_endpoint():
    api = CapturingGateApi(Config())
    api.cancel_futures_order("order-1")
    assert api.requests == [{"method": "DELETE", "path": "/futures/usdt/orders/order-1", "params": None, "json_body": None}]


@pytest.mark.parametrize("side,size", [(TradeStatus.LONG, 5), (TradeStatus.SHORT, -5)])
def test_holding_close_is_reduce_only_market_order(side, size):
    api = CapturingGateApi(Config())
    decision = replace(_decision(), should_enter=False, should_close=True, trade_status=side, order_size=size, close_reason="max_hold_len")
    close = api.close_long if side == TradeStatus.LONG else api.close_short
    close(decision)
    payload = api.requests[-1]["json_body"]
    assert payload["price"] == "0"
    assert payload["tif"] == "ioc"
    assert payload["reduce_only"] is True
    assert payload["size"] == str(-size)