from decimal import Decimal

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
        return Decimal("100")

    def _get_contract_spec(self):
        return {"quanto_multiplier": "1", "order_size_min": 1}


def _decision():
    return TradeDecision(
        should_close=False,
        should_enter=True,
        trade_status=TradeStatus.LONG,
        transition_type="t3_t3",
        predictions={},
        thresholds={},
        feature_result=FeatureCalculationResult(
            features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
            candidate_ids=torch.empty(0, dtype=torch.long),
        ),
        stop_loss_price=99.0,
        take_profit_price=101.0,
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
    assert payload["tpsl_sl_trigger_price"] == "99"
    assert payload["tpsl_tp_trigger_price"] == "101"