from decimal import Decimal

import torch

from chan.config.settings import Config
from chan.trading_executor import TradeDecision
from chan.utils.utilities import FEAT_NUM, FeatureCalculationResult, TradeStatus
from scripts.offline_simulation import INIT_BARS, OfflineRestApi


def _bars(count=INIT_BARS):
    return [
        {"t": index * 60, "o": "100", "h": "101", "l": "99", "c": "100", "v": "1"}
        for index in range(count)
    ]


def _feature_result():
    return FeatureCalculationResult(
        features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
        candidate_ids=torch.empty(0, dtype=torch.long),
    )


def test_offline_api_models_partial_first_take_profit_close():
    api = OfflineRestApi(_bars(), Decimal("100"), Config())
    entry_decision = TradeDecision(
        should_close=False,
        should_enter=True,
        trade_status=TradeStatus.LONG,
        transition_type="t1_t3",
        predictions={},
        thresholds={},
        feature_result=_feature_result(),
        stop_loss_price=99.0,
        take_profit_price=None,
    )

    entry_order = api.enter_long(entry_decision)
    close_decision = TradeDecision(
        should_close=True,
        should_enter=False,
        trade_status=TradeStatus.LONG,
        transition_type="t1_t3",
        predictions={},
        thresholds={},
        feature_result=_feature_result(),
        close_reason="first_take_profit",
        position_id=entry_order["id"],
        order_size=400,
        close_fraction=0.4,
    )

    api.close_long(close_decision)

    position = api.positions[entry_order["id"]]
    assert entry_order["size"] == "1000"
    assert position.order_size == 600
    assert position.quantity == Decimal("3.000")
    assert len(api.trade_log) == 1
    assert api.trade_log[0].quantity == Decimal("2.000")
    assert api.trade_log[0].reason == "first_take_profit"
