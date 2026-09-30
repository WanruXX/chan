from decimal import Decimal
import logging
from types import SimpleNamespace

import pytest
import torch

from chan.config.settings import Config
from chan.trading_executor import TradeDecision, TradingExecutor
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


def test_offline_api_closes_requested_order_size():
    api = OfflineRestApi(_bars(), Decimal("100"), Config())
    entry_decision = TradeDecision(
        should_close=False,
        should_enter=True,
        trade_status=TradeStatus.LONG,
        transition_type="t3_t1",
        feature_result=_feature_result(),
        stop_loss_price=99.0,
        take_profit_price=102.0,
        entry_price=100.0,
    )

    entry_order = api.enter_long(entry_decision)
    assert api.positions[entry_order["id"]].stop_loss_price == Decimal("98.6100")
    assert api.positions[entry_order["id"]].entry_fee == Decimal("0.1")
    close_decision = TradeDecision(
        should_close=True,
        should_enter=False,
        trade_status=TradeStatus.LONG,
        transition_type="t3_t1",
        feature_result=_feature_result(),
        close_reason="requested_close",
        position_id=entry_order["id"],
        order_size=400,
    )

    api.close_long(close_decision)

    position = api.positions[entry_order["id"]]
    assert entry_order["size"] == "1000"
    assert position.order_size == 600
    assert position.quantity == Decimal("3.000")
    assert len(api.trade_log) == 1
    assert api.trade_log[0].quantity == Decimal("2.000")
    assert api.trade_log[0].reason == "requested_close"


@pytest.mark.parametrize("side,entry,tp,sl", [
    (TradeStatus.LONG, 200, 204, "197.22"),
    (TradeStatus.SHORT, 200, 196, "202.78"),
])
def test_simulated_maker_entry_uses_decision_price_and_maker_fee(side, entry, tp, sl):
    api = OfflineRestApi(_bars(), Decimal("100"), Config())
    decision = TradeDecision(
        should_close=False,
        should_enter=True,
        trade_status=side,
        transition_type="t3_t1",
        feature_result=_feature_result(),
        entry_price=entry,
        take_profit_price=tp,
    )
    enter = api.enter_long if side == TradeStatus.LONG else api.enter_short
    order = enter(decision)
    position = api.positions[order["id"]]
    assert position.entry_price == Decimal("200")
    assert position.quantity == Decimal("2.5")
    assert position.entry_fee == Decimal("0.1")
    assert position.stop_loss_price == Decimal(sl)
    assert position.take_profit_price == Decimal(tp)


def test_replay_holding_deadline_closes_at_latest_market_price_with_taker_fee():
    cfg = Config(max_hold_len=2)
    api = OfflineRestApi(_bars(), Decimal("100"), cfg)
    executor = TradingExecutor(SimpleNamespace(), None, api, cfg, logging.getLogger(__name__))
    decision = TradeDecision(False, True, TradeStatus.LONG, "t3_t1", _feature_result(), entry_price=100, take_profit_price=110)
    executor._execute_trade_decision(decision)
    submitted_at = executor.open_positions[0].submitted_at
    api.last_returned_bar = {"t": submitted_at + 119, "c": "100.5", "l": "100", "h": "101"}
    executor.sync_active_order_status(force=True)
    assert not api.trade_log
    api.last_returned_bar["t"] = submitted_at + 120
    executor.sync_active_order_status()
    assert not executor.open_positions
    assert not api.positions
    trade = api.trade_log[0]
    assert trade.reason == "max_hold_len"
    assert trade.exit_price == Decimal("100.5")
    assert trade.entry_fee == Decimal("0.1")
    assert trade.exit_fee == Decimal("0.25125")


def test_replay_zero_cross_exit_uses_new_candle_close_and_taker_fee():
    cfg = Config()
    api = OfflineRestApi(_bars(), Decimal("100"), cfg)
    container = SimpleNamespace(cal_ml=SimpleNamespace(macd_hist=torch.tensor([-1.0, 1.0])))
    executor = TradingExecutor(container, None, api, cfg, logging.getLogger(__name__))
    decision = TradeDecision(False, True, TradeStatus.LONG, "t3_t1", _feature_result(), entry_price=100, take_profit_price=110)
    executor._execute_trade_decision(decision)
    api.last_returned_bar = {"t": api.get_execution_time() + 60, "c": "101", "l": "100", "h": "102"}
    executor._evaluate_after_feature_update(allow_entry=False)
    assert not executor.open_positions
    assert not api.positions
    trade = api.trade_log[0]
    assert trade.reason == "macd_l_zero_cross"
    assert trade.exit_price == Decimal("101")
    assert trade.exit_fee == Decimal("0.2525")
