import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from chan.config.settings import Config
from chan.trading_executor import OpenPosition, TradingExecutor
from chan.utils.utilities import FEAT_NUM, FeatureCalculationResult, FeaturePoint, TradeStatus, TradingPointType
from hsvcm_features import MacroRecent4hResult


class RecordingModel:
    def __init__(self):
        self.inputs = []
        self.tp_rate_grid = torch.arange(1, 8, dtype=torch.float64) / 100
        self.action = 7

    def __call__(self, inputs):
        assert torch.is_inference_mode_enabled()
        self.inputs.append(inputs.clone())
        return torch.tensor(self.action)


def feature_result(is_top=False, previous_type=TradingPointType.T3, current_type=TradingPointType.T1):
    return FeatureCalculationResult(
        features=torch.full((1, FEAT_NUM), 1.0),
        candidate_ids=torch.tensor([5]),
        points=(FeaturePoint(4, current_type, is_top),),
        previous_features=torch.full((1, FEAT_NUM), 3.0),
        previous_points=(FeaturePoint(2, previous_type, not is_top),),
        macro_recent_4h=MacroRecent4hResult(
            values=torch.arange(14, dtype=torch.float32).reshape(1, 7, 2),
            counts=torch.ones(1, 1, 2),
            feature_mask=torch.ones(1, 7, 2, dtype=torch.bool),
        ),
    )


@pytest.mark.parametrize("is_top", [False, True])
@pytest.mark.parametrize("action", [1, 7])
def test_model_gets_concatenated_input_and_action_sets_entry_prices(is_top, action):
    model = RecordingModel()
    model.action = action
    executor = TradingExecutor(SimpleNamespace(closes=torch.tensor([100.0])), model, SimpleNamespace(), Config(), logging.getLogger(__name__))
    result = feature_result(is_top)
    decision = executor.evaluate_entry(result)
    expected = torch.cat((result.features, result.previous_features, result.macro_recent_4h.values.flatten(1), torch.tensor([[float(not is_top)]])), dim=1)
    torch.testing.assert_close(model.inputs[0], expected)
    assert decision.action_index == action
    assert decision.should_enter and not decision.should_close
    assert decision.trade_status == (TradeStatus.SHORT if is_top else TradeStatus.LONG)
    assert decision.entry_price == 100
    assert decision.take_profit_price == pytest.approx(100 - action if is_top else 100 + action)
    assert decision.stop_loss_price == pytest.approx(101.39 if is_top else 98.61)


@pytest.mark.parametrize("previous,current", [
    (TradingPointType.T1, TradingPointType.T3),
    (TradingPointType.T3, TradingPointType.T3),
    (TradingPointType.T1, TradingPointType.T1),
])
def test_other_transitions_do_not_call_model(previous, current):
    model = RecordingModel()
    executor = TradingExecutor(SimpleNamespace(), model, SimpleNamespace(), Config(), logging.getLogger(__name__))
    assert executor.evaluate_entry(feature_result(previous_type=previous, current_type=current)).action_index is None
    assert not model.inputs


def test_absent_unfinished_model_does_not_load_legacy_artifacts():
    executor = TradingExecutor(SimpleNamespace(), None, SimpleNamespace(), Config(), logging.getLogger(__name__))
    assert executor.evaluate_entry(feature_result()).action_index is None


@pytest.mark.parametrize("missing", ["previous_features", "macro_recent_4h"])
def test_missing_input_skips_inference(missing):
    model = RecordingModel()
    executor = TradingExecutor(SimpleNamespace(), model, SimpleNamespace(), Config(), logging.getLogger(__name__))
    result = replace(feature_result(), **{missing: None})
    assert executor.evaluate_entry(result).action_index is None
    assert not model.inputs


def test_runtime_pipeline_executes_positive_action_without_strategy_exits():
    model = RecordingModel()
    entered = []
    api = SimpleNamespace(enter_long=lambda decision: entered.append(decision) or {"id": "order-2", "size": "5"})
    container = SimpleNamespace(get_current_x=lambda: feature_result(), closes=torch.tensor([100.0]))
    executor = TradingExecutor(container, model, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5)]
    decision = executor._evaluate_after_feature_update()
    assert decision.action_index == 7
    assert not decision.should_close and decision.should_enter
    assert entered == [decision]
    assert len(executor.open_positions) == 2


def test_zero_action_does_not_submit_an_order():
    model = RecordingModel()
    model.action = 0
    executor = TradingExecutor(SimpleNamespace(get_current_x=lambda: feature_result()), model, SimpleNamespace(), Config(), logging.getLogger(__name__))
    decision = executor._evaluate_after_feature_update()
    assert decision.action_index == 0
    assert not decision.should_enter


@pytest.mark.parametrize("left,expected_size", [(5, None), (3, 2), (0, 5)])
def test_finished_maker_entry_tracks_only_filled_quantity(left, expected_size):
    model = RecordingModel()
    api = SimpleNamespace(enter_long=lambda decision: {"id": "order-2", "size": "5", "status": "finished", "finish_as": "poc", "left": str(left)})
    executor = TradingExecutor(SimpleNamespace(closes=torch.tensor([100.0])), model, api, Config(), logging.getLogger(__name__))
    executor._execute_trade_decision(executor.evaluate_entry(feature_result()))
    if expected_size is None:
        assert not executor.open_positions
    else:
        assert executor.open_positions[0].order_size == expected_size


@pytest.mark.parametrize("left,expected_size", [(5, None), (3, 2)])
def test_canceled_pending_maker_entry_releases_unfilled_quantity(left, expected_size):
    api = SimpleNamespace(get_futures_order=lambda order_id: {"id": order_id, "size": "5", "status": "finished", "finish_as": "cancelled", "left": str(left)})
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5)]
    assert executor.sync_active_order_status(force=True)
    if expected_size is None:
        assert not executor.open_positions
    else:
        assert executor.open_positions[0].order_size == expected_size


@pytest.mark.parametrize("action", [-1, 8, 1.5, True, [1, 2]])
def test_invalid_action_is_rejected(action):
    model = RecordingModel()
    model.action = action
    executor = TradingExecutor(SimpleNamespace(), model, SimpleNamespace(), Config(), logging.getLogger(__name__))
    with pytest.raises(ValueError, match="action_index"):
        executor.evaluate_entry(feature_result())


def test_grid_is_snapshotted_and_position_limit_blocks_entry():
    model = RecordingModel()
    executor = TradingExecutor(SimpleNamespace(), model, SimpleNamespace(), Config(gate_max_open_positions=1), logging.getLogger(__name__))
    model.tp_rate_grid.fill_(0.5)
    assert executor.tp_rate_grid[-1].item() == pytest.approx(0.07)
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5)]
    decision = executor.evaluate_entry(feature_result())
    assert decision.action_index == 7
    assert not decision.should_enter


def test_default_seven_order_limit_and_released_slot_allow_new_entry():
    submitted = []
    def enter(decision):
        submitted.append(decision)
        return {"id": f"order-{len(submitted)}", "status": "open", "size": "5"}
    model = RecordingModel()
    container = SimpleNamespace(closes=torch.tensor([100.0]), get_current_x=lambda: feature_result())
    executor = TradingExecutor(container, model, SimpleNamespace(enter_long=enter), Config(), logging.getLogger(__name__))
    assert executor.cfg.gate_max_open_positions == 7
    for _ in range(7):
        assert executor._evaluate_after_feature_update().should_enter
    assert len(submitted) == 7
    assert len(executor.open_positions) == 7
    assert all(position.entry_pending for position in executor.open_positions)
    assert not executor._evaluate_after_feature_update().should_enter
    assert len(submitted) == 7
    executor._remove_open_position("order-1")
    assert executor._evaluate_after_feature_update().should_enter
    assert len(executor.open_positions) == 7
    assert len(submitted) == 8


def test_display_status_is_derived_from_current_positions():
    executor = TradingExecutor(SimpleNamespace(), None, SimpleNamespace(), Config(), logging.getLogger(__name__))
    assert executor.trade_status == TradeStatus.EMPTY
    executor.open_positions = [OpenPosition("order-1", TradeStatus.SHORT, "t3_t1", 0, None, -5)]
    assert executor.trade_status == TradeStatus.SHORT
    executor.open_positions.clear()
    assert executor.trade_status == TradeStatus.EMPTY


def test_sync_loss_can_still_close_tracked_position():
    closed = []
    api = SimpleNamespace(close_long=lambda decision: closed.append(decision))
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5)]
    decision = executor._emergency_sync_close_decision()
    executor._execute_trade_decision(decision)
    assert closed == [decision]
    assert decision.close_reason == "sync_lost"
    assert decision.order_size == 5
    assert not executor.open_positions
    assert executor.trade_status == TradeStatus.EMPTY


@pytest.mark.parametrize("left,expected_size", [(5, None), (3, 2), (0, 5)])
def test_maker_deadline_cancels_remainder_and_keeps_racing_fills(left, expected_size):
    canceled = []
    api = SimpleNamespace(
        get_futures_order=lambda order_id: {"status": "open", "size": "5", "left": "5"},
        cancel_futures_order=lambda order_id: canceled.append(order_id) or {"status": "finished", "finish_as": "cancelled", "size": "5", "left": str(left)},
    )
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5, 100, True)]
    executor.sync_active_order_status(force=True, now=159)
    assert not canceled
    executor.sync_active_order_status(now=160)
    assert canceled == ["order-1"]
    if expected_size is None:
        assert not executor.open_positions
    else:
        assert executor.open_positions[0].order_size == expected_size
        assert not executor.open_positions[0].entry_pending


@pytest.mark.parametrize("side,size", [(TradeStatus.LONG, 5), (TradeStatus.SHORT, -5)])
def test_holding_deadline_market_closes_confirmed_fill_from_submission(side, size):
    closed = []
    api = SimpleNamespace(
        get_futures_order=lambda order_id: {"status": "finished", "finish_as": "filled", "size": str(size), "left": "0"},
        close_long=lambda decision: closed.append(decision),
        close_short=lambda decision: closed.append(decision),
    )
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(max_hold_len=2), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", side, "t3_t1", 0, None, size, 100, True)]
    executor.sync_active_order_status(force=True, now=219)
    assert not closed
    executor.sync_active_order_status(now=220)
    assert len(closed) == 1
    assert closed[0].close_reason == "max_hold_len"
    assert closed[0].order_size == size
    assert not executor.open_positions


def test_cancellation_failure_retains_pending_slot_for_retry():
    def fail(order_id):
        raise RuntimeError("connection lost")
    api = SimpleNamespace(get_futures_order=lambda order_id: {"status": "open"}, cancel_futures_order=fail)
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5, 100, True)]
    assert not executor.sync_active_order_status(now=160)
    assert len(executor.open_positions) == 1


def test_exchange_closed_position_is_not_market_closed_again_at_deadline():
    api = SimpleNamespace(get_futures_order=lambda order_id: {"status": "finished", "finish_as": "tp"})
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(max_hold_len=2), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5, 100)]
    assert executor.sync_active_order_status(now=220)
    assert not executor.open_positions


def test_partial_timeout_market_close_retries_only_remaining_quantity():
    closed = []
    def close(decision):
        closed.append(decision.order_size)
        if len(closed) == 1:
            return {"status": "finished", "finish_as": "ioc", "left": "2"}
        return {"status": "finished", "finish_as": "filled", "left": "0"}
    api = SimpleNamespace(
        get_futures_order=lambda order_id: {"status": "finished", "finish_as": "filled", "size": "5", "left": "0"},
        close_long=close,
    )
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(max_hold_len=2), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5, 100)]
    executor.sync_active_order_status(now=220)
    assert executor.open_positions[0].order_size == 2
    executor.sync_active_order_status(now=221)
    assert closed == [5, 2]
    assert not executor.open_positions


def test_failed_timeout_market_close_keeps_position_for_retry():
    def close(decision):
        raise RuntimeError("exchange unavailable")
    api = SimpleNamespace(
        get_futures_order=lambda order_id: {"status": "finished", "finish_as": "filled", "size": "5", "left": "0"},
        close_long=close,
    )
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(max_hold_len=2), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5, 100)]
    assert not executor.sync_active_order_status(now=220)
    assert len(executor.open_positions) == 1


@pytest.mark.parametrize("side,size,histogram", [
    (TradeStatus.LONG, 5, [-1.0, 1.0]),
    (TradeStatus.SHORT, -5, [1.0, -1.0]),
])
def test_zero_cross_closes_confirmed_fill_without_t1_signal(side, size, histogram):
    closed = []
    api = SimpleNamespace(
        get_futures_order=lambda order_id: {"status": "finished", "finish_as": "filled", "size": str(size), "left": "0"},
        close_long=lambda decision: closed.append(decision),
        close_short=lambda decision: closed.append(decision),
    )
    container = SimpleNamespace(cal_ml=SimpleNamespace(macd_hist=torch.tensor(histogram)), get_current_x=lambda: replace(feature_result(), features=torch.empty((0, FEAT_NUM))))
    executor = TradingExecutor(container, None, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", side, "t3_t1", 0, None, size, None, True)]
    executor._evaluate_after_feature_update()
    assert closed[0].close_reason == "macd_l_zero_cross"
    assert closed[0].order_size == size
    assert not executor.open_positions


@pytest.mark.parametrize("histogram,expected", [
    ([1.0, 2.0], False), ([1.0, 0.0], False), ([0.0, -1.0], False),
    ([1.0, -1.0], True), ([-1.0, 1.0], True),
])
def test_zero_cross_matches_training_strict_sign_change(histogram, expected):
    container = SimpleNamespace(cal_ml=SimpleNamespace(macd_hist=torch.tensor(histogram)))
    executor = TradingExecutor(container, None, SimpleNamespace(), Config(), logging.getLogger(__name__))
    assert executor._has_long_macd_zero_cross() == expected


def test_zero_cross_detected_in_new_batch_but_not_old_history():
    container = SimpleNamespace(cal_ml=SimpleNamespace(macd_hist=torch.tensor([1.0, -1.0, -2.0, 1.0, 2.0])))
    executor = TradingExecutor(container, None, SimpleNamespace(), Config(), logging.getLogger(__name__))
    assert executor._has_long_macd_zero_cross(new_start_idx=2)
    assert not executor._has_long_macd_zero_cross(new_start_idx=4)


def test_zero_cross_close_failure_retries_after_cross_has_passed():
    closed = []
    def close(decision):
        closed.append(decision)
        if len(closed) == 1:
            raise RuntimeError("connection lost")
    api = SimpleNamespace(get_futures_order=lambda order_id: {"status": "finished", "finish_as": "filled", "size": "5", "left": "0"}, close_long=close)
    container = SimpleNamespace(cal_ml=SimpleNamespace(macd_hist=torch.tensor([-1.0, 1.0])), get_current_x=lambda: replace(feature_result(), features=torch.empty((0, FEAT_NUM))))
    executor = TradingExecutor(container, None, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5)]
    executor._evaluate_after_feature_update()
    assert executor.open_positions[0].exit_reason == "macd_l_zero_cross"
    container.cal_ml.macd_hist = torch.tensor([1.0, 2.0])
    executor._evaluate_after_feature_update()
    assert len(closed) == 2
    assert not executor.open_positions


def test_zero_cross_skips_unfilled_entry_and_exchange_tp_closed_position():
    def order(order_id):
        if order_id == "pending":
            return {"status": "open", "size": "5", "left": "5"}
        return {"status": "finished", "finish_as": "take_profit"}
    executor = TradingExecutor(SimpleNamespace(), None, SimpleNamespace(get_futures_order=order), Config(), logging.getLogger(__name__))
    executor.open_positions = [
        OpenPosition("pending", TradeStatus.LONG, "t3_t1", 0, None, 5, 100, True),
        OpenPosition("tp-closed", TradeStatus.LONG, "t3_t1", 0, None, 5, 100),
    ]
    executor.sync_active_order_status(force=True, now=120, exit_signal=True)
    assert len(executor.open_positions) == 1
    assert executor.open_positions[0].position_id == "pending"
    assert executor.open_positions[0].exit_reason is None


def test_zero_cross_cancels_partial_remainder_before_market_closing_all_fills():
    events = []
    def order(order_id):
        if order_id == "partial":
            return {"status": "open", "size": "5", "left": "3"}
        return {"status": "finished", "finish_as": "filled", "size": "-5", "left": "0"}
    def cancel(order_id):
        events.append(("cancel", order_id))
        return {"status": "finished", "finish_as": "cancelled", "size": "5", "left": "3"}
    def close(decision):
        events.append(("close", decision.position_id, decision.order_size))
    api = SimpleNamespace(get_futures_order=order, cancel_futures_order=cancel, close_long=close, close_short=close)
    executor = TradingExecutor(SimpleNamespace(), None, api, Config(), logging.getLogger(__name__))
    executor.open_positions = [
        OpenPosition("partial", TradeStatus.LONG, "t3_t1", 0, None, 5, 100, True),
        OpenPosition("filled", TradeStatus.SHORT, "t3_t1", 0, None, -5, 100),
    ]
    executor.sync_active_order_status(force=True, now=120, exit_signal=True)
    assert events == [("cancel", "partial"), ("close", "partial", 2), ("close", "filled", -5)]
    assert not executor.open_positions