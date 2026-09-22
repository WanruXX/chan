import logging
import math
from typing import Any, cast

import pytest
import torch

from chan.config.settings import Config
from chan.trading_executor import OpenPosition, TradingExecutor
from chan.utils.utilities import FEAT_NUM, FeatureCalculationResult, FeaturePoint, TradeStatus, TradingPointType


class FixedLogitArtifact:
    def __init__(self, prob):
        self.logit = math.log(prob / (1.0 - prob))

    def predict_transition(self, prev_features, curr_features, prev_label_known=None, return_aux=False, current_fx_type=None):
        return {"curr_binary_logit": torch.tensor([self.logit], dtype=torch.float32)}


class MacdStub:
    def __init__(self, macd_hist, dist2x):
        self.macd_hist = torch.tensor(macd_hist, dtype=torch.float32)
        self.dist2X = torch.tensor(dist2x, dtype=torch.long)


class FeatureContainerStub:
    def __init__(self, closes, highs, lows, macd_hist, dist2x):
        self.timestamps = torch.arange(len(closes), dtype=torch.long) * 60
        self.closes = torch.tensor(closes, dtype=torch.float32)
        self.highs = torch.tensor(highs, dtype=torch.float32)
        self.lows = torch.tensor(lows, dtype=torch.float32)
        self.cal_ml = MacdStub(macd_hist, dist2x)


class RestApiStub:
    def get_kline_data(self, limit=None):
        return []

    def enter_long(self, decision):
        return {"id": "entry-1", "size": "10"}

    def enter_short(self, decision):
        return {"id": "entry-1", "size": "-10"}

    def close_long(self, decision):
        return {"id": "close-1"}

    def close_short(self, decision):
        return {"id": "close-1"}


def _executor(container, transition_probs):
    cfg = Config()
    artifacts = {
        transition_type: {task: FixedLogitArtifact(prob) for task, prob in task_probs.items()}
        for transition_type, task_probs in transition_probs.items()
    }
    return TradingExecutor(
        cast(Any, container),
        cast(Any, artifacts),
        RestApiStub(),
        cfg,
        logging.getLogger("test.grouped_bot_strategy"),
    )


def _bot_feature_result(previous_type=TradingPointType.T1, current_idx=3, point_idx=2):
    return FeatureCalculationResult(
        features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        candidate_ids=torch.tensor([current_idx], dtype=torch.long),
        points=(FeaturePoint(index=point_idx, point_type=TradingPointType.T3, is_top=False),),
        previous_features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        previous_points=(FeaturePoint(index=0, point_type=previous_type, is_top=True),),
        previous_label_known=torch.tensor([0.0], dtype=torch.float32),
    )


def _top_exit_feature_result(previous_type=TradingPointType.T1, current_idx=4, point_idx=4):
    return FeatureCalculationResult(
        features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        candidate_ids=torch.tensor([current_idx], dtype=torch.long),
        points=(FeaturePoint(index=point_idx, point_type=TradingPointType.T3, is_top=True),),
        previous_features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        previous_points=(FeaturePoint(index=1, point_type=previous_type, is_top=False),),
        previous_label_known=torch.tensor([0.0], dtype=torch.float32),
    )


def test_t1_t3_bot_group_c_enters_from_const_thresholds_and_uses_nearer_stop():
    container = FeatureContainerStub(
        closes=[99.0, 99.5, 100.0, 101.0],
        highs=[100.0, 100.5, 101.0, 101.5],
        lows=[98.5, 99.4, 99.2, 99.3],
        macd_hist=[0.2, -0.1, -0.2, -0.3],
        dist2x=[0, 0, 1, 2],
    )
    executor = _executor(container, {"t1_t3": {"if_succ": 0.94, "sig_succ": 0.035, "big_fail": 0.01}})

    decision = executor.evaluate_entry(_bot_feature_result())

    assert decision.should_enter
    assert decision.trade_status == TradeStatus.LONG
    assert decision.entry_group == "C"
    assert decision.fx_extreme_price == pytest.approx(100.0)
    assert decision.stop_loss_price == pytest.approx(99.2)
    assert decision.take_profit_price is None


def test_group_b_first_take_profit_closes_configured_fraction_at_macd_cross():
    container = FeatureContainerStub(
        closes=[100.0, 100.5, 101.0, 101.5],
        highs=[100.5, 101.0, 101.5, 102.0],
        lows=[99.5, 100.0, 100.5, 101.0],
        macd_hist=[-0.4, -0.2, -0.1, 0.1],
        dist2x=[0, 0, 1, 0],
    )
    executor = _executor(container, {})
    executor.open_positions = [
        OpenPosition(
            position_id="entry-1",
            trade_status=TradeStatus.LONG,
            transition_type="t1_t3",
            entry_idx=2,
            account_balance=None,
            order_size=10,
            active_macd_exit_sign=-1,
            active_macd_exit_next_check_idx=3,
            entry_group="B",
            first_tp_ratio=0.4,
            active_exit_thresholds=Config().grouped_bot_active_exit_thresholds["enter_t1_t3_bot"]["B"],
        )
    ]

    decision = executor.evaluate_active_macd_exit()

    assert decision.should_close
    assert decision.close_reason == "first_take_profit"
    assert decision.order_size == 4
    assert decision.close_fraction == pytest.approx(0.4)

    executor._execute_trade_decision(decision)

    assert len(executor.open_positions) == 1
    assert executor.open_positions[0].order_size == 6
    assert executor.open_positions[0].first_tp_done


def test_grouped_bot_entry_execution_stores_staged_exit_state():
    container = FeatureContainerStub(
        closes=[99.0, 99.5, 100.0, 101.0],
        highs=[100.0, 100.5, 101.0, 101.5],
        lows=[98.5, 99.4, 99.2, 99.3],
        macd_hist=[0.2, -0.1, -0.2, -0.3],
        dist2x=[0, 0, 1, 2],
    )
    executor = _executor(container, {"t1_t3": {"if_succ": 0.84, "sig_succ": 0.05, "big_fail": 0.01}})

    decision = executor.evaluate_entry(_bot_feature_result())
    executor._execute_trade_decision(decision)

    assert len(executor.open_positions) == 1
    position = executor.open_positions[0]
    assert position.entry_group == "B"
    assert position.first_tp_ratio == pytest.approx(0.4)
    assert position.active_macd_exit_sign == -1
    assert position.active_macd_exit_next_check_idx == 4
    assert position.active_exit_thresholds == Config().grouped_bot_active_exit_thresholds["enter_t1_t3_bot"]["B"]


def test_group_b_active_threshold_exit_closes_remaining_after_first_tp():
    container = FeatureContainerStub(
        closes=[100.0, 100.5, 101.0, 101.5, 102.0],
        highs=[100.5, 101.0, 101.5, 102.0, 102.5],
        lows=[99.5, 100.0, 100.5, 101.0, 101.5],
        macd_hist=[-0.4, -0.2, -0.1, 0.1, 0.2],
        dist2x=[0, 0, 1, 0, 1],
    )
    cfg = Config()
    executor = _executor(container, {"t1_t3": {"if_succ": 0.5, "big_fail": 0.01}})
    executor.open_positions = [
        OpenPosition(
            position_id="entry-1",
            trade_status=TradeStatus.LONG,
            transition_type="t1_t3",
            entry_idx=2,
            account_balance=None,
            order_size=6,
            active_macd_exit_sign=-1,
            active_macd_exit_next_check_idx=4,
            entry_group="B",
            first_tp_ratio=0.4,
            first_tp_done=True,
            active_exit_thresholds=cfg.grouped_bot_active_exit_thresholds["enter_t1_t3_bot"]["B"],
        )
    ]

    decision = executor.evaluate_active_threshold_exit(_top_exit_feature_result())

    assert decision.should_close
    assert decision.close_reason == "active_threshold_exit"
    assert decision.order_size == 6
    assert not executor.open_positions
