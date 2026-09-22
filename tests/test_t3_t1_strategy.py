import logging
import math
from typing import Any, cast

import pytest
import torch

from chan.config.settings import Config
from chan.trading_executor import OpenPosition, TradingExecutor
from chan.utils.utilities import FEAT_NUM, FeatureCalculationResult, FeaturePoint, TradeStatus, TradingPointType


class FixedLogitArtifact:
    def __init__(self, logit):
        self.logit = logit

    def predict_transition(self, prev_features, curr_features, prev_label_known=None, return_aux=False, current_fx_type=None):
        return {"curr_binary_logit": torch.tensor([self.logit], dtype=torch.float32)}


class MacdStub:
    def __init__(self, macd_hist, dist2x):
        self.macd_hist = torch.tensor(macd_hist, dtype=torch.float32)
        self.dist2X = torch.tensor(dist2x, dtype=torch.long)


class FeatureContainerStub:
    def __init__(self, closes, highs, lows, macd_hist, dist2x):
        self.closes = torch.tensor(closes, dtype=torch.float32)
        self.highs = torch.tensor(highs, dtype=torch.float32)
        self.lows = torch.tensor(lows, dtype=torch.float32)
        self.cal_ml = MacdStub(macd_hist, dist2x)


class RestApiStub:
    def get_kline_data(self, limit=None):
        return []

    def enter_long(self, decision):
        return None

    def enter_short(self, decision):
        return None

    def close_long(self, decision):
        return None

    def close_short(self, decision):
        return None


def _logit(prob):
    return math.log(prob / (1.0 - prob))


def _executor(container, big_fail_prob=0.01):
    cfg = Config()
    cfg.enter_threshold["big_fail"]["t3_t1"]["top"] = 0.99
    cfg.enter_threshold["big_fail"]["t3_t1"]["bot"] = 0.99
    artifacts = {
        "t3_t1": {
            "if_succ": FixedLogitArtifact(_logit(0.99)),
            "sig_succ": FixedLogitArtifact(_logit(0.99)),
            "big_fail": FixedLogitArtifact(_logit(big_fail_prob)),
        }
    }
    return TradingExecutor(
        cast(Any, container),
        cast(Any, artifacts),
        RestApiStub(),
        cfg,
        logging.getLogger("test.t3_t1_strategy"),
    )


def _feature_result(is_top, current_idx=3, reference_idx=2):
    return FeatureCalculationResult(
        features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        candidate_ids=torch.tensor([current_idx], dtype=torch.long),
        points=(FeaturePoint(index=reference_idx, point_type=TradingPointType.T1, is_top=is_top),),
        previous_features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        previous_points=(FeaturePoint(index=0, point_type=TradingPointType.T3, is_top=not is_top),),
        previous_label_known=torch.tensor([0.0], dtype=torch.float32),
    )


def test_t3_t1_top_uses_macd_negative_segment_low_as_take_profit_and_ref_close_stop_loss():
    container = FeatureContainerStub(
        closes=[101.0, 100.5, 100.0, 99.0],
        highs=[102.0, 101.0, 100.5, 99.5],
        lows=[100.0, 99.2, 98.5, 98.8],
        macd_hist=[0.5, -0.1, -0.2, -0.3],
        dist2x=[0, 0, 1, 2],
    )
    executor = _executor(container)

    decision = executor.evaluate_entry(_feature_result(is_top=True))

    assert decision.should_enter
    assert decision.trade_status == TradeStatus.SHORT
    assert decision.fx_extreme_price == pytest.approx(100.0)
    assert decision.stop_loss_price == pytest.approx(101.0)
    assert decision.take_profit_price == pytest.approx(98.5)


def test_t3_t1_bot_uses_macd_positive_segment_high_as_take_profit_and_ref_close_stop_loss():
    container = FeatureContainerStub(
        closes=[99.0, 99.5, 100.0, 101.0],
        highs=[100.0, 100.8, 101.5, 101.2],
        lows=[98.5, 99.0, 99.5, 100.5],
        macd_hist=[-0.5, 0.1, 0.2, 0.3],
        dist2x=[0, 0, 1, 2],
    )
    executor = _executor(container)

    decision = executor.evaluate_entry(_feature_result(is_top=False))

    assert decision.should_enter
    assert decision.trade_status == TradeStatus.LONG
    assert decision.fx_extreme_price == pytest.approx(100.0)
    assert decision.stop_loss_price == pytest.approx(99.0)
    assert decision.take_profit_price == pytest.approx(101.5)


def test_t3_t1_rejects_entry_when_profit_space_is_not_large_enough():
    container = FeatureContainerStub(
        closes=[101.0, 100.5, 100.0, 99.0],
        highs=[102.0, 101.0, 100.5, 99.5],
        lows=[100.0, 99.2, 98.9, 98.9],
        macd_hist=[0.5, -0.1, -0.2, -0.3],
        dist2x=[0, 0, 1, 2],
    )
    executor = _executor(container)

    decision = executor.evaluate_entry(_feature_result(is_top=True))

    assert not decision.should_enter


def test_t3_t1_active_exit_closes_when_macd_l_crosses_back_to_opposite_sign():
    container = FeatureContainerStub(
        closes=[101.0, 100.5, 100.0, 99.0, 99.4],
        highs=[102.0, 101.0, 100.5, 99.5, 100.0],
        lows=[100.0, 99.2, 98.5, 98.8, 99.0],
        macd_hist=[0.5, -0.1, -0.2, -0.3, 0.1],
        dist2x=[0, 0, 1, 2, 0],
    )
    executor = _executor(container)
    executor.open_positions = [
        OpenPosition(
            position_id="order-1",
            trade_status=TradeStatus.SHORT,
            transition_type="t3_t1",
            entry_idx=3,
            account_balance=None,
            order_size=-5,
            active_macd_exit_sign=-1,
            active_macd_exit_next_check_idx=4,
        )
    ]

    decision = executor.evaluate_active_macd_exit()

    assert decision.should_close
    assert decision.close_reason == "macd_l_zero_cross"
    assert decision.passive_sl_trigger_idx == 4
