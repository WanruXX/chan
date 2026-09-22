import logging
import math
from typing import Any, cast

import pytest
import torch

from chan.config.settings import Config
from chan.trading_executor import TradingExecutor
from chan.utils.utilities import FEAT_NUM, FeatureCalculationResult, FeaturePoint, TradingPointType


class FixedLogitArtifact:
    def __init__(self, logit):
        self.logit = logit

    def predict_transition(self, prev_features, curr_features, prev_label_known=None, return_aux=False, current_fx_type=None):
        return {"curr_binary_logit": torch.tensor([self.logit], dtype=torch.float32)}


class FeatureContainerStub:
    def __init__(self, closes):
        self.closes = torch.tensor(closes, dtype=torch.float32)
        self.highs = torch.full_like(self.closes, 200.0)
        self.lows = torch.full_like(self.closes, 50.0)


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


def _executor(transition_type, closes, big_fail_prob=0.01):
    cfg = Config()
    cfg.enter_threshold["big_fail"][transition_type]["top"] = 0.99
    artifacts = {
        transition_type: {
            "if_succ": FixedLogitArtifact(_logit(0.99)),
            "sig_succ": FixedLogitArtifact(_logit(0.99)),
            "big_fail": FixedLogitArtifact(_logit(big_fail_prob)),
        }
    }
    return TradingExecutor(
        cast(Any, FeatureContainerStub(closes)),
        cast(Any, artifacts),
        RestApiStub(),
        cfg,
        logging.getLogger("test.fixed_top_strategy"),
    )


def _feature_result(previous_type, current_idx=2, reference_idx=1):
    return FeatureCalculationResult(
        features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        candidate_ids=torch.tensor([current_idx], dtype=torch.long),
        points=(FeaturePoint(index=reference_idx, point_type=TradingPointType.T3, is_top=True),),
        previous_features=torch.zeros((1, FEAT_NUM), dtype=torch.float32),
        previous_points=(FeaturePoint(index=0, point_type=previous_type, is_top=False),),
        previous_label_known=torch.tensor([0.0], dtype=torch.float32),
    )


def test_t1_t3_top_fixed_entry_uses_reference_close_for_sl_sp_and_ignores_big_fail():
    executor = _executor("t1_t3", closes=[99.0, 100.0, 100.7])

    decision = executor.evaluate_entry(_feature_result(TradingPointType.T1))

    assert decision.should_enter
    assert decision.trade_status.name == "SHORT"
    assert decision.fx_extreme_price == 100.0
    assert decision.stop_loss_price == pytest.approx(101.3)
    assert decision.take_profit_price == pytest.approx(98.7)


def test_t3_t3_top_fixed_entry_uses_configured_1_8_percent_sl_sp():
    executor = _executor("t3_t3", closes=[99.0, 100.0, 100.7])

    decision = executor.evaluate_entry(_feature_result(TradingPointType.T3))

    assert decision.should_enter
    assert decision.trade_status.name == "SHORT"
    assert decision.stop_loss_price == pytest.approx(101.8)
    assert decision.take_profit_price == pytest.approx(98.2)


def test_fixed_top_entry_rejects_current_close_move_at_or_above_limit():
    executor = _executor("t1_t3", closes=[99.0, 100.0, 100.8])

    decision = executor.evaluate_entry(_feature_result(TradingPointType.T1))

    assert not decision.should_enter
