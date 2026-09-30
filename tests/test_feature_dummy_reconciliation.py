import logging
import math

import pytest
import torch

import chan.utils.feature_engineer as feature_engineer
from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import StatusCode
from hsvcm_indicators import BollingerBandsCalculator


def _bar(timestamp, open_price, high, low, close, volume="1"):
    return {
        "t": timestamp,
        "o": str(open_price),
        "h": str(high),
        "l": str(low),
        "c": str(close),
        "v": str(volume),
    }


def test_true_kline_replaces_dummy_and_rebuilds_macd_features(monkeypatch):
    bars = []
    for index in range(80):
        timestamp = index * 60
        close = 100.0 + math.sin(index / 3.0) * 4.0
        open_price = close - math.cos(index / 3.0)
        bars.append(_bar(timestamp, open_price, close + 1.0, close - 1.0, close))

    dummy_timestamp = len(bars) * 60
    previous_close = float(bars[-1]["c"])
    monkeypatch.setattr(feature_engineer, "CURRENT_TIMESTAMP", lambda: dummy_timestamp + 61)
    container = FeatureContainer(logging.getLogger("test.feature_dummy_reconciliation"), Config())
    init_status = container.init_from_kline(bars)
    assert init_status == StatusCode.INIT
    container.init_features()

    assert container.upsert_dummy_kline(_bar(dummy_timestamp, previous_close, 105, 95, 104, volume="0")) == StatusCode.SYNC_SUCCESS
    dummy_macd_len = len(container.cal_ml.macd_hist)
    torch.testing.assert_close(
        container.cal_boll_l.bands,
        BollingerBandsCalculator(container.cfg.boll_l_param).calculate(container.closes),
        rtol=1e-5, atol=1e-4, equal_nan=True,
    )

    update_status = container.update_with_new_kline([
        bars[-1],
        _bar(dummy_timestamp, previous_close, 103, 97, 102, volume="2"),
    ])

    assert update_status == StatusCode.SYNC_SUCCESS
    assert container.dummy_kline_timestamp is None
    assert container.opens[-1].item() == pytest.approx(previous_close)
    assert container.highs[-1].item() == pytest.approx(103.0)
    assert container.lows[-1].item() == pytest.approx(97.0)
    assert container.closes[-1].item() == pytest.approx(102.0)
    assert container.volumes[-1].item() == pytest.approx(2.0)
    assert len(container.cal_ml.macd_hist) == dummy_macd_len
    assert container.features.shape[0] == len(container.timestamps)
    torch.testing.assert_close(
        container.cal_boll_l.bands,
        BollingerBandsCalculator(container.cfg.boll_l_param).calculate(container.closes),
        equal_nan=True,
    )
    history = list(container.cal_macro.history)
    container.init_features()
    rebuilt = list(container.cal_macro.history)
    assert len(rebuilt) == len(history)
    for actual, expected in zip(rebuilt, history):
        assert actual[:2] == expected[:2]
        torch.testing.assert_close(actual[2], expected[2])
