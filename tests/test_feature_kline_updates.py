import logging
import math

import pytest
import torch

import chan.utils.feature_engineer as feature_engineer
from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import StatusCode
from data.indicator_preprossing import BollingerBandsCalculator


def initialized_container(monkeypatch):
    bars = []
    for index in range(80):
        close = 100.0 + math.sin(index / 3.0) * 4.0
        bars.append({"t": index * 60, "o": str(close), "h": str(close + 1), "l": str(close - 1), "c": str(close), "v": "1"})
    monkeypatch.setattr(feature_engineer, "CURRENT_TIMESTAMP", lambda: 4861)
    container = FeatureContainer(logging.getLogger(__name__), Config())
    assert container.init_from_kline(bars) == StatusCode.INIT
    container.init_features()
    return container, bars


def test_real_kline_append_preserves_prices_volume_and_incremental_bands(monkeypatch):
    container, bars = initialized_container(monkeypatch)
    update = {"t": 4800, "o": "100", "h": "103", "l": "97", "c": "102", "v": "2"}
    assert container.update_with_new_kline([bars[-1], update]) == StatusCode.SYNC_SUCCESS
    assert container.timestamps[-1].item() == 4800
    assert container.opens[-1].item() == pytest.approx(100)
    assert container.highs[-1].item() == pytest.approx(103)
    assert container.lows[-1].item() == pytest.approx(97)
    assert container.closes[-1].item() == pytest.approx(102)
    assert container.volumes[-1].item() == pytest.approx(2)
    assert len(container.cal_ml.macd_hist) == len(container.timestamps) == 81
    torch.testing.assert_close(
        container.cal_boll_l.bands,
        BollingerBandsCalculator(container.cfg.boll_l_param).calculate(container.closes),
        rtol=1e-5, atol=1e-4, equal_nan=True,
    )


def test_non_successive_real_kline_does_not_mutate_history(monkeypatch):
    container, _ = initialized_container(monkeypatch)
    before = container.closes.clone()
    update = {"t": 4860, "o": "100", "h": "103", "l": "97", "c": "102", "v": "2"}
    assert container.update_with_new_kline([update]) == StatusCode.SYNC_RETRY_REQUIRED
    torch.testing.assert_close(container.closes, before)


def test_empty_and_gapped_batches_do_not_mutate_history(monkeypatch):
    container, _ = initialized_container(monkeypatch)
    before = container.closes.clone()
    assert container.update_with_new_kline([]) == StatusCode.SYNC_RETRY_REQUIRED
    bars = [
        {"t": timestamp, "o": "100", "h": "103", "l": "97", "c": "102", "v": "2"}
        for timestamp in (4800, 4920)
    ]
    assert container.update_with_new_kline(bars) == StatusCode.SYNC_RETRY_REQUIRED
    torch.testing.assert_close(container.closes, before)