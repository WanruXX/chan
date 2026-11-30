import logging

import pytest
import torch

from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import FEAT_NUM, Ft


@pytest.mark.parametrize("is_top", [True, False])
@pytest.mark.parametrize("change_type", [-1, 0, 1])
def test_m2_price_uses_interval_before_anchor(monkeypatch, is_top, change_type):
    container = FeatureContainer(logging.getLogger(__name__), Config())
    container.highs = torch.tensor([999.0, 110.0, 120.0, 115.0, 999.0, 1000.0])
    container.lows = torch.tensor([-999.0, 90.0, 80.0, 85.0, -999.0, -1000.0])
    monkeypatch.setattr(container, "_find_pr_last_meet", lambda anchor_id, anchor_price: (3, change_type))
    expected = -0.2 if (change_type == 1 if is_top else change_type == -1) else 0.2
    for retained_length in (6, 5):
        container.highs = container.highs[:retained_length]
        container.lows = container.lows[:retained_length]
        row = torch.zeros(FEAT_NUM)
        container._fill_m2_features(row, 4, torch.tensor(100.0), is_top)
        assert row[Ft.M2_dt0.value].item() == 3
        assert row[Ft.M2_dp0.value].item() == pytest.approx(expected)