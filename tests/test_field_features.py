import logging
from types import SimpleNamespace

import pytest
import torch

from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import FEAT_NUM


@pytest.mark.parametrize("level", ["s", "l", "q"])
@pytest.mark.parametrize("is_top", [True, False])
@pytest.mark.parametrize("macd_at_anchor", [-1.0, 0.0, 1.0])
def test_field_features_use_bounded_extrema_and_signal_close(level, is_top, macd_at_anchor):
    container = FeatureContainer(logging.getLogger(__name__), Config())
    container.highs = torch.tensor([200.0, 11.0, 15.0, 12.0, 13.0, 100.0, 200.0, 500.0])
    container.lows = torch.tensor([0.0, 9.0, 13.0, 6.0, 10.0, 0.0, 1.0, -100.0])
    container.closes = torch.tensor([100.0, 10.0, 14.0, 8.0, 11.0, 50.0, 12.0, 400.0])
    cal = SimpleNamespace(
        dist2X=torch.tensor([0, 0, 1, 2, 3, 4, 5, 6]),
        macd_hist=torch.tensor([0.0, 1.0, 1.0, 1.0, macd_at_anchor, 1.0, 1.0, -1.0]),
        prevF_prA_ids=torch.zeros(8, dtype=torch.long),
        interp_pr=torch.zeros(8),
    )
    anchor_id = 4
    candidate_idx = 6
    anchor_price = container.highs[anchor_id] if is_top else container.lows[anchor_id]
    cols = container._beichi_columns(level)
    use_maximum = macd_at_anchor > 0 if is_top else macd_at_anchor >= 0
    expected_price = 1.0 if use_maximum else 6.0 / 7.0
    expected_time = 4.0 if is_top else 3.0

    for retained_length in (8, candidate_idx + 1):
        container.highs = container.highs[:retained_length]
        container.lows = container.lows[:retained_length]
        container.closes = container.closes[:retained_length]
        row = torch.zeros(FEAT_NUM)
        container._fill_beichi_features(
            row, cal, anchor_id, anchor_price, is_top, level, candidate_idx,
        )
        assert row[cols["dp_0_F"]].item() == pytest.approx(expected_price)
        assert row[cols["dt_0_F"]].item() == expected_time