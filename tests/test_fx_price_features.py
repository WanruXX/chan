import logging
from types import SimpleNamespace

import pytest
import torch

from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import FEAT_NUM, Ft


@pytest.mark.parametrize("is_top", [True, False])
def test_fx_price_changes_use_four_extrema_and_current_direction(is_top):
    container = FeatureContainer(logging.getLogger(__name__), Config())
    container.cal_ml = SimpleNamespace(
        fx_ids=torch.tensor([2, 5, 8, 11, 14]),
        fx_interval_extrema=torch.tensor([80.0, 120.0, 90.0, 150.0, 999.0]),
    )
    row = torch.zeros(FEAT_NUM)
    container._fill_fx_price_features(row, 12, is_top)
    direction = -1 if is_top else 1
    assert row[Ft.dp_l_fx_02.value].item() == pytest.approx(25 * direction)
    assert row[Ft.dp_l_fx_13.value].item() == pytest.approx(12.5 * direction)


def test_missing_initial_interval_only_skips_unavailable_comparison():
    container = FeatureContainer(logging.getLogger(__name__), Config())
    container.cal_ml = SimpleNamespace(
        fx_ids=torch.tensor([2, 5, 8, 11]),
        fx_interval_extrema=torch.tensor([float("nan"), 120.0, 90.0, 150.0]),
    )
    row = torch.zeros(FEAT_NUM)
    container._fill_fx_price_features(row, 9, False)
    assert not row.any()
    container._fill_fx_price_features(row, 12, False)
    assert row[Ft.dp_l_fx_02.value].item() == pytest.approx(25)
    assert row[Ft.dp_l_fx_13.value].item() == 0