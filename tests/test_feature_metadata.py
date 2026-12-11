import torch

from chan.utils import utilities
from common.feature_def import DISCRETE_FEATURES, FEAT_LIST, LOCAL_FEAT_NUM, Ft


def test_feature_definitions_are_shared_with_jiushu():
    assert utilities.Ft is Ft
    assert utilities.FEAT_LIST is FEAT_LIST
    assert utilities.DISCRETE_FEATURES is DISCRETE_FEATURES
    assert utilities.FEAT_NUM == LOCAL_FEAT_NUM


def test_local_feature_width_includes_new_features_but_not_model_outputs():
    features = torch.zeros((1, utilities.FEAT_NUM))
    features[:, Ft.dp_l_fx_13.value] = 1.0

    assert features.shape == (1, LOCAL_FEAT_NUM)
    assert features[0, Ft.dp_l_fx_13.value].item() == 1.0
    assert Ft.macro_window_count.value == LOCAL_FEAT_NUM
    assert Ft.logits.value >= LOCAL_FEAT_NUM
    assert Ft.observed_rate.value >= LOCAL_FEAT_NUM