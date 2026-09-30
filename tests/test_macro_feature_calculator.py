import logging
from types import SimpleNamespace

import torch

from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.macro_feature_calculator import MacroRecent4hFeature
from hsvcm_features import LOCAL_FEAT_NUM, build_macro_features_recent_4h


def test_t1_stream_matches_training_with_t1_sample_ids():
    ids = torch.tensor([1, 20, 40, 60, 241, 242, 280, 500])
    is_top = torch.tensor([True, False, True, False, False, True, False, True])
    local = torch.arange(501 * LOCAL_FEAT_NUM, dtype=torch.float32).reshape(501, -1) / 100
    bottom_mask = torch.zeros(501, dtype=torch.bool)
    bottom_mask[ids - 1] = ~is_top
    expected = build_macro_features_recent_4h(ids, local, bottom_mask, "cpu")
    calculator = MacroRecent4hFeature()
    for position, sample_id in enumerate(ids.tolist()):
        if position == 0 or sample_id - int(ids[position - 1]) > 1:
            assert calculator.update((sample_id - 1) * 60, local[sample_id] * 100, True, False) is None
        actual = calculator.update(sample_id * 60, local[sample_id], bool(is_top[position]), True)
        torch.testing.assert_close(actual.values[0], expected.values[position])
        torch.testing.assert_close(actual.counts[0], expected.counts[position])
        torch.testing.assert_close(actual.feature_mask[0], expected.feature_mask[position])


def test_window_is_left_inclusive_and_repeated_row_is_not_counted():
    calculator = MacroRecent4hFeature()
    row = torch.ones(LOCAL_FEAT_NUM)
    first = calculator.update(0, row, True, True)
    assert not first.counts.any()
    assert not first.feature_mask.any()
    boundary = calculator.update(14400, row * 3, True, True)
    assert boundary.counts.tolist() == [[[1, 0]]]
    torch.testing.assert_close(boundary.values[0, :, 0], row[calculator.columns])
    repeated = calculator.update(14400, row * 5, True, True)
    assert repeated.counts.tolist() == [[[1, 0]]]
    assert len(calculator.history) == 2
    later = calculator.update(14401, row * 7, False, True)
    assert later.counts.tolist() == [[[0, 1]]]
    torch.testing.assert_close(later.values[0, :, 1], row[calculator.columns] * 5)


def test_container_rebuild_records_only_t1_and_live_result_exposes_macro(monkeypatch):
    container = FeatureContainer(logging.getLogger(__name__), Config())
    container.timestamps = torch.arange(7, dtype=torch.long) * 60
    container.cal_ml = SimpleNamespace(macd_hist=torch.tensor([-1., -3., -2., -4., -1., -5., -2.]))
    container.features = torch.zeros(7, LOCAL_FEAT_NUM)
    monkeypatch.setattr(
        container, "_build_local_feature_row", lambda candidate_idx, is_top: torch.full((LOCAL_FEAT_NUM,), float(candidate_idx)),
    )
    monkeypatch.setattr(container, "_get_previous_label_known", lambda previous, current: 0)
    container._rebuild_feature_state()
    assert [timestamp for timestamp, _, _ in container.cal_macro.history] == [180, 300]
    assert container.get_current_x().macro_recent_4h is None
    container.timestamps = container.timestamps[:6]
    container.cal_ml.macd_hist = container.cal_ml.macd_hist[:6]
    result = container.get_current_x()
    assert result.macro_recent_4h.counts.tolist() == [[[1, 0]]]
    torch.testing.assert_close(result.macro_recent_4h.values[0, :, 0], torch.full((7,), 3.0))
    assert len(container.cal_macro.history) == 2
    repeated = container.get_current_x()
    torch.testing.assert_close(repeated.macro_recent_4h.values, result.macro_recent_4h.values)
    assert len(container.cal_macro.history) == 2