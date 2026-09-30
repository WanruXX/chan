import copy

import torch

from chan.utils.macd_calculator import MacdFeature
from hsvcm_tensor_utils import get_fx_mask


def _assert_fx_state(feature):
    top = get_fx_mask(feature.macd_hist, top=True)
    mask = get_fx_mask(feature.macd_hist)
    ids = mask.nonzero(as_tuple=True)[0]
    torch.testing.assert_close(feature.fx_ids, ids)
    torch.testing.assert_close(feature.fx_is_top, top[ids])
    assert torch.isnan(feature.fx_interval_extrema[0])
    for position in range(1, len(ids)):
        start = int(ids[position - 1]) + 1
        end = int(ids[position]) + 2
        prices = feature.highs if top[ids[position]] else feature.lows
        expected_price = prices[start:end].max() if top[ids[position]] else prices[start:end].min()
        torch.testing.assert_close(feature.fx_interval_extrema[position], expected_price)
    expected = torch.zeros_like(feature.fx_count_at_signal)
    for point_idx in ids.tolist():
        distance = int(feature.dist2X[point_idx])
        if distance >= 0:
            expected[point_idx + 1] = mask[point_idx - distance:point_idx + 1].sum()
    valid = feature.dist2X[:-1] >= 0
    torch.testing.assert_close(feature.fx_count_at_signal[1:][valid], expected[1:][valid])
    start = len(mask) - 1 - int(feature.dist2X[-1])
    assert feature.current_field_fx_count == int(mask[start:].sum())


def test_initialization_and_incremental_updates_match_fx_masks():
    positions = torch.arange(240, dtype=torch.float32)
    closes = 100 + 5 * torch.sin(positions / 3) + 2 * torch.sin(positions / 11)
    feature = MacdFeature((8, 17, 9), track_fx=True)
    feature.init_with_prices(closes[:100] + 1, closes[:100] - 1, closes[:100])
    _assert_fx_state(feature)
    for index in range(100, len(closes)):
        feature.update_macd_with_current(closes[index] + 1, closes[index] - 1, closes[index])
        _assert_fx_state(feature)


def test_crossing_resets_after_recording_previous_point_count():
    feature = MacdFeature((8, 17, 9), track_fx=True)
    feature.macd_hist = torch.tensor([1.0, 3.0, 2.0, 4.0, -1.0, -3.0, -2.0])
    feature.highs = torch.arange(7, dtype=torch.float32) + 100
    feature.lows = feature.highs - 2
    feature.dist2X = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    feature.fx_count_at_signal = torch.zeros(7, dtype=torch.long)
    for sample_idx in range(7):
        feature._update_fx_state(sample_idx)
        if sample_idx == 4:
            assert feature.fx_count_at_signal[sample_idx] == 3
            assert feature.current_field_fx_count == 0
    assert feature.fx_ids.tolist() == [1, 2, 3, 5]
    assert feature.fx_count_at_signal[-1] == 1


def test_trimming_rebases_indices_and_preserves_counts():
    positions = torch.arange(120, dtype=torch.float32)
    closes = 100 + 5 * torch.sin(positions / 3)
    feature = MacdFeature((8, 17, 9), track_fx=True)
    feature.init_with_prices(closes + 1, closes - 1, closes)
    reference = copy.deepcopy(feature)
    old_ids = feature.fx_ids.clone()
    old_sides = feature.fx_is_top.clone()
    old_counts = feature.fx_count_at_signal.clone()
    old_current = feature.current_field_fx_count
    assert feature.trim_to_recent(40) == 80
    retained = old_ids >= 80
    torch.testing.assert_close(feature.fx_ids, old_ids[retained] - 80)
    torch.testing.assert_close(feature.fx_is_top, old_sides[retained])
    torch.testing.assert_close(feature.fx_interval_extrema, reference.fx_interval_extrema[retained])
    torch.testing.assert_close(feature.fx_count_at_signal, old_counts[80:])
    assert feature.current_field_fx_count == old_current
    for index in range(120, 160):
        close = 100 + 5 * torch.sin(torch.tensor(index / 3))
        feature.update_macd_with_current(close + 1, close - 1, close)
        reference.update_macd_with_current(close + 1, close - 1, close)
        torch.testing.assert_close(feature.fx_count_at_signal, reference.fx_count_at_signal[80:])
        retained = reference.fx_ids >= 80
        torch.testing.assert_close(feature.fx_ids, reference.fx_ids[retained] - 80)
        torch.testing.assert_close(feature.fx_is_top, reference.fx_is_top[retained])
        torch.testing.assert_close(feature.fx_interval_extrema, reference.fx_interval_extrema[retained])
        assert feature.current_field_fx_count == reference.current_field_fx_count


def test_tracking_is_optional():
    closes = 100 + 5 * torch.sin(torch.arange(80, dtype=torch.float32) / 3)
    feature = MacdFeature((8, 17, 9))
    feature.init_with_prices(closes + 1, closes - 1, closes)
    feature.update_macd_with_current(101, 99, 100)
    assert feature.fx_ids.numel() == 0
    assert feature.fx_count_at_signal.numel() == 0