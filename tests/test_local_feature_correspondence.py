import logging
from types import SimpleNamespace

import torch

import chan.utils.feature_engineer as live_features
from chan.config.settings import Config
from chan.utils.utilities import FEAT_NUM, Ft, KlineTensorBatch
import hsvcm_features as training_features
from hsvcm_tensor_utils import get_fx_mask
from hsvcm_indicators import BollingerBandsCalculator


def test_signal_indexing_and_shared_formulas(monkeypatch):
    length = 2000
    positions = torch.arange(length, dtype=torch.float32)
    closes = (
        100 + 8 * torch.sin(positions / 17)
        + 3 * torch.sin(positions / 5) + 0.002 * positions
    )
    highs = closes + 1 + 0.3 * torch.cos(positions / 7)
    lows = closes - 1 - 0.2 * torch.sin(positions / 11)
    volumes = 1 + positions.remainder(13) / 4
    monkeypatch.setattr(live_features, "MAX_LOOKUP_LEN", 64)
    container = live_features.FeatureContainer(logging.getLogger(__name__), Config())
    container._set_batch(KlineTensorBatch(
        (positions * 60).long(), lows, highs, closes, closes, volumes,
    ))
    detect_fx = container._is_ml_fx
    monkeypatch.setattr(
        container, "_is_ml_fx", lambda index, top: index >= 240 and detect_fx(index, top),
    )
    container.init_features()
    monkeypatch.setattr(container, "_is_ml_fx", detect_fx)
    klines = torch.stack((positions * 60, lows, highs, closes, closes, volumes), dim=1)

    def full_macd(cal):
        return torch.stack((
            cal.ema_fast, cal.ema_slow, cal.macd_line, cal.signal_line, cal.macd_hist,
        ), dim=1)

    stored = {
        "s": full_macd(container.cal_ms),
        "l": full_macd(container.cal_ml),
        "q": full_macd(container.cal_mq),
        "boll": BollingerBandsCalculator(container.cfg.boll_l_param).calculate(closes),
    }
    monkeypatch.setattr(training_features.torch, "load", lambda path: stored[path])
    top_mask = get_fx_mask(container.cal_ml.macd_hist, top=True)
    bot_mask = get_fx_mask(container.cal_ml.macd_hist, top=False)
    expected = training_features.build_local_features_full(
        klines, top_mask, bot_mask,
        data_config=SimpleNamespace(macd_s="s", macd_l="l", macd_q="q", boll_l="boll"),
        device="cpu", max_lookup_len=64, check_bound=240,
    ).features
    ids = (top_mask | bot_mask)[240:-240].nonzero(as_tuple=True)[0] + 241
    ids = ids[6:-2]
    assert top_mask[ids - 1].any() and bot_mask[ids - 1].any()
    for index in range(1, length - 1):
        assert container._is_ml_fx(index, top=True) == bool(top_mask[index])
        assert container._is_ml_fx(index, top=False) == bool(bot_mask[index])

    actual = container.features[ids]
    reference = expected[ids]
    matched = torch.isclose(actual, reference, rtol=1e-5, atol=1e-5, equal_nan=True)
    macd_columns = [feature.value for feature in (
        Ft.dp_ms_fast_cur, Ft.dp_ms_slow_cur, Ft.ms_macd,
        Ft.ms_signal, Ft.dp_ml_slow_cur, Ft.ml_signal,
    )]
    torch.testing.assert_close(
        actual[:, macd_columns], reference[:, macd_columns],
        rtol=1e-5, atol=1e-5,
    )
    bollinger_columns = [Ft.boll_l_F.value, Ft.boll_l_F_cur.value]
    torch.testing.assert_close(
        actual[:, bollinger_columns], reference[:, bollinger_columns],
        rtol=1e-5, atol=1e-5,
    )
    shared = [
        Ft.vol_norm, Ft.ms, Ft.dms, Ft.ml, Ft.dml, Ft.dml2, Ft.mq, Ft.dmq, Ft.dmq2,
        Ft.s3_slope_right, Ft.ms3, Ft.d_ml_ms3, Ft.dt_fx_prev,
        Ft.ml_slope_fx_prev, Ft.cur_range, Ft.avg_range_s3_cur, Ft.dp_0_cur,
        Ft.nth2X_ml,
    ]
    field_columns = [feature.value for feature in (
        Ft.dp_s_0_F, Ft.dt_s_0_F, Ft.dp_l_0_F,
        Ft.dt_l_0_F, Ft.dp_q_0_F, Ft.dt_q_0_F,
    )]
    torch.testing.assert_close(
        actual[:, field_columns], reference[:, field_columns],
        rtol=1e-5, atol=1e-5,
    )
    torch.testing.assert_close(
        actual[:, [Ft.M2_dt0.value, Ft.M2_dp0.value]],
        reference[:, [Ft.M2_dt0.value, Ft.M2_dp0.value]],
        rtol=1e-5, atol=1e-5,
    )
    torch.testing.assert_close(
        actual[:, [Ft.dp_l_fx_02.value, Ft.dp_l_fx_13.value]],
        reference[:, [Ft.dp_l_fx_02.value, Ft.dp_l_fx_13.value]],
        rtol=1e-5, atol=1e-5,
    )
    torch.testing.assert_close(
        actual[:, [feature.value for feature in shared]],
        reference[:, [feature.value for feature in shared]],
        rtol=1e-5, atol=1e-4,
    )
    print(f"Compared {ids.numel()} signal rows; matching columns:")
    print([feature.name for feature in Ft if feature.value < FEAT_NUM and matched[:, feature.value].all()])
    for feature in Ft:
        if feature.value >= FEAT_NUM or matched[:, feature.value].all():
            continue
        column = feature.value
        first = (~matched[:, column]).nonzero(as_tuple=True)[0][0]
        print(
            feature.name, "mismatched rows:", int((~matched[:, column]).sum()),
            "sample:", int(ids[first]), "live:", float(actual[first, column]),
            "training:", float(reference[first, column]),
        )