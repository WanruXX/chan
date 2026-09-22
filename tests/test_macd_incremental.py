import json
import logging
import pickle
from pathlib import Path

import torch

from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import FeaturePoint, StatusCode, TradingPointType
from scripts.offline_simulation import INIT_BARS


def _load_fixture_bars():
    path = Path(__file__).resolve().parents[1] / "scripts" / "ETH_USDT_test-2355840-2363040.json"
    return sorted(json.loads(path.read_text(encoding="utf-8")), key=lambda entry: int(entry["t"]))


def test_incremental_pr_anchor_interpolation_matches_full_recompute():
    bars = _load_fixture_bars()
    end = 5858
    cfg = Config()
    logger = logging.getLogger("test.macd_incremental")

    incremental = FeatureContainer(logger, cfg)
    assert incremental.init_from_kline(bars[:INIT_BARS]) == StatusCode.INIT
    incremental.init_features()
    for bar in bars[INIT_BARS:end]:
        assert incremental.update_with_new_kline([bar]) == StatusCode.SYNC_SUCCESS

    full = FeatureContainer(logger, cfg)
    assert full.init_from_kline(bars[:end]) == StatusCode.INIT
    full.init_features()

    window = slice(5828, 5858)
    assert torch.equal(incremental.cal_ms.prevF_prA_ids[window], full.cal_ms.prevF_prA_ids[window])
    assert torch.allclose(incremental.cal_ms.interp_pr[window], full.cal_ms.interp_pr[window])


def test_warmup_initialization_replays_historical_feature_rows():
    bars = _load_fixture_bars()
    cfg = Config()
    container = FeatureContainer(logging.getLogger("test.feature_warmup"), cfg)

    assert container.init_from_kline(bars[:INIT_BARS]) == StatusCode.INIT
    container.init_features()

    warmup_rows = container.features[:INIT_BARS]
    assert container.features.shape[0] == len(container.timestamps)
    assert int((warmup_rows.abs().sum(dim=1) > 0).sum().item()) > 0
    assert container.last_fx_row is not None
    assert container.last_fx_idx + 1 < INIT_BARS
    assert torch.allclose(container.last_fx_row, container.features[container.last_fx_idx + 1])


def test_t1_t3_known_label_uses_causal_extreme_update_after_zero_cross():
    bars = _load_fixture_bars()
    cfg = Config()
    container = FeatureContainer(logging.getLogger("test.feature_known_label"), cfg)

    assert container.init_from_kline(bars[:INIT_BARS + 7200]) == StatusCode.INIT
    container.init_features()

    assert container._current_field_extreme_idx(5497, is_top=False) == 5497
    assert container._current_field_extreme_idx(7972, is_top=False) == 7972
    assert container._current_field_extreme_idx(8581, is_top=False) == 8581

    assert container._get_previous_label_known(
        FeaturePoint(index=5495, point_type=TradingPointType.T1, is_top=True),
        FeaturePoint(index=5496, point_type=TradingPointType.T3, is_top=False),
    ) == 1
    assert container._get_previous_label_known(
        FeaturePoint(index=7970, point_type=TradingPointType.T1, is_top=True),
        FeaturePoint(index=7971, point_type=TradingPointType.T3, is_top=False),
    ) == 1
    assert container._get_previous_label_known(
        FeaturePoint(index=8541, point_type=TradingPointType.T1, is_top=True),
        FeaturePoint(index=8557, point_type=TradingPointType.T3, is_top=False),
    ) == 1


def test_t1_t3_known_label_pickle_comparison_without_feature_rebuild():
    bars = _load_fixture_bars()
    expected_path = Path(__file__).resolve().parents[1] / "scripts" / "ETH_USDT_test_expected_results-2355840-2363040.pkl"
    expected = pickle.loads(expected_path.read_bytes())
    expected_rels = [idx for idx, trans_type in enumerate(expected["trans_types"]) if abs(int(trans_type)) == 2]
    expected_known = {
        rel: int(expected["if_succ"]["t1_t3"]["dataset"]["prev_known"][pos])
        for pos, rel in enumerate(expected_rels)
    }

    cfg = Config()
    logger = logging.getLogger("test.feature_known_label_pickle")
    full = FeatureContainer(logger, cfg)
    assert full.init_from_kline(bars[:INIT_BARS + 7200]) == StatusCode.INIT
    full.init_features()

    warmup = FeatureContainer(logger, cfg)
    assert warmup.init_from_kline(bars[:INIT_BARS]) == StatusCode.INIT
    warmup.init_features()

    previous_point = warmup.last_fx_point
    seen = 0
    mismatches = []
    for candidate_idx in range(INIT_BARS, INIT_BARS + 7200):
        point_idx = candidate_idx - 1
        is_top = full._is_ml_fx(point_idx, top=True)
        is_bottom = full._is_ml_fx(point_idx, top=False)
        if not is_top and not is_bottom:
            continue

        current_point = FeaturePoint(
            index=point_idx,
            point_type=full._get_point_type(point_idx, is_top),
            is_top=is_top,
        )
        rel = candidate_idx - INIT_BARS
        if previous_point is not None and rel in expected_known:
            seen += 1
            got = full._get_previous_label_known(previous_point, current_point)
            want = expected_known[rel]
            if got != want:
                mismatches.append(rel)
        previous_point = current_point

    assert seen == len(expected_rels)
    assert len(mismatches) == 14