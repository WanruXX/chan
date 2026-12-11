import json
import logging
from pathlib import Path

import pytest
import torch

from chan.config.settings import Config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import StatusCode


INIT_BARS = 1440


def _load_fixture_bars():
    path = Path(__file__).resolve().parents[1] / "scripts" / "ETH_USDT_test-2355840-2363040.json"
    if not path.is_file():
        pytest.skip("Optional historical MACD fixture is not installed")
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

