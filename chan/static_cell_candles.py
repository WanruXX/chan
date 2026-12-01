"""Build static-cell inputs from completed candles using Jiushu's references."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch

import chan  # Initializes Jiushu's import path.
from jiushu.hsvcm_config import DataConfig, KCol, Task
from jiushu.hsvcm_features import (
    FEAT_LIST, build_local_features_full, build_macro_features_recent_4h, build_rank_surprise_features,
    create_curr_id_to_index,
)
from jiushu.hsvcm_indicators import BollingerBandsCalculator, MacdCalculator, remove_successive_same_macd
from jiushu.hsvcm_local_minus_4h import build_local_minus_4h_volatility
from jiushu.hsvcm_targets import extended_exit_end_bank, get_observed_rate_until_x, next_cross_endpoints
from jiushu.hsvcm_tensor_utils import get_fx_mask
from jiushu.policy_v1_inference import static_cell_inputs

if TYPE_CHECKING:
    from jiushu.policy_v1_inference import ProductionStaticCellV1


DAY = 1440
TIMESTAMP_ORIGIN = 1640995200  # Native candle ID zero: 2022-01-01 00:00 UTC.
LOCAL_EDGE = 240  # The batch local builder excludes this many rows at each edge.


def decode_candles(candles, timestamp_origin: int, start: int, end: int, *,
                   log_volume: bool = True) -> torch.Tensor:
    if (len(candles) != end - start
            or any(int(candle["t"]) != timestamp_origin + 60 * (start + i)
                   for i, candle in enumerate(candles))):
        raise ValueError("Replay candles must be consecutive on the original native-ID axis")
    market = torch.tensor([
        [start + i, *(float(candle[key]) for key in ("l", "h", "o", "c")), float(candle["v"])]
        for i, candle in enumerate(candles)
    ], dtype=torch.float64)
    if log_volume:
        market[:, KCol.VOLUME] = market[:, KCol.VOLUME].expm1()
    return market.float()


def _local_bank(market, top, bot, indicators, cfg, *, include_latest=False):
    with TemporaryDirectory() as directory:
        for name, indicator in indicators.items():
            path = Path(directory, f"{name}.pt")
            torch.save(indicator, path)
            setattr(cfg, name, str(path))
        return build_local_features_full(
            market, top, bot, data_config=cfg, device="cpu",
            max_lookup_len=cfg.max_lookup_len, check_bound=LOCAL_EDGE, include_latest=include_latest,
        ).features


@torch.inference_mode()
def build_indicators(market: torch.Tensor, cfg: DataConfig) -> dict[str, torch.Tensor]:
    """Build trailing indicators whose row i uses only candles through i."""
    close = market[:, KCol.CLOSE]
    indicators = {
        f"macd_{name}": MacdCalculator(getattr(cfg, f"macd_{name}_param")).calculate(close)
        for name in ("s", "l", "q")
    }
    indicators["boll_l"] = BollingerBandsCalculator(cfg.boll_l_param).calculate(close)
    return indicators


@torch.inference_mode()
def reconstruct_inputs(market: torch.Tensor, native_start: int, score_start: int,
                       model: ProductionStaticCellV1, *, include_latest: bool = False,
                       indicators: dict[str, torch.Tensor] | None = None):
    """Build inputs for the given history; batch fixtures reserve the final day for outcomes."""
    tail = 0 if include_latest else DAY
    if len(market) < 2 * DAY + tail:
        raise ValueError("Candle reconstruction requires at least two warmup days")
    cfg = DataConfig()
    close = market[:, KCol.CLOSE]
    if indicators is None:
        indicators = build_indicators(market, cfg)
    hist = remove_successive_same_macd(indicators["macd_l"][:, -1].clone())
    top, bot = get_fx_mask(hist, top=True), get_fx_mask(hist, top=False)
    eligible = ((top | bot) & market[:, KCol.VOLUME].ne(0)).nonzero(as_tuple=True)[0]
    cohort = ((top & hist.lt(0)) | (bot & hist.gt(0)))[eligible]
    positions = cohort.nonzero(as_tuple=True)[0]
    positions = positions[(positions > 0) & (eligible[positions] < len(market) - tail)]
    pairs = torch.stack((eligible[positions - 1] + 1, eligible[positions] + 1), dim=1)
    pairs = pairs[pairs[:, 0] > LOCAL_EDGE]
    if include_latest and (not len(pairs) or int(pairs[-1, 1]) != len(market) - 1):
        return None
    local = _local_bank(market, top, bot, indicators, cfg, include_latest=include_latest)
    columns = [feature.value for feature in FEAT_LIST["local"]]
    finite = local[:, columns].isfinite().all(1)[pairs].all(1)
    if bool((~finite & (pairs[:, 1] + native_start >= score_start)).any()):
        raise ValueError("A scored-window signal has incomplete local feature history")
    pairs = pairs[finite]
    ids = pairs[:, 1].contiguous()
    macro = build_macro_features_recent_4h(ids, local, bot, "cpu")
    inputs = static_cell_inputs(
        pairs, local_x_data=local, macro_x_data=macro, bot_fx_mask=bot,
        curr_id_to_index=create_curr_id_to_index(ids, len(market)),
        mask_unsupported_macro=model.mask_unsupported_macro,
    )
    inputs["curr_ids"] = ids + native_start
    inputs["prev_ids"] = pairs[:, 0] + native_start
    warm = model(**inputs, bcrcm_surprise_warmup=True)
    crosses = (hist[1:].sign() - hist[:-1].sign()).abs().eq(2).nonzero(as_tuple=True)[0] + 1
    bar_indices = torch.arange(len(market))
    cross_bank = torch.cat((crosses, torch.tensor([-1])))[
        torch.searchsorted(crosses, bar_indices, right=True)
    ]
    first, second = next_cross_endpoints(ids, cross_bank)
    first = first.masked_fill(first <= ids, -1)
    observed = get_observed_rate_until_x(
        ids, bot_fx_mask=bot, kline_tensor=market, next_x_ids=cross_bank,
    )[Task.SVV_EX]
    end_bank = extended_exit_end_bank(cross_bank)
    maturity = end_bank[ids - 1]
    available = observed.isfinite() & (maturity < len(market))
    volatility = build_local_minus_4h_volatility(market)[ids]
    context = dict(price_volatility=volatility, price_volatility_available=volatility.isfinite().all(1))
    ready = torch.ones_like(available)
    if model.ex_model.include_surprise:
        side = inputs["is_long"]
        encoder = model.ex_model.backbones[0].rate_percentile_encoder_1
        truth = encoder.encode_column(observed.masked_fill(~available, 0), 0, is_long=side)
        ex = warm["ex"]
        surprise = build_rank_surprise_features(
            ids, ex["logit_percentile"], ex["estimated_percentile_residual"], truth, side,
            end_bank, k_len_day=DAY, target_mask=available, min_mature=model.ex_surprise_min_mature,
            history_mode=model.ex_surprise_history_mode,
            normalization=tuple(model.ex_surprise_normalization.cpu().tolist()),
        )
        ready = surprise.valid_row_mask
        context["ex_surprise_context"] = surprise.values.masked_fill(~ready[:, None], torch.nan)
    features = {**inputs, **context, "ex_surprise_available": ready & model.ex_model.include_surprise}
    tracker = dict(t2_id=(first + native_start).masked_fill(first < 0, -1),
                   t3_id=(second + native_start).masked_fill(second < 0, -1),
                   bounded_ex=observed.masked_fill(~available, torch.nan),
                   bounded_ex_maturity_id=torch.where(available, maturity + native_start, -1))
    return features, warm, tracker, ready, close[ids], crosses
