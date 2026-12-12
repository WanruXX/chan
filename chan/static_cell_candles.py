"""Decode completed Gate and fixture candles on the model's native clock."""

import chan  # Initializes Jiushu's import path.
import torch

from common.data_config import KCol, MODEL_DAY_KLINES


DAY = MODEL_DAY_KLINES
TIMESTAMP_ORIGIN = 1640995200  # Native candle ID zero: 2022-01-01 00:00 UTC.
LOCAL_EDGE = 240  # The batch local builder excludes this many rows at each edge.


def decode_candles(candles, timestamp_origin: int, start: int, end: int, *,
                   log_volume: bool = True, interval_seconds: int = 60) -> torch.Tensor:
    if (len(candles) != end - start
            or any(int(candle["t"]) != timestamp_origin + interval_seconds * (start + i)
                   for i, candle in enumerate(candles))):
        raise ValueError(f"{interval_seconds // 60}m candles must be consecutive on the native-ID axis")
    market = torch.tensor([
        [start + i, *(float(candle[key]) for key in ("l", "h", "o", "c")), float(candle["v"])]
        for i, candle in enumerate(candles)
    ], dtype=torch.float64)
    if log_volume:
        market[:, KCol.VOLUME] = market[:, KCol.VOLUME].expm1()
    return market.float()
