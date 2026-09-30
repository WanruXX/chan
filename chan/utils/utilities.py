from enum import Enum
import datetime
from dataclasses import dataclass, fields
import torch

from hsvcm_features import DISCRETE_FEATURES, FEAT_LIST, LOCAL_FEAT_NUM, Ft, MacroRecent4hResult


SEC_IN_MIN = 60

def CURRENT_TIMESTAMP():
    return int(datetime.datetime.now().timestamp())


FEAT_NUM = LOCAL_FEAT_NUM

class StatusCode(Enum):
    INIT = 0
    RUNNING = 1
    SYNC_SUCCESS = 2
    SYNC_RETRY_REQUIRED = 4
    REINIT_REQUIRED = 5
    STOPPED = 6
    REFRESHING = 7

class TradeStatus(Enum):
    LONG = 1
    SHORT = -1
    EMPTY = 0


class TradingPointType(Enum):
    T1 = "t1"
    T3 = "t3"


@dataclass(frozen=True)
class KlineBar:
    timestamp: int
    low: float
    high: float
    open: float
    close: float
    volume: float

    @classmethod
    def from_kline_json(cls, entry):
        return cls(
            timestamp=int(entry["t"]),
            low=float(entry["l"]),
            high=float(entry["h"]),
            open=float(entry.get("o", entry["c"])),
            close=float(entry["c"]),
            volume=float(entry["v"]),
        )


@dataclass(frozen=True)
class KlineTensorBatch:
    timestamps: torch.Tensor
    lows: torch.Tensor
    highs: torch.Tensor
    opens: torch.Tensor
    closes: torch.Tensor
    volumes: torch.Tensor

    @classmethod
    def from_kline_json(cls, entries):
        return cls.from_bars([KlineBar.from_kline_json(entry) for entry in entries])

    def select(self, indices):
        return type(self)(**{field.name: getattr(self, field.name)[indices] for field in fields(self)})

    @classmethod
    def from_bars(cls, bars):
        if len(bars) == 0:
            return cls.empty()

        return cls(
            timestamps=torch.tensor([bar.timestamp for bar in bars], dtype=torch.long),
            lows=torch.tensor([bar.low for bar in bars], dtype=torch.float32),
            highs=torch.tensor([bar.high for bar in bars], dtype=torch.float32),
            opens=torch.tensor([bar.open for bar in bars], dtype=torch.float32),
            closes=torch.tensor([bar.close for bar in bars], dtype=torch.float32),
            volumes=torch.tensor([bar.volume for bar in bars], dtype=torch.float32),
        )

    @classmethod
    def empty(cls):
        return cls(
            timestamps=torch.empty(0, dtype=torch.long),
            lows=torch.empty(0, dtype=torch.float32),
            highs=torch.empty(0, dtype=torch.float32),
            opens=torch.empty(0, dtype=torch.float32),
            closes=torch.empty(0, dtype=torch.float32),
            volumes=torch.empty(0, dtype=torch.float32),
        )


@dataclass(frozen=True)
class FeaturePoint:
    index: int
    point_type: TradingPointType
    is_top: bool


@dataclass(frozen=True)
class FeatureCalculationResult:
    features: torch.Tensor
    candidate_ids: torch.Tensor
    points: tuple[FeaturePoint, ...] = ()
    previous_features: torch.Tensor | None = None
    previous_points: tuple[FeaturePoint, ...] = ()
    macro_recent_4h: MacroRecent4hResult | None = None
    
    
def get_slice_extrema_dist(m, m1, m2, min_extrema=True):
    m = torch.as_tensor(m)
    m1 = torch.as_tensor(m1, dtype=torch.long)
    m2 = torch.as_tensor(m2, dtype=torch.long)

    n = m1.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.long)

    lengths = m2 - m1
    max_len = int(lengths.max().item())

    row_offsets = torch.arange(max_len, dtype=torch.long)[None, :]     # shape [1, max_len]
    row_offsets = row_offsets.expand(n, max_len)                       # shape [n, max_len]

    start_indices = m1[:, None]                                        # shape [n, 1]
    all_indices = start_indices + row_offsets                          # shape [n, max_len]

    valid = row_offsets < lengths[:, None]
    safe_indices = torch.clamp(all_indices, 0, m.shape[0] - 1)
    gathered = m[safe_indices]

    if min_extrema:
        masked_values = torch.where(valid, gathered, torch.full_like(gathered, float("inf")))
        local_arg = torch.argmin(masked_values, dim=1)
    else:
        masked_values = torch.where(valid, gathered, torch.full_like(gathered, float("-inf")))
        local_arg = torch.argmax(masked_values, dim=1)

    return local_arg


def get_slice_mean(values, start_ids, end_ids):
    values = torch.as_tensor(values, dtype=torch.float32)
    start_ids = torch.as_tensor(start_ids, dtype=torch.long)
    end_ids = torch.as_tensor(end_ids, dtype=torch.long)

    n = start_ids.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.float32)

    lengths = end_ids - start_ids
    max_len = int(lengths.max().item())
    row_offsets = torch.arange(max_len, dtype=torch.long)[None, :].expand(n, max_len)
    all_indices = start_ids[:, None] + row_offsets
    valid = row_offsets < lengths[:, None]
    safe_indices = torch.clamp(all_indices, 0, values.shape[0] - 1)
    gathered = values[safe_indices]
    masked_values = torch.where(valid, gathered, torch.zeros_like(gathered))

    return masked_values.sum(dim=1) / lengths.to(torch.float32)


