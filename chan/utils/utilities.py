from enum import Enum
import datetime
from dataclasses import dataclass
import torch


SEC_IN_MIN = 60

def CURRENT_TIMESTAMP():
    return int(datetime.datetime.now().timestamp())


class Ft(Enum):
    vol_norm = 0
    ms = 1
    dms = 2
    ml = 3
    dml = 4
    dml2 = 5
    mq = 6
    dmq = 7
    dmq2 = 8

    s3_slope_right = 9
    ms3 = 10
    d_ml_ms3 = 11
    dml_fx_prev = 12
    ml_slope_fx_prev = 13

    dist2X_ml = 14
    cur_range = 15
    avg_range_s3_cur = 40
    dp_0_cur = 16

    dp_s_01 = 17
    dp_s_02 = 18
    dp_s_03 = 19
    dp_s_21 = 20
    dp_s_01_21 = 21
    dp_s_0_F = 22
    dt_s_0_F = 23

    dp_l_01 = 24
    dp_l_02 = 25
    dp_l_03 = 26
    dp_l_21 = 27
    dp_l_01_21 = 28
    dp_l_0_F = 29
    dt_l_0_F = 30

    dp_q_01 = 31
    dp_q_02 = 32
    dp_q_03 = 33
    dp_q_21 = 34
    dp_q_01_21 = 35
    dp_q_0_F = 36
    dt_q_0_F = 37

    M2_dt0 = 38
    M2_dp0 = 39

    dt_fx_prev = 41

FEAT_NUM = 42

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


class MacdLevel(Enum):
    SHORT = "s"
    LONG = "l"
    QUSHI = "q"


class TradingPointType(Enum):
    T1 = "t1"
    T3 = "t3"


class ClassificationTask(Enum):
    IF_SUCC = "if_succ"
    IF_SUCC_FLIP = "if_succ_flip"
    SIG_SUCC = "sig_succ"
    BIG_FAIL = "big_fail"

class StopType(Enum):
    SL = 0
    TP = 1
    ACTIVE_SIG = 2
    PASSIVE_SL = 3
    TIMEOUT = 4
    
@dataclass(frozen=True)
class KlineBar:
    timestamp: int
    low: float
    high: float
    open: float
    close: float
    volume: float

    @classmethod
    def from_kline_json(cls, entry, volume_scalar=1.0):
        return cls(
            timestamp=int(entry["t"]),
            low=float(entry["l"]),
            high=float(entry["h"]),
            open=float(entry.get("o", entry["c"])),
            close=float(entry["c"]),
            volume=float(entry["v"]) * volume_scalar,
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
    previous_label_known: torch.Tensor | None = None
    
    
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


def create_range_mask(n, start_ids, end_ids, end_included=True):
    start_ids = torch.as_tensor(start_ids, dtype=torch.long)
    end_ids = torch.as_tensor(end_ids, dtype=torch.long)
    mask = torch.zeros(n, dtype=torch.bool)
    offset = 1 if end_included else 0

    if start_ids.numel() == 0:
        return mask

    indices = torch.cat((start_ids, end_ids + offset))
    values = torch.cat((torch.ones_like(start_ids), -torch.ones_like(end_ids)))
    sorted_indices, sort_order = indices.sort()
    sorted_values = values[sort_order]
    changes = torch.zeros(n + 1, dtype=torch.long)
    changes.index_add_(0, sorted_indices, sorted_values)

    return changes.cumsum(0)[:n] > 0


def get_fx_mask(values, top=None):
    values = torch.as_tensor(values, dtype=torch.float32)
    if values.numel() < 3:
        return torch.zeros(values.shape[0], dtype=torch.bool)

    curr = values[1:-1]
    fx_left = curr - values[:-2]
    fx_right = curr - values[2:]
    if top is None:
        mask = (fx_left * fx_right >= 0) & (fx_right != 0)
    elif top:
        mask = (fx_left * fx_right >= 0) & (fx_right > 0)
    else:
        mask = (fx_left * fx_right >= 0) & (fx_right < 0)

    result = torch.zeros(values.shape[0], dtype=torch.bool)
    result[1:-1] = mask
    return result


def get_dist_to_last(n, init_indices):
    init_indices = torch.as_tensor(init_indices, dtype=torch.long)
    dist_to_last = torch.full((n,), -1, dtype=torch.long)
    if init_indices.numel() == 0:
        return dist_to_last

    dist_to_last[init_indices] = 0
    dist = 1
    while True:
        idx = torch.nonzero((dist_to_last[:-1] != -1) & (dist_to_last[1:] == -1), as_tuple=True)[0]
        if idx.numel() == 0:
            break
        dist_to_last[idx + 1] = dist
        dist += 1

    return dist_to_last
