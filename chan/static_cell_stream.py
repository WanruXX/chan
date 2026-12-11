"""Incremental candle and signal state shared by replay and demo execution."""

import logging
from collections import deque
from dataclasses import dataclass

import torch

from chan.config.settings import Config
from chan.static_cell_candles import DAY, LOCAL_EDGE
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import FeaturePoint
from jiushu.hsvcm_config import KCol
from jiushu.hsvcm_features import FEAT_LIST
from jiushu.hsvcm_local_minus_4h import build_local_minus_4h_volatility
from jiushu.hsvcm_rank_geometry import local_rank_geometry
from jiushu.hsvcm_tensor_utils import get_fx_mask


HISTORY_RETAIN_BARS = 3 * DAY
HISTORY_TRIM_INTERVAL = 7 * DAY


@dataclass
class SignalInputs:
    features: dict
    ranks: dict
    ready: bool

    def model_inputs(self):
        return {key: value for key, value in self.features.items()
                if key != "ex_surprise_available" and value is not None}


@dataclass
class _Donor:
    origin: int
    side: bool
    close: torch.Tensor
    baseline: torch.Tensor
    extreme: torch.Tensor | None = None


class StaticCellStream:
    def __init__(self, model, cfg: Config):
        self.model = model
        self.local = FeatureContainer(logging.getLogger(__name__), cfg)
        self.previous = None
        self.macro = deque()
        self.pending = []
        self.mature = deque()
        self.volatility = deque(maxlen=DAY + 2)
        self.last_id = None
        self._next_trim_id = None
        self.trimmed = False
        self.local_columns = [ft.value for ft in FEAT_LIST["local"]]
        self.macro_columns = [ft.value for ft in FEAT_LIST["macro_recent_4h"]]

    @torch.inference_mode()
    def append(self, native_id: int, candle: torch.Tensor, *, detect=True):
        if self.last_id is not None and native_id != self.last_id + 1:
            raise ValueError("Static-cell stream requires consecutive completed candles")
        self.trimmed = False
        if self._next_trim_id is None:
            self._next_trim_id = native_id + HISTORY_RETAIN_BARS + HISTORY_TRIM_INTERVAL
        elif native_id >= self._next_trim_id:
            self.trimmed = self.trim_history()
            self._next_trim_id = native_id + HISTORY_TRIM_INTERVAL
        self.last_id = native_id
        local = self.local
        i = len(local.closes)
        for field, column in (("lows", KCol.LOW), ("highs", KCol.HIGH),
                              ("closes", KCol.CLOSE), ("volumes", KCol.VOLUME)):
            setattr(local, field, torch.cat((getattr(local, field), candle[column].reshape(1))))
        close = candle[KCol.CLOSE]
        self.volatility.append(close)
        if not i:
            for cal in (local.cal_ms, local.cal_ml, local.cal_mq):
                cal.init_macd_raws(local.closes)
                cal.highs, cal.lows = local.highs, local.lows
                cal.all_Xs = torch.zeros(1, dtype=torch.long)
                cal.dist2X = torch.zeros(1, dtype=torch.long)
                cal.prevF_prA_ids = torch.zeros(1, dtype=torch.long)
                cal.interp_pr = torch.zeros(1)
                cal.fx_count_at_signal = torch.zeros(1, dtype=torch.long)
            local.cal_boll_l.init_with_prices(local.closes)
            return False, None

        local.update_features_with_at_kline_idx(i)
        hist = local.cal_ml.macd_hist
        crossed = bool((hist[-1].sign() - hist[-2].sign()).abs() == 2)
        self._advance_donors(native_id, candle, crossed)
        top = i >= 2 and local._is_ml_fx(i - 1, True)
        bottom = i >= 2 and local._is_ml_fx(i - 1, False)
        if not (top or bottom):
            return crossed, None
        point = FeaturePoint(index=i - 1, point_type=local._get_point_type(i - 1, top), is_top=top)
        row = local._build_local_feature_row(i, top) if local.last_fx_point is not None and i > LOCAL_EDGE else None
        local.last_fx_idx, local.last_fx_point = i - 1, point
        if not bool(local.volumes[i - 1]):
            return crossed, None
        previous = self.previous
        self.previous = (native_id, top, row)
        is_signal = bool(hist[-2] < 0 if top else hist[-2] > 0)
        if not detect or not is_signal or row is None or previous is None or previous[2] is None:
            return crossed, None
        if not bool(torch.isfinite(row[self.local_columns]).all()
                    and torch.isfinite(previous[2][self.local_columns]).all()):
            if i >= 2 * DAY:
                raise ValueError(f"Incomplete local features at candle {native_id}")
            return crossed, None
        return crossed, self._signal(native_id, top, row, previous, close)

    @torch.inference_mode()
    def trim_history(self) -> bool:
        local = self.local
        retain = HISTORY_RETAIN_BARS
        offset = len(local.closes) - retain
        if offset <= 0 or local.last_fx_idx < offset:
            return False
        # Keep prior extrema and interpolation anchors needed by the next local row.
        for cal in (local.cal_ms, local.cal_ml, local.cal_mq):
            if (len(cal.all_Xs) < 10 or int(cal.all_Xs[-10]) < offset
                    or not bool(cal.macd_hist[-1])):
                return False
        if len(local.cal_ml.fx_ids) < 4 or int(local.cal_ml.fx_ids[-4]) < offset:
            return False
        short = local.cal_ms.macd_hist[offset:]
        if not all(bool(get_fx_mask(short, top=side).any()) for side in (True, False)):
            return False
        return bool(local.trim_to_recent(retain))

    def _advance_donors(self, native_id, candle, crossed):
        recent = self.model.ex_surprise_history_mode == "recent24h"
        cutoff = native_id - DAY
        if recent:
            while self.mature and self.mature[0][0] < cutoff:
                self.mature.popleft()
        for donor in tuple(self.pending):
            if recent and donor.origin < cutoff:
                self.pending.remove(donor)
                continue
            price = candle[KCol.HIGH if donor.side else KCol.LOW]
            if donor.extreme is None:
                if crossed:
                    donor.extreme = price
                continue
            donor.extreme = (torch.maximum if donor.side else torch.minimum)(donor.extreme, price)
            if crossed:
                rate = (donor.extreme - donor.close) / donor.close
                if not donor.side:
                    rate = -rate
                encoder = self.model.ex_model.backbones[0].rate_percentile_encoder_1
                truth = encoder.encode_column(rate.reshape(1), 0, is_long=torch.tensor([donor.side]))
                self.mature.append((donor.origin, native_id, donor.side,
                                    truth.reshape(()).double() - donor.baseline))
                self.pending.remove(donor)
        if not recent:
            while len(self.mature) > 100 and self.mature[-100][1] < native_id:
                self.mature.popleft()

    def _signal(self, native_id, side, row, previous, close):
        prev_id, prev_side, prev_row = previous
        while self.macro and self.macro[0][0] < native_id - 240:
            self.macro.popleft()
        macro_row = row[self.macro_columns]
        means, counts = [], []
        for direction in (side, not side):
            rows = [values for _, candidate, values in self.macro if candidate == direction]
            means.append(torch.stack(rows).double().mean(0).float() if rows else macro_row)
            counts.append(len(rows))
        self.macro.append((native_id, side, macro_row))
        mean = torch.stack(means, dim=-1)[None]
        count = torch.tensor([[counts]], dtype=torch.float32)
        features = dict(
            raw=dict(curr_self=row[None, self.local_columns], prev_curr=prev_row[None, self.local_columns],
                     macro_recent_4h=mean, macro_count=count),
            curr_ids=torch.tensor([native_id]), prev_ids=torch.tensor([prev_id]),
            is_long=torch.tensor([side]), prev_is_long=torch.tensor([prev_side]),
            rank_geometry=local_rank_geometry(torch.stack((prev_row, row)), torch.tensor([[0, 1]])),
            masks={"macro_recent_4h": count.bool().expand_as(mean)}
            if self.model.mask_unsupported_macro else None,
        )
        ranks = self.model(**features, bcrcm_surprise_warmup=True)
        volatility = torch.full((1, 2), torch.nan, dtype=torch.float64)
        if len(self.volatility) == DAY + 2:
            trailing = torch.stack(tuple(self.volatility))
            window = trailing.new_zeros((len(trailing), len(KCol)))
            window[:, KCol.CLOSE] = trailing
            volatility = build_local_minus_4h_volatility(window)[-1:]
        features.update(price_volatility=volatility, price_volatility_available=volatility.isfinite().all(1))
        ready = True
        if self.model.ex_model.include_surprise:
            ex = ranks["ex"]
            baseline = (ex["logit_percentile"] + ex["estimated_percentile_residual"]).clamp(0, 1).mean().double()
            self.pending.append(_Donor(native_id, side, close, baseline))
            eligible = [donor for donor in self.mature if donor[1] < native_id]
            if self.model.ex_surprise_history_mode == "rolling100":
                eligible = eligible[-100:] if len(eligible) >= 100 else []
            errors = [error for _, _, direction, error in eligible if direction != side]
            ready = len(errors) >= self.model.ex_surprise_min_mature
            surprise = torch.full((1, 1), torch.nan)
            if ready:
                center, scale = self.model.ex_surprise_normalization.cpu()
                surprise[0, 0] = (torch.stack(errors).std(unbiased=False) - center) / scale
            features["ex_surprise_context"] = surprise
        features["ex_surprise_available"] = torch.tensor([ready and self.model.ex_model.include_surprise])
        return SignalInputs(features, ranks, ready)
