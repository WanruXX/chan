"""Feature engineering utilities for quantitative analysis."""

import torch
from chan.utils.utilities import (
    StatusCode,
    CURRENT_TIMESTAMP,
    SEC_IN_MIN,
    Ft,
    FEAT_NUM,
    KlineBar,
    KlineTensorBatch,
    FeatureCalculationResult,
    FeaturePoint,
    TradingPointType,
    get_slice_extrema_dist,
)
from chan.utils.macd_calculator import MacdFeature
from chan.utils.bollinger_calculator import BollingerFeature
from chan.utils.macro_feature_calculator import MacroRecent4hFeature
from chan.config.settings import Config


MAX_LOOKUP_LEN = 60 * 24


class FeatureContainer:
    def __init__(self, logger, cfg: Config):
        self.logger = logger
        self.cfg = cfg
        
        self.timestamps = torch.empty(0, dtype=torch.long)
        self.opens = torch.empty(0, dtype=torch.float32)
        self.highs = torch.empty(0, dtype=torch.float32)
        self.lows = torch.empty(0, dtype=torch.float32)
        self.closes = torch.empty(0, dtype=torch.float32)
        self.volumes = torch.empty(0, dtype=torch.float32)
        
        self.cal_ms = MacdFeature(cfg.macd_s_param)
        self.cal_ml = MacdFeature(cfg.macd_l_param, track_fx=True)
        self.cal_mq = MacdFeature(cfg.macd_q_param)
        self.cal_boll_l = BollingerFeature(cfg.boll_l_param)
        self.cal_macro = MacroRecent4hFeature()
        self.last_fx_prev_idx = -1
        self.last_fx_idx = -1
        self.last_fx_row = None
        self.last_fx_point = None
        self.dummy_kline_timestamp = None
        self._passive_stop_ids1_cache = None
        self._passive_stop_ids1_cache_len = 0
        

    def _append_batch(self, batch: KlineTensorBatch):
        self.timestamps = torch.cat((self.timestamps, batch.timestamps))
        self.opens = torch.cat((self.opens, batch.opens))
        self.highs = torch.cat((self.highs, batch.highs))
        self.lows = torch.cat((self.lows, batch.lows))
        self.closes = torch.cat((self.closes, batch.closes))
        self.volumes = torch.cat((self.volumes, batch.volumes))
        self._clear_passive_stop_cache()

    def _set_batch(self, batch: KlineTensorBatch):
        self.timestamps = batch.timestamps
        self.opens = batch.opens
        self.highs = batch.highs
        self.lows = batch.lows
        self.closes = batch.closes
        self.volumes = batch.volumes
        self.dummy_kline_timestamp = None
        self._clear_passive_stop_cache()

    def _clear_passive_stop_cache(self):
        self._passive_stop_ids1_cache = None
        self._passive_stop_ids1_cache_len = 0
        
    def init_from_kline(self, kline_json):
        bars = [KlineBar.from_kline_json(entry) for entry in kline_json]
        self._set_batch(KlineTensorBatch.from_bars(bars))
        if len(self.timestamps) == 0:
            self.logger.warning("No kline data loaded. All feature arrays are empty.")
            return StatusCode.REINIT_REQUIRED
        else:
            self.logger.debug(f"Loaded {len(self.timestamps)} kline entries. Timestamp range: {self.timestamps[0]} to {self.timestamps[-1]}")
            missed_t = torch.nonzero(self.timestamps[1:] - self.timestamps[:-1] != SEC_IN_MIN, as_tuple=True)[0]
            if len(missed_t) > 0:
                self.logger.warning(f"Missing timestamps at indices: {missed_t + 1}, corresponding to timestamps: {self.timestamps[missed_t + 1]}")
                return StatusCode.REINIT_REQUIRED
            return StatusCode.INIT

    def init_features(self):
        self.cal_ms.init_with_prices(self.highs, self.lows, self.closes)
        self.cal_ml.init_with_prices(self.highs, self.lows, self.closes)
        self.cal_mq.init_with_prices(self.highs, self.lows, self.closes)
        self.cal_boll_l.init_with_prices(self.closes)
        
        self.features = torch.zeros((len(self.timestamps), FEAT_NUM), dtype=torch.float32)
        self._rebuild_feature_state()

    def upsert_dummy_kline(self, kline_json):
        bar = KlineBar.from_kline_json(kline_json)
        if len(self.timestamps) == 0:
            return StatusCode.REINIT_REQUIRED

        last_timestamp = int(self.timestamps[-1].item())
        if bar.timestamp == last_timestamp:
            self._replace_last_bar(bar)
            self.dummy_kline_timestamp = bar.timestamp
            self.init_features()
            return StatusCode.SYNC_SUCCESS
        if bar.timestamp != last_timestamp + SEC_IN_MIN:
            self.logger.warning("Dummy kline timestamp %s does not follow existing last timestamp %s", bar.timestamp, last_timestamp)
            return StatusCode.SYNC_RETRY_REQUIRED

        self._append_batch(KlineTensorBatch.from_bars([bar]))
        self.update_features_with_at_kline_idx(len(self.timestamps) - 1)
        self.dummy_kline_timestamp = bar.timestamp
        return StatusCode.SYNC_SUCCESS
        
    def update_with_new_kline(self, new_kline_json):
        if CURRENT_TIMESTAMP() - self.timestamps[-1] < SEC_IN_MIN:
            return StatusCode.SYNC_SUCCESS

        new_klines = FeatureContainer(self.logger, self.cfg)
        new_kline_status = new_klines.init_from_kline(new_kline_json)
        if new_kline_status != StatusCode.INIT:
            self.logger.warning(f"Failed to initialize new kline data. Status code: {new_kline_status}")
            return StatusCode.SYNC_RETRY_REQUIRED
        
        replaced_dummy = False
        if self.dummy_kline_timestamp is not None:
            dummy_matches = torch.nonzero(new_klines.timestamps == self.dummy_kline_timestamp, as_tuple=True)[0]
            if len(dummy_matches) > 0 and len(self.timestamps) > 0 and int(self.timestamps[-1].item()) == self.dummy_kline_timestamp:
                match_idx = int(dummy_matches[-1].item())
                self._replace_last_bar(KlineBar(
                    timestamp=int(new_klines.timestamps[match_idx].item()),
                    low=float(new_klines.lows[match_idx].item()),
                    high=float(new_klines.highs[match_idx].item()),
                    open=float(new_klines.opens[match_idx].item()),
                    close=float(new_klines.closes[match_idx].item()),
                    volume=float(new_klines.volumes[match_idx].item()),
                ))
                self.dummy_kline_timestamp = None
                self.init_features()
                replaced_dummy = True

        if new_klines.timestamps[0] <= self.timestamps[-1]:
            self.logger.warning(f"New kline data overlaps with existing data. Existing last timestamp: {self.timestamps[-1]}, New first timestamp: {new_klines.timestamps[0]}")
            overlap_index = torch.nonzero(new_klines.timestamps > self.timestamps[-1], as_tuple=True)[0]
            if len(overlap_index) == 0:
                if replaced_dummy:
                    return StatusCode.SYNC_SUCCESS
                self.logger.warning("All new kline data overlaps with existing data. No update performed.")
                return StatusCode.SYNC_RETRY_REQUIRED
            new_klines.timestamps = new_klines.timestamps[overlap_index]
            new_klines.opens = new_klines.opens[overlap_index]
            new_klines.highs = new_klines.highs[overlap_index]
            new_klines.lows = new_klines.lows[overlap_index]
            new_klines.closes = new_klines.closes[overlap_index]
            new_klines.volumes = new_klines.volumes[overlap_index]
        
        if new_klines.timestamps[0] != self.timestamps[-1] + SEC_IN_MIN:
            self.logger.warning(f"Non-successive timestamps detected after overlap. Expected first new timestamp: {self.timestamps[-1] + SEC_IN_MIN}, Actual first new timestamp: {new_klines.timestamps[0]}")
            return StatusCode.SYNC_RETRY_REQUIRED

        self._append_batch(KlineTensorBatch(
            timestamps=new_klines.timestamps,
            opens=new_klines.opens,
            highs=new_klines.highs,
            lows=new_klines.lows,
            closes=new_klines.closes,
            volumes=new_klines.volumes,
        ))
        for idx in range(len(self.timestamps) - len(new_klines.timestamps), len(self.timestamps)):
            self.update_features_with_at_kline_idx(idx)
        return StatusCode.SYNC_SUCCESS

    def _replace_last_bar(self, bar: KlineBar):
        self.timestamps[-1] = int(bar.timestamp)
        self.opens[-1] = float(bar.open)
        self.highs[-1] = float(bar.high)
        self.lows[-1] = float(bar.low)
        self.closes[-1] = float(bar.close)
        self.volumes[-1] = float(bar.volume)
        
    def update_features_with_at_kline_idx(self, idx):
        high = self.highs[idx]
        low = self.lows[idx]
        close = self.closes[idx]

        self.cal_ms.update_macd_with_current(high, low, close)
        self.cal_ml.update_macd_with_current(high, low, close)
        self.cal_mq.update_macd_with_current(high, low, close)
        self.cal_boll_l.update_with_current(close)
        
        return StatusCode.SYNC_SUCCESS
    
    def get_current_x(self):
        candidate_idx = len(self.cal_ml.macd_hist) - 1
        point_idx = candidate_idx - 1
        is_top = self._is_ml_fx(point_idx, top=True)
        is_bottom = self._is_ml_fx(point_idx, top=False)
        if not is_top and not is_bottom:
            return FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            )

        row = self._build_local_feature_row(candidate_idx, is_top)
        self._ensure_feature_rows(len(self.cal_ml.macd_hist))
        self.features[candidate_idx] = row

        point_type = self._get_point_type(point_idx, is_top)
        point = FeaturePoint(index=point_idx, point_type=point_type, is_top=is_top)
        macro = self.cal_macro.update(
            self.timestamps[candidate_idx], row, is_top, point_type == TradingPointType.T1,
        )
        previous_features = None if self.last_fx_row is None else self.last_fx_row.unsqueeze(0)
        previous_points = () if self.last_fx_point is None else (self.last_fx_point,)
        previous_label_known = None
        if self.last_fx_point is not None:
            previous_label_known = torch.tensor(
                [self._get_previous_label_known(self.last_fx_point, point)],
                dtype=torch.float32,
            )

        self.last_fx_prev_idx = self.last_fx_idx
        self.last_fx_idx = point_idx
        self.last_fx_row = row.clone()
        self.last_fx_point = point

        return FeatureCalculationResult(
            features=row.unsqueeze(0),
            candidate_ids=torch.tensor([candidate_idx], dtype=torch.long),
            points=(point,),
            previous_features=previous_features,
            previous_points=previous_points,
            previous_label_known=previous_label_known,
            macro_recent_4h=macro,
        )

    def _ensure_feature_rows(self, row_count):
        if not hasattr(self, "features"):
            self.features = torch.zeros((row_count, FEAT_NUM), dtype=torch.float32)
            return

        if self.features.shape[0] >= row_count:
            return

        new_rows = torch.zeros((row_count - self.features.shape[0], FEAT_NUM), dtype=torch.float32)
        self.features = torch.cat((self.features, new_rows))

    def trim_to_recent(self, retain_count):
        if len(self.timestamps) <= retain_count:
            return 0

        offset = len(self.timestamps) - retain_count
        self.timestamps = self.timestamps[offset:]
        self.opens = self.opens[offset:]
        self.highs = self.highs[offset:]
        self.lows = self.lows[offset:]
        self.closes = self.closes[offset:]
        self.volumes = self.volumes[offset:]
        if hasattr(self, "features"):
            self.features = self.features[offset:]

        self.cal_ms.trim_to_recent(retain_count)
        self.cal_ml.trim_to_recent(retain_count)
        self.cal_mq.trim_to_recent(retain_count)
        self.cal_boll_l.trim_to_recent(retain_count)
        self.last_fx_prev_idx = self._rebase_retained_idx(self.last_fx_prev_idx, offset)
        self.last_fx_idx = self._rebase_retained_idx(self.last_fx_idx, offset)
        if self.last_fx_point is not None:
            point_idx = self._rebase_retained_idx(self.last_fx_point.index, offset)
            if point_idx < 0:
                self.last_fx_point = None
                self.last_fx_row = None
            else:
                self.last_fx_point = FeaturePoint(
                    index=point_idx,
                    point_type=self.last_fx_point.point_type,
                    is_top=self.last_fx_point.is_top,
                )
        return offset

    @staticmethod
    def _rebase_retained_idx(idx, offset):
        if idx is None or idx < 0:
            return -1
        rebased_idx = idx - offset
        return rebased_idx if rebased_idx >= 0 else -1

    def _is_ml_fx(self, idx, top):
        macd = self.cal_ml.macd_hist
        left = macd[idx] - macd[idx - 1]
        right = macd[idx] - macd[idx + 1]
        if top:
            return bool((left * right >= 0) and (right > 0))
        return bool((left * right >= 0) and (right < 0))

    def _get_point_type(self, point_idx, is_top):
        ml = self.cal_ml.macd_hist[point_idx]
        is_t1 = (is_top and ml < 0) or ((not is_top) and ml > 0)
        return TradingPointType.T1 if is_t1 else TradingPointType.T3

    def _build_local_feature_row(self, candidate_idx, is_top):
        row = torch.zeros(FEAT_NUM, dtype=torch.float32)
        ms = self.cal_ms.macd_hist
        ml = self.cal_ml.macd_hist
        mq = self.cal_mq.macd_hist

        fx_idx = candidate_idx - 1
        dml_sign = torch.tensor(-1.0 if is_top else 1.0, dtype=torch.float32)
        row[Ft.vol_norm.value] = torch.log1p(self.volumes[fx_idx])
        row[Ft.ms.value] = ms[fx_idx] * dml_sign
        row[Ft.dms.value] = (ms[candidate_idx] - ms[fx_idx]) * dml_sign
        row[Ft.ml.value] = ml[fx_idx].abs()
        row[Ft.dml.value] = (ml[candidate_idx] - ml[fx_idx]) * dml_sign
        row[Ft.mq.value] = mq[fx_idx] * dml_sign
        row[Ft.dmq.value] = (mq[candidate_idx] - mq[fx_idx]) * dml_sign
        row[Ft.dml2.value] = (ml[candidate_idx] - 2 * ml[fx_idx] + ml[fx_idx - 1]) * dml_sign
        row[Ft.dmq2.value] = (mq[candidate_idx] - 2 * mq[fx_idx] + mq[fx_idx - 1]) * dml_sign

        close = self.closes[candidate_idx]
        row[Ft.dp_ms_fast_cur.value] = (self.cal_ms.ema_fast[candidate_idx] - close) * dml_sign
        row[Ft.dp_ms_slow_cur.value] = (self.cal_ms.ema_slow[candidate_idx] - close) * dml_sign
        row[Ft.ms_macd.value] = self.cal_ms.macd_line[candidate_idx] * dml_sign
        row[Ft.ms_signal.value] = self.cal_ms.signal_line[candidate_idx] * dml_sign
        row[Ft.dp_ml_slow_cur.value] = (self.cal_ml.ema_slow[candidate_idx] - close) * dml_sign
        row[Ft.ml_signal.value] = self.cal_ml.signal_line[candidate_idx] * dml_sign

        last_s3_id = self._find_last_same_s_fx(fx_idx, is_top)
        dist_to_s3 = candidate_idx - last_s3_id
        row[Ft.s3_slope_right.value] = (ms[candidate_idx] - ms[last_s3_id]) * dml_sign / max(dist_to_s3, 1)
        row[Ft.ms3.value] = ms[last_s3_id] * dml_sign
        row[Ft.d_ml_ms3.value] = (ml[candidate_idx] - ms[last_s3_id]) * dml_sign

        previous_dml_sign = torch.tensor(-1.0 if self.last_fx_point is not None and self.last_fx_point.is_top else 1.0, dtype=torch.float32)
        dt_fx_prev = fx_idx - self.last_fx_idx
        dml_fx_prev = (ml[fx_idx] - ml[self.last_fx_idx]) * previous_dml_sign
        row[Ft.ml_slope_fx_prev.value] = dml_fx_prev / max(dt_fx_prev, 1)
        row[Ft.dt_fx_prev.value] = float(dt_fx_prev)

        anchor_id, anchor_price = self._find_current_price_anchor(last_s3_id, candidate_idx, is_top)
        row[Ft.cur_range.value] = (self.highs[candidate_idx] - self.lows[candidate_idx]) * 100 / anchor_price
        row[Ft.avg_range_s3_cur.value] = (self.highs[last_s3_id:candidate_idx + 1] - self.lows[last_s3_id:candidate_idx + 1]).mean() * 100 / anchor_price
        if is_top:
            row[Ft.dp_0_cur.value] = (-self.lows[candidate_idx] + anchor_price) * 100 / anchor_price
        else:
            row[Ft.dp_0_cur.value] = (self.highs[candidate_idx] - anchor_price) * 100 / anchor_price

        self._fill_beichi_features(row, self.cal_ms, anchor_id, anchor_price, is_top, "s", candidate_idx)
        self._fill_beichi_features(row, self.cal_ml, anchor_id, anchor_price, is_top, "l", candidate_idx)
        row[Ft.dist2X_ml.value] = float(self.cal_ml.dist2X[fx_idx].item())
        row[Ft.nth2X_ml.value] = self.cal_ml.fx_count_at_signal[candidate_idx].float()
        self._fill_fx_price_features(row, candidate_idx, is_top)
        self._fill_bollinger_features(row, anchor_id, candidate_idx, is_top)
        self._fill_beichi_features(row, self.cal_mq, anchor_id, anchor_price, is_top, "q", candidate_idx)
        self._fill_m2_features(row, anchor_id, anchor_price, is_top)

        return row

    def _fill_fx_price_features(self, row, candidate_idx, is_top):
        end = int(torch.searchsorted(self.cal_ml.fx_ids, candidate_idx - 1, right=True))
        if end < 4 or self.cal_ml.fx_ids[end - 1] != candidate_idx - 1:
            return
        prices = self.cal_ml.fx_interval_extrema[end - 4:end]
        direction = -1.0 if is_top else 1.0
        if bool(torch.isfinite(prices[[1, 3]]).all()):
            row[Ft.dp_l_fx_02.value] = (prices[3] - prices[1]) * direction * 100 / prices[1]
        if bool(torch.isfinite(prices[[0, 2]]).all()):
            row[Ft.dp_l_fx_13.value] = (prices[2] - prices[0]) * direction * 100 / prices[0]

    def _fill_bollinger_features(self, row, anchor_id, candidate_idx, is_top):
        start_x = anchor_id - int(self.cal_ml.dist2X[anchor_id].item())
        if is_top:
            field_id = start_x + int(torch.argmax(self.highs[start_x:anchor_id + 1]).item())
        else:
            field_id = start_x + int(torch.argmin(self.lows[start_x:anchor_id + 1]).item())
        upper = self.cal_boll_l.bands[:, 0]
        lower = self.cal_boll_l.bands[:, 2]
        row[Ft.boll_l_F.value] = (
            (self.closes[field_id] - lower[field_id])
            / (upper[field_id] - lower[field_id] + 1e-4)
        )
        current_position = (
            (self.closes[candidate_idx] - lower[candidate_idx])
            / (upper[candidate_idx] - lower[candidate_idx] + 1e-4)
        )
        row[Ft.boll_l_F_cur.value] = (
            (-current_position if is_top else current_position) - row[Ft.boll_l_F.value]
        )

    def _find_last_same_s_fx(self, fx_idx, is_top):
        macd = self.cal_ms.macd_hist
        if is_top:
            for idx in range(fx_idx, 0, -1):
                left = macd[idx] - macd[idx - 1]
                right = macd[idx] - macd[idx + 1]
                if left * right >= 0 and right > 0:
                    return idx
        else:
            for idx in range(fx_idx, 0, -1):
                left = macd[idx] - macd[idx - 1]
                right = macd[idx] - macd[idx + 1]
                if left * right >= 0 and right < 0:
                    return idx
        return 0

    def _init_last_fx_idx(self):
        for idx in range(len(self.cal_ml.macd_hist) - 2, 0, -1):
            if self._is_ml_fx(idx, top=True) or self._is_ml_fx(idx, top=False):
                return idx
        return -1

    def _find_previous_ml_fx_idx(self, before_idx):
        for idx in range(before_idx - 1, 0, -1):
            if self._is_ml_fx(idx, top=True) or self._is_ml_fx(idx, top=False):
                return idx
        return -1

    def _rebuild_feature_state(self):
        self.cal_macro = MacroRecent4hFeature()
        self.last_fx_prev_idx = -1
        self.last_fx_idx = -1
        self.last_fx_row = None
        self.last_fx_point = None

        for candidate_idx in range(2, len(self.cal_ml.macd_hist)):
            point_idx = candidate_idx - 1
            is_top = self._is_ml_fx(point_idx, top=True)
            is_bottom = self._is_ml_fx(point_idx, top=False)
            if not is_top and not is_bottom:
                continue

            point_type = self._get_point_type(point_idx, is_top)
            point = FeaturePoint(index=point_idx, point_type=point_type, is_top=is_top)
            if self.last_fx_point is None:
                self.last_fx_idx = point_idx
                self.last_fx_point = point
                continue

            row = self._build_local_feature_row(candidate_idx, is_top)
            self.features[candidate_idx] = row
            self.cal_macro.update(
                self.timestamps[candidate_idx], row, is_top, point_type == TradingPointType.T1,
            )
            self.last_fx_prev_idx = self.last_fx_idx
            self.last_fx_idx = point_idx
            self.last_fx_row = row.clone()
            self.last_fx_point = point

    def _get_previous_label_known(self, previous_point, current_point):
        if previous_point.point_type == TradingPointType.T3 and current_point.point_type == TradingPointType.T3:
            return 1
        if previous_point.point_type == TradingPointType.T3 and current_point.point_type == TradingPointType.T1:
            return 0
        if previous_point.point_type == TradingPointType.T1 and current_point.point_type == TradingPointType.T3:
            return self._is_previous_t1_passive_stop_known(previous_point, current_point)
        return 0

    def _is_previous_t1_extreme_known(self, previous_point, current_point):
        if previous_point.index < 1 or current_point.index <= previous_point.index:
            return 0

        previous_candidate_idx = previous_point.index + 1
        current_candidate_idx = current_point.index + 1
        if current_candidate_idx >= len(self.cal_ml.macd_hist):
            current_candidate_idx = len(self.cal_ml.macd_hist) - 1

        extreme_idx = self._current_field_extreme_idx(current_candidate_idx, current_point.is_top)
        return int(extreme_idx is not None and previous_candidate_idx < extreme_idx <= current_candidate_idx)

    def _current_field_extreme_idx(self, current_idx, is_top):
        cross_idx = self._find_last_zero_axis_cross(current_idx, up=is_top)
        if cross_idx is None:
            return None

        if is_top:
            return cross_idx + int(torch.argmax(self.highs[cross_idx:current_idx + 1]).item())
        return cross_idx + int(torch.argmin(self.lows[cross_idx:current_idx + 1]).item())

    def _find_last_zero_axis_cross(self, end_idx, up):
        ml = self.cal_ml.macd_hist
        for idx in range(end_idx, 0, -1):
            prev = ml[idx - 1]
            curr = ml[idx]
            if up:
                if prev <= 0 and curr > 0:
                    return idx
            elif prev >= 0 and curr < 0:
                return idx
        return None

    def _is_previous_t1_passive_stop_known(self, previous_point, current_point):
        return self._is_previous_t1_extreme_known(previous_point, current_point)

    def _get_passive_stop_ids1(self):
        if self._passive_stop_ids1_cache is not None and self._passive_stop_ids1_cache_len == len(self.cal_ml.macd_hist):
            return self._passive_stop_ids1_cache

        passive_stop_ids1 = self._calculate_passive_stop_ids1()
        self._passive_stop_ids1_cache = passive_stop_ids1
        self._passive_stop_ids1_cache_len = len(self.cal_ml.macd_hist)
        return passive_stop_ids1

    def _calculate_passive_stop_ids1(self):
        n = len(self.cal_ml.macd_hist)
        passive_stop_ids1 = torch.zeros((n,), dtype=torch.long)
        if n == 0 or self.cal_ml.all_Xs.numel() < 2:
            return passive_stop_ids1

        dw_s, dw_e, up_s, up_e, _ = self.cal_ml.get_up_dw_X_s_e()
        if dw_s.numel() == 0 or up_s.numel() == 0:
            return passive_stop_ids1

        trend_bot_start = get_slice_extrema_dist(self.lows, dw_s, dw_e, min_extrema=True) + dw_s
        trend_top_start = get_slice_extrema_dist(self.highs, up_s, up_e, min_extrema=False) + up_s
        top_fx_mask, bot_fx_mask = self._get_ml_fx_masks(n)
        trend_bot_start = self._adjust_trend_start_to_ml_fx(trend_bot_start, bot_fx_mask, top_fx_mask)
        trend_top_start = self._adjust_trend_start_to_ml_fx(trend_top_start, top_fx_mask, bot_fx_mask)

        passive_stop_ids1[dw_e - 1] = dw_e
        passive_stop_ids1[up_e - 1] = up_e
        extrema_values = torch.zeros((n,), dtype=torch.float32)
        extrema_values[dw_s] = self.lows[dw_s]
        extrema_values[up_s] = self.highs[up_s]

        if int(dw_s[0].item()) < int(up_s[0].item()):
            passive_stop_ids1[:dw_s[0]] = dw_s[0]
            extrema_values[:dw_s[0]] = self.lows[dw_s[0]]
        else:
            passive_stop_ids1[:up_s[0]] = up_s[0]
            extrema_values[:up_s[0]] = self.highs[up_s[0]]

        if int(dw_s[-1].item()) > int(up_s[-1].item()):
            passive_stop_ids1[dw_s[-1]:] = n - 1
            extrema_values[dw_s[-1]:] = self.lows[dw_s[-1]]
        else:
            passive_stop_ids1[up_s[-1]:] = n - 1
            extrema_values[up_s[-1]:] = self.highs[up_s[-1]]

        dist = 1
        while True:
            next_check = dw_s + dist
            next_check = next_check[next_check <= trend_bot_start]
            if next_check.numel() == 0:
                break
            update_extrema = self.lows[next_check] < extrema_values[next_check - 1]
            extrema_values[next_check] = torch.where(update_extrema, self.lows[next_check], extrema_values[next_check - 1])
            passive_stop_ids1[next_check[update_extrema] - 1] = next_check[update_extrema]
            dist += 1

        dist = 1
        while True:
            next_check = up_s + dist
            next_check = next_check[next_check <= trend_top_start]
            if next_check.numel() == 0:
                break
            update_extrema = self.highs[next_check] > extrema_values[next_check - 1]
            extrema_values[next_check] = torch.where(update_extrema, self.highs[next_check], extrema_values[next_check - 1])
            passive_stop_ids1[next_check[update_extrema] - 1] = next_check[update_extrema]
            dist += 1

        while True:
            next_check = ((passive_stop_ids1[:-1] == 0) & (passive_stop_ids1[1:] != 0)).nonzero(as_tuple=True)[0]
            if next_check.numel() == 0:
                break
            passive_stop_ids1[next_check] = passive_stop_ids1[next_check + 1]

        return passive_stop_ids1

    def _get_ml_fx_masks(self, n):
        top_fx_mask = torch.zeros(n, dtype=torch.bool)
        bot_fx_mask = torch.zeros(n, dtype=torch.bool)
        for idx in range(1, n - 1):
            top_fx_mask[idx] = self._is_ml_fx(idx, top=True)
            bot_fx_mask[idx] = self._is_ml_fx(idx, top=False)
        return top_fx_mask, bot_fx_mask

    @staticmethod
    def _adjust_trend_start_to_ml_fx(trend_start, fx_same, fx_oppo):
        trend_start = trend_start.clone()
        n = fx_same.shape[0]
        same_indices = fx_same.nonzero(as_tuple=True)[0]
        oppo_indices = fx_oppo.nonzero(as_tuple=True)[0]
        if same_indices.numel() == 0:
            return trend_start

        adjusted = trend_start.clone()
        for row_idx in range(trend_start.numel()):
            start = int(trend_start[row_idx].item())
            next_same_pos = torch.searchsorted(same_indices, torch.tensor(start), right=False)
            next_oppo_pos = torch.searchsorted(oppo_indices, torch.tensor(start), right=False) if oppo_indices.numel() else torch.tensor(0)

            next_same = int(same_indices[next_same_pos].item()) if int(next_same_pos.item()) < same_indices.numel() else n - 1
            next_oppo = int(oppo_indices[next_oppo_pos].item()) if oppo_indices.numel() and int(next_oppo_pos.item()) < oppo_indices.numel() else n - 1
            if next_same <= next_oppo:
                adjusted[row_idx] = next_same
                continue

            prev_same_pos = torch.searchsorted(same_indices, torch.tensor(start), right=False) - 1
            adjusted[row_idx] = same_indices[prev_same_pos] if int(prev_same_pos.item()) >= 0 else same_indices[0]
        trend_start = adjusted
        return trend_start

    def _is_previous_t1_known_positive(self, previous_point, current_point):
        if self.last_fx_prev_idx < 0:
            return 0

        before_start = previous_point.index - self.cal_ml.dist2X[previous_point.index].item()
        before_end = previous_point.index + 1
        current_start = previous_point.index
        current_end = current_point.index + 1
        if before_end <= before_start or current_end <= current_start:
            return 0

        if current_point.is_top:
            before_high = self.highs[before_start:before_end].max()
            current_high = self.highs[current_start:current_end].max()
            return int(current_high > before_high)

        before_low = self.lows[before_start:before_end].min()
        current_low = self.lows[current_start:current_end].min()
        return int(current_low < before_low)

    def _find_current_price_anchor(self, last_s3_id, candidate_idx, is_top):
        if is_top:
            anchor_id = last_s3_id + int(torch.argmax(self.highs[last_s3_id:candidate_idx + 1]).item())
            return anchor_id, self.highs[anchor_id]

        anchor_id = last_s3_id + int(torch.argmin(self.lows[last_s3_id:candidate_idx + 1]).item())
        return anchor_id, self.lows[anchor_id]

    def _fill_beichi_features(self, row, cal, anchor_id, anchor_price, is_top, level, candidate_idx):
        cols = self._beichi_columns(level)
        start_x = anchor_id - int(cal.dist2X[anchor_id].item())
        
        max_a = start_x + int(torch.argmax(self.highs[start_x:anchor_id + 1]).item())
        min_a = start_x + int(torch.argmin(self.lows[start_x:anchor_id + 1]).item())
        macd_at_anchor = cal.macd_hist[anchor_id]
        close = self.closes[candidate_idx]

        if is_top:
            row[cols["dt_0_F"]] = float(candidate_idx - max_a)
            if macd_at_anchor > 0:
                row[cols["dp_0_F"]] = -(close - self.highs[max_a]) / (self.highs[max_a] - self.lows[max_a] + 1)
                id_1 = int(cal.prevF_prA_ids[anchor_id].item())
            else:
                row[cols["dp_0_F"]] = (close - self.lows[min_a]) / (self.highs[min_a] - self.lows[min_a] + 1)
                id_1 = min_a
        else:
            row[cols["dt_0_F"]] = float(candidate_idx - min_a)
            if macd_at_anchor < 0:
                row[cols["dp_0_F"]] = (close - self.lows[min_a]) / (self.highs[min_a] - self.lows[min_a] + 1)
                id_1 = int(cal.prevF_prA_ids[anchor_id].item())
            else:
                row[cols["dp_0_F"]] = -(close - self.highs[max_a]) / (self.highs[max_a] - self.lows[max_a] + 1)
                id_1 = max_a

        if id_1 < 0 or id_1 >= cal.prevF_prA_ids.numel():
            return
        id_2 = int(cal.prevF_prA_ids[id_1].item())
        if id_2 < 0 or id_2 >= cal.prevF_prA_ids.numel():
            return
        id_3 = int(cal.prevF_prA_ids[id_2].item())
        if id_3 < 0 or id_3 >= cal.interp_pr.numel():
            return

        if is_top:
            id_1_price = self.lows[id_1]
            dp_01 = anchor_price - id_1_price
            dp_21 = cal.interp_pr[id_2] - id_1_price
            row[cols["dp_03"]] = (anchor_price - cal.interp_pr[id_3]) * 100 / anchor_price
            row[cols["dp_02"]] = (anchor_price - cal.interp_pr[id_2]) * 100 / anchor_price
        else:
            id_1_price = self.highs[id_1]
            dp_01 = -anchor_price + id_1_price
            dp_21 = -cal.interp_pr[id_2] + id_1_price
            row[cols["dp_03"]] = (-anchor_price + cal.interp_pr[id_3]) * 100 / anchor_price
            row[cols["dp_02"]] = (-anchor_price + cal.interp_pr[id_2]) * 100 / anchor_price

        row[cols["dp_01"]] = dp_01 * 100 / anchor_price
        row[cols["dp_21"]] = dp_21 * 100 / anchor_price
        row[cols["dp_01_21"]] = dp_01 / (max(dp_21, 0) + 1)
        if level == "l":
            row[Ft.dist2X_ml.value] = float(cal.dist2X[anchor_id].item())

    def _beichi_columns(self, level):
        if level == "s":
            return {
                "dp_01": Ft.dp_s_01.value,
                "dp_02": Ft.dp_s_02.value,
                "dp_03": Ft.dp_s_03.value,
                "dp_21": Ft.dp_s_21.value,
                "dp_01_21": Ft.dp_s_01_21.value,
                "dp_0_F": Ft.dp_s_0_F.value,
                "dt_0_F": Ft.dt_s_0_F.value,
            }
        if level == "l":
            return {
                "dp_01": Ft.dp_l_01.value,
                "dp_02": Ft.dp_l_02.value,
                "dp_03": Ft.dp_l_03.value,
                "dp_21": Ft.dp_l_21.value,
                "dp_01_21": Ft.dp_l_01_21.value,
                "dp_0_F": Ft.dp_l_0_F.value,
                "dt_0_F": Ft.dt_l_0_F.value,
            }
        return {
            "dp_01": Ft.dp_q_01.value,
            "dp_02": Ft.dp_q_02.value,
            "dp_03": Ft.dp_q_03.value,
            "dp_21": Ft.dp_q_21.value,
            "dp_01_21": Ft.dp_q_01_21.value,
            "dp_0_F": Ft.dp_q_0_F.value,
            "dt_0_F": Ft.dt_q_0_F.value,
        }

    def _fill_m2_features(self, row, anchor_id, anchor_price, is_top):
        dt0, change_type = self._find_pr_last_meet(anchor_id, anchor_price)
        row[Ft.M2_dt0.value] = float(dt0)
        m2_id = anchor_id - dt0
        if m2_id < 0:
            return
        if is_top:
            if change_type == 1:
                extrema_id = m2_id + int(torch.argmax(self.highs[m2_id:anchor_id]).item())
                row[Ft.M2_dp0.value] = -(self.highs[extrema_id] - anchor_price) / anchor_price
            else:
                extrema_id = m2_id + int(torch.argmin(self.lows[m2_id:anchor_id]).item())
                row[Ft.M2_dp0.value] = -(self.lows[extrema_id] - anchor_price) / anchor_price
        else:
            if change_type == -1:
                extrema_id = m2_id + int(torch.argmin(self.lows[m2_id:anchor_id]).item())
                row[Ft.M2_dp0.value] = (self.lows[extrema_id] - anchor_price) / anchor_price
            else:
                extrema_id = m2_id + int(torch.argmax(self.highs[m2_id:anchor_id]).item())
                row[Ft.M2_dp0.value] = (self.highs[extrema_id] - anchor_price) / anchor_price

    def _find_pr_last_meet(self, anchor_id, anchor_price):
        cal = self.cal_ms
        interp_pr = cal.interp_pr
        start_offset = max(-MAX_LOOKUP_LEN, -anchor_id)
        if start_offset >= -1:
            return MAX_LOOKUP_LEN + 1, 0

        prev_anchor_id = int(cal.prevF_prA_ids[anchor_id].item())
        prev_anchor_price = interp_pr[prev_anchor_id]

        offsets = torch.arange(start_offset, 0, dtype=torch.long)
        indices = anchor_id + offsets
        prices = interp_pr[indices].clone()
        interpolate_mask = indices > prev_anchor_id
        if interpolate_mask.any():
            ratios = offsets[interpolate_mask].to(torch.float32) / float(prev_anchor_id - anchor_id)
            prices[interpolate_mask] = anchor_price + ratios * (prev_anchor_price - anchor_price)

        diff = prices - anchor_price
        sign_changes = diff[:-1] * diff[1:] < 0
        if bool(sign_changes.any()):
            change_positions = torch.nonzero(sign_changes, as_tuple=True)[0]
            last_change_pos = int(change_positions[-1].item()) + 1
            offset = int(offsets[last_change_pos].item())
            change_type = 1 if float(diff[last_change_pos - 1].item()) < 0 else -1
            return -offset, change_type

        return MAX_LOOKUP_LEN + 1, 0
