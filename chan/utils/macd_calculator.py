import torch
from chan.utils.utilities import get_slice_extrema_dist

class MacdFeature:
    def __init__(self, window_params, *, track_fx=False):
        fast, slow, signal = window_params
        self.fast_alpha = 2 / (fast + 1)
        self.slow_alpha = 2 / (slow + 1)
        self.signal_alpha = 2 / (signal + 1)
        
        self.ema_fast = torch.empty(0, dtype=torch.float32)
        self.ema_slow = torch.empty(0, dtype=torch.float32)
        self.macd_line = torch.empty(0, dtype=torch.float32)
        self.signal_line = torch.empty(0, dtype=torch.float32)
        self.macd_hist = torch.empty(0, dtype=torch.float32)
        self.highs = torch.empty(0, dtype=torch.float32)
        self.lows = torch.empty(0, dtype=torch.float32)
        
        self.all_Xs = torch.empty(0, dtype=torch.long)
        self.last_x_type = None
        
        self.dist2X = torch.empty(0, dtype=torch.long)
        self.prevF_prA_ids = torch.empty(0, dtype=torch.long)
        self.valid_prA_end = None
        self.interp_pr = torch.empty(0, dtype=torch.float32)
        self.track_fx = bool(track_fx)
        self.fx_ids = torch.empty(0, dtype=torch.long)
        self.fx_is_top = torch.empty(0, dtype=torch.bool)
        self.fx_interval_extrema = torch.empty(0, dtype=torch.float32)
        self.fx_count_at_signal = torch.empty(0, dtype=torch.long)
        self.current_field_fx_count = 0
        
    @staticmethod
    def _append_scalar(values, scalar, dtype):
        return torch.cat((values, torch.as_tensor(scalar, dtype=dtype).reshape(1)))
        
    @staticmethod
    def calculate_ema(prices, alpha):
        prices = torch.as_tensor(prices, dtype=torch.float32)
        ema = torch.zeros_like(prices, dtype=torch.float32)
        if len(prices) == 0:
            return ema

        ema[0] = prices[0]
        for i in range(1, len(prices)):
            ema[i] = alpha * prices[i] + (1 - alpha) * ema[i - 1]
        return ema

    def init_with_prices(self, highs, lows, closes):
        self.highs = torch.as_tensor(highs, dtype=torch.float32)
        self.lows = torch.as_tensor(lows, dtype=torch.float32)
        self.init_macd_raws(closes)
        self.init_dist2X_prA_interpolates(highs, lows)
        self.last_x_type = int(torch.sign(self.macd_hist[self.all_Xs[-1]]).item())
        if self.track_fx:
            self.fx_ids = torch.empty(0, dtype=torch.long)
            self.fx_is_top = torch.empty(0, dtype=torch.bool)
            self.fx_interval_extrema = torch.empty(0, dtype=torch.float32)
            self.fx_count_at_signal = torch.zeros(len(self.macd_hist), dtype=torch.long)
            self.current_field_fx_count = 0
            for sample_idx in range(len(self.macd_hist)):
                self._update_fx_state(sample_idx)

    def _update_fx_state(self, sample_idx):
        point_idx = sample_idx - 1
        if point_idx >= 1:
            left = self.macd_hist[point_idx] - self.macd_hist[point_idx - 1]
            right = self.macd_hist[point_idx] - self.macd_hist[sample_idx]
            if bool((left * right >= 0) & (right != 0)):
                extremum = float("nan")
                if self.fx_ids.numel():
                    start = int(self.fx_ids[-1]) + 1
                    prices = self.highs if right > 0 else self.lows
                    interval = prices[start:sample_idx + 1]
                    extremum = interval.max() if right > 0 else interval.min()
                self.fx_interval_extrema = self._append_scalar(
                    self.fx_interval_extrema, extremum, torch.float32,
                )
                self.fx_ids = self._append_scalar(self.fx_ids, point_idx, torch.long)
                self.fx_is_top = self._append_scalar(self.fx_is_top, right > 0, torch.bool)
                self.current_field_fx_count += 1
                self.fx_count_at_signal[sample_idx] = self.current_field_fx_count
        if self.dist2X[sample_idx] == 0:
            self.current_field_fx_count = 0
    
    def init_macd_raws(self, closes):
        closes = torch.as_tensor(closes, dtype=torch.float32)
        if len(closes) < 1:
            return torch.zeros((0, 5), dtype=torch.float32)

        self.ema_fast = self.calculate_ema(closes, self.fast_alpha)
        self.ema_slow = self.calculate_ema(closes, self.slow_alpha)
        self.macd_line = self.ema_fast - self.ema_slow
        self.signal_line = self.calculate_ema(self.macd_line, self.signal_alpha)
        self.macd_hist = self.macd_line - self.signal_line
            
    def get_up_dw_X_s_e(self):
        sign_change_mask = torch.zeros(self.macd_hist.shape[0], dtype=torch.long)
        sign_change_mask[1:] = torch.sign(self.macd_hist[1:]) - torch.sign(self.macd_hist[:-1])  # 2: cross up, -2: cross down

        upX = torch.nonzero(sign_change_mask == 2, as_tuple=True)[0]
        dwX = torch.nonzero(sign_change_mask == -2, as_tuple=True)[0]

        all_Xs = torch.zeros(upX.numel() + dwX.numel(), dtype=torch.long)

        if dwX[0] < upX[0]:
            if dwX.numel() > upX.numel():
                dw_s = dwX[:-1]
                dw_e = upX
                up_s = upX
                up_e = dwX[1:]
            else:
                dw_s = dwX
                dw_e = upX
                up_s = upX[:-1]
                up_e = dwX[1:]

            all_Xs[0::2] = dwX
            all_Xs[1::2] = upX
        else:
            if upX.numel() > dwX.numel():
                dw_s = dwX
                dw_e = upX[1:]
                up_s = upX[:-1]
                up_e = dwX
            else:
                dw_s = dwX[:-1]
                dw_e = upX[1:]
                up_s = upX
                up_e = dwX

            all_Xs[0::2] = upX
            all_Xs[1::2] = dwX

        return dw_s, dw_e, up_s, up_e, all_Xs

    def init_dist2X_prA_interpolates(self, highs, lows):
        highs = torch.as_tensor(highs, dtype=torch.float32)
        lows = torch.as_tensor(lows, dtype=torch.float32)
        N = self.macd_hist.shape[0]
        dw_s, dw_e, up_s, up_e, self.all_Xs = self.get_up_dw_X_s_e()

        negF_prA_ids = get_slice_extrema_dist(lows, dw_s, dw_e, min_extrema=True) + dw_s
        posF_prA_ids = get_slice_extrema_dist(highs, up_s, up_e, min_extrema=False) + up_s

        self.interp_pr = torch.zeros(N, dtype=torch.float32)
        self.interp_pr[negF_prA_ids] = lows[negF_prA_ids]
        self.interp_pr[posF_prA_ids] = highs[posF_prA_ids]

        self.prevF_prA_ids = torch.zeros(N, dtype=torch.long)
        self.prevF_prA_ids[dw_e] = negF_prA_ids
        self.prevF_prA_ids[up_e] = posF_prA_ids

        self.dist2X = torch.full((N,), -1, dtype=torch.long)
        self.dist2X[self.all_Xs] = 0

        dist = 1
        while True:
            idx = torch.nonzero((self.dist2X[:-1] != -1) & (self.dist2X[1:] == -1), as_tuple=True)[0]
            if idx.numel() == 0:
                break
            self.dist2X[idx + 1] = dist
            self.prevF_prA_ids[idx + 1] = self.prevF_prA_ids[idx]
            dist += 1

        self.valid_prA_end = int((posF_prA_ids[0] if negF_prA_ids[0] < posF_prA_ids[0] else negF_prA_ids[0]).item())

        dist = 1
        while True:
            next_fill = torch.nonzero(
                (self.interp_pr[self.valid_prA_end - 1:-1] == 0) &
                (self.interp_pr[self.valid_prA_end:] != 0),
                as_tuple=True
            )[0] + self.valid_prA_end

            if next_fill.numel() == 0:
                break

            next_A_id = next_fill + dist - 1
            prev_A_id = self.prevF_prA_ids[next_A_id]
            ratio = dist / (next_A_id - prev_A_id).to(torch.float32)

            self.interp_pr[next_fill - 1] = (
                self.interp_pr[next_A_id]
                - ratio * (self.interp_pr[next_A_id] - self.interp_pr[prev_A_id])
            )
            dist += 1

    def trim_to_recent(self, retain_count):
        if self.macd_hist.numel() <= retain_count:
            return 0

        offset = self.macd_hist.numel() - retain_count
        self.highs = self.highs[offset:].clone()
        self.lows = self.lows[offset:].clone()
        self.ema_fast = self.ema_fast[offset:].clone()
        self.ema_slow = self.ema_slow[offset:].clone()
        self.macd_line = self.macd_line[offset:].clone()
        self.signal_line = self.signal_line[offset:].clone()
        self.macd_hist = self.macd_hist[offset:].clone()
        self.dist2X = self.dist2X[offset:].clone()
        self.interp_pr = self.interp_pr[offset:].clone()
        if self.track_fx:
            retained = self.fx_ids >= offset
            self.fx_ids = self.fx_ids[retained] - offset
            self.fx_is_top = self.fx_is_top[retained]
            self.fx_interval_extrema = self.fx_interval_extrema[retained]
            self.fx_count_at_signal = self.fx_count_at_signal[offset:].clone()

        self.prevF_prA_ids = self.prevF_prA_ids[offset:] - offset
        self.prevF_prA_ids = torch.clamp(self.prevF_prA_ids, min=0)

        self.all_Xs = self.all_Xs[self.all_Xs >= offset] - offset
        if self.all_Xs.numel() == 0 and self.macd_hist.numel() > 0:
            self.all_Xs = torch.tensor([0], dtype=torch.long)

        if self.valid_prA_end is not None:
            self.valid_prA_end = max(0, self.valid_prA_end - offset)
        if self.macd_hist.numel() > 0:
            self.last_x_type = int(torch.sign(self.macd_hist[-1]).item())
        return offset
            
    def _fill_interp_between_anchors(self, prev_anchor_id, next_anchor_id):
        if next_anchor_id <= prev_anchor_id:
            return

        prev_price = self.interp_pr[prev_anchor_id]
        next_price = self.interp_pr[next_anchor_id]
        steps = next_anchor_id - prev_anchor_id
        for idx in range(prev_anchor_id + 1, next_anchor_id):
            ratio = (idx - prev_anchor_id) / steps
            self.interp_pr[idx] = prev_price + ratio * (next_price - prev_price)

    def update_macd_with_current(self, high, low, close):
        high = torch.as_tensor(high, dtype=torch.float32)
        low = torch.as_tensor(low, dtype=torch.float32)
        close = torch.as_tensor(close, dtype=torch.float32)
        cur_ema_fast = self.fast_alpha * close + (1 - self.fast_alpha) * self.ema_fast[-1]
        cur_ema_slow = self.slow_alpha * close + (1 - self.slow_alpha) * self.ema_slow[-1]
        cur_macd_line = cur_ema_fast - cur_ema_slow
        cur_signal_line = self.signal_alpha * cur_macd_line + (1 - self.signal_alpha) * self.signal_line[-1]
        cur_macd_hist = cur_macd_line - cur_signal_line
        
        new_index = len(self.macd_hist)
        cur_sign = int(torch.sign(cur_macd_hist).item())
        self.interp_pr = self._append_scalar(self.interp_pr, 0, torch.float32)
        if cur_sign != self.last_x_type and cur_sign != 0:
            prev_cross_id = int(self.all_Xs[-1].item())
            self.all_Xs = self._append_scalar(self.all_Xs, new_index, torch.long)
            self.last_x_type = cur_sign
            self.dist2X = self._append_scalar(self.dist2X, 0, torch.long)
            prev_anchor_id = int(self.prevF_prA_ids[prev_cross_id].item())
            if cur_sign > 0:
                self.valid_prA_end = int(torch.argmin(self.lows[prev_cross_id:new_index]).item()) + prev_cross_id
                self.interp_pr[self.valid_prA_end] = self.lows[self.valid_prA_end]
                self.prevF_prA_ids = self._append_scalar(self.prevF_prA_ids, self.valid_prA_end, torch.long)
            else:
                self.valid_prA_end = int(torch.argmax(self.highs[prev_cross_id:new_index]).item()) + prev_cross_id
                self.interp_pr[self.valid_prA_end] = self.highs[self.valid_prA_end]
                self.prevF_prA_ids = self._append_scalar(self.prevF_prA_ids, self.valid_prA_end, torch.long)
            self._fill_interp_between_anchors(prev_anchor_id, self.valid_prA_end)
        else:
            self.dist2X = self._append_scalar(self.dist2X, self.dist2X[-1] + 1, torch.long)
            self.prevF_prA_ids = self._append_scalar(self.prevF_prA_ids, self.prevF_prA_ids[-1], torch.long)                           
        
        self.highs = self._append_scalar(self.highs, high, torch.float32)
        self.lows = self._append_scalar(self.lows, low, torch.float32)
        self.ema_fast = self._append_scalar(self.ema_fast, cur_ema_fast, torch.float32)
        self.ema_slow = self._append_scalar(self.ema_slow, cur_ema_slow, torch.float32)
        self.macd_line = self._append_scalar(self.macd_line, cur_macd_line, torch.float32)
        self.signal_line = self._append_scalar(self.signal_line, cur_signal_line, torch.float32)
        self.macd_hist = self._append_scalar(self.macd_hist, cur_macd_hist, torch.float32)
        if self.track_fx:
            self.fx_count_at_signal = self._append_scalar(self.fx_count_at_signal, 0, torch.long)
            self._update_fx_state(new_index)

