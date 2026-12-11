import torch

from data.indicator_preprossing import BollingerBandsCalculator


class BollingerFeature:
    def __init__(self, window_params):
        self.calculator = BollingerBandsCalculator(window_params)
        if self.calculator.window < 2:
            raise ValueError("Bollinger window must be at least 2")
        self.bands = torch.empty((0, 3), dtype=torch.float32)
        self._recent_prices = torch.empty(0, dtype=torch.float32)
        self._num_prices = 0

    def init_with_prices(self, closes):
        closes = torch.as_tensor(closes, dtype=torch.float32)
        self.bands = self.calculator.calculate(closes)
        self._recent_prices = closes[-(self.calculator.window - 1):].clone()
        self._num_prices = closes.numel()

    def update_with_current(self, close):
        close = torch.as_tensor(close, dtype=torch.float32).reshape(())
        self._num_prices += 1
        if self._num_prices < self.calculator.window:
            current_bands = close.new_zeros(3)
        else:
            current_bands = torch.stack(
                self.calculator.calculate_cur(self._recent_prices, close)
            )
            if self._num_prices == self.calculator.window:
                self.bands.fill_(float("nan"))
        self.bands = torch.cat((self.bands, current_bands.unsqueeze(0)))
        self._recent_prices = torch.cat((self._recent_prices, close.reshape(1)))[
            -(self.calculator.window - 1):
        ]

    def trim_to_recent(self, retain_count):
        if retain_count < 1:
            raise ValueError("retain_count must be positive")
        offset = max(0, self.bands.shape[0] - retain_count)
        if offset:
            self.bands = self.bands[offset:].clone()
        return offset