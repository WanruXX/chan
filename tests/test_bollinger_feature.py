import pytest
import torch

from chan.utils.bollinger_calculator import BollingerFeature
from data.indicator_preprossing import BollingerBandsCalculator


@pytest.mark.parametrize("initial_length", [0, 5, 19, 20, 35])
@pytest.mark.parametrize("constant", [False, True])
def test_incremental_bands_match_training_calculator(initial_length, constant):
    positions = torch.arange(65, dtype=torch.float32)
    prices = torch.full_like(positions, 100) if constant else 100 + 4 * torch.sin(positions / 3)
    feature = BollingerFeature((20, 2))
    calculator = BollingerBandsCalculator((20, 2))
    feature.init_with_prices(prices[:initial_length])
    torch.testing.assert_close(feature.bands, calculator.calculate(prices[:initial_length]), equal_nan=True)
    for index in range(initial_length, prices.numel()):
        feature.update_with_current(prices[index])
        torch.testing.assert_close(
            feature.bands, calculator.calculate(prices[:index + 1]),
            rtol=1e-5, atol=1e-4, equal_nan=True,
        )


def test_trimming_preserves_rolling_context():
    prices = 100 + torch.sin(torch.arange(50, dtype=torch.float32))
    feature = BollingerFeature((20, 2))
    feature.init_with_prices(prices[:40])
    assert feature.trim_to_recent(5) == 35
    for index in range(40, 50):
        feature.update_with_current(prices[index])
    expected = BollingerBandsCalculator((20, 2)).calculate(prices)[35:]
    torch.testing.assert_close(feature.bands, expected, rtol=1e-5, atol=1e-4)