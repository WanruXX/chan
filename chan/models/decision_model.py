from typing import Protocol

import torch

from chan.utils.utilities import FeatureCalculationResult


class DecisionModel(Protocol):
    tp_rate_grid: torch.Tensor

    def __call__(self, inputs: torch.Tensor) -> int | torch.Tensor:
        ...


def get_tp_rate_grid(model: DecisionModel) -> torch.Tensor:
    grid = getattr(model, "tp_rate_grid", None)
    if not isinstance(grid, torch.Tensor) or grid.ndim != 1 or grid.numel() == 0:
        raise ValueError("model.tp_rate_grid must be a nonempty one-dimensional tensor")
    if grid.is_complex() or grid.dtype == torch.bool or not bool(torch.all(torch.isfinite(grid) & (grid > 0) & (grid < 1))):
        raise ValueError("model.tp_rate_grid must contain finite fractions strictly between zero and one")
    return grid.detach().cpu().clone()


def build_decision_input(result: FeatureCalculationResult) -> torch.Tensor:
    if result.previous_features is None or result.macro_recent_4h is None:
        raise ValueError("T3 local features and T1 macro features are required")
    if result.features.shape[0] != 1 or result.previous_features.shape[0] != 1:
        raise ValueError("Live inference requires exactly one transition")
    current = result.features
    previous = result.previous_features.to(current)
    macro = result.macro_recent_4h.values.to(current).reshape(1, -1)
    is_long = current.new_tensor([[not result.points[0].is_top]])
    return torch.cat((current, previous, macro, is_long), dim=1)