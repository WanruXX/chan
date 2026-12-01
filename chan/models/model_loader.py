import pickle
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch

from chan.config.settings import Config
from chan.models.decision_model import get_tp_rate_grid

if TYPE_CHECKING:
    from jiushu.policy_v1_inference import ProductionStaticCellV1


FEATURE_CONFIG_KEYS = (
    "macd_s_param", "macd_l_param", "macd_q_param", "boll_l_param", "max_lookup_len",
    "stop_loss_rate", "position_fraction", "maker_fee_rate", "taker_fee_rate", "max_hold_len",
    "leverage",
)


def load_static_cell_model(path: str | Path) -> "ProductionStaticCellV1":
    """Load an already assembled, calibrated policy from a trusted pickle."""
    with Path(path).expanduser().open("rb") as stream:
        artifact = pickle.load(stream)
    model = artifact.get("model") if isinstance(artifact, Mapping) else None
    policy_type = import_module("policy_v1_inference").ProductionStaticCellV1
    if model is None or not isinstance(model, policy_type) or model.policy is None:
        raise TypeError("Static-cell pickle must contain a calibrated policy under 'model'")
    return cast("ProductionStaticCellV1", model).cpu().eval()


class MockedDecisionModel(torch.nn.Module):
    """Stub decision model that always returns the no-entry action (0)."""

    def __init__(self, tp_rate: float = 0.01) -> None:
        super().__init__()
        if type(tp_rate) not in (int, float) or not 0 < tp_rate < 1:
            raise ValueError("tp_rate must be strictly between zero and one")
        # Single positive fraction strictly inside (0, 1) satisfies get_tp_rate_grid.
        self.tp_rate_grid = torch.tensor([float(tp_rate)], dtype=torch.float64)

    def forward(self, inputs: torch.Tensor) -> int:
        return 0


def load_decision_model(cfg: Config, mocked: bool = False) -> torch.nn.Module:
    """Load the decision model.

    When ``mocked`` is True, skip reading the pickle and return a stub model that
    always emits action ``0`` (no entry). ``cfg`` is left untouched in that case,
    since the values normally come from the pickle's ``feature_config``.
    """
    if mocked:
        model = MockedDecisionModel()
        model.cpu()
        model.eval()
        get_tp_rate_grid(model)  # validate the protocol surface
        return model

    path = Path(cfg.model_pickle_path).expanduser()
    with path.open("rb") as stream:
        artifact = pickle.load(stream)
    if not isinstance(artifact, Mapping):
        raise TypeError("Model pickle must contain a mapping with model and feature_config")
    model = artifact.get("model")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Model pickle must contain model as a torch.nn.Module")
    feature_config = artifact.get("feature_config")
    if not isinstance(feature_config, Mapping):
        raise TypeError("Model pickle must contain feature_config as a mapping")
    missing = set(FEATURE_CONFIG_KEYS) - feature_config.keys()
    if missing:
        raise ValueError(f"Missing feature_config keys: {', '.join(sorted(missing))}")

    validated = {}
    for key in FEATURE_CONFIG_KEYS[:3]:
        parameters = feature_config[key]
        if not isinstance(parameters, (tuple, list)) or len(parameters) != 3:
            raise ValueError(f"{key} must contain three positive integer periods")
        if any(type(period) is not int or period < 1 for period in parameters):
            raise ValueError(f"{key} must contain three positive integer periods")
        validated[key] = tuple(parameters)
    bollinger = feature_config["boll_l_param"]
    if not isinstance(bollinger, (tuple, list)) or len(bollinger) != 2:
        raise ValueError("boll_l_param must contain window and standard-deviation multiplier")
    window, multiplier = bollinger
    if type(window) is not int or window < 2:
        raise ValueError("Bollinger window must be an integer of at least two")
    if type(multiplier) not in (int, float) or not 0 < multiplier < float("inf"):
        raise ValueError("Bollinger multiplier must be positive and finite")
    validated["boll_l_param"] = (window, float(multiplier))
    lookup = feature_config["max_lookup_len"]
    if type(lookup) is not int or lookup < 2:
        raise ValueError("max_lookup_len must be an integer of at least two")
    validated["max_lookup_len"] = lookup
    rate = feature_config.get("stop_loss_rate")
    if type(rate) not in (int, float) or not 0 < rate < 1:
        raise ValueError("stop_loss_rate must be a fraction strictly between zero and one")
    validated["stop_loss_rate"] = float(rate)

    fraction = feature_config["position_fraction"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("position_fraction must be a fraction greater than zero and at most one")
    validated["gate_entry_balance_fraction"] = float(fraction)
    for key in ("maker_fee_rate", "taker_fee_rate"):
        fee = feature_config[key]
        if type(fee) not in (int, float) or not 0 <= fee < 1:
            raise ValueError(f"{key} must be a fraction at least zero and less than one")
        validated[f"gate_{key}"] = float(fee)
    hold_len = feature_config["max_hold_len"]
    if type(hold_len) is not int or hold_len < 1:
        raise ValueError("max_hold_len must be a positive integer")
    validated["max_hold_len"] = hold_len
    leverage = feature_config["leverage"]
    if type(leverage) is not int or leverage < 1:
        raise ValueError("leverage must be a positive integer")
    validated["gate_leverage"] = leverage

    model = model.cpu()
    model.eval()
    get_tp_rate_grid(model)
    for key, value in validated.items():
        setattr(cfg, key, value)
    return model