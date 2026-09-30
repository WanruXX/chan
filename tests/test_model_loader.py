import pickle

import pytest
import torch

from chan.config.settings import Config
from chan.models.model_loader import FEATURE_CONFIG_KEYS, load_decision_model
from chan.utils.feature_engineer import FeatureContainer


def save_artifact(tmp_path, feature_config=None, model=None):
    path = tmp_path / "model.pkl"
    if model is None:
        model = torch.nn.Linear(121, 1)
        model.register_buffer("tp_rate_grid", torch.tensor([0.01, 0.02]))
    artifact = {
        "model": model,
        "feature_config": {
            "macd_s_param": (4, 9, 3),
            "macd_l_param": (12, 26, 9),
            "macd_q_param": (36, 78, 27),
            "boll_l_param": (30, 2.5),
            "max_lookup_len": 72,
            "stop_loss_rate": 0.02,
            "position_fraction": 0.25,
            "maker_fee_rate": 0.0001,
            "taker_fee_rate": 0.0004,
            "max_hold_len": 90,
            "leverage": 20,
        } if feature_config is None else feature_config,
    }
    with path.open("wb") as stream:
        pickle.dump(artifact, stream)
    return Config(model_pickle_path=str(path))


def test_loads_eval_cpu_model_and_training_feature_config(tmp_path):
    cfg = save_artifact(tmp_path)
    model = load_decision_model(cfg)
    assert not model.training
    assert next(model.parameters()).device.type == "cpu"
    torch.testing.assert_close(model.tp_rate_grid, torch.tensor([0.01, 0.02]))
    assert cfg.macd_l_param == (12, 26, 9)
    assert cfg.boll_l_param == (30, 2.5)
    assert cfg.max_lookup_len == 72
    assert cfg.stop_loss_rate == 0.02
    assert cfg.gate_entry_balance_fraction == 0.25
    assert cfg.gate_maker_fee_rate == 0.0001
    assert cfg.gate_taker_fee_rate == 0.0004
    assert cfg.max_hold_len == 90
    assert cfg.gate_leverage == 20
    assert cfg.gate_max_open_positions == 7
    assert "gate_max_open_positions" not in FEATURE_CONFIG_KEYS
    container = FeatureContainer(None, cfg)
    assert container.cal_ms.fast_alpha == 2 / 5
    assert container._find_pr_last_meet(0, torch.tensor(100.0)) == (73, 0)


def test_missing_feature_config_is_rejected_without_mutation(tmp_path):
    cfg = save_artifact(tmp_path, feature_config={"max_lookup_len": 72})
    with pytest.raises(ValueError, match="Missing feature_config keys"):
        load_decision_model(cfg)
    assert cfg.max_lookup_len == 1440


def test_non_module_model_is_rejected(tmp_path):
    cfg = save_artifact(tmp_path, model="unfinished")
    with pytest.raises(TypeError, match="torch.nn.Module"):
        load_decision_model(cfg)


@pytest.mark.parametrize("grid", [None, torch.tensor([]), torch.tensor([[0.01]]), torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([float("nan")]), torch.tensor([float("inf")])])
def test_invalid_model_tp_grid_is_rejected_without_config_mutation(tmp_path, grid):
    model = torch.nn.Linear(121, 1)
    if grid is not None:
        model.register_buffer("tp_rate_grid", grid)
    cfg = save_artifact(tmp_path, model=model)
    with pytest.raises(ValueError, match="tp_rate_grid"):
        load_decision_model(cfg)
    assert cfg.gate_entry_balance_fraction == 0.1
    assert cfg.stop_loss_rate == 0.0139


@pytest.mark.parametrize("key", FEATURE_CONFIG_KEYS)
def test_each_exported_setting_is_required(tmp_path, key):
    cfg = save_artifact(tmp_path)
    with open(cfg.model_pickle_path, "rb") as stream:
        artifact = pickle.load(stream)
    del artifact["feature_config"][key]
    with open(cfg.model_pickle_path, "wb") as stream:
        pickle.dump(artifact, stream)
    with pytest.raises(ValueError, match=key):
        load_decision_model(cfg)
    assert cfg.gate_entry_balance_fraction == 0.1
    assert cfg.max_hold_len == 120


@pytest.mark.parametrize("key,value", [
    ("macd_s_param", (0, 9, 3)),
    ("macd_l_param", (12, 26)),
    ("boll_l_param", (1, 2.0)),
    ("boll_l_param", (20, float("nan"))),
    ("max_lookup_len", 1),
    ("stop_loss_rate", 0),
    ("stop_loss_rate", 1),
    ("stop_loss_rate", float("nan")),
    ("position_fraction", 0),
    ("position_fraction", 1.1),
    ("position_fraction", float("nan")),
    ("position_fraction", True),
    ("maker_fee_rate", -0.0001),
    ("maker_fee_rate", float("inf")),
    ("taker_fee_rate", 1),
    ("taker_fee_rate", float("nan")),
    ("max_hold_len", 0),
    ("max_hold_len", 1.5),
    ("max_hold_len", True),
    ("leverage", 0),
    ("leverage", 2.5),
    ("leverage", True),
])
def test_invalid_settings_do_not_partially_change_config(tmp_path, key, value):
    cfg = save_artifact(tmp_path)
    with open(cfg.model_pickle_path, "rb") as stream:
        artifact = pickle.load(stream)
    artifact["feature_config"][key] = value
    with open(cfg.model_pickle_path, "wb") as stream:
        pickle.dump(artifact, stream)
    with pytest.raises(ValueError):
        load_decision_model(cfg)
    assert cfg.macd_s_param == (8, 17, 9)
    assert cfg.max_lookup_len == 1440
    assert cfg.gate_entry_balance_fraction == 0.1
    assert cfg.gate_maker_fee_rate == 0.0002
    assert cfg.gate_taker_fee_rate == 0.0005
    assert cfg.max_hold_len == 120


def test_full_position_fraction_and_zero_fees_are_valid(tmp_path):
    cfg = save_artifact(tmp_path)
    with open(cfg.model_pickle_path, "rb") as stream:
        artifact = pickle.load(stream)
    artifact["feature_config"].update(position_fraction=1, maker_fee_rate=0, taker_fee_rate=0)
    with open(cfg.model_pickle_path, "wb") as stream:
        pickle.dump(artifact, stream)
    load_decision_model(cfg)
    assert cfg.gate_entry_balance_fraction == 1.0
    assert cfg.gate_maker_fee_rate == 0.0
    assert cfg.gate_taker_fee_rate == 0.0