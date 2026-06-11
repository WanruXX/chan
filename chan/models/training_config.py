"""Training configuration objects for notebook-driven model experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch


@dataclass
class TrainingDataPaths:
    data_dir: str | Path = "data/training"
    kline_pt: str = "pre_0_time_successive_202201-020604.pt"
    x_data_pt: str = "x_data.pt"
    metadata_pt: str = "metadata.pt"
    ml_fx_scores_pt: str = "ml_fx_scores_signed.pt"

    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return Path(self.data_dir) / path


@dataclass
class TrainingContext:
    x_data: torch.Tensor
    metadata: dict[str, Any]
    ml_fx_scores_signed: torch.Tensor | None = None
    start_kid: int = 0
    end_kid: int | None = None
    device: torch.device | str | None = None

    def __post_init__(self):
        if self.device is None:
            self.device = self.x_data.device
        self.device = torch.device(self.device)
        self.x_data = self.x_data.to(self.device)
        if self.ml_fx_scores_signed is not None:
            self.ml_fx_scores_signed = self.ml_fx_scores_signed.to(self.device)
        if self.end_kid is None:
            self.end_kid = int(self.x_data.shape[0])


@dataclass
class SingleTrainConfig:
    type_name: str = "t1"
    task_name: str = "if_succ"
    mode: str = "cse"
    clip_woe: float | None = None

    fixed_split: bool = True
    seed: int = 42
    n_splits: int = 5
    shuffle: bool = True
    fixed_split_chunk_size: int = 30 * 1440

    batch_size: int = 4096
    epochs: int = 150
    epochs_stage1: int = 100
    epochs_stage2: int = 50
    lr: float = 8e-3
    lr_stage1: float = 8e-3
    lr_stage2: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str | None = None
    pos_weight: float | None = None

    lambda_gate_adjust: float = 1e-4
    lambda_interaction_l1: float = 1e-4
    lambda_feature_l2: float = 1e-5
    lambda_smoothness: float = 1e-4
    lambda_corr_penalty: float = 0.0
    lambda_corr_prior: float = 1e-4
    lambda_recon_prior: float = 1e-4
    lambda_rd_gate_bounds: float = 1e-4

    early_stopping_patience: int = int(1e6)
    do_eval: bool = True
    monitor_metric: str = "pr_auc"
    two_stage_redundancy: bool = True

    recon_score_mode: str = "raw"
    recon_score_ridge: float = 1e-3

    learn_corr_prior: bool = True
    corr_init_alpha: float = 1.0
    corr_init_prior_min: float = 0.85
    corr_init_prior_max: float = 1.0

    learn_recon_prior: bool = True
    recon_init_alpha: float = 1.0
    recon_init_prior_min: float = 0.85
    recon_init_prior_max: float = 1.0

    learn_redundancy_gate: bool = True
    learn_rd_gate_bounds: bool = True
    rd_gate_bound_max_delta: float = 0.25
    rd_gate_min: float = 0.9
    rd_gate_max: float = 1.1

    confidence_num_bins: int = 50
    cf_gate_min: float = 0.5
    cf_gate_max: float = 2.0

    model_save_path: str | None = None


@dataclass
class TransitionTrainConfig:
    transition_type: str = "t3_t1"
    prev_type: str = "t3"
    curr_type: str = "t1"
    mode: str = "cse"

    fixed_split: bool = True
    seed: int = 42
    n_splits: int = 5
    shuffle: bool = True
    fixed_split_chunk_size: int = 30 * 1440
    batch_size: int = 4096

    pretrained_prev_models: Any = None
    pretrained_prev_self_models: Any = None
    pretrained_curr_models: Any = None

    use_prev_logit: bool = True
    use_curr_logit: bool = True
    use_summary_stats: bool = True
    use_transition_specific_stats: bool = False
    use_empirical_priors: bool = False
    empirical_pair_priors: Sequence[float] | None = None
    use_prev_contrib: bool = False
    use_curr_contrib: bool = False
    use_prev_self_logit: bool = True
    use_prev_self_contrib: bool = False

    known_hidden: int = 8
    fusion_hidden: int = 64
    dropout: float = 0.0
    use_layernorm: bool = False
    aux_pair_loss_weight: float = 0.3
    class_weights: Sequence[float] | None = None

    two_stage_tuning: bool = True
    freeze_prev_stage1: bool = True
    freeze_curr_stage1: bool = True
    freeze_prev_self_stage1: bool = True

    epochs: int = 50
    epochs_stage1: int = 100
    epochs_stage2: int = 50
    lr: float = 3e-3
    lr_stage1: float = 3e-3
    lr_stage2: float = 1e-4
    weight_decay: float = 0.0
    pos_weight: float | None = 1.0
    scheduler: str | None = None

    early_stopping_patience: int = int(1e6)
    do_eval: bool = True
    monitor_metric: str = "pr_auc"
    model_save_path: str | None = None
    do_temperature_scaling: bool = True

    def get_num_classes(self) -> int:
        if self.transition_type in {"t3_t1", "t3_t3"}:
            return 2
        if self.transition_type == "t1_t3":
            return 3
        raise ValueError(f"Unsupported transition_type: {self.transition_type}")


def make_single_setting(setting_id: int, type_name: str, task_name: str, mode: str = "cse", save_model: bool = True, suffix: str = "") -> SingleTrainConfig:
    cfg = SingleTrainConfig(type_name=type_name, task_name=task_name, mode=mode, do_eval=False)
    if save_model:
        label = suffix or type_name
        stem_suffix = "_baseline" if task_name in {"if_succ", "if_succ_flip"} else ""
        cfg.model_save_path = f"chan/models/checkpoints/{label}_[{task_name}]_{setting_id}_{mode}{stem_suffix}"

    if setting_id < 4:
        cfg.pos_weight = None
    elif setting_id < 8:
        cfg.pos_weight = 2.0
    elif setting_id < 10:
        cfg.pos_weight = 1.0
    elif setting_id == 10:
        cfg.pos_weight = 1.5
    elif setting_id == 11:
        cfg.pos_weight = 2.5
    else:
        cfg.pos_weight = 3.0

    cfg.monitor_metric = "log_loss" if setting_id in {2, 3, 6, 7, 9} else "pr_auc"
    if setting_id in {0, 2, 4, 6}:
        cfg.two_stage_redundancy = False
        cfg.learn_redundancy_gate = False
        cfg.learn_rd_gate_bounds = False
    return cfg
