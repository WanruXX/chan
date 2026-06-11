"""Training-time evidence encoders.

The class names intentionally match the notebook objects (``EvidenceEncoder`` and
``EvidenceEncoderOrg``) so newly trained pickle artifacts remain straightforward to
load, while state is now supplied through ``TrainingContext`` instead of globals.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from chan.models.feature_encoders import FtEncoder
from chan.models.feature_lists import get_feature_list_for_type
from chan.models.training_config import TrainingContext
from chan.utils.utilities import Ft


MAX_LOOKUP_LEN = 60 * 24


def _empty_encoder(device):
    return FtEncoder(torch.tensor([0.0], device=device), np.array([0.5, 0.5]), np.array([0.5, 0.5]), device=device)


def _histogram_encoder(sig_feat: torch.Tensor, non_feat: torch.Tensor, num_bins: int, clip: tuple[float, float], device) -> FtEncoder:
    sig_feat = sig_feat.float()
    non_feat = non_feat.float()
    if sig_feat.numel() == 0 or non_feat.numel() == 0:
        return _empty_encoder(device)
    all_feat = torch.cat([sig_feat, non_feat])
    left, right = clip
    q_left = torch.quantile(all_feat, torch.tensor(left / 100.0, device=device))
    q_right = torch.quantile(all_feat, torch.tensor(right / 100.0, device=device))
    if torch.isclose(q_left, q_right):
        q_right = q_left + 1e-6
    bins = torch.linspace(q_left, q_right, steps=max(num_bins - 1, 2), device=device)
    pos_counts = torch.histc(sig_feat.clamp(q_left, q_right), bins=bins.numel() + 1, min=float(q_left.item()), max=float(q_right.item()))
    neg_counts = torch.histc(non_feat.clamp(q_left, q_right), bins=bins.numel() + 1, min=float(q_left.item()), max=float(q_right.item()))
    pos_probs = (pos_counts / pos_counts.sum().clamp_min(1)).detach().cpu().numpy()
    neg_probs = (neg_counts / neg_counts.sum().clamp_min(1)).detach().cpu().numpy()
    return FtEncoder(bins.detach(), pos_probs, neg_probs, device=device)


def _discrete_encoder(sig_feat: torch.Tensor, non_feat: torch.Tensor, bins: torch.Tensor, device) -> FtEncoder:
    if sig_feat.numel() == 0 or non_feat.numel() == 0:
        return _empty_encoder(device)
    pos_cdf = torch.stack([(sig_feat <= edge).float().mean() for edge in bins])
    neg_cdf = torch.stack([(non_feat <= edge).float().mean() for edge in bins])
    pos_probs = torch.cat([pos_cdf[:1], pos_cdf[1:] - pos_cdf[:-1], torch.ones(1, device=device) - pos_cdf[-1:]]).clamp_min(0)
    neg_probs = torch.cat([neg_cdf[:1], neg_cdf[1:] - neg_cdf[:-1], torch.ones(1, device=device) - neg_cdf[-1:]]).clamp_min(0)
    return FtEncoder(bins, pos_probs.detach().cpu().numpy(), neg_probs.detach().cpu().numpy(), device=device)


def _special_feature_encoder(sig_feat: torch.Tensor, non_feat: torch.Tensor, feature: Ft, type_name: str, device) -> FtEncoder:
    if feature == Ft.M2_dt0:
        bins = torch.arange(1, 65, device=device) if type_name == "t1" else torch.arange(2, 130, 2, device=device)
    elif feature == Ft.dist2X_ml:
        bins = torch.arange(0, 64, device=device)
    elif feature in {Ft.dt_s_0_F, Ft.dt_l_0_F}:
        bins = torch.arange(1, 32, device=device)
    elif feature == Ft.dt_q_0_F:
        bins = torch.arange(1, 65, device=device)
    else:
        raise ValueError(f"No special bins registered for {feature}.")
    return _discrete_encoder(sig_feat, non_feat, bins.float(), device)


_FEATURE_CLIPS = {
    Ft.vol_norm: (0, 90), Ft.ms: (2, 98), Ft.dms: (2, 98), Ft.ml: (0, 98), Ft.dml: (0, 98), Ft.dml2: (0, 98),
    Ft.mq: (2, 98), Ft.dmq: (2, 98), Ft.dmq2: (2, 98), Ft.s3_slope_right: (2, 98), Ft.ms3: (2, 98),
    Ft.d_ml_ms3: (2, 98), Ft.dml_fx_prev: (0, 98), Ft.ml_slope_fx_prev: (0, 98), Ft.cur_range: (0, 98),
    Ft.avg_range_s3_cur: (0, 98), Ft.dp_0_cur: (0, 98), Ft.dp_s_01: (1, 98), Ft.dp_s_02: (1, 99),
    Ft.dp_s_03: (1, 99), Ft.dp_s_21: (1, 99), Ft.dp_s_01_21: (1, 99), Ft.dp_s_0_F: (1, 98),
    Ft.dp_l_01: (2, 98), Ft.dp_l_02: (2, 98), Ft.dp_l_03: (1, 99), Ft.dp_l_21: (1, 99),
    Ft.dp_l_01_21: (1, 99), Ft.dp_l_0_F: (0, 99), Ft.dp_q_01: (1, 98), Ft.dp_q_02: (2, 98),
    Ft.dp_q_03: (1, 99), Ft.dp_q_21: (1, 99), Ft.dp_q_01_21: (1, 99), Ft.dp_q_0_F: (0, 99),
    Ft.M2_dp0: (2, 98),
}

_SPECIAL_FEATURES = {Ft.M2_dt0, Ft.dist2X_ml, Ft.dt_s_0_F, Ft.dt_l_0_F, Ft.dt_q_0_F}


def build_feature_encoders(x_data: torch.Tensor, indices: torch.Tensor, labels: torch.Tensor, type_name: str) -> dict[Ft, FtEncoder]:
    device = x_data.device
    labels = labels.to(device)
    selected = indices.long().to(device)
    x_pos = x_data[selected[labels == 1]]
    x_neg = x_data[selected[labels != 1]]
    encoders = {}
    for feature in Ft:
        if feature == Ft.dt_fx_prev:
            continue
        if feature in {Ft.M2_dt0, Ft.M2_dp0}:
            pos_mask = x_pos[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
            neg_mask = x_neg[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
            pos_values = x_pos[pos_mask, feature.value]
            neg_values = x_neg[neg_mask, feature.value]
        else:
            pos_values = x_pos[:, feature.value]
            neg_values = x_neg[:, feature.value]
        if feature in _SPECIAL_FEATURES:
            encoders[feature] = _special_feature_encoder(pos_values, neg_values, feature, type_name, device)
        elif feature in _FEATURE_CLIPS:
            encoders[feature] = _histogram_encoder(pos_values, neg_values, 64, _FEATURE_CLIPS[feature], device)
    return encoders


class EvidenceEncoder:
    def __init__(self, train_indices, labels, type_name: str, task_name: str, context: TrainingContext, feature_list=None):
        labels = labels.to(context.device)
        self.all_pos = int((labels == 1).sum().item()) == int(labels.numel())
        self.all_neg = int((labels == 1).sum().item()) == 0
        self.type_name = type_name
        self.task_name = task_name
        self.feature_list = tuple(feature_list or get_feature_list_for_type(type_name, task_name))
        self.context = context
        if not self.all_pos and not self.all_neg:
            self.feat_encoders = build_feature_encoders(context.x_data, train_indices, labels, type_name)

    def transform(self, indices, mode_name: str):
        x_data = self.context.x_data[indices.long().to(self.context.device)]
        feat_num = len(self.feature_list)
        if self.all_pos or self.all_neg:
            fill_value = 4.0 if mode_name == "woe" and self.all_pos else -4.0 if mode_name == "woe" else 1.0 if self.all_pos else -1.0
            return torch.full((x_data.shape[0], feat_num), fill_value, dtype=torch.float32, device=self.context.device)
        out = torch.zeros((x_data.shape[0], feat_num), dtype=torch.float32, device=self.context.device)
        for out_idx, feature in enumerate(self.feature_list):
            if feature in {Ft.M2_dt0, Ft.M2_dp0}:
                has_dt0 = x_data[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
                values = x_data[has_dt0, feature.value]
                if values.numel() > 0:
                    out[has_dt0, out_idx] = self._transform_feature(feature, values, mode_name)
            else:
                out[:, out_idx] = self._transform_feature(feature, x_data[:, feature.value], mode_name)
        return out

    def _transform_feature(self, feature: Ft, values: torch.Tensor, mode_name: str):
        if mode_name == "cse":
            return self.feat_encoders[feature].transform_cse(values)
        if mode_name == "woe":
            return self.feat_encoders[feature].transform_woe(values)
        raise ValueError(f"Unsupported encoder mode: {mode_name}")

    def dump_cpu(self):
        obj = copy.copy(self)
        obj.context = None
        if hasattr(self, "feat_encoders"):
            obj.feat_encoders = {feature: encoder.dump_cpu() for feature, encoder in self.feat_encoders.items()}
        return obj


class EvidenceEncoderOrg(EvidenceEncoder):
    def __init__(self, encoder: EvidenceEncoder):
        self.feat_encoders = encoder.feat_encoders
        self.type_name = encoder.type_name
        self.task_name = encoder.task_name
        self.feature_list = encoder.feature_list
        self.context = encoder.context
        self.all_pos = False
        self.all_neg = False
