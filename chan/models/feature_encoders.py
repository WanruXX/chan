import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

import torch

from chan.models.feature_lists import get_feature_lists_for_artifact
from chan.utils.utilities import Ft


MAX_LOOKUP_LEN = 60 * 24


class LiveEncoder(Protocol):
    def transform(self, features) -> torch.Tensor:
        ...


def _cpu_float_tensor(values):
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().to(torch.float32)
    return torch.as_tensor(values, dtype=torch.float32)


def _coerce_ft(value):
    if isinstance(value, Ft):
        return value
    if isinstance(value, str):
        return Ft[value] if value in Ft.__members__ else Ft(value)
    if hasattr(value, "name") and value.name in Ft.__members__:
        return Ft[value.name]
    return Ft(value)


class FtEncoder:
    def __init__(self, bins, pos_probs, neg_probs):
        self.bins = _cpu_float_tensor(bins)
        self.pos_probs = pos_probs
        self.neg_probs = neg_probs
        self.cses = _cpu_float_tensor(2 * ((self.pos_probs + 1e-6) / (self.pos_probs + self.neg_probs + 2e-6)) - 1)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.bins = _cpu_float_tensor(self.bins)
        if hasattr(self, "cses"):
            self.cses = _cpu_float_tensor(self.cses)
        elif hasattr(self, "pos_probs") and hasattr(self, "neg_probs"):
            self.cses = _cpu_float_tensor(2 * ((self.pos_probs + 1e-6) / (self.pos_probs + self.neg_probs + 2e-6)) - 1)
        else:
            self.cses = torch.zeros(len(self.bins) + 1, dtype=torch.float32)

    def transform(self, x):
        x = _cpu_float_tensor(x)
        return self.cses[torch.searchsorted(self.bins, x)]


class PickledEvidenceEncoder:
    pass


class _NotebookEvidenceUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "FtEncoder":
            return FtEncoder
        if name == "EvidenceEncoder":
            return PickledEvidenceEncoder
        if name == "Ft":
            return Ft
        if module == "__main__" and name in {"UnifiedEvidenceInteractionModel", "FusionCore", "FusionTwoUEIM", "MLPBlock"}:
            from chan.models.ueim import FusionCore, FusionTwoUEIM, MLPBlock, UnifiedEvidenceInteractionModel

            return {
                "UnifiedEvidenceInteractionModel": UnifiedEvidenceInteractionModel,
                "FusionCore": FusionCore,
                "FusionTwoUEIM": FusionTwoUEIM,
                "MLPBlock": MLPBlock,
            }[name]
        return super().find_class(module, name)


def load_pickled_training_artifact(path):
    with open(path, "rb") as file:
        return _NotebookEvidenceUnpickler(file).load()


def _get_results_payload(artifact):
    if not isinstance(artifact, dict) or not isinstance(artifact.get("results"), dict):
        raise TypeError("Expected latest notebook artifact with a 'results' dict.")
    return artifact["results"]


def extract_pickled_model(artifact):
    payload = _get_results_payload(artifact)
    if "model" not in payload:
        available = ", ".join(str(key) for key in payload.keys())
        raise KeyError(f"Model not found. Available artifact keys: {available}")
    model = payload["model"].cpu()
    model.eval()
    return model


class EvidenceEncoderLive:
    def __init__(self, feat_encoders, feature_list=None, all_pos=False, all_neg=False):
        self.feat_encoders = {
            _coerce_ft(feature): encoder
            for feature, encoder in feat_encoders.items()
        }
        self.feature_list = None if feature_list is None else tuple(_coerce_ft(feature) for feature in feature_list)
        self.all_pos = all_pos
        self.all_neg = all_neg

    @classmethod
    def from_pickled_encoder(cls, encoder, feature_list=None):
        return cls(
            encoder.feat_encoders,
            feature_list=feature_list,
            all_pos=encoder.all_pos,
            all_neg=encoder.all_neg,
        )

    def transform(self, features, feature_list=None) -> torch.Tensor:
        features = _cpu_float_tensor(features)
        if features.ndim == 1:
            features = features.unsqueeze(0)

        active_features = feature_list if feature_list is not None else self.feature_list
        if active_features is None:
            active_features = tuple(sorted(self.feat_encoders.keys(), key=lambda feature: feature.value))
        else:
            active_features = tuple(_coerce_ft(feature) for feature in active_features)

        if self.all_pos:
            return torch.full((features.shape[0], len(active_features)), 1.0, dtype=torch.float32)
        if self.all_neg:
            return torch.full((features.shape[0], len(active_features)), -1.0, dtype=torch.float32)

        encoded = torch.zeros((features.shape[0], len(active_features)), dtype=torch.float32)
        for out_idx, feature in enumerate(active_features):
            if feature in {Ft.M2_dt0, Ft.M2_dp0}:
                has_dt0 = features[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
                if has_dt0.any():
                    encoded[has_dt0, out_idx] = self._transform_feature(feature, features[has_dt0, feature.value])
            else:
                encoded[:, out_idx] = self._transform_feature(feature, features[:, feature.value])

        return encoded

    def _transform_feature(self, feature, values):
        encoder = self.feat_encoders[feature]
        return encoder.transform(values)


@dataclass
class LiveModelArtifact:
    cfg: dict
    model: torch.nn.Module
    encoders: Mapping[str, LiveEncoder]

    def encode(self, encoder_name, features) -> torch.Tensor:
        return self.encoders[encoder_name].transform(features)

    @property
    def is_fusion_model(self):
        return {"prev2self_top", "prev2self_bot", "prev2curr_top", "prev2curr_bot", "curr_top", "curr_bot"}.issubset(self.encoders)

    @property
    def is_pair_model(self):
        return {"prev_top", "prev_bot", "curr_top", "curr_bot"}.issubset(self.encoders)

    @staticmethod
    def _encoder_name_for_current_fx(base_name, current_fx_type):
        if current_fx_type not in {"top", "bot"}:
            raise ValueError(f"current_fx_type must be 'top' or 'bot', got {current_fx_type!r}")
        return f"{base_name}_{current_fx_type}"

    def encode_pair_transition(self, prev_features, curr_features, current_fx_type):
        x_prev = self.encode(self._encoder_name_for_current_fx("prev", current_fx_type), prev_features)
        x_curr = self.encode(self._encoder_name_for_current_fx("curr", current_fx_type), curr_features)
        return x_prev, x_curr

    def encode_fusion_transition(self, prev_features, curr_features, current_fx_type):
        x_prev_self = self.encode(self._encoder_name_for_current_fx("prev2self", current_fx_type), prev_features)
        x_prev2curr = self.encode(self._encoder_name_for_current_fx("prev2curr", current_fx_type), prev_features)
        x_curr = self.encode(self._encoder_name_for_current_fx("curr", current_fx_type), curr_features)
        return x_prev_self, x_prev2curr, x_curr

    @torch.no_grad()
    def predict_transition(self, prev_features, curr_features, prev_label_known=None, return_aux=False, current_fx_type=None):
        if self.is_fusion_model:
            x_prev_self, x_prev2curr, x_curr = self.encode_fusion_transition(prev_features, curr_features, current_fx_type)
            if prev_label_known is None:
                prev_label_known = torch.zeros(x_curr.shape[0], dtype=torch.float32)
            else:
                prev_label_known = torch.as_tensor(prev_label_known, dtype=torch.float32)

            out = self.model(x_prev2self=x_prev_self, x_prev2curr=x_prev2curr, x_curr=x_curr, prev_label_known=prev_label_known, return_aux=return_aux)
            out["curr_binary_prob"] = torch.sigmoid(out["curr_binary_logit"])
            out["pair_probs"] = torch.softmax(out["pair_logits"], dim=-1)
            return out

        elif self.is_pair_model:
            x_prev, x_curr = self.encode_pair_transition(prev_features, curr_features, current_fx_type)
            logits = self.model(torch.cat([x_prev, x_curr], dim=-1)).view(-1)
            pair_logits = torch.zeros((logits.shape[0], 2), dtype=logits.dtype, device=logits.device)
            return {
                "curr_binary_logit": logits,
                "curr_binary_prob": torch.sigmoid(logits),
                "pair_logits": pair_logits,
                "pair_probs": torch.softmax(pair_logits, dim=-1),
            }

        raise ValueError("Artifact encoders must match the latest pair or fusion schema.")


def load_live_model_artifact(path, encoder_feature_lists=None):
    artifact = load_pickled_training_artifact(path)
    payload = _get_results_payload(artifact)

    if encoder_feature_lists is None:
        encoder_feature_lists = {}

    if not isinstance(payload.get("evd_encoders"), dict):
        raise TypeError("Expected latest notebook artifact results containing an 'evd_encoders' dict.")
    encoder_payload = payload["evd_encoders"]
    encoders = {}
    for encoder_name in ("prev2self_top", "prev2self_bot", "prev2curr_top", "prev2curr_bot", "prev_top", "prev_bot", "curr_top", "curr_bot"):
        if encoder_name in encoder_payload and encoder_payload[encoder_name] is not None:
            encoders[encoder_name] = EvidenceEncoderLive.from_pickled_encoder(
                encoder_payload[encoder_name],
                feature_list=encoder_feature_lists.get(encoder_name),
            )

    if encoder_feature_lists:
        expected_encoder_names = set(encoder_feature_lists)
        actual_encoder_names = set(encoders)
        if actual_encoder_names != expected_encoder_names:
            missing = ", ".join(sorted(expected_encoder_names - actual_encoder_names)) or "none"
            unexpected = ", ".join(sorted(actual_encoder_names - expected_encoder_names)) or "none"
            raise ValueError(f"Artifact encoder schema does not match expected notebook schema. Missing: {missing}; unexpected: {unexpected}")

    return LiveModelArtifact(
        cfg=artifact["cfg"],
        model=extract_pickled_model(artifact),
        encoders=encoders,
    )


def load_live_model_artifacts_from_config(cfg, encoder_feature_lists=None, require_exists=True):
    artifacts = {}
    for transition_type, task_paths in cfg.model_pkl_path.items():
        if task_paths is None:
            continue
        artifacts[transition_type] = {}
        for task_name, path in task_paths.items():
            if path is None:
                continue
            model_path = Path(path)
            if not model_path.is_absolute():
                model_path = Path.cwd() / "chan" / model_path
            if not model_path.exists():
                if require_exists:
                    raise FileNotFoundError(f"Model pickle not found for {transition_type}/{task_name}: {model_path}")
                continue
            feature_lists = None
            if encoder_feature_lists is not None:
                feature_lists = encoder_feature_lists.get(transition_type, {}).get(task_name)
            if feature_lists is None:
                feature_lists = get_feature_lists_for_artifact(transition_type, task_name)
            artifacts[transition_type][task_name] = load_live_model_artifact(model_path, feature_lists)
    return artifacts


