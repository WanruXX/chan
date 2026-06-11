import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from chan.models.feature_lists import get_feature_lists_for_artifact
from chan.utils.utilities import Ft


MAX_LOOKUP_LEN = 60 * 24


def _cpu_float_tensor(values):
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().to(torch.float32)
    return torch.as_tensor(values, dtype=torch.float32)


def _float_tensor(values, device=None):
    if isinstance(values, torch.Tensor):
        return values.detach().to(device=device, dtype=torch.float32)
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def _float_numpy(values):
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().astype(np.float32)
    return np.asarray(values, dtype=np.float32)


def _coerce_ft(value):
    if isinstance(value, Ft):
        return value
    if isinstance(value, str):
        return Ft[value] if value in Ft.__members__ else Ft(value)
    if hasattr(value, "name") and value.name in Ft.__members__:
        return Ft[value.name]
    return Ft(value)


class FtEncoder:
    def __init__(self, bins, pos_probs, neg_probs, device=None):
        device = device or (bins.device if isinstance(bins, torch.Tensor) else "cpu")
        self.bins = _float_tensor(bins, device=device)
        self.pos_probs = _float_numpy(pos_probs)
        self.neg_probs = _float_numpy(neg_probs)
        self.cses = _float_tensor(2 * ((self.pos_probs + 1e-6) / (self.pos_probs + self.neg_probs + 2e-6)) - 1, device=device)
        self.woes = _float_tensor(np.log((self.pos_probs + 1e-6) / (self.neg_probs + 1e-6)), device=device).clamp(-4, 4)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.bins = _cpu_float_tensor(self.bins)
        self.cses = _cpu_float_tensor(self.cses)
        self.woes = _cpu_float_tensor(self.woes)

    def transform_cse(self, x):
        x = _float_tensor(x, device=self.bins.device).contiguous()
        return self.cses[torch.searchsorted(self.bins, x)]

    def transform_woe(self, x):
        x = _float_tensor(x, device=self.bins.device).contiguous()
        return self.woes[torch.searchsorted(self.bins, x)]

    def dump_cpu(self):
        return FtEncoder(self.bins.cpu(), self.pos_probs, self.neg_probs, device="cpu")


class PickledEvidenceEncoder:
    pass


class PickledObjectPlaceholder:
    pass


class _NotebookEvidenceUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "FtEncoder":
            return FtEncoder
        if name in {"EvidenceEncoder", "EvidenceEncoderOrg"}:
            return PickledEvidenceEncoder
        if name == "Ft":
            return Ft
        if module == "__main__" and name in {"UnifiedEvidenceInteractionModel", "TransitionFusionTwoUEIM", "MLPBlock"}:
            from chan.models.ueim import MLPBlock, TransitionFusionTwoUEIM, UnifiedEvidenceInteractionModel

            return {
                "UnifiedEvidenceInteractionModel": UnifiedEvidenceInteractionModel,
                "TransitionFusionTwoUEIM": TransitionFusionTwoUEIM,
                "MLPBlock": MLPBlock,
            }[name]
        if module == "__main__":
            return PickledObjectPlaceholder
        return super().find_class(module, name)


def load_pickled_evidence_encoder(path):
    with open(path, "rb") as file:
        return _NotebookEvidenceUnpickler(file).load()


def _get_artifact_payload(artifact):
    if isinstance(artifact, dict):
        if "results" in artifact and isinstance(artifact["results"], dict):
            return artifact["results"]
        if "final" in artifact and isinstance(artifact["final"], dict):
            return artifact["final"]
    return artifact


def load_pickled_training_artifact(path):
    with open(path, "rb") as file:
        return _NotebookEvidenceUnpickler(file).load()


def extract_pickled_evidence_encoder(artifact, encoder_name):
    payload = _get_artifact_payload(artifact)
    if not isinstance(payload, dict):
        raise TypeError("Expected a training artifact dict containing saved encoders.")
    if encoder_name not in payload:
        available = ", ".join(str(key) for key in payload.keys())
        raise KeyError(f"Encoder {encoder_name!r} not found. Available artifact keys: {available}")
    return payload[encoder_name]


def extract_pickled_model(artifact):
    payload = _get_artifact_payload(artifact)
    if not isinstance(payload, dict):
        raise TypeError("Expected a training artifact dict containing a saved model.")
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
            getattr(encoder, "feat_encoders", {}),
            feature_list=feature_list,
            all_pos=getattr(encoder, "all_pos", False),
            all_neg=getattr(encoder, "all_neg", False),
        )

    @classmethod
    def from_pickle(cls, path, feature_list=None):
        encoder = load_pickled_evidence_encoder(path)
        return cls.from_pickled_encoder(encoder, feature_list=feature_list)

    @classmethod
    def from_training_pickle(cls, path, encoder_name, feature_list=None):
        artifact = load_pickled_training_artifact(path)
        encoder = extract_pickled_evidence_encoder(artifact, encoder_name)
        return cls.from_pickled_encoder(encoder, feature_list=feature_list)

    def transform(self, features, mode_name="cse", feature_list=None):
        features = _cpu_float_tensor(features)
        if features.ndim == 1:
            features = features.unsqueeze(0)

        active_features = feature_list if feature_list is not None else self.feature_list
        if active_features is None:
            active_features = tuple(sorted(self.feat_encoders.keys(), key=lambda feature: feature.value))
        else:
            active_features = tuple(_coerce_ft(feature) for feature in active_features)

        if self.all_pos:
            fill_value = 4.0 if mode_name == "woe" else 1.0
            return torch.full((features.shape[0], len(active_features)), fill_value, dtype=torch.float32)
        if self.all_neg:
            fill_value = -4.0 if mode_name == "woe" else -1.0
            return torch.full((features.shape[0], len(active_features)), fill_value, dtype=torch.float32)

        encoded = torch.zeros((features.shape[0], len(active_features)), dtype=torch.float32)
        for out_idx, feature in enumerate(active_features):
            if feature in {Ft.M2_dt0, Ft.M2_dp0}:
                has_dt0 = features[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
                if has_dt0.any():
                    encoded[has_dt0, out_idx] = self._transform_feature(feature, features[has_dt0, feature.value], mode_name)
            else:
                encoded[:, out_idx] = self._transform_feature(feature, features[:, feature.value], mode_name)

        return encoded

    def _transform_feature(self, feature, values, mode_name):
        encoder = self.feat_encoders[feature]
        if mode_name == "cse":
            return encoder.transform_cse(values)
        if mode_name == "woe":
            return encoder.transform_woe(values)
        raise ValueError(f"Unsupported encoder mode: {mode_name}")


@dataclass
class LiveModelArtifact:
    cfg: dict
    model: torch.nn.Module
    encoders: dict[str, EvidenceEncoderLive]

    @property
    def mode(self):
        return self.cfg.get("mode", "cse")

    def encode(self, encoder_name, features, mode_name=None):
        return self.encoders[encoder_name].transform(features, mode_name or self.mode)

    @property
    def is_transition_model(self):
        return {"encoder_prev", "encoder_prev_self", "encoder_curr"}.issubset(self.encoders)

    @property
    def is_single_model(self):
        return "encoder" in self.encoders

    @torch.no_grad()
    def predict_single(self, features, encoder_name=None, mode_name=None):
        if encoder_name is None:
            encoder_name = "encoder" if "encoder" in self.encoders else "encoder_curr"
        x = self.encode(encoder_name, features, mode_name)
        logits = self.model(x).view(-1)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
        }

    @torch.no_grad()
    def predict_transition(self, prev_features, prev_self_features, curr_features, prev_label_known=None, mode_name=None, return_aux=False):
        x_prev = self.encode("encoder_prev", prev_features, mode_name)
        x_prev_self = self.encode("encoder_prev_self", prev_self_features, mode_name)
        x_curr = self.encode("encoder_curr", curr_features, mode_name)
        if prev_label_known is None:
            prev_label_known = torch.zeros(x_curr.shape[0], dtype=torch.float32)
        else:
            prev_label_known = torch.as_tensor(prev_label_known, dtype=torch.float32)

        out = self.model(
            x_prev=x_prev,
            x_prev_self=x_prev_self,
            x_curr=x_curr,
            prev_label_known=prev_label_known,
            return_aux=return_aux,
        )
        out["curr_binary_prob"] = torch.sigmoid(out["curr_binary_logit"])
        out["pair_probs"] = torch.softmax(out["pair_logits"], dim=-1)
        return out


def _get_single_encoder_name(payload):
    if "encoder" in payload:
        return "encoder"
    if "evd_encoder" in payload:
        return "evd_encoder"
    if "encoder_curr" in payload and "encoder_prev" not in payload:
        return "encoder_curr"
    return None


def load_live_model_artifact(path, encoder_feature_lists=None):
    artifact = load_pickled_training_artifact(path)
    payload = _get_artifact_payload(artifact)
    if not isinstance(payload, dict):
        raise TypeError("Expected a training artifact dict containing model results.")

    if encoder_feature_lists is None:
        encoder_feature_lists = {}

    encoders = {}
    for encoder_name in ("encoder_prev", "encoder_prev_self", "encoder_curr"):
        if encoder_name in payload:
            encoders[encoder_name] = EvidenceEncoderLive.from_pickled_encoder(
                payload[encoder_name],
                feature_list=encoder_feature_lists.get(encoder_name),
            )

    single_encoder_name = _get_single_encoder_name(payload)
    if single_encoder_name is not None:
        encoders["encoder"] = EvidenceEncoderLive.from_pickled_encoder(
            payload[single_encoder_name],
            feature_list=encoder_feature_lists.get("encoder"),
        )

    return LiveModelArtifact(
        cfg=artifact.get("cfg", {}) if isinstance(artifact, dict) else {},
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


