import torch

from chan.models.feature_encoders import LiveModelArtifact
from chan.models.feature_lists import get_feature_lists_for_artifact


class RecordingEncoder:
    def __init__(self, name, value, calls):
        self.name = name
        self.value = value
        self.calls = calls

    def transform(self, features) -> torch.Tensor:
        self.calls.append((self.name, features.clone()))
        return torch.full((features.shape[0], 1), self.value, dtype=torch.float32)


class PairModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_x = None

    def forward(self, x):
        self.last_x = x.clone()
        return x.sum(dim=-1)


class FusionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_inputs = None

    def forward(self, x_prev2self, x_prev2curr, x_curr, prev_label_known, return_aux=False):
        self.last_inputs = {
            "x_prev2self": x_prev2self.clone(),
            "x_prev2curr": x_prev2curr.clone(),
            "x_curr": x_curr.clone(),
            "prev_label_known": prev_label_known.clone(),
        }
        logit = x_prev2self[:, 0] + x_prev2curr[:, 0] + x_curr[:, 0]
        return {
            "curr_binary_logit": logit,
            "pair_logits": torch.zeros((logit.shape[0], 2), dtype=torch.float32),
        }


def _encoders(names, calls):
    return {
        name: RecordingEncoder(name, idx + 1, calls)
        for idx, name in enumerate(names)
    }


def test_latest_notebook_schema_selects_pair_or_fusion_by_transition_and_task():
    pair_names = {"prev_top", "prev_bot", "curr_top", "curr_bot"}
    fusion_names = {"prev2self_top", "prev2self_bot", "prev2curr_top", "prev2curr_bot", "curr_top", "curr_bot"}

    for transition in ("t1_t3", "t3_t3", "t3_t1"):
        for task in ("sig_succ", "big_fail"):
            assert set(get_feature_lists_for_artifact(transition, task)) == pair_names

    assert set(get_feature_lists_for_artifact("t3_t3", "if_succ")) == pair_names
    assert set(get_feature_lists_for_artifact("t1_t3", "if_succ")) == fusion_names
    assert set(get_feature_lists_for_artifact("t3_t1", "if_succ")) == fusion_names


def test_pair_transition_uses_current_fx_side_for_prev_and_curr_rows():
    calls = []
    model = PairModel()
    artifact = LiveModelArtifact(
        cfg={},
        model=model,
        encoders=_encoders(["prev_top", "prev_bot", "curr_top", "curr_bot"], calls),
    )
    prev_features = torch.full((1, 41), 11.0)
    curr_features = torch.full((1, 41), 22.0)

    artifact.predict_transition(prev_features, curr_features, current_fx_type="bot")

    assert [name for name, _features in calls] == ["prev_bot", "curr_bot"]
    assert torch.equal(calls[0][1], prev_features)
    assert torch.equal(calls[1][1], curr_features)
    assert model.last_x is not None
    assert torch.equal(model.last_x, torch.tensor([[2.0, 4.0]]))


def test_fusion_transition_uses_current_fx_side_for_all_three_rows():
    calls = []
    model = FusionModel()
    artifact = LiveModelArtifact(
        cfg={},
        model=model,
        encoders=_encoders(
            ["prev2self_top", "prev2self_bot", "prev2curr_top", "prev2curr_bot", "curr_top", "curr_bot"],
            calls,
        ),
    )
    prev_features = torch.full((1, 41), 11.0)
    curr_features = torch.full((1, 41), 22.0)

    artifact.predict_transition(
        prev_features=prev_features,
        curr_features=curr_features,
        prev_label_known=torch.tensor([1.0]),
        current_fx_type="top",
    )

    assert [name for name, _features in calls] == ["prev2self_top", "prev2curr_top", "curr_top"]
    assert torch.equal(calls[0][1], prev_features)
    assert torch.equal(calls[1][1], prev_features)
    assert torch.equal(calls[2][1], curr_features)
    assert model.last_inputs is not None
    assert torch.equal(model.last_inputs["x_prev2self"], torch.tensor([[1.0]]))
    assert torch.equal(model.last_inputs["x_prev2curr"], torch.tensor([[3.0]]))
    assert torch.equal(model.last_inputs["x_curr"], torch.tensor([[5.0]]))