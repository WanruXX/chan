import pickle
from collections.abc import Mapping
from pathlib import Path

from policy.policy_v1_inference import ProductionStaticCellV1
from policy.policy_v2 import ProductionK5Context, ProductionStaticCellV2


def load_static_cell_model(path: str | Path) -> ProductionStaticCellV1 | ProductionStaticCellV2:
    """Load an already assembled, calibrated policy from a trusted pickle."""
    with Path(path).expanduser().open("rb") as stream:
        artifact = pickle.load(stream)
    model = artifact.get("model") if isinstance(artifact, Mapping) else None
    if isinstance(model, ProductionStaticCellV2):
        if (artifact.get("version") == 2 and isinstance(model.k1, ProductionStaticCellV1)
                and model.k1.policy is not None and isinstance(model.k5, ProductionK5Context)
                and getattr(model.k5, "gate", None) is not None):
            return model.cpu().eval()
    elif isinstance(model, ProductionStaticCellV1) and model.policy is not None:
        return model.cpu().eval()
    raise TypeError("Static-cell pickle must contain a calibrated policy under 'model'")
