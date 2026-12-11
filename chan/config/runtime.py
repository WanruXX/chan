"""Persist the operator-selected policy path without changing startup defaults."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


RUNTIME_CONFIG = Path("chan-runtime.yaml")


def configured_model(path: Path = RUNTIME_CONFIG) -> Path | None:
    if not path.exists():
        return None
    # JSON is a YAML 1.2 subset; this file is managed by the update command.
    config = json.loads(path.read_text(encoding="utf-8"))
    value = config.get("model_path") if isinstance(config, dict) else None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path} must specify a nonempty model_path")
    return Path(value)


def save_model(model: Path, path: Path = RUNTIME_CONFIG) -> None:
    tmp = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump({"model_path": str(model)}, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
