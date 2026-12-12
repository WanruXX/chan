"""Read and persist the active policy path in the service's .env file."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


MODEL_PATH_ENV = "CHAN_MODEL_PATH"
ENV_PATH = Path(".env")


def _assignments(text: str, key: str) -> list[int]:
    return [i for i, line in enumerate(text.splitlines()) if "=" in line
            and line.split("=", 1)[0].strip() == key]


def _model_assignment(path: Path, text: str) -> tuple[int, Path]:
    matches = _assignments(text, MODEL_PATH_ENV)
    if len(matches) != 1:
        raise ValueError(f"{path} must specify {MODEL_PATH_ENV} exactly once")
    value = text.splitlines()[matches[0]].split("=", 1)[1].strip()
    if value.startswith('"'):
        value = json.loads(value)
    elif value.startswith("'") and value.endswith("'"):
        value = value[1:-1]
    if not isinstance(value, str) or not value.strip() or any(ch in value for ch in "\r\n\0"):
        raise ValueError(f"{MODEL_PATH_ENV} must be a nonempty model path")
    model = Path(value).expanduser()
    return matches[0], model if model.is_absolute() else path.parent / model


def configured_model(path: Path = ENV_PATH) -> Path:
    if not path.is_file():
        raise ValueError(f"Set {MODEL_PATH_ENV} in {path} before starting Chan")
    return _model_assignment(path, path.read_text(encoding="utf-8"))[1]


def replace_env_file(path: Path, text: str) -> None:
    tmp = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def save_model(model: Path, path: Path = ENV_PATH) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        text = stream.read()
    i, current = _model_assignment(path, text)
    if current.resolve() == model.resolve():
        return
    lines = text.splitlines(keepends=True)
    old = lines[i]
    value = str(model)
    if any(ch in value for ch in "\r\n\0"):
        raise ValueError("Invalid replacement model path")
    lines[i] = f"{MODEL_PATH_ENV}={json.dumps(value, ensure_ascii=False)}" + old[len(old.rstrip("\r\n")):]
    replace_env_file(path, "".join(lines))
