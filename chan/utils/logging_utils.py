"""Logging setup for live trading runtime."""

import logging
from pathlib import Path

from chan.config.settings import Config


def setup_runtime_logger(cfg: Config | None = None, name="chan.live"):
    cfg = cfg or Config()
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, cfg.log_level.upper(), logging.INFO))
    logger.propagate = False

    runtime_path = log_dir / cfg.runtime_log_file
    error_path = log_dir / cfg.error_log_file
    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    _ensure_file_handler(logger, runtime_path, logging.INFO, formatter)
    _ensure_file_handler(logger, error_path, logging.ERROR, formatter)

    return logger


def _ensure_file_handler(logger, path, level, formatter):
    resolved_path = str(path.resolve())
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).resolve() == Path(resolved_path):
            return

    handler = logging.FileHandler(resolved_path, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
