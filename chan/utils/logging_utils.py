"""Logging setup for live trading runtime."""

import logging
import time
from copy import copy
from pathlib import Path

from chan.config.settings import Config


class _MonthlyRuntimeHandler(logging.FileHandler):
    def __init__(self, path: Path):
        self.path = path.resolve()
        self._month: str | None = None
        super().__init__(self.path, encoding="utf-8", delay=True)

    def emit(self, record):
        month = time.strftime("%Y-%m", time.gmtime(record.created))
        if month != self._month:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            self.baseFilename = str(self.path.with_name(f"{self.path.stem}-{month}{self.path.suffix}"))
            self._month = month
        super().emit(record)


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

    if not any(isinstance(handler, _MonthlyRuntimeHandler) and handler.path == runtime_path.resolve()
               for handler in logger.handlers):
        runtime_handler = _MonthlyRuntimeHandler(runtime_path)
        runtime_handler.setLevel(logging.INFO)
        runtime_formatter = copy(formatter)
        runtime_formatter.converter = time.gmtime
        runtime_handler.setFormatter(runtime_formatter)
        logger.addHandler(runtime_handler)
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
