import logging
from datetime import datetime, timezone

from chan.config.settings import Config
from chan.utils.logging_utils import setup_runtime_logger


def test_runtime_log_switches_utc_month_and_appends_after_restart(tmp_path):
    cfg = Config(log_dir=str(tmp_path))
    name = "chan.test.monthly_runtime"
    logger = setup_runtime_logger(cfg, name)
    old_log = tmp_path / "runtime.log"
    old_log.write_text("existing runtime history\n", encoding="utf-8")

    def emit(message, year, month, day, hour, minute, *, level=logging.INFO):
        created = datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp()
        logger.handle(logging.makeLogRecord({
            "name": name, "created": created, "levelno": level,
            "levelname": logging.getLevelName(level), "msg": message,
        }))

    def close_handlers():
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()

    try:
        emit("before rollover", 2026, 12, 31, 23, 59)
        setup_runtime_logger(cfg, name)
        emit("after rollover", 2027, 1, 1, 0, 0)
        emit("also in error log", 2027, 1, 1, 0, 1, level=logging.ERROR)
        close_handlers()
        setup_runtime_logger(cfg, name)
        emit("after restart", 2027, 1, 2, 0, 0)
    finally:
        close_handlers()

    december = (tmp_path / "runtime-2026-12.log").read_text(encoding="utf-8").splitlines()
    january = (tmp_path / "runtime-2027-01.log").read_text(encoding="utf-8").splitlines()
    assert december == [f"2026-12-31 23:59:00 INFO [{name}] before rollover"]
    assert [line.rsplit("] ", 1)[1] for line in january] == [
        "after rollover", "also in error log", "after restart",
    ]
    assert "also in error log" in (tmp_path / "error.log").read_text(encoding="utf-8")
    assert old_log.read_text(encoding="utf-8") == "existing runtime history\n"
