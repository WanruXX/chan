"""Optional Healthchecks.io heartbeat driven by the live runner."""

import logging
import re
from concurrent.futures import Future, ThreadPoolExecutor

import requests


_PERIOD = 15 * 60
_RETRY = 60


def _ping(url: str) -> int:
    with requests.get(url, timeout=(3, 5), allow_redirects=False, stream=True) as response:
        return response.status_code


class Heartbeat:
    def __init__(self, url: str, logger: logging.Logger):
        if not re.fullmatch(r"https://hc-ping\.com/[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", url):
            raise ValueError("CHAN_HEARTBEAT_URL must be an HTTPS Healthchecks.io check URL")
        self._url = url
        self._logger = logger
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chan-heartbeat")
        self._pending: Future[int] | None = None
        self._sent_at = 0.0
        self._next_at: float | None = None

    def step(self, now: float, *, ready: bool):
        if self._pending is not None:
            if not self._pending.done():
                return
            try:
                status = self._pending.result()
            except requests.RequestException as exc:
                self._logger.warning("Healthchecks heartbeat request failed (%s); retrying", type(exc).__name__)
            else:
                if 200 <= status < 300:
                    self._next_at = self._sent_at + _PERIOD
                else:
                    self._logger.warning("Healthchecks heartbeat returned HTTP %d; retrying", status)
            self._pending = None
        if ready and (self._next_at is None or now >= self._next_at):
            self._pending = self._worker.submit(_ping, self._url)
            self._sent_at = now
            self._next_at = now + _RETRY

    def close(self):
        self._worker.shutdown(wait=False, cancel_futures=True)
