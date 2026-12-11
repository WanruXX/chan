import logging
from concurrent.futures import Future

import requests

from chan.heartbeat import Heartbeat


_URL = "https://hc-ping.com/00000000-0000-0000-0000-000000000001"


def test_heartbeat_waits_for_readiness_retries_and_uses_hourly_cadence(monkeypatch, caplog):
    heartbeat = Heartbeat(_URL, logging.getLogger(__name__))
    calls = []

    def submit(send, url):
        assert url == _URL
        result = Future()
        calls.append(result)
        return result

    monkeypatch.setattr(heartbeat._worker, "submit", submit)
    try:
        heartbeat.step(0, ready=False)
        assert not calls
        heartbeat.step(1, ready=True)
        heartbeat.step(60, ready=True)
        assert len(calls) == 1
        calls[0].set_exception(requests.Timeout(f"Do not log {_URL}"))
        heartbeat.step(60, ready=True)
        assert len(calls) == 1
        heartbeat.step(61, ready=True)
        assert len(calls) == 2
        calls[1].set_result(200)
        heartbeat.step(3660, ready=True)
        heartbeat.step(3661, ready=False)
        assert len(calls) == 2
        heartbeat.step(3662, ready=True)
        assert len(calls) == 3
    finally:
        heartbeat.close()
    assert "Timeout" in caplog.text
    assert _URL not in caplog.text
