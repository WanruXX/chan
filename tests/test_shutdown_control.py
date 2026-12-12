import logging
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from chan.shutdown_control import ShutdownControl, request_shutdown


@pytest.mark.parametrize("argv, action", [
    (["pause", "--new-entries"], "PAUSE_ENTRIES"), (["pause", "--all"], "PAUSE_ALL"),
    (["resume"], "RESUME_ENTRIES"), (["pause-heartbeat"], "PAUSE_HEARTBEAT"),
    (["resume-heartbeat"], "RESUME_HEARTBEAT"),
])
def test_runtime_cli_uses_local_control_without_loading_a_model(monkeypatch, argv, action):
    import main

    sent = []
    monkeypatch.setattr(main, "request_operator_action", lambda path, command: sent.append((path, command)) or 0)
    assert main.main([*argv, "--shutdown-socket", "custom.sock"]) == 0
    assert sent == [(Path("custom.sock"), action)]


@pytest.mark.parametrize("reply,changed,resume", [
    (b"NO\n", False, False), (b"YES\n", True, False), (b"YES\n", False, False),
    (b"SCHEDULE\n", False, False), (b"SCHEDULE\n", False, True),
    (b'UPDATE "model file.pkl"\n', False, False),
    (b"PAUSE_ENTRIES\n", False, False), (b"PAUSE_ALL\n", False, False),
    (b"RESUME_ENTRIES\n", False, False), (b"PAUSE_HEARTBEAT\n", False, False),
    (b"RESUME_HEARTBEAT\n", False, False),
    (b"YES\n", False, None),
])
def test_shutdown_requires_approval_and_verified_flatness(tmp_path, monkeypatch, reply, changed, resume):
    monkeypatch.chdir(tmp_path)
    path = Path("shutdown.sock")
    orders = [{"id": 12, "left": "1.5", "is_reduce_only": False}]
    positions = [{"mode": "dual_long", "size": "2", "entry_price": "100"}]
    api = SimpleNamespace(
        get_open_contract_orders=lambda: orders,
        get_static_cell_positions=lambda: positions,
        get_futures_ticker=lambda: {"mark_price": "105"},
        _get_contract_spec=lambda: {"quanto_multiplier": "0.01"},
    )
    calls = []
    runner = SimpleNamespace(api=api, signals={1: None}, request_shutdown=lambda: calls.append("drain"))
    peer, client = socket.socketpair()
    peers = [peer]

    class Listener:
        def bind(self, path):
            Path(path).touch()

        def listen(self, backlog):
            pass

        def setblocking(self, blocking):
            pass

        def accept(self):
            if not peers:
                raise BlockingIOError
            return peers.pop(0), None

        def close(self):
            peer.close()

    monkeypatch.setattr("chan.shutdown_control._local_socket", Listener)
    control = ShutdownControl(path, logging.getLogger(__name__))
    actions = {
        b"PAUSE_ENTRIES\n": (True, False, True),
        b"PAUSE_ALL\n": (True, True, True),
        b"RESUME_ENTRIES\n": (False, False, True),
        b"PAUSE_HEARTBEAT\n": (True, True, True),
        b"RESUME_HEARTBEAT\n": (True, True, False),
    }
    try:
        with client:
            client.settimeout(2)
            if reply not in actions and resume is not None and not reply.startswith(b"UPDATE "):
                client.sendall(b"PREVIEW\n")
            assert not control.step(runner)
            assert control.paused
            with client.makefile(encoding="utf-8") as lines:
                if reply in actions or resume is None:
                    runner.operator_entries_paused = runner.operator_cancel_pending = True
                    runner.operator_heartbeat_paused = reply != b"PAUSE_HEARTBEAT\n"
                    api.get_open_contract_orders = lambda: pytest.fail("No Gate preview for this request")
                    client.sendall(reply)
                    assert not control.step(runner)
                    assert not calls and not control.paused
                    if resume is None:
                        assert next(lines).startswith("ABORT ")
                    else:
                        assert next(lines).startswith("DONE ")
                        assert (runner.operator_entries_paused, runner.operator_cancel_pending,
                                runner.operator_heartbeat_paused) == actions[reply]
                    return
                queued = []
                if reply.startswith(b"UPDATE "):
                    client.sendall(reply)
                    assert not control.step(runner, queued.append)
                    assert queued == [Path("model file.pkl")]
                    assert next(lines).startswith("DONE Model update queued")
                    assert not calls and not control.paused
                    return
                assert not control.step(runner)
                preview = [next(lines) for _ in range(5)]
                assert "Open entry 12: 1.5 contracts" in preview[1]
                assert "+5.000% (+0.1000 USDT)" in preview[2]
                assert preview[-1] == "CONFIRM 1 1 1\n"
                if changed:
                    orders[0]["left"] = "0.5"
                client.sendall(reply)
                assert not control.step(runner, queued.append)
                if reply == b"NO\n" or changed:
                    assert not calls
                    assert not control.paused
                    assert next(lines).startswith("ABORT ")
                    return

                scheduled = reply == b"SCHEDULE\n"
                assert calls == ([] if scheduled else ["drain"])
                assert next(lines).startswith("DONE Stop scheduled." if scheduled else "WAIT Shutdown approved.")
                if scheduled:
                    assert runner.scheduled_stop and control.paused and not control.approved
                if resume:
                    resume_peer, resume_client = socket.socketpair()
                    peers.append(resume_peer)
                    with resume_client:
                        resume_client.settimeout(2)
                        resume_client.sendall(b"RESUME\n")
                        assert not control.step(runner)
                        assert not control.step(runner)
                        with resume_client.makefile(encoding="utf-8") as messages:
                            assert next(messages).startswith("DONE Scheduled stop cancelled.")
                    assert not runner.scheduled_stop and not control.paused
                    assert runner.signals
                    return
                assert not control.step(runner)
                runner.signals.clear()
                assert not control.step(runner)  # Even without tracked slots, Gate isn't flat.
                if not scheduled:
                    assert next(lines).startswith("WAIT Untracked exposure remains.")
                orders.clear()
                positions.clear()
                monkeypatch.setattr("chan.shutdown_control.time.monotonic", lambda: control._next_check)
                assert control.step(runner)
                if not scheduled:
                    assert next(lines).startswith("DONE ")
    finally:
        control.close()


@pytest.mark.parametrize("answers,expected", [
    (["1", "Y", "N"], b"NO\n"), (["1", "Y", "Y"], b"YES\n"),
    (["2", "Y"], b"SCHEDULE\n"), (["2", "N"], b"NO\n"), (["3"], b"NO\n"),
])
def test_shutdown_cli_requires_yes_at_both_prompts(monkeypatch, answers, expected):
    sent = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def connect(self, path):
            pass

        def makefile(self, **kwargs):
            from io import StringIO

            return StringIO("CONFIRM 1 1 1\n" + ("ABORT Declined\n" if expected == b"NO\n" else "DONE OK\n"))

        def sendall(self, reply):
            sent.append(reply)

    replies = iter(answers)
    monkeypatch.setattr("chan.shutdown_control._local_socket", Client)
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    assert request_shutdown() == (1 if expected == b"NO\n" else 0)
    assert sent == [b"PREVIEW\n", expected]
