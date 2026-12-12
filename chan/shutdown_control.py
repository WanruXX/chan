"""Local operator control for the systemd runner."""

import json
import logging
import os
import socket
import time
from decimal import Decimal
from pathlib import Path

from requests import RequestException


SOCKET_PATH = Path("/run/chan-live-trader/shutdown.sock")
CONFIRM_SECONDS = 120
CHECK_ERRORS = (RequestException, RuntimeError, ValueError, TypeError, KeyError, ArithmeticError)
_OPERATOR_ACTIONS = {
    b"PAUSE_ENTRIES\n": (True, False, None, "New entries paused; existing orders are managed normally."),
    b"PAUSE_ALL\n": (True, True, None, "New entries paused; pending entry cancellation requested."),
    b"RESUME_ENTRIES\n": (False, False, None, "Operator trading pause cleared; automatic safeguards still apply."),
    b"PAUSE_HEARTBEAT\n": (None, None, True, "Heartbeat paused."),
    b"RESUME_HEARTBEAT\n": (None, None, False, "Heartbeat enabled when the runner is healthy."),
}


def _local_socket() -> socket.socket:
    if not hasattr(socket, "AF_UNIX"):
        raise OSError("Shutdown control requires Unix-domain socket support")
    return socket.socket(socket.AF_UNIX)


def _snapshot(api):
    orders = api.get_open_contract_orders()
    if not isinstance(orders, list):
        raise ValueError("Expected a list of open orders")
    pending = tuple(sorted((str(o["id"]), Decimal(str(o["left"])), o["reduce_only"]
                            if "reduce_only" in o else o["is_reduce_only"]) for o in orders))
    positions = tuple(sorted((p["mode"], Decimal(str(p["size"])), Decimal(str(p["entry_price"])))
                             for p in api.get_static_cell_positions() if Decimal(str(p["size"]))))
    if any(side not in {"dual_long", "dual_short"} or basis <= 0 for side, _, basis in positions):
        raise ValueError("Missing or invalid Hedge position cost basis")
    return pending, positions


def _preview(api, snapshot) -> str:
    orders, positions = snapshot
    lines = ["Chan shutdown preview"]
    for order, left, reduce_only in orders:
        lines.append(f"Open {'exit' if reduce_only else 'entry'} {order}: {abs(left)} contracts remaining")
    if positions:
        mark = Decimal(str(api.get_futures_ticker()["mark_price"]))
        multiplier = Decimal(str(api._get_contract_spec()["quanto_multiplier"]))
        if not mark.is_finite() or mark <= 0:
            raise ValueError("Invalid Gate mark price")
        for side, size, basis in positions:
            sign = 1 if side == "dual_long" else -1
            pnl = sign * abs(size) * multiplier * (mark - basis)
            rate = 100 * sign * (mark - basis) / basis
            lines.append(f"{side}: {abs(size)} contracts, average entry {basis}, mark {mark}; "
                         f"estimated gross return {rate:+.3f}% ({pnl:+.4f} USDT)")
        lines.append("Mark-price estimate only; actual market fills, slippage and fees will differ.")
    entries = any(not o[2] for o in orders)
    lines.append(f"CONFIRM {int(bool(orders))} {int(bool(positions) or entries)} {int(entries)}")
    return "\n".join(lines) + "\n"


class ShutdownControl:
    def __init__(self, path: Path, logger: logging.Logger):
        self.path = path
        self.logger = logger
        self.listener = _local_socket()
        try:
            self.listener.bind(str(path))
            try:
                os.chmod(path, 0o600)
                self.listener.listen(1)
                self.listener.setblocking(False)
            except OSError:
                path.unlink()
                raise
        except OSError:
            self.listener.close()
            raise
        self.client: socket.socket | None = None
        self.approved = False
        self.scheduled = False
        self._reply = b""
        self._quoted = None
        self._until = 0.0
        self._next_check = 0.0

    @property
    def paused(self) -> bool:
        return self.client is not None or self.approved or self.scheduled

    def close(self):
        self._disconnect()
        self.listener.close()
        self.path.unlink(missing_ok=True)

    def _disconnect(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def _send(self, text: str):
        if self.client is None:
            return
        try:
            self.client.settimeout(0.5)
            self.client.sendall(text.encode())
            self.client.setblocking(False)
        except OSError as exc:
            self.logger.warning("Shutdown operator connection lost: %s", exc)
            self._disconnect()

    def _check_flat(self, runner) -> bool:
        if runner.signals or time.monotonic() < self._next_check:
            return False
        try:
            orders, positions = _snapshot(runner.api)
            if not orders and not positions:
                message = "Gate confirms no open orders or positions. Chan is exiting."
                self.logger.info("%s", message)
                self._send(f"DONE {message}\n")
                return True
            message = "Untracked exposure remains. Check Gate; Chan is still running with entries paused."
        except CHECK_ERRORS as exc:
            message = f"Cannot verify flatness; Chan is still running with entries paused: {exc}"
        self.logger.warning("%s", message)
        self._send(f"WAIT {message}\n")
        self._next_check = time.monotonic() + 30
        return False

    def step(self, runner, queue_update=None) -> bool:
        if self.approved:
            return self._check_flat(runner)

        if self.client is None:
            try:
                self.client, _ = self.listener.accept()
            except BlockingIOError:
                return self.scheduled and self._check_flat(runner)
            self.client.setblocking(False)
            self._reply = b""
            self._quoted = None
            self._until = time.monotonic() + CONFIRM_SECONDS
            return False

        if time.monotonic() >= self._until:
            self._decline("Confirmation expired.")
            return False
        try:
            chunk = self.client.recv(4096)
        except BlockingIOError:
            return False
        except OSError as exc:
            self._decline(f"Operator connection lost: {exc}")
            return False
        if not chunk:
            self._disconnect()
            return False
        self._reply += chunk
        if len(self._reply) > 16384:
            self._decline("Control request is too large.")
            return False
        if not self._reply.endswith(b"\n"):
            return False
        if self._reply in _OPERATOR_ACTIONS:
            pause, cancel, heartbeat, message = _OPERATOR_ACTIONS[self._reply]
            if pause is not None:
                runner.operator_entries_paused = pause
                runner.operator_cancel_pending = cancel
            if heartbeat is not None:
                runner.operator_heartbeat_paused = heartbeat
            self.logger.info("Operator control: %s", message)
            self._send(f"DONE {message}\n")
            self._disconnect()
            return False
        if self._reply == b"PREVIEW\n":
            if self.scheduled:
                self._send("SCHEDULED A scheduled stop is already active. Use --resume to restore entries.\n")
                self._disconnect()
                return False
            try:
                self._quoted = _snapshot(runner.api)
                self._send(_preview(runner.api, self._quoted))
                self._until = time.monotonic() + CONFIRM_SECONDS
                self._reply = b""
            except CHECK_ERRORS as exc:
                self._decline(f"Could not preview Gate exposure: {exc}")
            return False
        prefix = b"UPDATE "
        if queue_update is not None and self._reply.startswith(prefix):
            try:
                if self.scheduled:
                    raise RuntimeError("Cancel the scheduled stop before updating the model")
                queue_update(Path(json.loads(self._reply[len(prefix):])))
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                self._decline(f"Model update rejected: {exc}")
            else:
                self._send("DONE Model update queued; check the runtime log for activation or failure.\n")
                self._disconnect()
            return False
        if self._reply == b"RESUME\n":
            if not self.scheduled:
                self._decline("No scheduled stop to resume.")
                return False
            self.scheduled = False
            self._next_check = 0.0
            runner.scheduled_stop = False
            self.logger.info("Operator cancelled scheduled stop; new entries enabled")
            self._send("DONE Scheduled stop cancelled. New entries are enabled.\n")
            self._disconnect()
            return False
        if self.scheduled:
            self._send("ABORT A scheduled stop is already active. Use --resume first.\n")
            self._disconnect()
            return False
        if self._quoted is None or self._reply not in (b"YES\n", b"SCHEDULE\n"):
            self._decline("Shutdown not approved.")
            return False
        try:
            if _snapshot(runner.api) != self._quoted:
                self._decline("Orders or positions changed. Run the shutdown command again for a fresh preview.")
                return False
        except CHECK_ERRORS as exc:
            self._decline(f"Could not recheck Gate exposure: {exc}")
            return False

        if self._reply == b"SCHEDULE\n":
            self.scheduled = True
            runner.scheduled_stop = True
            self.logger.info("Scheduled stop approved; cancelling pending entries and managing existing fills")
            self._send("DONE Stop scheduled. New entries are paused. Use --resume before Chan exits.\n")
            self._disconnect()
            return False

        self.approved = True
        runner.request_shutdown()
        self.logger.info("Operator approved clean shutdown; draining tracked slots")
        self._send("WAIT Shutdown approved. Waiting for Gate to confirm flatness.\n")
        return False

    def _decline(self, message: str):
        self.logger.info("Shutdown not started: %s", message)
        self._send(f"ABORT {message} Chan will keep running.\n")
        self._disconnect()


def request_model_update(path: Path, model: Path) -> int:
    return _request_control(path, b"UPDATE " + json.dumps(str(model)).encode() + b"\n", "model update")


def request_operator_action(path: Path, action: str) -> int:
    return _request_control(path, action.encode("ascii") + b"\n", "operator action")


def _request_control(path: Path, payload: bytes, description: str) -> int:
    try:
        with _local_socket() as client:
            client.settimeout(30)
            client.connect(str(path))
            client.sendall(payload)
            with client.makefile(encoding="utf-8") as lines:
                for line in lines:
                    if line.startswith(("DONE ", "ABORT ")):
                        print(line.split(" ", 1)[1].strip())
                        return int(line.startswith("ABORT "))
    except OSError as exc:
        print(f"Could not request {description}: {exc}")
        return 1
    print(f"Chan did not acknowledge the {description}")
    return 1


def request_shutdown(path: Path = SOCKET_PATH, *, resume: bool = False) -> int:
    try:
        with _local_socket() as client:
            if resume:
                client.settimeout(30)
            client.connect(str(path))
            client.sendall(b"RESUME\n" if resume else b"PREVIEW\n")
            with client.makefile(encoding="utf-8") as lines:
                for line in lines:
                    if line.startswith("SCHEDULED "):
                        if not resume:
                            print(line[10:].strip())
                            return 1
                    elif line.startswith("CONFIRM "):
                        if resume:
                            continue
                        _, orders, positions, entries = line.split()
                        choice = input("1) Market close and stop  2) Scheduled stop  3) Cancel: ").strip()
                        if choice == "2":
                            prompt = ("Cancel pending entries and schedule stop? Type Y: " if entries == "1"
                                      else "Pause new entries and schedule stop? Type Y: ")
                            client.sendall(b"SCHEDULE\n" if input(prompt).strip().upper() == "Y" else b"NO\n")
                            continue
                        if choice != "1":
                            client.sendall(b"NO\n")
                            continue
                        cancel = orders == "0" or input("Cancel open orders? Type Y: ").strip().upper() == "Y"
                        close = cancel and (positions == "0" or input(
                            "Market-close positions, including any fills during cancellation? Type Y: "
                        ).strip().upper() == "Y")
                        client.sendall(b"YES\n" if cancel and close else b"NO\n")
                    elif line.startswith("DONE "):
                        print(line[5:].strip())
                        return 0
                    elif line.startswith("ABORT "):
                        print(line[6:].strip())
                        return 1
                    else:
                        print(line.removeprefix("WAIT ").rstrip(), flush=True)
    except (OSError, EOFError, KeyboardInterrupt) as exc:
        print(f"Chan control command interrupted: {exc}. Check service status; the request is not confirmed.")
        return 1
    print("Chan disconnected without confirming a clean shutdown. Check service status and Gate.")
    return 1
