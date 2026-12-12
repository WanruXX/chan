"""Run the Chan static-cell policy on Gate.io futures."""

import argparse
import os
import sys
from pathlib import Path

from chan.config.runtime import configured_model
from chan.gateio_api import _load_dotenv_if_present
from chan.shutdown_control import SOCKET_PATH, request_model_update, request_operator_action, request_shutdown
from chan.static_cell_demo import run_static_cell


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    actions = {
        "pause": "PAUSE_ENTRIES",
        "resume": "RESUME_ENTRIES",
        "pause-heartbeat": "PAUSE_HEARTBEAT",
        "resume-heartbeat": "RESUME_HEARTBEAT",
    }
    if argv and argv[0] in actions:
        command = argv[0]
        control = argparse.ArgumentParser(prog=f"chan-live-trader {command}")
        control.add_argument("--shutdown-socket", default=SOCKET_PATH, type=Path)
        if command == "pause":
            mode = control.add_mutually_exclusive_group(required=True)
            mode.add_argument("--new-entries", action="store_true", help="Pause new entries only")
            mode.add_argument("--all", action="store_true", help="Pause new entries and cancel pending entries")
        args = control.parse_args(argv[1:])
        action = "PAUSE_ALL" if command == "pause" and args.all else actions[command]
        return request_operator_action(args.shutdown_socket, action)
    if argv[:1] == ["update"]:
        update = argparse.ArgumentParser(prog="chan-live-trader update")
        update.add_argument("--model-path", required=True, type=Path)
        update.add_argument("--shutdown-socket", default=SOCKET_PATH, type=Path)
        args = update.parse_args(argv[1:])
        if not args.model_path.is_file():
            update.error("Model path must be an existing file")
        return request_model_update(args.shutdown_socket, args.model_path.resolve())
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Runtime commands: update, pause, resume, pause-heartbeat, resume-heartbeat.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--static-cell-demo", action="store_true", help="Run on Gate.io testnet")
    mode.add_argument("--static-cell-live", action="store_true", help="Supervised Gate.io production (requires opt-in)")
    mode.add_argument("--shutdown", action="store_true", help="Request a clean shutdown of the systemd runner")
    mode.add_argument("--resume", action="store_true", help="Cancel a scheduled stop and resume new entries")
    parser.add_argument("--shutdown-socket", type=Path, help="Local socket for the running service's shutdown control")
    args = parser.parse_args(argv)
    if args.shutdown or args.resume:
        return request_shutdown(args.shutdown_socket or SOCKET_PATH, resume=args.resume)
    try:
        model = configured_model()
        if not model.is_file():
            raise ValueError(f"Configured model is not a file: {model}")
        _load_dotenv_if_present()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.static_cell_demo or args.static_cell_live:
        live = args.static_cell_live
    else:
        env = os.environ.get("CHAN_GATE_ENV", "live").strip().lower() or "live"
        if env not in {"live", "demo", "testnet"}:
            parser.error("Unsupported CHAN_GATE_ENV. Use 'live' or 'demo'.")
        live = env == "live"
    if args.shutdown_socket:
        return run_static_cell(model, live=live, shutdown_socket=args.shutdown_socket)
    return run_static_cell(model, live=live)


if __name__ == "__main__":
    raise SystemExit(main())
