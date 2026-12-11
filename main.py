"""Run the Chan static-cell policy on Gate.io futures."""

import argparse
import os
import sys
from pathlib import Path

from chan.config.settings import Config
from chan.config.runtime import configured_model
from chan.shutdown_control import SOCKET_PATH, request_model_update, request_shutdown
from chan.static_cell_demo import run_static_cell


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["update"]:
        update = argparse.ArgumentParser(prog="chan-live-trader update")
        update.add_argument("--model-path", required=True, type=Path)
        update.add_argument("--shutdown-socket", default=SOCKET_PATH, type=Path)
        args = update.parse_args(argv[1:])
        if not args.model_path.is_file():
            update.error("Model path must be an existing file")
        return request_model_update(args.shutdown_socket, args.model_path.resolve())
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--static-cell-demo", action="store_true", help="Run on Gate.io testnet")
    mode.add_argument("--static-cell-live", action="store_true", help="Trade real funds on Gate.io")
    mode.add_argument("--shutdown", action="store_true", help="Request a clean shutdown of the systemd runner")
    mode.add_argument("--resume", action="store_true", help="Cancel a scheduled stop and resume new entries")
    parser.add_argument("--shutdown-socket", type=Path, help="Local socket for the running service's shutdown control")
    parser.add_argument("--model", type=Path,
                        help="Trusted static-cell policy pickle")
    args = parser.parse_args(argv)
    if args.shutdown or args.resume:
        return request_shutdown(args.shutdown_socket or SOCKET_PATH, resume=args.resume)
    try:
        saved_model = configured_model()
        model = ((saved_model or args.model) if args.shutdown_socket else (args.model or saved_model))
        model = model or Path(Config().model_pickle_path)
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
