"""Run the Chan static-cell policy on Gate.io futures."""

import argparse
import os
from pathlib import Path

from chan.config.settings import Config
from chan.shutdown_control import SOCKET_PATH, request_shutdown
from chan.static_cell_demo import run_static_cell


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--static-cell-demo", action="store_true", help="Run on Gate.io testnet")
    mode.add_argument("--static-cell-live", action="store_true", help="Trade real funds on Gate.io")
    mode.add_argument("--shutdown", action="store_true", help="Request a clean shutdown of the systemd runner")
    mode.add_argument("--resume", action="store_true", help="Cancel a scheduled stop and resume new entries")
    parser.add_argument("--shutdown-socket", type=Path, help="Local socket for the running service's shutdown control")
    parser.add_argument("--model", default=Path(Config().model_pickle_path), type=Path,
                        help="Trusted static-cell policy pickle")
    args = parser.parse_args(argv)
    if args.shutdown or args.resume:
        return request_shutdown(args.shutdown_socket or SOCKET_PATH, resume=args.resume)
    if args.static_cell_demo or args.static_cell_live:
        live = args.static_cell_live
    else:
        env = os.environ.get("CHAN_GATE_ENV", "live").strip().lower() or "live"
        if env not in {"live", "demo", "testnet"}:
            parser.error("Unsupported CHAN_GATE_ENV. Use 'live' or 'demo'.")
        live = env == "live"
    if args.shutdown_socket:
        return run_static_cell(args.model, live=live, shutdown_socket=args.shutdown_socket)
    return run_static_cell(args.model, live=live)


if __name__ == "__main__":
    raise SystemExit(main())
