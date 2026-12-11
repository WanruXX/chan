"""Operator-run Gate USDT transfer smoke test; dry-run unless explicitly submitted."""

import argparse
import re
import sys
from decimal import Decimal

from requests import RequestException

from chan.config.settings import Config
from chan.gateio_api import GateIoFuturesRestApi


_WALLET_HOST = "https://api.gateio.ws"
_DIRECTIONS = {"spot-to-futures": ("spot", "futures"), "futures-to-spot": ("futures", "spot")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=_DIRECTIONS, required=True)
    parser.add_argument("--amount", type=Decimal, required=True)
    parser.add_argument("--id", required=True, help="Unique Gate client order ID (keep it for status checks)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="Send one real transfer on Gate")
    mode.add_argument("--status", action="store_true", help="Only check the given ID; never submit")
    parser.add_argument("--tx-id", help="Gate transaction ID to use with --status")
    args = parser.parse_args(argv)
    if not args.amount.is_finite() or args.amount <= 0:
        parser.error("--amount must be positive and finite")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.id):
        parser.error("--id must be 1-64 letters, digits, hyphens or underscores")
    if args.tx_id is not None and (not args.status or not re.fullmatch(r"[0-9]+", args.tx_id)):
        parser.error("--tx-id must be a numeric Gate transaction ID and requires --status")
    source, destination = _DIRECTIONS[args.direction]
    amount = format(args.amount, "f")
    print(f"{amount} USDT: {source} -> {destination}; client ID: {args.id}", flush=True)
    if not (args.submit or args.status):
        print("Preview only; no request sent.")
        return 0
    api = GateIoFuturesRestApi(Config(gate_host=_WALLET_HOST))
    tx_id = args.tx_id
    try:
        if args.submit:
            submitted = api._private_request(
                "POST", "/wallet/transfers",
                json_body={"currency": "USDT", "from": source, "to": destination,
                           "amount": amount, "settle": "usdt", "client_order_id": args.id},
            )
            candidate = str(submitted.get("tx_id")) if isinstance(submitted, dict) else ""
            if re.fullmatch(r"[0-9]+", candidate):
                tx_id = candidate
                print(f"Gate returned transaction ID {tx_id}; checking status.", flush=True)
        params = {"tx_id": tx_id} if tx_id else {"client_order_id": args.id}
        status = api._private_request("GET", "/wallet/order_status", params=params)
        if not isinstance(status, dict):
            raise ValueError("Malformed Gate transfer status")
        if str(status.get("status", "")).lower() != "success":
            raise ValueError("Gate has not confirmed a successful transfer")
        if (not status.get("tx_id") or (tx_id and str(status["tx_id"]) != tx_id)
                or status.get("currency") != "USDT"
                or status.get("from_account") != source or status.get("to_account") != destination
                or status.get("settle") != "usdt" or Decimal(str(status.get("amount"))) != args.amount):
            raise ValueError("Gate transfer confirmation does not match the requested transfer")
        print(f"Gate confirmed transfer transaction {status['tx_id']}")
        return 0
    except (RequestException, RuntimeError, ValueError, ArithmeticError) as exc:
        lookup = f" with --tx-id {tx_id}" if tx_id else " and the same ID"
        print(f"{exc}. Verify in Gate history or rerun with --status{lookup}; do not submit again.",
              file=sys.stderr)
        return 1
    finally:
        api.session.close()


if __name__ == "__main__":
    raise SystemExit(main())
