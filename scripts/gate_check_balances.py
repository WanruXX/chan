"""Read current USDT spot and futures balances from production Gate.io."""

import argparse
import sys
from decimal import Decimal

from requests import RequestException, Session

from chan.config.settings import Config
from chan.gate_funding import GateFundingVenue
from chan.gateio_api import GateIoFuturesRestApi


def _show_spot(api):
    spot = GateFundingVenue(api).available_spot()
    print(f"Spot available:         {spot:f} USDT")


def _show_futures(api):
    account = api.get_futures_account()
    if not isinstance(account, dict):
        raise ValueError("Invalid Gate futures account response")
    total, available, unrealised = (Decimal(str(account[key]))
                                   for key in ("total", "available", "unrealised_pnl"))
    if not all(amount.is_finite() for amount in (total, available, unrealised)):
        raise ValueError("Non-finite Gate futures balance")
    print(f"Futures balance:        {total:f} USDT")
    print(f"Futures available:      {available:f} USDT")
    print(f"Futures unrealised P&L: {unrealised:f} USDT")
    print(f"Futures marked equity:  {total + unrealised:f} USDT")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    result = 0
    try:
        with Session() as session:
            session.max_redirects = 0
            api = GateIoFuturesRestApi(Config(gate_host="https://api.gateio.ws"), session=session)
            for name, check in (("Spot", _show_spot), ("Futures", _show_futures)):
                try:
                    check(api)
                except (RequestException, RuntimeError, ValueError, ArithmeticError, KeyError, TypeError) as exc:
                    print(f"{name} balance check failed: {exc}", file=sys.stderr)
                    result = 1
    except (OSError, ValueError) as exc:
        print(f"Could not initialize the Gate client: {exc}", file=sys.stderr)
        return 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
