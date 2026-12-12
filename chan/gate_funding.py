"""Gate wallet transfer adapter for the live funding controller."""

import re
from decimal import Decimal
from time import time

from chan.gateio_api import GateIoFuturesRestApi
from chan.live_milestone import Transfer


def _decimal(value) -> Decimal:
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Invalid Gate funding balance or amount")
    return amount


def futures_is_flat(api: GateIoFuturesRestApi) -> bool:
    root = f"/futures/{api.cfg.gate_settle}"
    orders = api._private_request("GET", f"{root}/orders", params={"status": "open", "limit": 1})
    positions = api._private_request("GET", f"{root}/positions", params={"holding": "true", "limit": 1})
    if not isinstance(orders, list) or not isinstance(positions, list):
        raise ValueError("Cannot verify Gate futures account flatness")
    return not orders and not positions


class GateFundingVenue:
    def __init__(self, api: GateIoFuturesRestApi):
        if api.cfg.gate_host != "https://api.gateio.ws" or api.cfg.gate_settle != "usdt":
            raise ValueError("Wallet funding requires the Gate production USDT account")
        self.api = api

    def available_spot(self) -> Decimal:
        rows = self.api._private_request("GET", "/spot/accounts", params={"currency": "USDT"})
        if not isinstance(rows, list) or len(rows) > 1:
            raise ValueError("Expected the Gate USDT spot balance")
        if not rows:
            return Decimal(0)
        if rows[0]["currency"] != "USDT":
            raise ValueError("Gate returned the wrong spot currency")
        return _decimal(rows[0]["available"])

    def liquidations_since(self, since: int) -> list[tuple[int, str]]:
        limit, until = 100, int(time())
        events: dict[str, int] = {}
        for offset in range(0, 1000, limit):
            rows = self.api._private_request(
                "GET", "/futures/usdt/liquidates",
                params={"contract": self.api.cfg.gate_contract, "from": since, "to": until,
                        "limit": limit, "offset": offset},
            )
            if not isinstance(rows, list) or len(rows) > limit:
                raise ValueError("Invalid Gate liquidation history response")
            for row in rows:
                timestamp, order_id = row["time"], str(row["order_id"])
                if (row["contract"] != self.api.cfg.gate_contract or type(timestamp) is not int
                        or not since <= timestamp <= until or not re.fullmatch(r"[1-9][0-9]*", order_id)
                        or order_id in events):
                    raise ValueError("Invalid or repeated Gate liquidation record")
                events[order_id] = timestamp
            if len(rows) < limit:
                return [(timestamp, order_id) for order_id, timestamp in events.items()]
        raise ValueError("Cannot verify complete Gate liquidation history")

    def flat_equity(self) -> Decimal | None:
        if not futures_is_flat(self.api):
            return None
        return self.futures_balance()

    def futures_balance(self) -> Decimal:
        return self._futures_total(self.api.get_futures_account())

    @staticmethod
    def _futures_total(account) -> Decimal:
        total = Decimal(str(account["total"]))
        if not total.is_finite():
            raise ValueError("Invalid Gate futures balance")
        return total

    def exposure_matches(self, orders: dict[str, Decimal], positions: dict[str, Decimal]) -> bool:
        root = "/futures/usdt"

        def pages(endpoint, **filters):
            limit, offset = 100, 0
            while True:
                page = self.api._private_request(
                    "GET", f"{root}/{endpoint}", params={**filters, "limit": limit, "offset": offset},
                )
                if not isinstance(page, list):
                    raise ValueError(f"Invalid Gate {endpoint} reconciliation response")
                yield from page
                if len(page) < limit:
                    return
                offset += len(page)

        current_orders = {}
        for row in pages("orders", status="open"):
            order_id = str(row["id"])
            if row["contract"] != self.api.cfg.gate_contract or order_id in current_orders:
                return False
            current_orders[order_id] = abs(Decimal(str(row["left"])))
        current_positions = {}
        for row in pages("positions", holding="true"):
            size = Decimal(str(row["size"]))
            if not size:
                continue
            mode = row["mode"]
            if (row["contract"] != self.api.cfg.gate_contract or mode in current_positions
                    or not ((mode == "dual_long" and size > 0) or (mode == "dual_short" and size < 0))):
                return False
            current_positions[mode] = abs(size)
        if current_orders != orders or current_positions != positions:
            return False
        account = self.api.get_futures_account()
        marked = Decimal(str(account["total"])) + Decimal(str(account["unrealised_pnl"]))
        return marked.is_finite() and marked > 0

    @staticmethod
    def _direction(transfer: Transfer) -> tuple[str, str]:
        return ("futures", "spot") if transfer.to_pool > 0 else ("spot", "futures")

    def check_transfer(self, transfer: Transfer) -> Decimal:
        source, _ = self._direction(transfer)
        ordered_amount = abs(transfer.to_pool)
        if not ordered_amount or transfer.tx_id is not None:
            raise ValueError("Expected an unsent, nonzero transfer")
        if transfer.with_exposure:
            account = self.api.get_futures_account()
            futures = self._futures_total(account)
            available = _decimal(account["available"]) if source == "futures" else transfer.spot_before
        else:
            futures = self.flat_equity()
            if futures is None or futures != transfer.futures_before:
                raise RuntimeError("Gate futures balance or exposure changed before funding submission")
            available = transfer.spot_before
        if available is not None and available < ordered_amount:
            raise RuntimeError(f"Gate {source} has insufficient available USDT for the full transfer")
        return futures

    def submit_transfer(self, transfer: Transfer) -> str | None:
        source, destination = self._direction(transfer)
        response = self.api._private_request(
            "POST", "/wallet/transfers",
            json_body={"currency": "USDT", "from": source, "to": destination, "settle": "usdt",
                       "amount": format(abs(transfer.to_pool), "f"), "client_order_id": transfer.id},
        )
        tx_id = str(response.get("tx_id")) if isinstance(response, dict) else ""
        return tx_id if re.fullmatch(r"[0-9]+", tx_id) else None
