"""Gate.io REST adapter used by the live trading executor."""

import hashlib
import hmac
import json
import os
import re
import time
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import requests

from chan.config.settings import Config


def _load_dotenv_if_present(path=None):
    env_path = Path(path) if path is not None else Path.cwd() / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class GateIoFuturesRestApi:
    def __init__(self, cfg: Config, logger=None, session=None, api_key=None, api_secret=None, *,
                 decimal_sizes: bool = False):
        self.cfg = cfg
        self.logger = logger
        self.session = session or requests.Session()
        _load_dotenv_if_present()
        self.api_key = api_key or os.environ.get(cfg.gate_api_key_env)
        self.api_secret = api_secret or os.environ.get(cfg.gate_api_secret_env)
        self._contract_spec = None
        self.headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        self._size_headers = {"X-Gate-Size-Decimal": "1"} if decimal_sizes else {}

    def get_kline_data(self, limit=None, *, start=None, end=None, interval=None):
        url = f"{self.cfg.gate_host}{self.cfg.gate_prefix}/futures/{self.cfg.gate_settle}/candlesticks"
        params = {
            "contract": self.cfg.gate_contract,
            "interval": self.cfg.gate_kline_interval if interval is None else interval,
        }
        if start is None and end is None:
            params["limit"] = limit or self.cfg.gate_kline_limit
        elif start is not None and end is not None and limit is None:
            params.update({"from": start, "to": end})
        else:
            raise ValueError("Supply a candle limit or both range endpoints")
        response = self.session.get(url, params=params, headers=self.headers, timeout=10)
        response.raise_for_status()
        klines = response.json()
        if not isinstance(klines, list):
            raise ValueError(f"Unexpected Gate.io kline response: {klines!r}")
        return sorted((self._normalize_kline(entry) for entry in klines), key=lambda entry: entry["t"])

    def get_futures_account(self):
        return self._private_request("GET", f"/futures/{self.cfg.gate_settle}/accounts")

    def get_futures_order(self, order_id):
        return self._private_request("GET", f"/futures/{self.cfg.gate_settle}/orders/{order_id}")

    def cancel_futures_order(self, order_id):
        return self._private_request("DELETE", f"/futures/{self.cfg.gate_settle}/orders/{order_id}")

    def get_open_contract_orders(self):
        return self._private_request("GET", f"/futures/{self.cfg.gate_settle}/orders",
                                     params={"contract": self.cfg.gate_contract, "status": "open"})

    def get_contract_order_trades(self, order_id):
        return self._private_request("GET", f"/futures/{self.cfg.gate_settle}/my_trades",
                                     params={"contract": self.cfg.gate_contract, "order": order_id, "limit": 1000})

    def submit_static_cell_order(self, size, price, text, *, reduce_only=False):
        if size == 0:
            raise ValueError("Static-cell orders must specify a nonzero slot quantity")
        # In Hedge mode a signed reduce-only order targets the opposite position leg.
        return self._private_request(
            "POST", f"/futures/{self.cfg.gate_settle}/orders",
            json_body={"contract": self.cfg.gate_contract, "size": format(Decimal(str(size)), "f"),
                       "price": self._format_decimal(price), "text": text,
                       "tif": "ioc" if price == 0 else "poc", "reduce_only": reduce_only},
        )

    def get_static_cell_positions(self) -> list[dict]:
        positions = []
        limit = 100
        offset = 0
        while True:
            page = self._private_request(
                "GET", f"/futures/{self.cfg.gate_settle}/positions",
                params={"holding": "true", "limit": limit, "offset": offset},
            )
            if not isinstance(page, list) or not all(
                isinstance(row, dict) and isinstance(row.get("contract"), str) and row["contract"]
                for row in page
            ):
                raise ValueError("Expected a Gate.io positions list with a contract on each row")
            positions.extend(row for row in page if row["contract"] == self.cfg.gate_contract)
            if len(page) < limit:
                return positions
            offset += len(page)

    def set_static_cell_leverage(self):
        leverage = str(self.cfg.gate_leverage)
        params = ({"leverage": "0", "cross_leverage_limit": leverage}
                  if self.cfg.gate_pos_margin_mode == "cross" else {"leverage": leverage})
        return self._private_request(
            "POST", f"/futures/{self.cfg.gate_settle}/dual_comp/positions/{self.cfg.gate_contract}/leverage",
            params=params,
        )

    def get_futures_ticker(self):
        url = f"{self.cfg.gate_host}{self.cfg.gate_prefix}/futures/{self.cfg.gate_settle}/tickers"
        response = self.session.get(url, params={"contract": self.cfg.gate_contract}, headers=self.headers, timeout=10)
        response.raise_for_status()
        payload = response.json()
        ticker = payload[0] if isinstance(payload, list) and payload else payload
        if not isinstance(ticker, dict):
            raise ValueError(f"Unexpected Gate.io ticker response: {payload!r}")
        return ticker

    def _private_request(self, method, path, params=None, json_body=None):
        if not self.api_key or not self.api_secret:
            raise RuntimeError(
                f"Gate.io credentials are required. Set {self.cfg.gate_api_key_env} and {self.cfg.gate_api_secret_env}."
            )
        method = method.upper()
        query_param = urlencode(params or {})
        body = "" if json_body is None else json.dumps(json_body, separators=(",", ":"))
        request_path = self.cfg.gate_prefix + path
        headers = {**self.headers, **self._size_headers}
        headers.update(self._gen_sign(method, request_path, query_param, body))
        wallet_request = path.startswith("/wallet/")
        response = self.session.request(
            method,
            self.cfg.gate_host + request_path,
            params=params,
            data=body if body else None,
            headers=headers,
            timeout=10,
            **({"allow_redirects": False} if wallet_request else {}),
        )
        if wallet_request and 300 <= response.status_code < 400:
            raise requests.HTTPError("Unexpected redirect for a signed Gate wallet request", response=response)
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            try:
                payload = response.json()
            except requests.exceptions.JSONDecodeError:
                payload = None
            label = payload.get("label") if isinstance(payload, dict) else None
            if isinstance(label, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,79}", label):
                raise requests.HTTPError(f"{exc} (Gate.io label: {label})", response=response) from None
            raise
        if not response.content:
            return None
        return response.json()

    def _gen_sign(self, method, request_path, query_param="", body=""):
        if self.api_key is None or self.api_secret is None:
            raise RuntimeError("Gate.io credentials are required before signing a private request.")
        api_key = self.api_key
        api_secret = self.api_secret
        body_hash = hashlib.sha512(body.encode("utf-8")).hexdigest()
        timestamp = str(time.time())
        sign_string = "\n".join([method, request_path, query_param, body_hash, timestamp])
        signature = hmac.new(
            api_secret.encode("utf-8"),
            sign_string.encode("utf-8"),
            hashlib.sha512,
        ).hexdigest()
        return {"KEY": api_key, "Timestamp": timestamp, "SIGN": signature}

    def _get_mark_price(self):
        ticker = self.get_futures_ticker()
        price = ticker.get("mark_price") or ticker.get("last") or ticker.get("index_price")
        if price is None:
            raise ValueError(f"Gate.io ticker response does not contain a usable price: {ticker!r}")
        return Decimal(str(price))

    def _get_contract_spec(self):
        if self._contract_spec is not None:
            return self._contract_spec
        url = f"{self.cfg.gate_host}{self.cfg.gate_prefix}/futures/{self.cfg.gate_settle}/contracts/{self.cfg.gate_contract}"
        response = self.session.get(url, headers={**self.headers, **self._size_headers}, timeout=10)
        response.raise_for_status()
        spec = response.json()
        if not isinstance(spec, dict):
            raise ValueError(f"Unexpected Gate.io contract response: {spec!r}")
        self._contract_spec = spec
        return spec

    def _format_decimal(self, value):
        return format(Decimal(str(value)).normalize(), "f")

    def _normalize_kline(self, entry):
        if isinstance(entry, dict):
            return {
                "t": int(entry["t"]),
                "v": entry["v"],
                "c": entry["c"],
                "h": entry["h"],
                "l": entry["l"],
                "o": entry.get("o", entry["c"]),
            }
        if isinstance(entry, (list, tuple)) and len(entry) >= 6:
            return {
                "t": int(entry[0]),
                "v": entry[1],
                "c": entry[2],
                "h": entry[3],
                "l": entry[4],
                "o": entry[5],
            }
        raise ValueError(f"Unsupported Gate.io kline entry: {entry!r}")

