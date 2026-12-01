import json
import logging
from decimal import Decimal
from types import SimpleNamespace

import torch
import pytest

from chan import static_cell_demo
from chan.static_cell_demo import DEMO_HOST, LIVE_HOST, StaticCellExecutor, _load_history


@pytest.mark.parametrize(("live", "host", "key", "secret"), [
    (False, DEMO_HOST, "GATE_DEMO_API_KEY", "GATE_DEMO_API_SECRET"),
    (True, LIVE_HOST, "GATE_API_KEY", "GATE_API_SECRET"),
])
@pytest.mark.parametrize("long_size,short_size", [("1", "0"), ("0", "-1")])
def test_static_cell_startup_selects_credentials_and_refuses_existing_positions(
    monkeypatch, tmp_path, live, host, key, secret, long_size, short_size,
):
    class Gate:
        def __init__(self, cfg, *, logger):
            assert (cfg.gate_host, cfg.gate_api_key_env, cfg.gate_api_secret_env) == (host, key, secret)
            self.cfg = cfg

        def get_futures_account(self):
            return {"position_mode": "dual"}

        def get_open_contract_orders(self):
            return []

        def get_static_cell_positions(self):
            return [{"mode": "dual_long", "size": long_size}, {"mode": "dual_short", "size": short_size}]

    model_path = tmp_path / "policy.pkl"
    loaded = []
    monkeypatch.setattr(static_cell_demo, "GateIoFuturesRestApi", Gate)
    monkeypatch.setattr(static_cell_demo, "setup_runtime_logger", lambda cfg, name: logging.getLogger(name))
    monkeypatch.setattr(static_cell_demo, "load_static_cell_model", loaded.append)
    with pytest.raises(RuntimeError, match="Start with no open ETH_USDT"):
        static_cell_demo.run_static_cell(model_path, live=live)
    assert loaded == [model_path]


@pytest.mark.parametrize("direction", [1, -1])
def test_demo_quotes_real_partial_fill_and_closes_only_remainder_at_t3(tmp_path, caplog, direction):
    class Policy:
        def policy_update_t1(self, plan, close, filled):
            side = 1 if plan["is_long"][0] else -1
            assert close[filled].tolist() == [99 if side == direction else 95]
            return {"post_exit": filled, "exit_price": close + 2 * side}

    class Gate:
        cfg = SimpleNamespace(gate_host=DEMO_HOST, gate_leverage=1,
                              gate_account_balance_field="total", gate_max_open_positions=7)

        def __init__(self):
            self.orders = {}
            self.submitted = []
            self.balance_checks = 0

        def _get_contract_spec(self):
            return dict(order_price_round="0.5", order_size_min="1",
                        order_size_max="100", quanto_multiplier="1")

        def get_futures_account(self):
            self.balance_checks += 1
            return dict(total="980", available="980", position_mode="dual")

        def submit_static_cell_order(self, size, price, text, *, reduce_only):
            self.submitted.append((size, price, reduce_only))
            order_id = len(self.submitted)
            order = dict(id=order_id, status="open", left=abs(size), size=size)
            if price == 0:
                # First IOC fills one contract. The next one closes the rest.
                order.update(status="finished", left=abs(size) - 1, fill_price="95", finish_time=241)
            self.orders[order_id] = order
            return order.copy()

        def get_futures_order(self, order_id):
            return self.orders[order_id].copy()

        def get_contract_order_trades(self, order_id):
            if order_id == 1:
                return [dict(id="trade-1", size=3 * direction, create_time_ms="121300", create_time=121, price="98")]
            assert order_id == 3
            return [dict(id="trade-2", size=-2 * direction, create_time=181, price="98")]

        def cancel_futures_order(self, order_id):
            order = self.orders[order_id]
            order["status"] = "finished"
            if order_id == 2:
                order["left"] -= 1  # Maker fills one contract while cancellation is pending.
                order.update(fill_price=str(99 + 2 * direction), finish_time=240)
            return order.copy()

    gate = Gate()
    archive = tmp_path / "demo_finished_orders.jsonl"
    caplog.set_level(logging.INFO)
    executor = StaticCellExecutor(gate, Policy(), logging.getLogger(__name__), archive)
    plan = {
        "is_long": torch.tensor([direction > 0]),
        "active": torch.tensor([[True, False, False, False]]),
        "entry_price": torch.tensor([[98., 0, 0, 0]]),
        "margin": torch.tensor([[0.5, 0, 0, 0]]),
    }
    executor.enter(60, plan)
    assert gate.submitted == [(5 * direction, 98, False)]
    gate.orders[1]["left"] = 2
    executor.poll()
    assert len(gate.submitted) == 1
    executor.on_bar(120, 99, crossed=True)
    assert gate.orders[1]["status"] == "finished"
    assert gate.submitted[-1] == (-3 * direction, 99 + 2 * direction, True)

    # A new opposite entry fills while the original leg still has a resting exit.
    executor.enter(120, {**plan, "is_long": torch.tensor([direction < 0]),
                         "margin": torch.tensor([[0.375, 0, 0, 0]])})
    assert gate.submitted[-1] == (-3 * direction, 98, False)
    gate.orders[3]["left"] = 1
    executor.poll()
    assert gate.orders[2]["status"] == "open"

    executor.on_bar(180, 95, crossed=True)
    assert gate.orders[2]["status"] == "finished"
    assert gate.submitted[-2:] == [(-2 * direction, 0, True), (2 * direction, 95 - 2 * direction, True)]
    executor.poll()
    assert gate.submitted[-1] == (-1 * direction, 0, True)
    assert list(executor.signals) == [120]
    assert gate.orders[5]["status"] == "open"  # The opposite leg's exit was not cancelled.
    executor.poll()
    record, = map(json.loads, archive.read_text().splitlines())
    assert record["entry"]["id"] == 1
    assert record["entry_trades"][0]["price"] == "98"
    assert [item["reason"] for item in record["exits"]] == ["take_profit", "t3", "t3"]
    assert record["account_balance"] == "980"
    assert gate.balance_checks == 3
    for event in ("entry_posted", "entry_filled", "entry_cancelled", "take_profit_posted",
                  "exit_filled reason=take_profit", "exit_filled reason=t3", "position_closed"):
        assert event in caplog.text
    expected_price = 99 + 2 * direction
    expected_return = Decimal(direction * (expected_price - 98)) / 98
    assert f"price={expected_price} gross_price_return={expected_return}" in caplog.text


def test_demo_bootstrap_pages_completed_candles():
    class Gate:
        def __init__(self):
            self.requests = []

        def get_kline_data(self, *, start, end):
            self.requests.append((start, end))
            return [{"t": t} for t in range(start, end + 2, 60)]

    gate = Gate()
    candles = _load_history(gate, 60, 60 + 4320 * 60)
    assert len(gate.requests) == 5
    assert [bar["t"] for bar in candles] == list(range(60, 60 + 4320 * 60, 60))


def test_demo_caps_combined_margin_not_slot_count():
    class Gate:
        cfg = SimpleNamespace(gate_host=DEMO_HOST, gate_leverage=1,
                              gate_account_balance_field="total", gate_max_open_positions=7)

        def __init__(self):
            self.orders = []

        def _get_contract_spec(self):
            return dict(order_price_round="0.5", order_size_min="1",
                        order_size_max="100", quanto_multiplier="1")

        def get_futures_account(self):
            return dict(total="1000", available="1000", in_dual_mode=True)

        def submit_static_cell_order(self, size, price, text, *, reduce_only):
            order = dict(id=len(self.orders) + 1, status="open", left=abs(size), size=size)
            self.orders.append(order)
            return order

        def get_futures_order(self, order_id):
            return self.orders[order_id - 1]

        def get_contract_order_trades(self, order_id):
            if order_id == 1:
                return [dict(id="trade-1", size=4, create_time=121)]
            return []

    def plan(*margins, long=True):
        return {
            "is_long": torch.tensor([long]),
            "active": torch.tensor([[True] * len(margins) + [False] * (4 - len(margins))]),
            "entry_price": torch.full((1, 4), 10.),
            "margin": torch.tensor([list(margins) + [0.] * (4 - len(margins))]),
        }

    gate = Gate()
    executor = StaticCellExecutor(gate, None, logging.getLogger(__name__))
    executor.enter(60, plan(*([0.0625] * 4)))
    executor.enter(120, plan(*([0.0625] * 4)))
    assert [order["size"] for order in gate.orders] == [6] * 8
    gate.orders[0]["left"] = 2  # Four fills, two contracts still waiting.
    gate.orders[1]["left"] = 0  # Fills confirmed before trade timestamps arrive.
    gate.orders[1]["status"] = "finished"
    executor.poll()
    executor.enter(180, plan(0.225, 0.015625, long=False))
    assert [order["size"] for order in gate.orders] == [6] * 8 + [-22]  # 700 of 1,000

    gate.orders[0]["status"] = "finished"  # Cancels the two waiting contracts only.
    executor.poll()
    executor.enter(240, plan(0.03125, 0.0234375))
    assert [order["size"] for order in gate.orders] == [6] * 8 + [-22, 2]


@pytest.mark.parametrize("mode", ["single", "split", "dual_plus"])
def test_static_cell_rejects_nonstandard_hedge_modes(mode):
    with pytest.raises(RuntimeError, match="requires standard Hedge mode"):
        static_cell_demo._require_hedge_mode({"position_mode": mode, "in_dual_mode": True})


def test_gate_static_cell_hedge_requests(monkeypatch):
    from chan.config.settings import Config
    from chan.gateio_api import GateIoFuturesRestApi

    api = GateIoFuturesRestApi(Config(), api_key="unused", api_secret="unused")
    requests = []

    def request(method, path, **kwargs):
        requests.append((method, path, kwargs))
        return []

    monkeypatch.setattr(api, "_private_request", request)
    assert api.get_static_cell_positions() == []
    api.set_static_cell_leverage()
    api.submit_static_cell_order(2, 0, "t-short-exit", reduce_only=True)
    assert requests == [
        ("GET", "/futures/usdt/positions", {"params": {"holding": "true", "limit": 100, "offset": 0}}),
        ("POST", "/futures/usdt/dual_comp/positions/ETH_USDT/leverage",
         {"params": {"leverage": "0", "cross_leverage_limit": "50"}}),
        ("POST", "/futures/usdt/orders", {"json_body": {
            "contract": "ETH_USDT", "size": "2", "price": "0", "text": "t-short-exit",
            "tif": "ioc", "reduce_only": True,
        }}),
    ]


def test_static_cell_position_lookup_keeps_both_legs_across_pages(monkeypatch):
    from chan.config.settings import Config
    from chan.gateio_api import GateIoFuturesRestApi

    api = GateIoFuturesRestApi(Config(), api_key="unused", api_secret="unused")
    long = {"contract": "ETH_USDT", "mode": "dual_long", "size": "1"}
    short = {"contract": "ETH_USDT", "mode": "dual_short", "size": "-1"}
    pages = {
        0: [{"contract": f"OTHER{i}_USDT", "size": "1"} for i in range(99)] + [long],
        100: [short],
    }

    def request(method, path, *, params):
        return pages[params["offset"]]

    monkeypatch.setattr(api, "_private_request", request)
    assert api.get_static_cell_positions() == [long, short]


def test_static_cell_position_lookup_surfaces_gate_error_without_treating_it_as_flat(monkeypatch):
    import requests

    from chan.config.settings import Config
    from chan.gateio_api import GateIoFuturesRestApi

    api = GateIoFuturesRestApi(Config(), api_key="unused", api_secret="unused")
    response = requests.Response()
    response.status_code = 400
    response.url = "https://api.gateio.ws/api/v4/futures/usdt/positions"
    response.reason = "Bad Request"
    response._content = b'{"label":"INVALID_PARAM","message":"diagnostic details"}'
    monkeypatch.setattr(api.session, "request", lambda *args, **kwargs: response)

    with pytest.raises(requests.HTTPError, match="Gate.io label: INVALID_PARAM") as error:
        api.get_static_cell_positions()
    assert error.value.response is response
    assert "diagnostic details" not in str(error.value)
