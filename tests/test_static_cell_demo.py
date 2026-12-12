import json
import logging
from concurrent.futures import Future
from decimal import Decimal
from types import SimpleNamespace

import torch
import pytest


def _sizing(*fractions):
    weights = torch.tensor([fractions], dtype=torch.float64) / .4
    return dict(long_window=(None,), in_depth=torch.full(weights.shape, 2),
                a_band=torch.full(weights.shape, -1), a_margin_weight=torch.zeros_like(weights),
                b_margin_weight=weights)
from requests import HTTPError, Response, Timeout

from chan import static_cell_demo
from chan.static_cell_demo import DEMO_HOST, StaticCellExecutor, _load_history


@pytest.mark.parametrize("cancel_pending", [False, True])
def test_operator_pause_blocks_entries_but_manages_partial_fills(cancel_pending):
    order = dict(id=1, size="2", left="2", status="open")
    orders = []

    def submit(size, price, text, *, reduce_only):
        orders.append((size, reduce_only))
        return (order.copy() if not reduce_only else
                dict(id=2, size=str(size), left=str(abs(size)), status="open"))

    def cancel(order_id):
        assert cancel_pending and order_id == 1
        order.update(status="finished")
        return order.copy()

    gate = SimpleNamespace(
        cfg=static_cell_demo.Config(gate_leverage=1),
        _get_contract_spec=lambda: dict(order_size_min="1", order_size_max="100",
                                        order_price_round="1", quanto_multiplier="1"),
        get_futures_account=lambda: dict(total="1000", available="1000", unrealised_pnl="0", position_mode="dual"),
        submit_static_cell_order=submit, cancel_futures_order=cancel,
        get_futures_order=lambda _: order.copy(),
        get_contract_order_trades=lambda _: [dict(id="fill", size="1", price="100", create_time=121)],
    )
    policy = SimpleNamespace(policy_update_t1=lambda plan, close, filled, **kwargs: {
        "post_exit": filled, "exit_price": close + 1,
    })
    runner = StaticCellExecutor(gate, policy, logging.getLogger(__name__), live=True)
    plan = dict(is_long=torch.tensor([True]), active=torch.tensor([[True]]),
                entry_price=torch.tensor([[100.]]), **_sizing(.2))
    runner.enter(60, plan)
    runner.operator_entries_paused = True
    runner.operator_cancel_pending = cancel_pending
    runner.enter(120, plan)
    order["left"] = "1"
    runner.poll()
    runner.on_bar(120, 100, crossed=False)
    assert orders == [(Decimal(2), False), (Decimal(-1), True)]
    slot = runner.signals[60].slots[0]
    assert slot.accounted == 1 and slot.entry["status"] == ("finished" if cancel_pending else "open")
    runner.operator_entries_paused = runner.operator_cancel_pending = False
    runner.enter(180, plan)
    assert orders[-1] == (Decimal(2), False)


@pytest.mark.parametrize("label", ["FUTURES_BALANCE_NOT_ENOUGH", "SIZE_TOO_SMALL", "SIZE_TOO_LARGE", None])
def test_entry_rejection_does_not_reserve_margin_or_retry(label, caplog):
    submissions = []

    def submit(size, price, text, *, reduce_only):
        assert not reduce_only
        submissions.append((size, text))
        if len(submissions) == 1:
            if label is None:
                raise Timeout("submission outcome unknown")
            response = Response()
            response.status_code = 400
            response._content = json.dumps({"label": label}).encode()
            raise HTTPError(response=response)
        return dict(id=2, size=str(size), status="open", left=str(size))

    api = SimpleNamespace(
        cfg=static_cell_demo.Config(gate_leverage=1),
        _get_contract_spec=lambda: dict(order_size_min="1", order_size_max="100",
                                        order_price_round="1", quanto_multiplier="1"),
        get_futures_account=lambda: dict(total="1000", available="1000", unrealised_pnl="0", position_mode="dual"),
        submit_static_cell_order=submit,
    )
    runner = StaticCellExecutor(api, None, logging.getLogger(__name__), live=True)
    plan = dict(is_long=torch.tensor([True]), active=torch.tensor([[True, True]]),
                entry_price=torch.tensor([[100., 100.]]), **_sizing(.6, .6))
    if label is None:
        with pytest.raises(Timeout, match="submission outcome unknown"):
            runner.enter(60, plan)
        assert len(submissions) == 1
    else:
        runner.enter(60, plan)
        assert len(submissions) == 2 and submissions[0][1] != submissions[1][1]
        assert [slot.index for slot in runner.signals[60].slots] == [1]
        assert f"label={label}" in caplog.text


@pytest.mark.parametrize("long_size,short_size", [("1", "0"), ("0", "-1")])
def test_static_cell_startup_selects_credentials_and_refuses_existing_positions(
    monkeypatch, tmp_path, long_size, short_size,
):
    class Gate:
        def __init__(self, cfg, *, logger, decimal_sizes):
            assert (cfg.gate_host, cfg.gate_api_key_env, cfg.gate_api_secret_env) == (
                DEMO_HOST, "GATE_DEMO_API_KEY", "GATE_DEMO_API_SECRET",
            )
            assert decimal_sizes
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
        static_cell_demo.run_static_cell(model_path)
    assert loaded == [model_path]


@pytest.mark.parametrize("direction", [1, -1])
def test_demo_quotes_real_partial_fill_and_closes_only_remainder_at_t3(tmp_path, caplog, direction):
    class Policy:
        def policy_update_t1(self, plan, close, filled, *, k5_overlay_on_time):
            side = 1 if plan["is_long"][0] else -1
            assert not k5_overlay_on_time.any()
            assert close[filled].tolist() == [99 if side == direction else 95]
            return {"post_exit": filled, "exit_price": close + 2 * side}

    class Gate:
        cfg = SimpleNamespace(gate_host=DEMO_HOST, gate_leverage=1, max_hold_len=300,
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
        **_sizing(.5, 0, 0, 0),
    }
    if direction < 0:
        plan["long_window"] = (SimpleNamespace(cycle=1),)
    executor.enter(60, plan)
    assert gate.submitted == [(5 * direction, 98, False)]
    gate.orders[1]["left"] = 2
    executor.poll()
    assert len(gate.submitted) == 1
    executor.on_bar(120, 99, crossed=True, closed_k5_cycle=1)
    assert gate.orders[1]["status"] == "finished"
    assert gate.submitted[-1] == (-3 * direction, 99 + 2 * direction, True)

    # A new opposite entry fills while the original leg still has a resting exit.
    executor.enter(120, {**plan, "is_long": torch.tensor([direction < 0]),
                         **_sizing(.375, 0, 0, 0)})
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


@pytest.mark.parametrize("label,direction,left", [
    ("ORDER_POC_IMMEDIATE", 1, 0),
    ("ORDER_POC_IMMEDIATE", -1, 1),
    ("POC_FILL_IMMEDIATELY", 1, 2),
])
def test_rejected_post_only_take_profit_tries_market_exit(caplog, label, direction, left):
    class Gate:
        cfg = SimpleNamespace(gate_host=DEMO_HOST, gate_leverage=1, max_hold_len=300,
                              gate_account_balance_field="total")

        def _get_contract_spec(self):
            return dict(order_price_round="1", order_size_min="1",
                        order_size_max="100", quanto_multiplier="1")

        def get_futures_account(self):
            return dict(total="1000", available="1000", position_mode="dual")

        def submit_static_cell_order(self, size, price, text, *, reduce_only):
            submissions.append((size, price, reduce_only))
            if price and reduce_only:
                response = Response()
                response.status_code = 400
                response._content = json.dumps({"label": label}).encode()
                raise HTTPError(response=response)
            return dict(id=len(submissions), status="finished", left=left if len(submissions) == 3 else 0,
                        size=size, fill_price="100")

        def get_contract_order_trades(self, order_id):
            return [dict(id="entry-trade", size=2 * direction, create_time=121, price="100")]

    def update(plan, close, filled, *, k5_overlay_on_time):
        return {"post_exit": filled, "exit_price": close + direction}

    submissions = []
    caplog.set_level(logging.INFO)
    runner = StaticCellExecutor(Gate(), SimpleNamespace(policy_update_t1=update), logging.getLogger(__name__))
    runner.enter(60, {
        "is_long": torch.tensor([direction > 0]),
        "active": torch.tensor([[True]]),
        "entry_price": torch.tensor([[100.]]),
        **_sizing(.25),
    })
    runner.poll()
    runner.on_bar(120, 100, crossed=True)
    runner.poll()
    expected = [(2 * direction, 100, False), (-2 * direction, 100 + direction, True),
                (-2 * direction, 0, True)]
    assert submissions == expected
    assert f"label={label}" in caplog.text
    assert ("exit_filled reason=take_profit_taker" in caplog.text) == (left < 2)
    assert bool(runner.signals) == bool(left)
    runner.on_bar(180, 99, crossed=True)
    assert submissions == expected + ([(-left * direction, 0, True)] if left else [])
    assert not runner.signals
    assert ("exit_filled reason=t3" in caplog.text) == bool(left)


@pytest.mark.parametrize("failure", ["rejected", "timeout"])
def test_slot_error_closes_only_confirmed_remainder_without_stopping_other_slots(caplog, failure):
    class Gate:
        cfg = SimpleNamespace(gate_host=DEMO_HOST, gate_leverage=1, max_hold_len=300,
                              gate_account_balance_field="total")

        def _get_contract_spec(self):
            return dict(order_price_round="1", order_size_min="1",
                        order_size_max="100", quanto_multiplier="1")

        def get_futures_account(self):
            return dict(total="1000", available="1000", position_mode="dual")

        def submit_static_cell_order(self, size, price, text, *, reduce_only):
            submissions.append((size, price, reduce_only))
            order = dict(id=len(submissions), status="finished", left=0, size=size, fill_price="100")
            if not reduce_only:
                orders[order["id"]] = dict(order, status="open", left=1)
                return orders[order["id"]]
            if price and size < 0:
                if failure == "timeout":
                    orders[text] = dict(order, status="open", left=1)
                    raise Timeout("quote outcome unknown")
                response = Response()
                response.status_code = 400
                response._content = b'{"label":"INVALID_PARAM"}'
                raise HTTPError(response=response)
            if not price and failure == "rejected" and size == -2:
                order["left"] = 1  # The first emergency IOC fills only one contract.
            return order

        def get_futures_order(self, order_id):
            if isinstance(order_id, str) and not lookup_ready:
                raise Timeout("lookup unavailable")
            return orders[order_id].copy()

        def cancel_futures_order(self, order_id):
            cancellations.append(order_id)
            if order_id == 1:
                return dict(orders[1], status="finished", left=0)  # Remainder fills during cancellation.
            order = next(row for row in orders.values() if row["id"] == order_id)
            return dict(order, status="finished", left=0)

        def get_contract_order_trades(self, order_id):
            return [dict(id=order_id, size=1, create_time=121, price="100")]

    def plan(long):
        return {
            "is_long": torch.tensor([long]),
            "active": torch.tensor([[True]]),
            "entry_price": torch.tensor([[100.]]),
            **_sizing(.25),
        }

    def update(plan, close, filled, *, k5_overlay_on_time):
        return {"post_exit": filled, "exit_price": close + (1 if plan["is_long"][0] else -1)}

    submissions, orders, cancellations = [], {}, []
    lookup_ready = False
    caplog.set_level(logging.INFO)
    runner = StaticCellExecutor(Gate(), SimpleNamespace(policy_update_t1=update), logging.getLogger(__name__))
    runner.enter(60, plan(True))
    runner.enter(61, plan(False))
    runner.poll()
    runner.on_bar(120, 100, crossed=False)
    assert 61 in runner.signals
    assert (1, 99, True) in submissions  # The healthy short still placed its take-profit.
    assert 2 not in cancellations
    assert "slot_recovery_started" in caplog.text
    if failure == "timeout":
        assert not any(price == 0 for _, price, _ in submissions)
        assert "emergency_close_unconfirmed" in caplog.text
        runner.poll()
        assert caplog.text.count("emergency_close_unconfirmed entry=1") == 1
        runner.enter(180, plan(False))  # Recovery does not block unrelated entries.
        lookup_ready = True
        runner.poll()
    if failure == "rejected":
        assert 60 in runner.signals
        runner.poll()
    expected = [(-1, 0, True)] if failure == "timeout" else [(-2, 0, True), (-1, 0, True)]
    assert [order for order in submissions if order[1] == 0] == expected
    assert cancellations == ([1, 3] if failure == "timeout" else [1])
    assert 60 not in runner.signals
    assert "exit_filled reason=emergency" in caplog.text


@pytest.mark.parametrize("next_status", ["open", "finished", "missing"])
def test_entry_order_not_found_retries_before_recovery(caplog, next_status):
    entry = dict(id=1, status="open", size="10", left="10")
    lookups, cancellations = [], []

    def lookup(order_id):
        lookups.append(order_id)
        if len(lookups) > 1 and next_status != "missing":
            return dict(entry, status=next_status)
        response = Response()
        response.status_code = 404
        response._content = b'{"label":"ORDER_NOT_FOUND"}'
        raise HTTPError(response=response)

    def cancel(order_id):
        cancellations.append(order_id)
        return dict(entry, status="finished")

    api = SimpleNamespace(cfg=SimpleNamespace(gate_host=DEMO_HOST, max_hold_len=300),
                          get_futures_order=lookup, cancel_futures_order=cancel)
    runner = StaticCellExecutor(api, None, logging.getLogger(__name__))
    runner.signals[60] = static_cell_demo._Signal({}, slots=[
        static_cell_demo._Slot(0, entry, Decimal(1), float("inf"))
    ])
    runner.poll()
    assert lookups == [1]
    assert not cancellations
    assert 60 in runner.signals
    assert "entry_lookup_not_found order=1" in caplog.text
    assert "slot_recovery_started" not in caplog.text

    runner.poll()
    assert lookups == [1, 1]
    assert cancellations == ([1] if next_status == "missing" else [])
    assert (60 in runner.signals) == (next_status == "open")
    assert ("slot_recovery_started" in caplog.text) == (next_status == "missing")


def test_incomplete_fill_logs_immediately_then_every_five_minutes_per_order(monkeypatch, caplog):
    now = 0.0
    monkeypatch.setattr(static_cell_demo, "time", SimpleNamespace(monotonic=lambda: now))
    lookups = []

    def trades(order_id):
        lookups.append(order_id)
        return []

    api = SimpleNamespace(cfg=SimpleNamespace(gate_host=DEMO_HOST, max_hold_len=300),
                          get_contract_order_trades=trades)
    runner = StaticCellExecutor(api, None, logging.getLogger(__name__))
    runner.signals[60] = static_cell_demo._Signal({}, slots=[
        static_cell_demo._Slot(
            order_id, dict(id=order_id, status="finished", size="1", left="0"), Decimal(1), 18_000,
        )
        for order_id in (1, 2)
    ])

    def warned_orders():
        return [r.args[0] for r in caplog.records if r.msg.startswith("entry_fill_details_incomplete")]

    runner.poll()
    assert warned_orders() == [1, 2]
    for now in (1.0, 299.999):
        runner.poll()
    assert warned_orders() == [1, 2]
    assert lookups == [1, 2] * 3
    now = 300.0
    runner.poll()
    assert warned_orders() == [1, 2, 1, 2]


@pytest.mark.parametrize("reason", ["max_hold_len", "shutdown", "t3", "k5"])
def test_forced_exit_closes_remainder_without_a_cross(monkeypatch, caplog, reason):
    class Gate:
        cfg = SimpleNamespace(gate_host=DEMO_HOST, gate_leverage=1, max_hold_len=5,
                              gate_account_balance_field="total")

        def _get_contract_spec(self):
            return dict(order_price_round="1", order_size_min="1",
                        order_size_max="100", quanto_multiplier="1")

        def get_futures_account(self):
            return dict(total="1000", available="1000", position_mode="dual")

        def submit_static_cell_order(self, size, price, text, *, reduce_only):
            orders.append(dict(id=len(orders) + 1, status="open" if price else "finished",
                               left=abs(size) if price else 0, size=size, price=price,
                               reduce_only=reduce_only, fill_price="100"))
            return orders[-1].copy()

        def get_futures_order(self, order_id):
            return orders[order_id - 1].copy()

        def get_contract_order_trades(self, order_id):
            return [dict(id="entry-trade", size=2, create_time=121, price="100")]

        def cancel_futures_order(self, order_id):
            cancelled.append(order_id)
            return dict(orders[order_id - 1], status="finished", left=1)

    orders, cancelled = [], []
    now = 100.0
    monkeypatch.setattr(static_cell_demo, "time", SimpleNamespace(monotonic=lambda: now))
    caplog.set_level(logging.INFO)
    policy = SimpleNamespace(policy_update_t1=lambda plan, close, filled, **kwargs: {
        "post_exit": filled, "exit_price": close + 1,
    })
    runner = StaticCellExecutor(Gate(), policy, logging.getLogger(__name__))
    runner.enter(60, {
        "is_long": torch.tensor([True]),
        "active": torch.tensor([[True]]),
        "entry_price": torch.tensor([[100.]]),
        **(_sizing(.375) | {"long_window": (SimpleNamespace(cycle=0) if reason == "k5" else None,)}),
    })
    now = 160.0
    orders[0]["left"] = 1  # Two of three entry contracts filled.
    runner.poll()
    runner.model = SimpleNamespace(policy_update_t1=lambda *args: pytest.fail("Older fills must use their entry model"))
    runner.on_bar(120, 100, crossed=False)
    assert orders[1]["size"] == -2
    now = 399.999
    runner.poll()
    assert len(orders) == 2
    assert not cancelled
    if reason == "shutdown":
        runner.request_shutdown()
    elif reason == "max_hold_len":
        now = 400.0
    elif reason == "k5":
        runner.on_bar(180, 99, crossed=True)
        runner.on_bar(240, 98, crossed=True)
        assert cancelled == [1] and len(orders) == 2  # Native t3 cannot close the overlay.
        runner.on_bar(300, 98, crossed=False, closed_k5_cycle=0)
    else:
        runner.scheduled_stop = True
        runner.poll()
        assert cancelled == [1]  # The entry remainder is cancelled; the existing TP is untouched.
        assert len(orders) == 2  # Scheduling itself never sends a market close.
        runner.on_bar(180, 99, crossed=True)
        runner.on_bar(240, 98, crossed=True)
    runner.poll()
    assert cancelled == [1, 2]
    assert (orders[2]["size"], orders[2]["price"], orders[2]["reduce_only"]) == (-1, 0, True)
    exit_reason = "t3" if reason == "k5" else reason
    assert f"exit_filled reason={exit_reason}" in caplog.text
    assert not runner.signals


def test_k5_cross_fill_has_no_maker_interval_and_later_lot_uses_k1():
    orders, submitted, fills, routing = {}, [], [], []

    def submit(size, price, text, *, reduce_only):
        order = dict(id=len(orders) + 1, size=size, left=abs(size) if price else 0,
                     status="open" if price else "finished")
        orders[order["id"]] = order
        submitted.append((size, price, reduce_only))
        return order.copy()

    def cancel(order_id):
        orders[order_id]["status"] = "finished"
        return orders[order_id].copy()

    def update(plan, close, filled, *, k5_overlay_on_time):
        routing.append(bool(k5_overlay_on_time[filled].item()))
        return dict(post_exit=filled, exit_price=close + 1)

    gate = SimpleNamespace(
        cfg=SimpleNamespace(gate_host=DEMO_HOST, max_hold_len=180, gate_leverage=1,
                            gate_account_balance_field="total"),
        get_futures_account=lambda: dict(total="1000", available="1000", position_mode="dual"),
        _get_contract_spec=lambda: dict(order_price_round="1", order_size_min="1",
                                        order_size_max="100", quanto_multiplier="1"),
        submit_static_cell_order=submit, cancel_futures_order=cancel,
        get_futures_order=lambda order_id: orders[order_id].copy(),
        get_contract_order_trades=lambda order_id: fills,
    )
    runner = StaticCellExecutor(gate, SimpleNamespace(policy_update_t1=update), logging.getLogger(__name__))
    runner.enter(180, {
        "is_long": torch.tensor([True]), "active": torch.tensor([[True]]),
        "entry_price": torch.tensor([[100.]]), **(_sizing(.375) | {"long_window": (SimpleNamespace(cycle=1),)}),
    })
    fills.append(dict(id=1, size="1", create_time=241, price="100"))
    orders[1]["left"] -= 1
    runner.poll()
    runner.on_bar(240, 100, crossed=False, closed_k5_cycle=1)
    assert submitted == [(3, 100, False), (-1, 0, True)]
    assert routing == []
    assert orders[1]["status"] == "open"  # k5 t2 does not cancel the k1 entry.

    fills.append(dict(id=2, size="1", create_time=301, price="100"))
    orders[1]["left"] -= 1
    runner.poll()
    runner.on_bar(300, 101, crossed=True)
    assert routing == [False]
    assert submitted[-1] == (-1, 102, True)
    assert orders[1]["status"] == "finished"
    runner.on_bar(360, 99, crossed=True)
    assert submitted[-1] == (-1, 0, True)
    assert not runner.signals


@pytest.mark.parametrize("failure", [None, "warmup", "persist"])
def test_model_update_waits_for_natural_flatness_and_persists_only_at_activation(tmp_path, monkeypatch, failure):
    from chan.config.runtime import configured_model, save_model

    model_path = tmp_path / "replacement model.pkl"
    model_path.touch()
    config_path = tmp_path / ".env"
    original = b"# active\r\nCHAN_MODEL_PATH=old.pkl\r\nCHAN_V2_MILESTONE_STATE={}\r\n"
    config_path.write_bytes(original)
    old, new = object(), object()
    fetched = []
    stream = SimpleNamespace(append=lambda index, _: fetched.append(index))
    orders, positions = [{"reduce_only": True}], [{"size": "1"}]
    now = 123
    runner = SimpleNamespace(
        model=old, signals={60: object()}, model_update_paused=False,
        api=SimpleNamespace(cfg=SimpleNamespace(gate_settle="usdt"), _private_request=(
            lambda method, path, **kwargs: orders if path.endswith("/orders") else positions
        )),
    )
    update = static_cell_demo._ModelUpdate(runner, logging.getLogger(__name__))
    future = Future()
    monkeypatch.setattr(update.worker, "submit", lambda *args: future)
    monkeypatch.setattr(static_cell_demo.time, "time", lambda: now)

    def persist(path):
        assert runner.model_update_paused and runner.model is old
        if failure == "persist":
            raise OSError("disk write failed")
        save_model(path, config_path)

    monkeypatch.setattr(static_cell_demo, "save_model", persist)
    update.queue(model_path, 120)
    assert not runner.model_update_paused
    assert config_path.read_bytes() == original
    assert update.step(120) is None
    if failure == "warmup":
        future.set_exception(ValueError("invalid bundle"))
        assert update.step(120) is None
        assert runner.model is old and not runner.model_update_paused
        assert config_path.read_bytes() == original
        return
    future.set_result((new, stream))
    assert update.step(120) is None
    assert not runner.model_update_paused and runner.model is old
    runner.signals.clear()
    assert update.step(120) is None  # Even a reduce-only order prevents switching.
    orders.clear()
    assert update.step(120) is None  # A position without orders also prevents switching.
    positions.clear()
    verify = runner.api._private_request

    def crosses_boundary(method, path, **kwargs):
        nonlocal now
        now = 180
        return verify(method, path, **kwargs)

    runner.api._private_request = crosses_boundary
    assert update.step(120) is None  # Flatness arrived after the minute rolled over.
    runner.api._private_request = verify
    assert update.step(120) is None  # Wait for the old model to process the new close.
    update.append(2, torch.tensor([1.]))
    now = 183
    assert update.step(180) is (None if failure else stream)
    assert fetched == [2]
    if failure:
        assert runner.model is old and not runner.model_update_paused
        assert config_path.read_bytes() == original
        return
    assert runner.model is new and not runner.model_update_paused
    assert configured_model(config_path) == model_path
    assert config_path.read_bytes().split(b"\r\n")[2:] == original.split(b"\r\n")[2:]


def test_update_cli_checks_path_before_contacting_runner(tmp_path, monkeypatch):
    import main

    calls = []
    model_path = tmp_path / "replacement model.pkl"
    monkeypatch.setattr(main, "request_model_update", lambda socket, model: calls.append((socket, model)) or 0)
    with pytest.raises(SystemExit) as exc:
        main.main(["update", "--model-path", str(model_path)])
    assert exc.value.code == 2
    assert not calls
    model_path.touch()
    assert main.main(["update", "--model-path", str(model_path)]) == 0
    assert calls == [(main.SOCKET_PATH, model_path.resolve())]


@pytest.mark.parametrize(("env", "args", "live"), [
    (None, [], True),
    ("demo", [], False),
    ("demo", ["--static-cell-live"], True),
    ("live", ["--static-cell-demo"], False),
])
def test_main_starts_static_cell_policy(monkeypatch, tmp_path, env, args, live):
    import main

    monkeypatch.chdir(tmp_path)
    model = tmp_path / "current model.pkl"
    model.touch()
    (tmp_path / ".env").write_text(f"CHAN_MODEL_PATH='{model.name}'\n", encoding="utf-8")
    monkeypatch.setenv("CHAN_MODEL_PATH", "stale service environment.pkl")
    if env is None:
        monkeypatch.delenv("CHAN_GATE_ENV", raising=False)
    else:
        monkeypatch.setenv("CHAN_GATE_ENV", env)
    calls = []

    def run(model, *, live):
        calls.append((model, live))
        return 0

    monkeypatch.setattr(main, "run_static_cell", run)
    assert main.main(args) == 0
    assert calls == [(model.relative_to(tmp_path), live)]


def test_main_requires_model_path_in_dotenv(monkeypatch, tmp_path, capsys):
    import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").touch()
    with pytest.raises(SystemExit) as exc:
        main.main(["--static-cell-demo"])
    assert exc.value.code == 2
    assert "CHAN_MODEL_PATH" in capsys.readouterr().err


@pytest.mark.parametrize("available,safe,attempted", [
    (512 * 1024, True, False),
    (512 * 1024 - 1, False, True),
    (512 * 1024 - 1, True, True),
])
def test_memory_pressure_only_trims_safe_history(available, safe, attempted, caplog):
    calls = []
    local = SimpleNamespace(closes=range(5000))

    def trim():
        calls.append("stream")
        if safe:
            local.closes = range(4320)
        return safe

    stream = SimpleNamespace(local=local, last_id=78, trim_history=trim)
    runner = SimpleNamespace(trim_closes=calls.append)
    pressured = static_cell_demo._trim_under_memory_pressure(
        stream, runner, logging.getLogger(__name__), available,
    )
    assert pressured == attempted
    if attempted and safe:
        assert calls == ["stream", static_cell_demo.TIMESTAMP_ORIGIN + 78 * 60]
        assert len(local.closes) == 4320
    else:
        assert calls == (["stream"] if attempted else [])
        assert len(local.closes) == 5000
    assert ("no safe candle history trim" in caplog.text) == (attempted and not safe)


def test_demo_bootstrap_pages_completed_candles():
    class Gate:
        def __init__(self):
            self.requests = []

        def get_kline_data(self, *, start, end, interval):
            assert interval == "1m"
            self.requests.append((start, end))
            return [{"t": t} for t in range(start, end + 2, 60)]

    gate = Gate()
    candles = _load_history(gate, 60, 60 + 4320 * 60)
    assert len(gate.requests) == 5
    assert [bar["t"] for bar in candles] == list(range(60, 60 + 4320 * 60, 60))


def test_warm_stream_joins_native_k5_to_resampled_k1(monkeypatch):
    from chan.static_cell_candles import TIMESTAMP_ORIGIN
    from chan.static_cell_stream import StaticCellStream
    from common.data_config import KCol

    k1_model, k5_model = object(), object()
    seen = {k1_model: [], k5_model: []}

    def append(clock, native_id, candle, **kwargs):
        clock.last_id = native_id
        seen[clock.model].append((native_id, candle[KCol.VOLUME].item()))
        return False, None

    monkeypatch.setattr(StaticCellStream, "append", append)

    class Gate:
        def get_kline_data(self, *, start, end, interval):
            step = {"1m": 60, "5m": 300}[interval]
            assert start % step == 0
            assert end - start < 1000 * step
            return [dict(t=t, l=1, h=3, o=2, c=2, v=step // 60)
                    for t in range(start, end + 1, step)]

    end = TIMESTAMP_ORIGIN + 60 * 20003
    model = SimpleNamespace(k1=k1_model, k5=k5_model)
    stream = static_cell_demo._warm_stream(Gate(), model, static_cell_demo.Config(), end)
    assert seen[k1_model] == [(i, 1) for i in range(17120, 20003)]
    assert seen[k5_model] == [(i, 5) for i in range(1120, 4000)]
    stream.append(20003, torch.ones(len(KCol)))
    stream.append(20004, torch.ones(len(KCol)))
    assert seen[k5_model][-1] == (4000, 5)


def test_demo_caps_combined_margin_not_slot_count():
    class Gate:
        cfg = SimpleNamespace(gate_host=DEMO_HOST, gate_leverage=1, max_hold_len=300,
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
            **_sizing(*margins, *([0.] * (4 - len(margins)))),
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
    executor.enter(180, plan(0.24, 0.015625, long=False))
    assert [order["size"] for order in gate.orders] == [6] * 8 + [-24]  # 740 of 1,000 reserved

    gate.orders[0]["status"] = "finished"  # Cancels the two waiting contracts only.
    executor.poll()
    executor.enter(240, plan(0.028, 0.0234375))
    assert [order["size"] for order in gate.orders] == [6] * 8 + [-24, 2]


@pytest.mark.parametrize("mode", ["single", "split", "dual_plus"])
def test_static_cell_rejects_nonstandard_hedge_modes(mode):
    with pytest.raises(RuntimeError, match="requires standard Hedge mode"):
        static_cell_demo._require_hedge_mode({"position_mode": mode, "in_dual_mode": True})


def test_live_fractional_entry_and_fills_are_all_quoted_and_reconciled(monkeypatch):
    from chan.config.settings import Config
    from chan.gateio_api import GateIoFuturesRestApi

    api = GateIoFuturesRestApi(Config(gate_leverage=1), api_key="unused",
                               api_secret="unused", decimal_sizes=True)
    spec = dict(order_price_round="0.01", order_size_min="0.1",
                order_size_max="100", quanto_multiplier="1", enable_decimal=True)
    orders = []

    def response(data):
        result = Response()
        result.status_code = 200
        result._content = json.dumps(data).encode()
        return result

    def get(url, *, headers, timeout):
        assert url.endswith("/contracts/ETH_USDT")
        assert headers["X-Gate-Size-Decimal"] == "1"
        return response(spec)

    def request(method, url, *, headers, params, data, timeout):
        assert headers["X-Gate-Size-Decimal"] == "1"
        if url.endswith("/accounts"):
            return response(dict(total="1000", available="1000", unrealised_pnl="0", position_mode="dual"))
        if url.endswith("/my_trades"):
            assert params["order"] == 1
            return response([
                dict(id="a", size="0.2", create_time=121, price="10"),
                dict(id="b", size="0.5", create_time=121, price="10"),
            ])
        assert method == "POST" and url.endswith("/orders")
        order = json.loads(data)
        orders.append(order)
        return response(dict(id=len(orders), size=order["size"], left="0", status="finished",
                             fill_price=order["price"]))

    monkeypatch.setattr(api.session, "get", get)
    monkeypatch.setattr(api.session, "request", request)
    policy = SimpleNamespace(policy_update_t1=lambda plan, close, filled, **kwargs: {
        "post_exit": filled, "exit_price": close + 1,
    })
    runner = StaticCellExecutor(api, policy, logging.getLogger(__name__), live=True)
    plan = {
        "is_long": torch.tensor([True]),
        "active": torch.tensor([[True]]),
        "entry_price": torch.tensor([[10.]]),
    }
    runner.enter(0, {**plan, **_sizing(.0004)})
    assert not orders
    runner.enter(60, {**plan, **_sizing(.0065625)})
    runner.poll()
    runner.poll()  # The same entry fills must not be counted twice.
    runner.on_bar(120, 10, crossed=False)
    assert [(order["size"], order["reduce_only"]) for order in orders] == [
        ("0.7", False), ("-0.2", True), ("-0.5", True),
    ]
    assert not runner.signals


@pytest.mark.parametrize("price, fractions, available, expected", [
    (1000., (.375, .375), "1000", [Decimal("0.4")]),
    (1000., (.375,), "399", []),
    (1000., (.09, .12), "1000", [Decimal("0.1"), Decimal("0.1")]),
    (1000., (.25,), "1000", [Decimal("0.3")]),
])
def test_fractional_rounding_honors_collateral_and_admission_cap(price, fractions, available, expected):
    sizes = []

    def submit(size, price, text, *, reduce_only):
        sizes.append(size)
        return dict(id=len(sizes), status="open", size=str(size), left=str(size))

    gate = SimpleNamespace(
        cfg=static_cell_demo.Config(gate_leverage=1),
        _get_contract_spec=lambda: dict(order_size_min="0.1", order_size_max="100",
                                        quanto_multiplier="1", order_price_round="1", enable_decimal=True),
        get_futures_account=lambda: dict(total="1000", available=available, unrealised_pnl="0", position_mode="dual"),
        submit_static_cell_order=submit,
    )
    runner = StaticCellExecutor(gate, None, logging.getLogger(__name__), live=True)
    runner.enter(60, dict(is_long=torch.tensor([True]), active=torch.ones((1, len(fractions)), dtype=torch.bool),
                          entry_price=torch.full((1, len(fractions)), price), **_sizing(*fractions)))
    assert sizes == expected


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
