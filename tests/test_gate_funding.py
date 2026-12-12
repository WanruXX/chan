import json
import logging
from decimal import Decimal
from types import SimpleNamespace

import pytest
import torch
from requests import HTTPError, Response, Timeout

from chan import static_cell_demo
from chan.config.settings import Config
from chan.gate_funding import GateFundingVenue
from chan.live_milestone import LiveMilestone, MilestoneState, MilestoneStore
from chan.static_cell_demo import StaticCellExecutor, _Lot, _Signal, _Slot, _start_live_milestone


class Gate:
    cfg = Config()

    def __init__(self):
        self.spot = Decimal(4001)
        self.futures = Decimal(4100)
        self.rows = []
        self.liquidations = []
        self.orders = {}
        self.calls = []
        self.spot_forbidden = False
        self.transfer = None

    def get_futures_account(self):
        return {"total": str(self.futures), "available": str(self.futures),
                "position_mode": "dual", "unrealised_pnl": "0"}

    def get_static_cell_positions(self):
        return [row for row in self.rows if row["contract"] == "ETH_USDT"]

    def _private_request(self, method, path, *, params=None, json_body=None):
        self.calls.append((method, path, params))
        if path == "/spot/accounts":
            if self.spot_forbidden:
                raise HTTPError("403 Forbidden")
            return [{"currency": "USDT", "available": str(self.spot)}]
        if path == "/futures/usdt/orders":
            return [order.copy() for order in self.orders.values() if order["status"] == "open"]
        if path == "/futures/usdt/liquidates":
            assert params["contract"] == "ETH_USDT"
            rows = [row for row in self.liquidations if params["from"] <= row["time"] <= params["to"]]
            return rows[params["offset"]:params["offset"] + params["limit"]]
        if path == "/futures/usdt/positions":
            return self.rows
        if path == "/wallet/transfers":
            assert (json_body["currency"], json_body["settle"]) == ("USDT", "usdt")
            source, destination = json_body["from"], json_body["to"]
            assert {source, destination} == {"spot", "futures"}
            self.transfer = dict(tx_id="123", status="success", currency="USDT", settle="usdt",
                                 from_account=source, to_account=destination, amount=json_body["amount"])
            amount = Decimal(json_body["amount"]) * (1 if destination == "spot" else -1)
            self.spot += amount
            self.futures -= amount
            return {"tx_id": 123}
        pytest.fail(f"Unexpected Gate request: {method} {path}")


@pytest.mark.parametrize("spot_before, spot_after", [(True, True), (True, False), (False, True), (False, False)])
def test_milestone_verifies_futures_and_spot_when_readable(tmp_path, caplog, spot_before, spot_after):
    env = tmp_path / ".env"
    env.touch()
    initial = MilestoneState.initial(Decimal(1000))
    gate = Gate()
    gate.spot_forbidden = not spot_before
    caplog.set_level(logging.INFO)

    def restart():
        return LiveMilestone(initial, MilestoneStore(env), GateFundingVenue(gate), logging.getLogger(__name__))

    controller = restart()
    controller.observe_close(gate.futures)
    controller.advance(locally_flat=True, now=10, exposure_reconciled=lambda: True)
    controller = restart()
    assert controller.paused
    assert controller.state.pool == Decimal(4000)
    assert controller.state.transfer.tx_id == "123"
    gate.spot_forbidden = not spot_after
    controller.advance(locally_flat=True, now=14, exposure_reconciled=lambda: True)
    assert controller.paused
    if spot_before and spot_after:
        gate.spot -= Decimal(1)
        controller.advance(locally_flat=True, now=15, exposure_reconciled=lambda: True)
        assert not controller.paused and controller.needs_review and controller.state.base == Decimal(1000)
        gate.spot += Decimal(1)
    controller.advance(locally_flat=True, now=20, exposure_reconciled=lambda: True)
    controller = restart()
    assert not controller.paused
    assert controller.state.pool == Decimal(6480)
    assert [call[1] for call in gate.calls if call[0] == "POST"] == ["/wallet/transfers"]
    mode = "spot_and_futures" if spot_before and spot_after else "futures_only"
    assert f"confirmation={mode}" in caplog.text
    assert "direction=futures->spot amount=2480 USDT" in caplog.text


def test_other_contract_exposure_blocks_flat_confirmation():
    gate = Gate()
    gate.rows = [{"contract": "BTC_USDT", "size": "1"}]
    assert GateFundingVenue(gate).flat_equity() is None


def test_liquidation_history_reads_all_pages_even_at_same_timestamp():
    gate = Gate()
    gate.liquidations = [dict(contract="ETH_USDT", time=86300, order_id=i) for i in range(1, 102)]
    assert GateFundingVenue(gate).liquidations_since(86299) == [(86300, str(i)) for i in range(1, 102)]


def test_confirmed_liquidation_with_untracked_exposure_blocks_refill(tmp_path, monkeypatch):
    wall = [86099]
    monkeypatch.setattr(static_cell_demo.time, "time", lambda: wall[0])
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = Decimal(0)
    gate.rows = [dict(contract="ETH_USDT", mode="dual_short", size="-1")]
    initial = MilestoneState.initial(Decimal(1000))
    store = MilestoneStore(env)
    controller = LiveMilestone(initial, store, GateFundingVenue(gate), logging.getLogger(__name__))
    controller.start_liquidation_monitor(86299)
    runner = StaticCellExecutor(gate, None, controller.logger, live=True, milestone=controller)
    runner.on_bar(86040, 100, crossed=False)
    gate.liquidations = [dict(contract="ETH_USDT", time=86300, order_id=33)]
    wall[0] = 86399
    runner.poll()
    state = store.load(initial)
    assert state.shutdown_reason is None and controller.paused
    assert state.liquidation_order_id == "33" and state.liquidation_at == 86300
    controller.advance(locally_flat=True, now=86400)
    assert not [call for call in gate.calls if call[0] == "POST"]


def test_liquidation_keeps_surviving_hedge_leg_until_normal_exit(tmp_path, monkeypatch):
    wall = [86099]
    monkeypatch.setattr("chan.live_milestone.time", lambda: wall[0])
    monkeypatch.setattr(static_cell_demo, "time", SimpleNamespace(time=lambda: wall[0], monotonic=lambda: 10.))
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = Decimal(10)
    gate.liquidations = [dict(contract="ETH_USDT", time=86300, order_id=33)]
    gate.rows = [dict(contract="ETH_USDT", mode="dual_short", size="-1")]
    logger = logging.getLogger(__name__)
    controller = LiveMilestone(MilestoneState.initial(Decimal(1000)), MilestoneStore(env),
                               GateFundingVenue(gate), logger)
    controller.start_liquidation_monitor(86299)
    archive = tmp_path / "orders.jsonl"
    runner = StaticCellExecutor(gate, None, logger, archive, live=True, milestone=controller)
    runner.on_bar(86040, 100, crossed=False)
    exit_order = dict(id=3, status="open", size="1", left="1")
    gate.get_futures_order = lambda order_id: exit_order.copy()
    long = _Slot(0, dict(id=1, status="finished", size="1", left="0"), Decimal(1), float("inf"),
                 accounted=Decimal(1), lots=[_Lot(86040, Decimal(1), {})])
    short = _Slot(0, dict(id=2, status="finished", size="-1", left="0"), Decimal(1), float("inf"),
                  accounted=Decimal(1), lots=[_Lot(86040, Decimal(1), {}, quoted=True, exit_order=exit_order)])
    runner.signals = {86040: _Signal({}, [long]), 86100: _Signal({}, [short])}
    wall[0] = 86399
    runner.poll()
    assert long.archived and not short.archived and controller.paused
    wall[0] = 86400
    runner.poll()
    assert gate.transfer is None
    gate.rows.clear()
    exit_order.update(status="finished", left="0")
    runner.poll()
    assert controller.paused
    wall[0] += 5
    runner.poll()
    assert not runner.signals and not controller.paused and gate.futures == Decimal(1010)


@pytest.mark.parametrize("confirmed_liquidation", [False, True])
def test_partial_hedge_exit_waits_for_all_deadlines_and_reconciles_ioc_timeout(
    tmp_path, monkeypatch, confirmed_liquidation,
):
    wall = [86099]
    monkeypatch.setattr("chan.live_milestone.time", lambda: wall[0])
    monkeypatch.setattr(static_cell_demo, "time", SimpleNamespace(time=lambda: wall[0], monotonic=lambda: 10.))
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = Decimal(10)
    gate.rows = [dict(contract="ETH_USDT", mode="dual_long", size="3")]
    logger = logging.getLogger(__name__)
    controller = LiveMilestone(MilestoneState.initial(Decimal(1000)), MilestoneStore(env),
                               GateFundingVenue(gate), logger)
    controller.start_liquidation_monitor(86299)
    runner = StaticCellExecutor(gate, None, logger, live=True, milestone=controller)
    runner.on_bar(86040, 100, crossed=False)
    wall[0] = 86399
    gate.liquidations = [dict(contract="ETH_USDT", time=86300, order_id=33)] if confirmed_liquidation else []
    maker = dict(id=30, status="open", size="-1", left="1")
    first = _Slot(0, dict(id=1, status="finished", size="5", left="0"), Decimal(1), float("inf"),
                  accounted=Decimal(5), lots=[_Lot(86040, Decimal(5), {}, quoted=True)])
    second = _Slot(0, dict(id=2, status="finished", size="1", left="0"), Decimal(1), float("inf"),
                   accounted=Decimal(1), lots=[_Lot(86040, Decimal(1), {}, quoted=True, exit_order=maker)])
    runner.signals = {86040: _Signal({}, [first], exit_deadline=86160), 86100: _Signal({}, [second])}
    submissions = []
    visible = {}

    def submit(size, price, text, *, reduce_only):
        assert reduce_only and not price
        submissions.append((size, text))
        if size == -5:
            response = Response()
            response.status_code = 400
            response._content = b'{"label":"REDUCE_EXCEEDED"}'
            raise HTTPError(response=response)
        assert size == -2
        gate.rows.clear()
        raise Timeout("IOC result not yet indexed")

    def cancel(order_id):
        assert order_id == maker["id"]
        maker.update(status="finished", left="0")
        gate.rows[0]["size"] = "2"
        return maker.copy()

    gate.submit_static_cell_order = submit
    gate.cancel_futures_order = cancel
    gate.get_futures_order = lambda order_id: maker.copy() if order_id == 30 else visible[order_id].copy()
    runner.poll()
    runner.poll()
    expected = [] if confirmed_liquidation else [-5]
    assert [size for size, _ in submissions] == expected
    assert maker["status"] == "open"

    runner.signals[86100].exit_deadline = 86340
    runner.poll()
    assert [size for size, _ in submissions] == [*expected, -2]
    assert runner.signals
    client_id = submissions[-1][1]
    def lookup(order_id):
        if order_id == client_id and not visible:
            raise Timeout("IOC lookup not yet available")
        return maker.copy() if order_id == 30 else visible[order_id].copy()
    gate.get_futures_order = lookup
    runner.poll()
    assert [size for size, _ in submissions] == [*expected, -2]
    assert runner.signals
    visible[client_id] = dict(id=31, status="finished", size="-2", left="0")
    runner.poll()
    assert not runner.signals
    assert [size for size, _ in submissions] == [*expected, -2]


@pytest.mark.parametrize("residual, spot_forbidden", [(Decimal(0), False), (Decimal("0.4282"), True)])
def test_live_liquidation_reconciles_orders_and_refills_once_after_utc_boundary(
    tmp_path, monkeypatch, caplog, residual, spot_forbidden,
):
    wall = [86099]
    monkeypatch.setattr("chan.live_milestone.time", lambda: wall[0])
    monkeypatch.setattr(static_cell_demo.time, "time", lambda: wall[0])
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = residual
    gate.spot_forbidden = spot_forbidden
    caplog.set_level(logging.INFO)
    initial = MilestoneState.initial(Decimal(1000))
    store = MilestoneStore(env)
    logger = logging.getLogger(__name__)
    controller = LiveMilestone(initial, store, GateFundingVenue(gate), logger)
    controller.start_liquidation_monitor(86299)
    archive = tmp_path / "orders.jsonl"
    runner = StaticCellExecutor(gate, None, logger, archive, live=True, milestone=controller)
    runner.on_bar(86040, 100, crossed=False)
    gate.liquidations = [dict(contract="ETH_USDT", time=86300, order_id=33)]
    order = dict(id=1, size="-2", status="open", left="2")
    runner.signals[86100] = _Signal({}, [_Slot(0, order, Decimal(1), float("inf"))])
    # Exchange-wide lists are already flat. The order lookup must also show a terminal record.
    clock = [10.]
    monkeypatch.setattr(static_cell_demo, "time", SimpleNamespace(time=lambda: wall[0], monotonic=lambda: clock[0]))
    cancel_calls = []
    gate.get_futures_order = lambda _: order.copy()

    def cancel(order_id):
        cancel_calls.append(order_id)
        if len(cancel_calls) == 2:
            order.update(status="finished", finish_as="liquidated")
        raise HTTPError("Gate declined cancellation")

    gate.cancel_futures_order = cancel
    wall[0] = 86399
    runner.poll()
    assert runner.signals and not archive.exists()
    assert controller.state.liquidation_at == 86300
    with pytest.raises(RuntimeError, match="interrupted liquidation order reconciliation"):
        _start_live_milestone(gate, logger, initial, env)
    clock[0] = 14.
    runner.poll()
    assert cancel_calls == [1] and runner.signals
    clock[0] = 15.
    runner.poll()
    assert cancel_calls == [1, 1]
    assert not runner.signals
    assert json.loads(archive.read_text())["account_liquidation_order_id"] == "33"
    assert gate.transfer is None
    posts = []
    runner.on_bar(86340, 100, crossed=False, post=lambda: posts.append("before midnight"))
    assert not posts

    restarted = _start_live_milestone(gate, logger, initial, env)
    runner = StaticCellExecutor(gate, None, logger, live=True, milestone=restarted)
    wall[0] = 86400
    runner.poll()
    gate.futures -= Decimal(1000)
    wall[0] += 5
    runner.poll()
    runner.on_bar(86400, 100, crossed=False, post=lambda: posts.append("unconfirmed"))
    assert restarted.paused and not posts
    gate.futures += Decimal(1000)
    wall[0] += 5
    runner.poll()
    runner.on_bar(86460, 100, crossed=False, post=lambda: posts.append("confirmed"))
    assert posts == ["confirmed"]
    assert gate.futures == Decimal(1000) + residual and gate.spot == Decimal(3001)
    assert gate.transfer["from_account"] == "spot" and gate.transfer["amount"] == "1000"
    resumed = _start_live_milestone(gate, logger, initial, env)
    assert not resumed.paused and resumed.state.pool == Decimal(3000)
    assert (resumed.state.stage, resumed.state.target) == (0, Decimal(8000))
    assert [call[1] for call in gate.calls if call[0] == "POST"] == ["/wallet/transfers"]
    mode = "futures_only" if spot_forbidden else "spot_and_futures"
    assert f"confirmation={mode}" in caplog.text
    assert "direction=spot->futures amount=1000 USDT" in caplog.text


def test_daily_liquidation_lookup_uses_last_close_and_runs_between_minutes(tmp_path, monkeypatch):
    wall = [43200]
    monkeypatch.setattr(static_cell_demo.time, "time", lambda: wall[0])
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = Decimal(1000)
    logger = logging.getLogger(__name__)
    controller = _start_live_milestone(gate, logger, MilestoneState.initial(Decimal(1000)), env)
    runner = StaticCellExecutor(gate, None, logger, live=True, milestone=controller)
    slot = _Slot(0, {"id": 1}, Decimal(1), float("inf"), accounted=Decimal(1))
    gate.futures = Decimal("49.99")
    runner._archive_finished(43200, slot)
    gate.futures = Decimal(60)
    runner.on_bar(43260, 100, crossed=False)

    for timestamp, count in [(43200, 0), (86100, 0), (86129, 0), (86130, 1),
                             (86145, 1), (86400, 1), (172529, 1), (172530, 2)]:
        wall[0] = timestamp
        runner.poll()
        assert sum(path.endswith("/liquidates") for _, path, _ in gate.calls) == count
    gate.futures = Decimal(50)
    runner._archive_finished(172560, _Slot(0, {"id": 2}, Decimal(1), float("inf"), accounted=Decimal(1)))
    runner.on_bar(172560, 100, crossed=False)
    wall[0] = 258930
    runner.poll()
    _start_live_milestone(gate, logger, MilestoneState.initial(Decimal(1000)), env)
    assert sum(path.endswith("/liquidates") for _, path, _ in gate.calls) == 2


def test_low_live_equity_without_close_enables_daily_lookup_and_retries_failure(tmp_path, monkeypatch):
    elapsed = [0]
    monkeypatch.setattr(static_cell_demo, "time",
                        SimpleNamespace(time=lambda: 86000 + elapsed[0], monotonic=lambda: elapsed[0]))
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = Decimal(1000)
    initial = MilestoneState.initial(Decimal(1000))
    logger = logging.getLogger(__name__)
    controller = _start_live_milestone(gate, logger, initial, env)
    runner = StaticCellExecutor(gate, None, logger, live=True, milestone=controller)
    runner.poll()
    gate.futures = Decimal("5.01")
    posts = []
    runner.on_bar(60, 100, crossed=False, post=lambda: posts.append("low"))
    assert posts == ["low"] and not controller.paused
    history_calls = [call for call in gate.calls if call[1].endswith("/liquidates")]
    assert not history_calls

    gate.futures = Decimal(0)
    runner.on_bar(120, 100, crossed=False, post=lambda: posts.append("zero"))
    assert posts == ["low"] and controller.state.liquidation_at is None
    assert sum(path.endswith("/liquidates") for _, path, _ in gate.calls) == 1
    gate.futures = Decimal("49.99")
    gate.liquidations = [dict(contract="ETH_USDT", time=controller.state.liquidation_since, order_id=0)]
    runner.on_bar(180, 100, crossed=False)
    elapsed[0] = 130
    runner.poll()
    runner.on_bar(240, 100, crossed=False, post=lambda: posts.append("invalid"))
    assert posts == ["low"] and gate.transfer is None
    gate.liquidations.clear()
    elapsed[0] = 145
    runner.poll()
    runner.on_bar(300, 100, crossed=False, post=lambda: posts.append("before retry"))
    assert posts == ["low"]
    elapsed[0] = 430
    runner.poll()
    runner.on_bar(600, 100, crossed=False, post=lambda: posts.append("after retry"))
    assert posts == ["low", "after retry"]


def test_critical_post_close_balance_checks_without_waiting_for_daily_window(tmp_path, monkeypatch):
    monkeypatch.setattr(static_cell_demo, "time", SimpleNamespace(time=lambda: 43200, monotonic=lambda: 0.))
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = Decimal(1000)
    logger = logging.getLogger(__name__)
    controller = _start_live_milestone(gate, logger, MilestoneState.initial(Decimal(1000)), env)
    runner = StaticCellExecutor(gate, None, logger, live=True, milestone=controller)
    for order_id, balance, count in [(1, "5.01", 0), (2, "5", 1), (3, "4", 2)]:
        gate.futures = Decimal(balance)
        runner._archive_finished(43200, _Slot(0, {"id": order_id}, Decimal(1), float("inf"), accounted=Decimal(1)))
        runner.poll()
        runner.poll()
        assert sum(path.endswith("/liquidates") for _, path, _ in gate.calls) == count
    assert not controller.paused and gate.transfer is None


def test_live_milestone_keeps_orders_and_manages_new_fills_until_gate_reconciles(tmp_path, monkeypatch):
    wall = [43000]
    monkeypatch.setattr("chan.live_milestone.time", lambda: wall[0])
    class TradingGate(Gate):
        cfg = Config(gate_leverage=1)
        trades = []
        available = None

        def get_futures_account(self):
            account = super().get_futures_account()
            if self.available is not None:
                account["available"] = str(self.available)
            return account

        def _get_contract_spec(self):
            return dict(order_price_round="1", order_size_min="1", order_size_max="100",
                        quanto_multiplier="1")

        def submit_static_cell_order(self, size, price, text, *, reduce_only):
            order_id = len(self.orders) + 1
            order = dict(id=order_id, status="open", left=abs(size), size=size, price=price,
                         contract="ETH_USDT", reduce_only=reduce_only)
            self.orders[order_id] = order
            return order.copy()

        def get_futures_order(self, order_id):
            return self.orders[order_id].copy()

        def get_contract_order_trades(self, order_id):
            assert order_id == 1
            return self.trades

        def cancel_futures_order(self, order_id):
            pytest.fail(f"Milestone must not cancel order {order_id}")

    gate = TradingGate()
    gate.futures = Decimal(1000)
    env = tmp_path / ".env"
    env.touch()
    logger = logging.getLogger(__name__)
    controller = _start_live_milestone(gate, logger, MilestoneState.initial(Decimal(1000)), env)
    model = SimpleNamespace(policy_update_t1=lambda plan, close, filled, **kwargs: {
        "post_exit": filled, "exit_price": close + 2,
    })
    runner = StaticCellExecutor(gate, model, logger, live=True, milestone=controller)
    plan = dict(is_long=torch.tensor([True]), active=torch.tensor([[True]]),
                entry_price=torch.tensor([[100.]]), long_window=(None,),
                in_depth=torch.tensor([[2]]), a_band=torch.tensor([[-1]]),
                a_margin_weight=torch.zeros((1, 1)), b_margin_weight=torch.ones((1, 1)))
    runner.enter(60, plan)
    gate.trades = [dict(id="first-fill", size="2", create_time=121, price="100")]
    gate.orders[1]["left"] -= 2
    gate.rows = [dict(contract="ETH_USDT", mode="dual_long", size="2")]
    runner.poll()
    gate.futures = Decimal(4100)
    runner.on_bar(120, 100, crossed=False, post=lambda: runner.enter(120, plan))
    assert gate.orders[2]["reduce_only"] and not gate.orders[3]["reduce_only"]
    assert abs(gate.orders[3]["size"]) == 4  # Crossing-bar posts size against the old base.
    gate.available = Decimal(2479)
    runner.poll()
    assert controller.paused and controller.state.transfer is None
    assert not [call for call in gate.calls if call[0] == "POST"]
    gate.available = None
    runner.poll()
    assert controller.paused and controller.state.transfer.to_pool == Decimal(2480)
    assert all(order["status"] == "open" for order in gate.orders.values())
    runner.enter(180, plan)
    assert len(gate.orders) == 3

    gate.trades.append(dict(id="second-fill", size="1", create_time=181, price="100"))
    gate.orders[1]["left"] -= 1
    gate.orders[2].update(status="finished", left=0, fill_price="102")
    gate.rows[0]["size"] = "1"
    gate.futures += Decimal(4)  # Realized P&L can move the balance while the transfer is pending.
    runner.poll()
    runner.on_bar(180, 101, crossed=False)
    assert gate.orders[4]["reduce_only"] and gate.orders[4]["size"] == -1
    assert controller.paused

    wall[0] += 5
    runner.poll()
    posted_bases = []
    runner.on_bar(180, 101, crossed=False, post=lambda: posted_bases.append(controller.state.base))
    assert posted_bases == [Decimal(1000)]
    assert not controller.paused and controller.needs_review

    gate.futures -= Decimal(4)
    gate.rows[0]["size"] = "2"
    wall[0] += 5
    runner.poll()
    assert controller.needs_review  # Balances match, but hedge quantity is not reconciled.
    gate.rows[0]["size"] = "1"
    wall[0] += 5
    runner.poll()
    assert (controller.state.base, controller.state.pool, controller.state.target, controller.state.stage) == (
        Decimal(1620), Decimal(6480), Decimal(12960), 1,
    )
    assert not controller.paused
    assert [call[1] for call in gate.calls if call[0] == "POST"] == ["/wallet/transfers"]
    assert gate.orders[1]["left"] == 1 and gate.orders[3]["left"] == 4
    runner.enter(240, plan)
    assert len(gate.orders) == 4  # Carried exposure plus the full allocation exceeds the new cap.
    runner.enter(300, {**plan, "b_margin_weight": torch.full((1, 1), .75)})
    assert abs(gate.orders[5]["size"]) == 4


def test_production_start_validates_initial_balances_and_preserves_saved_stage(tmp_path):
    env = tmp_path / ".env"
    env.touch()
    initial = MilestoneState.initial(Decimal(1000))
    gate = Gate()
    logger = logging.getLogger(__name__)

    with pytest.raises(RuntimeError, match="Initial flat futures balance"):
        _start_live_milestone(gate, logger, initial, env)
    gate.futures, gate.spot = Decimal(1000), Decimal(3999)
    with pytest.raises(RuntimeError, match="Initial available spot"):
        _start_live_milestone(gate, logger, initial, env)
    gate.spot = Decimal(5000)
    gate.rows = [{"contract": "BTC_USDT", "size": "1"}]
    with pytest.raises(RuntimeError, match="entire USDT futures account"):
        _start_live_milestone(gate, logger, initial, env)
    gate.rows.clear()
    started = _start_live_milestone(gate, logger, initial, env).state
    assert started.liquidation_since is not None
    assert (started.base, started.pool, started.target, started.stage) == (initial.base, initial.pool, initial.target, 0)

    saved = MilestoneState(Decimal(1600), Decimal(6400), Decimal(12800), stage=1,
                           liquidation_since=started.liquidation_since)
    MilestoneStore(env).save(saved)
    gate.futures = Decimal(1370)
    controller = _start_live_milestone(gate, logger, initial, env)
    assert controller.state == saved and not controller.paused
    assert not [call for call in gate.calls if call[0] == "POST"]


def test_supervised_live_entry_point_wires_funding_and_heartbeat_without_startup_transfer(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHAN_V2_ENABLE_LIVE", "1")
    monkeypatch.setenv("CHAN_V2_INITIAL_BASE_USDT", "1000")
    monkeypatch.setenv("CHAN_V2_INITIAL_POOL_USDT", "4000")
    monkeypatch.setenv("CHAN_HEARTBEAT_URL", "https://hc-ping.com/00000000-0000-0000-0000-000000000001")
    env = tmp_path / ".env"
    env.touch()
    gate = Gate()
    gate.futures = Decimal(1000)
    gate.get_open_contract_orders = lambda: []
    gate.get_static_cell_positions = lambda: []
    gate.set_static_cell_leverage = lambda: None
    heartbeat = []

    def make_heartbeat(url, logger):
        heartbeat.append("opened")
        return SimpleNamespace(close=lambda: heartbeat.append("closed"))

    def poll(runner):
        assert runner.api is gate and runner.live
        assert runner.milestone.state.base == Decimal(1000)
        assert runner.milestone.state.liquidation_since is not None
        return True

    monkeypatch.setattr(static_cell_demo, "GateIoFuturesRestApi", lambda *args, **kwargs: gate)
    monkeypatch.setattr(static_cell_demo, "load_static_cell_model", lambda path: object())
    monkeypatch.setattr(static_cell_demo, "setup_runtime_logger", lambda *args, **kwargs: logging.getLogger(__name__))
    monkeypatch.setattr(static_cell_demo, "_warm_stream", lambda *args: object())
    monkeypatch.setattr(static_cell_demo, "Heartbeat", make_heartbeat)
    monkeypatch.setattr(static_cell_demo.StaticCellExecutor, "poll", poll)
    assert static_cell_demo.run_static_cell(tmp_path / "v2.pkl", live=True) == 1
    assert heartbeat == ["opened", "closed"]
    assert "CHAN_V2_MILESTONE_STATE=" in env.read_text()
    assert not [call for call in gate.calls if call[0] == "POST"]
