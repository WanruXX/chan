import json
import logging
from decimal import Decimal
from types import SimpleNamespace

import pytest
import torch
from requests import HTTPError, Response

from chan import static_cell_demo
from chan.config.settings import Config
from chan.gate_funding import GateFundingVenue
from chan.live_milestone import LiveMilestone, MilestoneState, MilestoneStore
from chan.static_cell_demo import StaticCellExecutor, _start_live_milestone


class Gate:
    cfg = Config()

    def __init__(self):
        self.spot = Decimal(4001)
        self.futures = Decimal(4100)
        self.rows = []
        self.orders = {}
        self.calls = []
        self.indexed = False

    def get_futures_account(self):
        return {"total": str(self.futures), "available": str(self.futures),
                "position_mode": "dual", "unrealised_pnl": "0"}

    def _private_request(self, method, path, *, params=None, json_body=None):
        self.calls.append((method, path, params))
        if path == "/spot/accounts":
            return [{"currency": "USDT", "available": str(self.spot)}]
        if path == "/futures/usdt/orders":
            return [order.copy() for order in self.orders.values() if order["status"] == "open"]
        if path == "/futures/usdt/positions":
            return self.rows
        if path == "/wallet/transfers":
            assert json_body["from"] == "futures" and json_body["to"] == "spot"
            assert (json_body["currency"], json_body["settle"], Decimal(json_body["amount"])) == (
                "USDT", "usdt", Decimal(2480),
            )
            self.spot += Decimal(2480)
            self.futures -= Decimal(2480)
            return {"tx_id": 123}
        assert path == "/wallet/order_status" and params == {"tx_id": "123"}
        if not self.indexed:
            response = Response()
            response.status_code = 400
            response._content = json.dumps({"label": "ORDER_NOT_EXISTS"}).encode()
            raise HTTPError(response=response)
        return dict(tx_id="123", status="success", currency="USDT", settle="usdt",
                    from_account="futures", to_account="spot", amount="2480")


def test_missing_status_does_not_resend_or_update_pool_even_when_balances_match(tmp_path):
    env = tmp_path / ".env"
    env.touch()
    initial = MilestoneState.initial(Decimal(1000))
    gate = Gate()

    def restart():
        return LiveMilestone(initial, MilestoneStore(env), GateFundingVenue(gate), logging.getLogger(__name__))

    controller = restart()
    controller.observe_close(gate.futures)
    with pytest.raises(RuntimeError, match="ORDER_NOT_EXISTS; balances match"):
        controller.advance(locally_flat=True, exposure_reconciled=lambda: True)
    controller = restart()
    assert controller.paused
    assert controller.state.pool == Decimal(4000)
    assert controller.state.transfer.tx_id == "123"
    gate.indexed = True
    gate.spot -= Decimal(1)
    with pytest.raises(RuntimeError, match="balances do not match"):
        controller.advance(locally_flat=True, exposure_reconciled=lambda: True)
    assert controller.paused
    gate.spot += Decimal(1)
    controller.advance(locally_flat=True, exposure_reconciled=lambda: True)
    controller = restart()
    assert not controller.paused
    assert controller.state.pool == Decimal(6480)
    assert [call[1] for call in gate.calls if call[0] == "POST"] == ["/wallet/transfers"]


def test_other_contract_exposure_blocks_flat_confirmation():
    gate = Gate()
    gate.rows = [{"contract": "BTC_USDT", "size": "1"}]
    assert GateFundingVenue(gate).flat_equity() is None


def test_live_milestone_keeps_orders_and_manages_new_fills_until_gate_reconciles(tmp_path):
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

    gate.indexed = True
    gate.rows[0]["size"] = "2"
    runner.poll()
    assert controller.paused  # Exact transfer confirmed, but hedge quantity is not reconciled.
    gate.rows[0]["size"] = "1"
    runner.poll()
    assert controller.state == MilestoneState(Decimal(1620), Decimal(6480), Decimal(12960), stage=1)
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
    assert _start_live_milestone(gate, logger, initial, env).state == initial

    saved = MilestoneState(Decimal(1600), Decimal(6400), Decimal(12800), stage=1)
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
        assert runner.milestone.state == MilestoneState.initial(Decimal(1000))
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
