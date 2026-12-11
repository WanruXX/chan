import json
import logging
from decimal import Decimal

import pytest
from requests import HTTPError, Response

from chan.config.settings import Config
from chan.gate_funding import GateFundingVenue
from chan.live_milestone import LiveMilestone, MilestoneState, MilestoneStore


class Gate:
    cfg = Config()

    def __init__(self):
        self.spot = Decimal(4001)
        self.futures = Decimal(4100)
        self.rows = []
        self.calls = []
        self.indexed = False

    def get_futures_account(self):
        return {"total": str(self.futures), "available": str(self.futures)}

    def _private_request(self, method, path, *, params=None, json_body=None):
        self.calls.append((method, path, params))
        if path == "/spot/accounts":
            return [{"currency": "USDT", "available": str(self.spot)}]
        if path == "/futures/usdt/orders":
            return []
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
        controller.advance(locally_flat=True)
    controller = restart()
    assert controller.paused
    assert controller.state.pool == Decimal(4000)
    assert controller.state.transfer.tx_id == "123"
    gate.indexed = True
    gate.spot -= Decimal(1)
    with pytest.raises(RuntimeError, match="balances do not match"):
        controller.advance(locally_flat=True)
    assert controller.paused
    gate.spot += Decimal(1)
    controller.advance(locally_flat=True)
    controller = restart()
    assert not controller.paused
    assert controller.state.pool == Decimal(6480)
    assert [call[1] for call in gate.calls if call[0] == "POST"] == ["/wallet/transfers"]


def test_other_contract_exposure_blocks_flat_confirmation():
    gate = Gate()
    gate.rows = [{"contract": "BTC_USDT", "size": "1"}]
    assert GateFundingVenue(gate).flat_equity() is None
