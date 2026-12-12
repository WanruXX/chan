import logging
from decimal import Decimal
from types import SimpleNamespace

import pytest

from chan.live_milestone import LiveMilestone, MilestoneState, MilestoneStore
from chan.static_cell_demo import DEMO_HOST, LIVE_HOST, StaticCellExecutor


class Venue:
    equity = None
    spot = Decimal(5000)
    futures = Decimal(4200)
    lose_response = False

    def __init__(self):
        self.sent = []

    def flat_equity(self):
        return self.equity

    def available_spot(self):
        return self.spot

    def check_transfer(self, transfer):
        return self.futures if transfer.with_exposure else self.equity

    def futures_balance(self):
        return self.futures

    def submit_transfer(self, transfer):
        self.sent.append(transfer)
        if self.lose_response:
            raise TimeoutError("Lost transfer response")

    def settle(self, transfer):
        self.spot += transfer.to_pool
        if transfer.with_exposure:
            self.futures -= transfer.to_pool
        else:
            self.equity -= transfer.to_pool


@pytest.fixture
def milestone(tmp_path):
    env = tmp_path / ".env"
    original = b"# operator settings\r\nCHAN_V2_INITIAL_BASE_USDT=1000\r\nUNRELATED=keep"
    env.write_bytes(original)
    initial = MilestoneState.initial(Decimal(1000))
    venue = Venue()

    def restart():
        return LiveMilestone(initial, MilestoneStore(env), venue, logging.getLogger(__name__))

    return restart, venue, env, original


def test_reset_uses_saved_crossing_mark_without_waiting_for_flatness(milestone):
    restart, venue, env, original = milestone
    controller = restart()
    controller.observe_close(Decimal(3900))
    assert not controller.paused
    controller.observe_close(Decimal(4200))
    controller = restart()
    assert controller.paused
    controller.advance(locally_flat=False, exposure_reconciled=lambda: False)
    assert not venue.sent
    controller.advance(locally_flat=False, now=10, exposure_reconciled=lambda: True)
    transfer, = venue.sent
    assert transfer.to_pool == Decimal(2560)
    assert controller.paused
    venue.settle(transfer)
    controller.advance(locally_flat=False, now=14, exposure_reconciled=lambda: True)
    assert controller.paused
    controller.advance(locally_flat=False, now=15, exposure_reconciled=lambda: True)
    assert not controller.paused
    assert restart().state == MilestoneState(Decimal(1640), Decimal(6560), Decimal(13120), stage=1)
    assert env.read_bytes().startswith(original + b"\r\n")


def test_unknown_transfer_requires_reconciliation_and_is_not_resubmitted(milestone):
    restart, venue, _, _ = milestone
    controller = restart()
    controller.observe_close(Decimal(4000))
    venue.equity = Decimal(4000)
    venue.lose_response = True
    with pytest.raises(TimeoutError):
        controller.advance(locally_flat=True, now=10, exposure_reconciled=lambda: True)
    transfer, = venue.sent
    controller = restart()
    controller.advance(locally_flat=True, now=15, exposure_reconciled=lambda: True)
    assert not controller.paused and controller.needs_review
    assert controller.state.base == Decimal(1000)
    assert venue.sent == [transfer]
    venue.settle(transfer)
    controller.advance(locally_flat=True, now=20, exposure_reconciled=lambda: False)
    assert controller.needs_review
    controller.advance(locally_flat=True, now=25, exposure_reconciled=lambda: True)
    assert not controller.paused and not controller.needs_review
    assert venue.sent == [transfer]


def test_checkpoint_failure_blocks_entries_and_does_not_transfer(milestone, monkeypatch):
    restart, venue, _, _ = milestone
    controller = restart()
    controller.observe_close(Decimal(4000))
    venue.equity = Decimal(4000)

    def fail(_):
        raise OSError("Disk write failed")

    monkeypatch.setattr(controller.store, "save", fail)
    with pytest.raises(OSError):
        controller.advance(locally_flat=True, exposure_reconciled=lambda: True)
    assert controller.paused
    controller.advance(locally_flat=True, exposure_reconciled=lambda: True)
    assert not venue.sent


@pytest.mark.parametrize(("spot", "pool"), [(999, 4000), (1000, 0)])
def test_liquidation_refill_shortfall_stays_paused_until_confirmed_flat(milestone, spot, pool):
    restart, venue, env, _ = milestone
    MilestoneStore(env).save(MilestoneState(Decimal(1000), Decimal(pool), Decimal(8000)))
    controller = restart()
    assert not controller.check_liquidation_refill(Decimal(spot))
    controller = restart()
    assert controller.paused
    assert not controller.check_liquidation_refill(Decimal(5000))
    controller.advance(locally_flat=True)
    assert not venue.sent
    assert not controller.shutdown_ready(locally_flat=True)
    runner = StaticCellExecutor(
        SimpleNamespace(cfg=SimpleNamespace(gate_host=DEMO_HOST, max_hold_len=180)),
        None, logging.getLogger(__name__), milestone=controller,
    )
    assert not runner.poll()
    venue.equity = Decimal(0)
    assert not controller.shutdown_ready(locally_flat=False)
    assert runner.poll()


def test_exact_available_base_does_not_request_shutdown(milestone):
    restart, venue, _, _ = milestone
    controller = restart()
    assert controller.check_liquidation_refill(Decimal(1000))
    assert not controller.paused
    assert not venue.sent


def test_confirmed_refill_persists_pool_debit_once_and_preserves_target(milestone):
    restart, venue, env, original = milestone
    MilestoneStore(env).save(MilestoneState(Decimal(1620), Decimal(6480), Decimal(12960), stage=1))
    controller = restart()
    controller.observe_liquidation(86300)
    controller = restart()
    assert controller.paused
    venue.equity = Decimal(0)
    controller.advance(locally_flat=True, now=86399)
    controller.advance(locally_flat=False, now=86400)
    assert not venue.sent
    venue.lose_response = True
    with pytest.raises(TimeoutError):
        controller.advance(locally_flat=True, now=86400)
    transfer, = venue.sent
    assert transfer.to_pool == Decimal(-1620)
    controller = restart()
    assert controller.state.pool == Decimal(6480)
    controller.advance(locally_flat=True, now=86405)
    assert controller.paused
    venue.settle(transfer)
    controller.advance(locally_flat=True, now=86410)
    controller = restart()
    controller.observe_liquidation(86300)
    assert not controller.paused
    assert controller.state == MilestoneState(
        Decimal(1620), Decimal(4860), Decimal(12960), stage=1, last_refilled_at=86300,
    )
    assert venue.sent == [transfer]
    assert env.read_bytes().startswith(original + b"\r\n")
    controller.observe_close(Decimal(6480))
    assert not controller.paused  # The old pool would have triggered the milestone here.
    controller.observe_close(Decimal(8100))
    assert controller.paused


def test_due_liquidation_refill_with_insufficient_spot_requests_shutdown(milestone):
    restart, venue, _, _ = milestone
    controller = restart()
    controller.observe_liquidation(86300)
    venue.equity = Decimal(0)
    venue.spot = Decimal(999)
    controller.advance(locally_flat=True, now=86400)
    assert restart().shutdown_ready(locally_flat=True)
    assert not venue.sent


def test_live_milestone_uses_marked_equity_and_current_pool_against_fixed_target(milestone):
    restart, _, env, _ = milestone
    MilestoneStore(env).save(MilestoneState(Decimal(1000), Decimal(3000), Decimal(8000)))
    account = {"total": "4800", "unrealised_pnl": "199"}
    runner = StaticCellExecutor(
        SimpleNamespace(cfg=SimpleNamespace(gate_host=LIVE_HOST, max_hold_len=180,
                                            gate_account_balance_field="total"),
                        get_futures_account=lambda: account),
        None, logging.getLogger(__name__), live=True, milestone=restart(),
    )
    runner.on_bar(60, 100, crossed=False)
    assert not runner.milestone.paused
    account["unrealised_pnl"] = "200"
    runner.on_bar(120, 100, crossed=False)
    assert restart().state.draining


def test_nonpositive_marked_equity_latches_operator_review_without_transferring(milestone):
    restart, venue, _, _ = milestone
    controller = restart()
    controller.observe_close(Decimal(0))
    venue.equity = Decimal(0)
    restarted = restart()
    assert restarted.shutdown_ready(locally_flat=True)
    restarted.advance(locally_flat=True)
    assert not venue.sent
