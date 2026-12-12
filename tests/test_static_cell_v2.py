import pytest
import torch

from chan.config.settings import Config
from chan import static_cell_demo
from chan.static_cell_v2_replay import StaticCellV2Replay
from chan.static_cell_stream import SignalInputs
from chan.static_cell_v2_stream import StaticCellV2Stream, V2Bar, _K5State
from common.data_config import KCol
from policy.policy_v2 import K5AWindow, K5PostingState


def _candle(low, high, close, *, open_=100., volume=1.):
    row = torch.zeros(len(KCol), dtype=torch.float64)
    for column, value in ((KCol.LOW, low), (KCol.HIGH, high), (KCol.CLOSE, close),
                          (KCol.OPEN, open_), (KCol.VOLUME, volume)):
        row[column] = value
    return row


def _bar(now, *, cross=False, cycle=None):
    return V2Bar(now, cross, None, cycle, cycle is not None, None, None,
                 K5PostingState(False, False, None))


def _plan(*, count=1, window=None):
    return dict(active=torch.ones(1, count, dtype=torch.bool),
                in_depth=torch.full((1, count), 2), a_band=torch.full((1, count), -1),
                a_margin_weight=torch.zeros(1, count), b_margin_weight=torch.ones(1, count),
                is_long=torch.tensor([True]), entry_price=torch.full((1, count), 100.),
                long_window=(window,))


class _Policy:
    ex_surprise_history_mode = "recent24h"

    @property
    def k1(self):
        return self

    @property
    def k5(self):
        return self

    def policy_update_t1(self, plan, close, filled, *, k5_overlay_on_time):
        return dict(use_k5_t2=k5_overlay_on_time, post_exit=filled,
                    exit_price=torch.full_like(close, 103.))


def test_aggregates_only_full_aligned_five_minute_bars(monkeypatch):
    stream = StaticCellV2Stream(_Policy(), Config(), timestamp_origin=0)
    five = []

    def capture(native, candle):
        five.append((native, candle))
        return False, None

    monkeypatch.setattr(stream.k5, "append", capture)
    for minute in range(2, 10):
        stream.append(minute, _candle(90 - minute, 110 + minute, 101 + minute,
                                     open_=100 + minute, volume=minute))
        assert len(five) == (minute == 9)
    native, candle = five[0]
    assert native == 1
    assert candle[[KCol.OPEN, KCol.HIGH, KCol.LOW, KCol.CLOSE, KCol.VOLUME]].tolist() == [105, 119, 81, 110, 35]


def test_k5_dummy_touch_activates_on_next_minute_and_expires_before_cross_bar():
    class Gate:
        depths = (2,)

    class Model:
        gate = Gate()

        def __call__(self, **inputs):
            return inputs

        def candidates(self, outputs, *, t0_close, is_long):
            return dict(is_long=is_long, entry_price=torch.tensor([[100.]]),
                        a_score=torch.tensor([[.5]]), a_rank=torch.tensor([[41]]),
                        eligible=torch.tensor([[True]]))

    state = _K5State(Model())
    signal = SignalInputs({"is_long": torch.tensor([True]),
                           "risk_daily_volatility_available": torch.tensor([True])}, {}, True)
    touch = _candle(99, 102, 101)
    _, _, posted = state.advance(300, touch, touch, True, signal, history_available=True)
    assert not posted.skip_short
    assert posted.long_window is None
    _, _, touched = state.advance(360, touch, None, False, None, history_available=True)
    assert touched.long_window is None
    _, _, active = state.advance(420, touch, None, False, None, history_available=True)
    assert active.long_window == K5AWindow(300, 300, 2, 40, .5, True, 360)
    cycle, _, reset = state.advance(600, touch, touch, True, None, history_available=True)
    assert cycle == 300
    assert reset == K5PostingState(False, True, None)


@pytest.mark.parametrize("fill_on_cross", [True, False])
def test_overlay_cross_at_fill_falls_back_but_late_fill_uses_k1(fill_on_cross):
    ledger = StaticCellV2Replay(_Policy(), 1000)
    window = K5AWindow(30, 0, 6, 40, 1., True, 45)
    ledger.on_bar(1, _candle(99, 102, 101), _bar(60), _plan(window=window))
    ledger.on_bar(2, _candle(99 if fill_on_cross else 101, 102, 101), _bar(120, cycle=0))
    slot = ledger.slots[0]
    if fill_on_cross:
        assert (slot.status, slot.fill, slot.exit, slot.exit_quote) == ("fallback", 120, 120, None)
    else:
        ledger.on_bar(3, _candle(99, 102, 101), _bar(180, cross=True))
        assert (slot.status, slot.overlay, slot.exit_quote) == ("open", False, 103)
        ledger.on_bar(4, _candle(101, 103, 102), _bar(240, cross=True))
        assert (slot.status, slot.exit, slot.exit_price) == ("maker", 240, 103)


def test_admission_uses_old_cap_on_milestone_and_preserves_reservation():
    ledger = StaticCellV2Replay(_Policy(), 1000)
    ledger.cash = 4100
    ledger.on_bar(1, _candle(99, 102, 101), _bar(60), _plan())
    assert ledger.slots[0].margin == pytest.approx(400)
    assert ledger.equity == ledger.base == pytest.approx(1620)
    assert ledger.pool == pytest.approx(6480)
    assert ledger.target == pytest.approx(12960)
    assert ledger.slots[0].quantity == pytest.approx(200)
    ledger.on_bar(2, _candle(101, 102, 101), _bar(120), _plan(count=2))
    assert [s.margin for s in ledger.slots] == pytest.approx([400, 648])
    assert ledger.rejected == 1


def test_refill_after_liquidation_keeps_stage_and_reports_negative_pool():
    ledger = StaticCellV2Replay(_Policy(), 1000)
    ledger.pool = 500
    plan = _plan(count=2)
    plan["b_margin_weight"].fill_(.5)
    plan["entry_price"][0, 1] = 87.
    ledger.on_bar(1436, _candle(100, 102, 101), _bar(86220), plan)
    ledger.on_bar(1437, _candle(88, 102, 90), _bar(86280), _plan())
    assert ledger.liquidations == [86280]
    assert ledger.equity == 0
    assert [slot.status for slot in ledger.slots] == ["liquidated", "cancelled"]
    assert not ledger.active
    ledger.on_bar(1438, _candle(88, 102, 90), _bar(86340), _plan())
    assert ledger.refills == [(86340, 1000)]
    assert ledger.minimum_pool == -500
    assert ledger.equity == 1000
    assert ledger.target == 8000
    assert len(ledger.slots) == 2
    ledger.on_bar(1439, _candle(88, 102, 90), _bar(86400), _plan())
    assert len(ledger.slots) == 3


def test_milestone_carries_open_maker_and_pending_reservation_over_new_cap():
    ledger = StaticCellV2Replay(_Policy(), 1000)
    window = K5AWindow(30, 0, 6, 40, 1., True, 45)
    ledger.on_bar(1, _candle(100, 102, 101), _bar(60), _plan(window=window))
    ledger.on_bar(2, _candle(99, 102, 101), _bar(120), _plan())
    opened, pending = ledger.active
    ledger.cash = 3800
    ledger.on_bar(3, _candle(101, 102, 101), _bar(180), _plan(count=2))
    assert ledger.milestones == [(180, 8000, 12800)]
    assert ledger.pool == 6400 and ledger.base == ledger.equity == 1600
    assert ledger.active[:2] == [opened, pending]
    assert [s.margin for s in ledger.active] == [400] * 4
    assert [s.quantity for s in ledger.active] == [200] * 4
    assert opened.exit_quote == 103 and opened.cycle == 0 and opened.overlay
    ledger.on_bar(4, _candle(101, 102, 101), _bar(240), _plan())
    assert ledger.budget_rejections == [(4, (4, 0))]
    assert len(ledger.active) == 4
    ledger.on_bar(5, _candle(101, 103, 102), _bar(300, cycle=0))
    assert (opened.status, opened.exit, opened.exit_price) == ("maker", 300, 103)


def test_v2_requires_production_opt_in_before_exchange_setup(monkeypatch, tmp_path):
    def unexpected_startup(*args, **kwargs):
        pytest.fail("Production must not load a model or initialize Gate without opt-in")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CHAN_V2_ENABLE_LIVE", raising=False)
    (tmp_path / ".env").touch()
    monkeypatch.setattr(static_cell_demo, "load_static_cell_model", unexpected_startup)
    monkeypatch.setattr(static_cell_demo, "GateIoFuturesRestApi", unexpected_startup)
    with pytest.raises(RuntimeError, match="CHAN_V2_ENABLE_LIVE=1"):
        static_cell_demo.run_static_cell(tmp_path / "v2.pkl", live=True)
