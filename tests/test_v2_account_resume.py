import gzip
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from chan.static_cell_v2_replay import StaticCellV2Replay, V2Slot
from common.data_config import KCol


FOLLOW_UP_BARS = 2 * 24 * 60


@pytest.fixture(scope="module")
def funded_cases():
    path = (Path(__file__).resolve().parents[1] / "scripts" / "executor_fixture"
            / "executor_v2_account_resume_fixtures.pkl.gz")
    if not path.is_file():
        pytest.skip("Requires the trusted production funded-account fixture")
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def _check_trades(actual, expected):
    assert len(actual) == len(expected)
    for (bar, tag, margin, pnl, forced), row in zip(actual, expected):
        assert (bar, tag, forced) == (row[0], row[1], row[4])
        assert (margin, pnl) == pytest.approx((row[2], row[3]), rel=0, abs=1e-12)


@pytest.mark.parametrize("name", ["normal", "admission_cap", "milestone", "liquidation"])
def test_funded_replay_resumes_from_checkpoint(funded_cases, name):
    if name not in funded_cases:
        pytest.skip(f"Export did not find a qualifying {name} case")
    case = funded_cases[name]
    initial, raw, model, expected = (case[k] for k in ("initial_state", "raw", "model", "replay"))
    state, stage = initial["trading"], initial["milestone"]
    ledger = StaticCellV2Replay(None, stage["opening_trading"])
    ledger.equity, ledger.target = state["marked_equity"], stage["target_combined"]
    ledger.pool = ledger.minimum_pool = initial["pool"]["balance"]
    ledger.refill_at = state["next_funding_close_timestamp"] if state["waiting_for_funding_close"] else None
    prices = raw["k1"][:, KCol.CLOSE]
    first = raw["first_native_k1_bar"]
    start, stop = expected["first_post_bar"], expected["last_bar"]
    event_end = expected["event_end_bar"]
    assert start <= event_end and stop == event_end + FOLLOW_UP_BARS
    assert initial["bar"] == start - 1
    clock = raw["k1_close_timestamp"][start - 1 - first:stop + 1 - first]
    np.testing.assert_array_equal(clock, expected["close_timestamp"])
    np.testing.assert_array_equal(np.diff(clock), np.full(stop - start + 1, 60))
    assert initial["close_timestamp"] == clock[0]
    assert case["settings"]["stops"] is False
    assert [int(bar) for bar, ts in zip(range(start, stop + 1), clock[1:]) if ts % 86400 == 86340] == (
        expected["funding_bars"]
    )

    orders = model["slots"]
    pending = dict(state["pending"])
    positions = dict(state["positions"])
    carried = set(pending) | set(positions)
    assert {row[0] for row in model["carried_attempts"]} == carried
    for tag in sorted(carried):
        order = orders[tag]
        saved = positions[tag] if tag in positions else pending[tag]
        margin, entry, side = saved["margin"], order["entry_price"], order["side"]
        quantity = saved["quantity"] if tag in positions else 50 * margin / entry
        slot = V2Slot(*tag, {}, margin, quantity, entry, side == 1, None)
        if tag in positions:
            assert (entry, side) == (saved["entry_price"], saved["side"])
            slot.fill = int(raw["timestamp_origin"] + 60 * (order["fill_bar"] + 1))
            slot.status = "open"
            slot.exit_quote = order["exit_quote"]
            slot.overlay = order["use_k5_t2"]
        ledger.active.append(slot)
        ledger.slots.append(slot)
    opening = [s for s in ledger.active if s.status == "open"]
    signed = sum(s.quantity if s.is_long else -s.quantity for s in opening)
    assert (signed, sum(s.quantity for s in opening), sum(s.margin for s in opening),
            sum(s.margin for s in ledger.active if s.status == "pending")) == pytest.approx(
        tuple(state[key] for key in ("signed_quantity", "gross_quantity", "open_margin", "reserved_margin")),
        rel=0, abs=1e-12,
    )
    ledger.cash = state["cash"] + sum(s.entry * s.quantity * (1 if s.is_long else -1) for s in opening)
    assert ledger.cash + sum(s.pnl(float(prices[start - 1 - first])) for s in opening) == pytest.approx(
        ledger.equity, rel=0, abs=1e-12,
    )

    attempts = sorted(model["sized_attempts"])
    expiry = {tag: bar for tag, _, bar, fills in attempts + model["carried_attempts"] if not fills}
    schedule = case["settings"]["margin_pct_by_side"]
    counts = Counter()
    trading, pool = [ledger.equity], [ledger.pool]
    trades, splits, pool_marks, refills, liquidations = [], [], [], [], []
    liquidation = None
    for bar, now in zip(range(start, stop + 1), clock[1:]):
        close = float(prices[bar - first])
        active = {(s.origin, s.index): s for s in ledger.active}
        before_pool, before_stage = ledger.pool, len(ledger.milestones)
        if ledger.refill_at is None:
            for tag, slot in active.items():
                if slot.status == "pending" and expiry.get(tag) == bar:
                    slot.status, slot.exit = "expired", now
                    counts["expired"] += 1
            for _, kind, tag, entry, quantity_per_base, price, side, deadline, maker in (
                row for row in model["candidate_events"] if row[0] == bar
            ):
                slot = active.get(tag)
                if slot is None:
                    continue
                assert (slot.entry, slot.is_long) == (entry, side == 1)
                assert slot.quantity == pytest.approx(quantity_per_base * slot.margin / sum(
                    schedule["long" if side == 1 else "short"][key] * weight / 100
                    for key, weight in orders[tag]["sleeve_weights"].items()
                ))
                if kind == 0 and slot.status == "pending":
                    ledger._book_fill(slot, now)
                    counts["filled"] += 1
                elif kind in (1, 2) and slot.status == "open":
                    assert (kind == 1) == maker
                    assert bar <= deadline if maker else bar == deadline
                    if maker:
                        assert price == orders[tag]["exit_quote"]
                    reason, fee = ("maker", .0002) if maker else ("fallback", .0005)
                    ledger._close(slot, now, price, reason, fee)
                    trades.append((bar, tag, slot.margin, slot.net_pnl(price, fee), False))
                    counts[f"{reason}_exits"] += 1
            ledger.active = [s for s in ledger.active if s.status in {"open", "pending"}]

        def post():
            for tag, coefficient, _, _ in attempts:
                if tag[0] != bar:
                    continue
                order = orders[tag]
                rates = schedule["long" if order["side"] == 1 else "short"]
                weight = sum(rates[key] * value / 100 for key, value in order["sleeve_weights"].items())
                assert weight == pytest.approx(coefficient, rel=0, abs=1e-12)
                counts["attempts"] += 1
                before = len(ledger.slots)
                ledger._post(*tag, {}, coefficient, order["entry_price"], order["side"] == 1, None)
                counts["accepted"] += len(ledger.slots) - before

        marked = ledger.cash + sum(s.pnl(close) for s in ledger.active if s.status == "open")
        ledger._settle_bar(now, close, post)
        if ledger.liquidations and ledger.liquidations[-1] == now:
            liquidations.append(bar)
            liquidation = dict(bar=bar, marked_equity=marked, equity_after_close=ledger.equity,
                               cancelled_pending=sum(s.status == "cancelled" for s in active.values()),
                               closed_slots=sum(s.status == "liquidated" for s in active.values()))
            for tag, slot in active.items():
                if slot.status == "liquidated":
                    trades.append((bar, tag, slot.margin, slot.net_pnl(close, .0005), True))
        if len(ledger.milestones) > before_stage:
            _, combined, target = ledger.milestones[-1]
            splits.append((bar, combined, ledger.base))
            assert target == pytest.approx(1.6 * combined)
        if ledger.refills and ledger.refills[-1][0] == now:
            refills.append((bar, ledger.refills[-1][1]))
            # The export counts pool-to-trading refills as external to the trading ledger.
            counts["external_capital_added"] += ledger.refills[-1][1]
        if ledger.pool != before_pool:
            pool_marks.append((bar, ledger.pool))
        trading.append(ledger.equity)
        pool.append(ledger.pool)

    for values, key in ((trading, "trading"), (pool, "pool"), (np.add(trading, pool), "combined"),
                        (splits, "rolling_milestones"), (pool_marks, "signed_pool_marks"),
                        (refills, "funding_refills")):
        np.testing.assert_allclose(values, expected[key], rtol=0, atol=1e-12, err_msg=key)
    assert ledger.budget_rejections == expected["budget_rejections"]
    assert liquidations == expected["liquidation_bars"]
    if liquidation is None:
        assert expected["liquidation"] is None
    else:
        assert liquidation == pytest.approx(expected["liquidation"], rel=0, abs=1e-12)
    counts.update(budget_rejected=ledger.rejected, liquidation_count=len(liquidations), restart_count=len(refills))
    for key in ("attempts", "accepted", "budget_rejected", "filled", "expired", "maker_exits",
                "fallback_exits", "liquidation_count", "restart_count", "external_capital_added"):
        assert counts[key] == expected[key], key
    _check_trades(trades, expected["trade_ledger"])
    if name == "liquidation":
        refill_bar, _ = refills[0]
        assert refill_bar == event_end
        assert all(not liquidations[0] <= slot.origin <= refill_bar for slot in ledger.slots)
        resumed_trades = [row for row in expected["trade_ledger"] if row[1][0] > refill_bar and not row[4]]
        assert resumed_trades, "The fixture must exercise a complete trade posted after refill"
        slots = {(slot.origin, slot.index): slot for slot in ledger.slots}
        for exit_bar, tag, margin, _, _ in resumed_trades:
            slot, order = slots[tag], orders[tag]
            fill_bar = order["fill_bar"]
            assert refill_bar < slot.origin < fill_bar <= exit_bar <= stop
            assert slot.fill == clock[fill_bar - start + 1]
            assert slot.exit == clock[exit_bar - start + 1]
            assert slot.status == ("maker" if order["maker_exit"] else "fallback")
            assert (slot.margin, slot.exit_price) == pytest.approx((margin, order["exit_price"]), rel=0, abs=1e-12)
    residual = [(stop, (s.origin, s.index), s.margin, s.net_pnl(float(prices[stop - first])), False)
                for s in ledger.active if s.status == "open"]
    _check_trades(sorted(residual), sorted(expected["marked_open_ledger"]))
