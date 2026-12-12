"""Fixture assertions for the independent k1 plans inside the V2 export."""

import numpy as np
import torch

from common.data_config import KCol
from policy._calibration_replay import trade_change_rate_pt


def _check(actual, expected, *, atol=2e-6, field="value"):
    if isinstance(actual, dict):
        for key in expected:
            _check(actual[key], expected[key], atol=atol, field=f"{field}.{key}")
    else:
        expected = torch.as_tensor(expected)
        torch.testing.assert_close(actual.cpu(), expected,
                                   rtol=2e-5 if expected.is_floating_point() else 0,
                                   atol=atol if expected.is_floating_point() else 0, equal_nan=True,
                                   msg=lambda message: f"{field}: {message}")


def _take(tree, rows):
    return {key: _take(value, rows) if isinstance(value, dict) else value[rows]
            for key, value in tree.items() if value is not None}


def _advance(executor, bar, candle, *, crossed):
    low, high = candle[KCol.LOW], candle[KCol.HIGH]
    for slot in executor.active_slots:
        if slot.status == "entry_pending" and (
            low <= slot.entry_price if slot.is_long else high >= slot.entry_price
        ):
            executor.record_entry_fill(slot.origin, slot.index, bar)
        elif slot.status == "exit_pending" and slot.exit_quote is not None and (
            high >= slot.exit_quote if slot.is_long else low <= slot.exit_quote
        ):
            executor.record_maker_fill(slot.origin, slot.index, bar, slot.exit_quote)
    executor.on_bar(bar, candle[KCol.CLOSE], crossed=crossed)


def _check_outcomes(plan, slots, ids, fixture):
    outcomes = fixture["outcomes"]
    origin = fixture["timestamp_origin"]
    shape = plan["active"].shape
    status = np.full(shape, "inactive", dtype="U16")
    event_ids = {name: torch.full(shape, -1) for name in ("entry", "exit", "cancel")}
    close, price, net = (torch.full(shape, torch.nan, dtype=torch.float64) for _ in range(3))
    for key, slot in slots.items():
        status[key] = slot.status
        event_ids["entry"][key], event_ids["exit"][key], event_ids["cancel"][key] = (
            slot.entry_id, slot.exit_id, slot.cancel_id,
        )
        close[key], price[key] = slot.t1_close, slot.realized_exit_price
        if slot.cancel_id >= 0:
            net[key] = 0
    np.testing.assert_array_equal(status, outcomes["status"])
    for name, values in event_ids.items():
        _check(values, outcomes[f"{name}_id"])
        _check((origin + 60 * values).masked_fill(values < 0, -1), outcomes[f"{name}_timestamp"])
    entry, exit_ = event_ids["entry"], event_ids["exit"]
    closed = exit_ >= 0
    maker = torch.from_numpy(status == "maker_filled")
    _check(entry >= 0, outcomes["filled"])
    _check(event_ids["cancel"] >= 0, outcomes["cancelled"])
    _check(closed, outcomes["closed"])
    _check(maker, outcomes["maker_filled"])
    _check((entry - torch.as_tensor(ids)[:, None]).masked_fill(entry < 0, -1), outcomes["t0_to_t1_minutes"])
    _check((exit_ - entry).masked_fill(exit_ < 0, -1), outcomes["t1_to_exit_minutes"])
    _check(close.to(torch.as_tensor(outcomes["t1_close"]).dtype), outcomes["t1_close"])
    _check(price, outcomes["realized_exit_price"])
    post = torch.zeros(shape, dtype=torch.bool)
    quotes = torch.full_like(price, torch.nan)
    for key, slot in slots.items():
        if slot.exit_quote is not None:
            post[key], quotes[key] = True, slot.exit_quote
    _check(post, outcomes["post_exit"])
    _check(quotes, outcomes["exit_price"])
    net[closed] = trade_change_rate_pt(
        plan["entry_price"][closed], price[closed], plan["is_long"][:, None].expand(shape)[closed],
        maker[closed],
        position_fraction=plan["margin"][closed], leverage=fixture["leverage"],
        maker_fee_rate=fixture["maker_fee"], taker_fee_rate=fixture["taker_fee"],
    )
    _check(net, outcomes["account_return"])
