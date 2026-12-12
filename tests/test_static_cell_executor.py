import json
import os
from pathlib import Path

import pytest
import torch

from chan.static_cell_executor import StaticCellExecutor


def test_early_history_trim_preserves_live_features():
    from chan.config.settings import Config
    from chan.model_loader import load_static_cell_model
    from chan.static_cell_candles import TIMESTAMP_ORIGIN, decode_candles
    from chan.static_cell_stream import HISTORY_RETAIN_BARS, StaticCellStream

    root = Path(__file__).resolve().parents[1]
    candles_path = root / "scripts" / "executor_fixture" / "klines.json"
    model_path = os.environ.get("CHAN_TEST_MODEL_PATH")
    if not candles_path.is_file() or not model_path:
        pytest.skip("Requires the candle fixture and CHAN_TEST_MODEL_PATH pointing to a trusted V2 policy")

    boundary = HISTORY_RETAIN_BARS + 240
    candles = json.loads(candles_path.read_text())[:boundary + 120]
    start = (candles[0]["t"] - TIMESTAMP_ORIGIN) // 60
    market = decode_candles(candles, TIMESTAMP_ORIGIN, start, start + len(candles))
    model = load_static_cell_model(model_path).k1
    reference = StaticCellStream(model, Config())
    trimmed = StaticCellStream(model, Config())
    compared = 0
    for i, candle in enumerate(market):
        if i == boundary:
            assert trimmed.trim_history()
            closes = trimmed.local.closes
            assert closes.numel() == HISTORY_RETAIN_BARS
            assert closes.untyped_storage().nbytes() == closes.numel() * closes.element_size()
        expected_cross, expected = reference.append(start + i, candle)
        actual_cross, actual = trimmed.append(start + i, candle)
        if i >= boundary:
            assert actual_cross == expected_cross
            assert (actual is None) == (expected is None)
            if expected is not None:
                assert actual.ready == expected.ready
                torch.testing.assert_close(actual.features, expected.features, equal_nan=True)
                torch.testing.assert_close(actual.ranks, expected.ranks, equal_nan=True)
                compared += 1
    assert compared


def test_staggered_entry_fills_and_t3_exit_priority():
    class Policy:
        def policy_update_t1(self, plan, t1_close, filled):
            return {"post_exit": filled, "exit_price": t1_close + 3}

    executor = StaticCellExecutor(Policy())
    executor.on_bar(100, 100, crossed=True)
    a, b, missed, cancelled = executor.enter(100, {
        "active": torch.tensor([[True, True, True, True]]),
        "order_num": torch.tensor([4]),
        "is_long": torch.tensor([True]),
        "cell_type": torch.tensor([[1, 2, 1, 2]]),
        "entry_price": torch.tensor([[98., 97., 96., 95.]]),
        "margin": torch.tensor([[0.125, 0.25, 0.125, 0.25]]),
        "t0_close": torch.tensor([100.]),
    })
    assert (a.entry_price, b.entry_price, a.margin, b.margin) == (98, 97, 0.125, 0.25)
    executor.record_entry_fill(100, 0, 101)
    assert a.exit_quote is None
    executor.on_bar(101, 99, crossed=False)
    assert a.exit_quote == 102

    executor.record_entry_fill(100, 1, 102)
    executor.record_entry_fill(100, 2, 102)
    executor.on_bar(102, 98, crossed=True)
    assert (a.exit_quote, b.exit_quote, missed.exit_quote) == (102, 101, 101)
    assert (cancelled.status, cancelled.cancel_id) == ("cancelled", 102)

    executor.record_maker_fill(100, 1, 103, 101)
    executor.on_bar(103, 96, crossed=True)
    assert (b.status, b.realized_exit_price) == ("maker_filled", 101)
    assert (a.status, a.exit_id, a.realized_exit_price) == ("maker_missed", 103, 96)
    assert (missed.status, missed.exit_id) == ("maker_missed", 103)
    assert not executor.active_slots
