import json
import pickle
from pathlib import Path

import pytest
import torch

from chan.static_cell_executor import StaticCellExecutor


def test_static_cell_executor_matches_jiushu_candle_replay():
    root = Path(__file__).resolve().parents[1]
    directory = root / "scripts" / "executor_sample"
    model_path = root / "chan" / "models" / "ETH_policy_v1.pkl"
    if not all(path.is_file() for path in (directory / "klines.json", directory / "executor_sample.pkl", model_path)):
        pytest.skip("Requires the trusted ETH policy and Jiushu executor sample")

    from scripts.static_cell_replay import verify_replay

    _, scored, slots = verify_replay(directory, model_path)
    assert scored > 0 and slots > 0

    from chan.config.settings import Config
    from chan.models.model_loader import load_static_cell_model
    from chan.static_cell_candles import decode_candles
    from chan.static_cell_stream import StaticCellStream

    with (directory / "executor_sample.pkl").open("rb") as stream:
        fixture = pickle.load(stream)
    row = int(fixture["decisions"]["signal_index"][0])
    start = fixture["candle_start_id"]
    signal_id = int(fixture["signals"]["native_id"][row])
    candles = json.loads((directory / "klines.json").read_text())[:signal_id + 1 - start]
    market = decode_candles(candles, fixture["timestamp_origin"], start, signal_id + 1)
    model = load_static_cell_model(model_path)
    stream = StaticCellStream(model, Config())
    signal = None
    for bar, candle in enumerate(market, start):
        _, signal = stream.append(bar, candle)
    assert signal is not None and signal.ready
    features = signal.features
    assert int(features["curr_ids"][-1]) == signal_id
    torch.testing.assert_close(features["raw"]["curr_self"][-1],
                               torch.as_tensor(fixture["features"]["raw"]["curr_self"][row]))
    torch.testing.assert_close(features["ex_surprise_context"][-1],
                               torch.as_tensor(fixture["features"]["ex_surprise_context"][row]),
                               atol=2e-6, rtol=2e-5)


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
