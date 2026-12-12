"""Replay the supplied V2 bundle from candles and report fixture mismatches."""

import argparse
import gzip
import json
import os
import pickle
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from chan.config.settings import Config
from chan.config.runtime import configured_model
from chan.gateio_api import _load_dotenv_if_present
from chan.models.model_loader import load_static_cell_model
from chan.static_cell_candles import DAY, decode_candles
from chan.static_cell_executor import StaticCellExecutor
from chan.static_cell_v2_replay import StaticCellV2Replay
from chan.static_cell_v2_stream import StaticCellV2Stream
from common.data_config import KCol
from policy.policy_v2 import ProductionStaticCellV2
from scripts._replay_checks import _advance, _check, _check_outcomes, _take


@torch.inference_mode()
def replay(directory: Path, model_path: Path, *, base: float, prefix_path: Path | None = None):
    with (directory / "executor_sample.pkl").open("rb") as stream:
        k1 = pickle.load(stream)
    with gzip.open(directory / "executor_k5_sample.pkl.gz", "rb") as stream:
        k5 = pickle.load(stream)
    model = load_static_cell_model(model_path)
    if not isinstance(model, ProductionStaticCellV2) or k1["format_version"] != 2 or k5["format_version"] != 2:
        raise ValueError("Expected the V2 policy bundle and format-2 fixtures")
    candles = json.loads((directory / "klines.json").read_text())
    prefix = json.loads(prefix_path.read_text()) if prefix_path else []
    start = k1["candle_start_id"] - len(prefix)
    origin, score_start, end = (k1[key] for key in ("timestamp_origin", "score_start_id", "candle_end_id"))
    market = decode_candles(prefix + candles, origin, start, end)
    stream = StaticCellV2Stream(model, Config(), timestamp_origin=origin)
    ledger = StaticCellV2Replay(model, base)
    shadow = StaticCellExecutor(model.k1)
    base_ids, base_plans, base_slots = [], [], {}
    maps = [{int(value): i for i, value in enumerate(ids)}
            for ids in (k1["signals"]["native_id"], k5["k5_signals"]["close_timestamp"])]
    scored = [{int(row): i for i, row in enumerate(rows)}
              for rows in (k1["decisions"]["signal_index"], k5["k5_forecast_signal_index"])]
    k5_crosses = set(k5["k5_cross_close_timestamp"])
    mismatches, checked = Counter(), Counter()
    examples = {}

    def check(field, actual, expected, bar, atol=2e-6):
        checked[field] += 1
        try:
            _check(actual, expected, atol=atol, field=field)
        except AssertionError as exc:
            mismatches[field] += 1
            examples.setdefault(field, (bar, str(exc)))

    for native_id, candle in enumerate(market, start=start):
        bar = stream.append(native_id, candle, detect_k1=native_id < end - DAY)
        if native_id < score_start:
            continue
        _advance(shadow, native_id, candle.tolist(), crossed=bar.k1_cross)
        plan = None
        row = maps[0].get(native_id)
        check("k1 detection", torch.tensor(bar.k1_signal is not None), row is not None, native_id)
        if bar.k1_signal is not None:
            signal = bar.k1_signal
            compact = scored[0].get(row)
            if row is not None:
                sl = slice(row, row + 1)
                for name, value in _take(k1["features"], sl).items():
                    check(f"k1 {name}", signal.features[name], value, native_id)
                check("k1 ranks", signal.ranks, _take(k1["bcrcm"], sl), native_id, atol=5e-6)
                check("k1 readiness", torch.tensor(signal.ready), compact is not None, native_id)
            if signal.ready:
                inputs = signal.model_inputs()
                forecasts = model.k1(**inputs)
                params = dict(t0_close=candle[KCol.CLOSE].reshape(1), is_long=inputs["is_long"])
                base_plan = model.k1.policy_entry_t0(forecasts, **params)
                for slot in shadow.enter(native_id, base_plan):
                    base_slots[len(base_ids), slot.index] = slot
                base_ids.append(native_id)
                base_plans.append(base_plan)
                if compact is not None:
                    sl = slice(compact, compact + 1)
                    check("k1 forecasts", forecasts, _take(k1["forecasts"], sl), native_id, atol=2.5e-5)
                    check("k1 base plan", base_plan, _take(k1["decisions"]["plan"], sl), native_id, atol=3e-6)
                plan = model.policy_entry_t0(forecasts, **params, k5_states=[bar.posting])
        check("k5 crossing", torch.tensor(bar.k5_cross), bar.close_time in k5_crosses, native_id)
        if native_id >= end - DAY:
            ledger.on_bar(native_id, candle, bar)
            continue
        row = maps[1].get(bar.close_time)
        check("k5 detection", torch.tensor(bar.k5_signal is not None), row is not None, native_id)
        if row is not None and bar.k5_signal is not None:
            sl = slice(row, row + 1)
            for name, value in _take(k5["k5_features"], sl).items():
                check(f"k5 {name}", bar.k5_signal.features[name], value, native_id)
            check("k5 ranks", bar.k5_signal.ranks, _take(k5["k5_bcrcm"], sl), native_id, atol=5e-6)
            compact = scored[1].get(row)
            check("k5 readiness", torch.tensor(bar.k5_plan is not None), compact is not None, native_id)
            if compact is not None and bar.k5_plan is not None:
                check("k5 candidate plan", bar.k5_plan, _take(k5["k5_candidate_plan"], slice(compact, compact + 1)),
                      native_id, atol=3e-6)
        timeline = k5["timeline"][native_id - k1["candle_start_id"]]
        for key, actual in asdict(bar.posting).items():
            expected = timeline[key]
            if key == "long_window":
                check("k5 overlay", torch.tensor(actual is not None), expected is not None, native_id)
                if actual is not None and expected is not None:
                    for attr, value in actual.items():
                        check(f"k5 overlay {attr}", torch.tensor(value), expected[attr], native_id)
            else:
                check(f"k5 {key}", torch.tensor(actual), expected, native_id)
        ledger.on_bar(native_id, candle, bar, plan)
    expected_ids = k1["signals"]["native_id"][k1["decisions"]["signal_index"]]
    check("k1 scored sequence", torch.tensor(base_ids, dtype=torch.long), expected_ids, end)
    if not mismatches["k1 scored sequence"]:
        checked["k1 base outcomes"] = 1
        try:
            _check_outcomes({key: torch.cat([plan[key] for plan in base_plans]) for key in base_plans[0]},
                            base_slots, torch.tensor(base_ids), k1)
        except AssertionError as exc:
            mismatches["k1 base outcomes"] = 1
            examples["k1 base outcomes"] = (end, str(exc))
    return ledger, checked, mismatches, examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path("scripts", "executor_fixture"))
    parser.add_argument("--model", type=Path, help="Override CHAN_MODEL_PATH from .env for offline replay")
    parser.add_argument("--base", type=float, help="Override the initial trading equity (in USDT) for this replay")
    parser.add_argument("--prefix", type=Path, help="Earlier consecutive fixture-format candles, ending at fixture start")
    parser.add_argument("--examples", action="store_true", help="Print the first mismatch per comparison")
    args = parser.parse_args()
    try:
        model_path = args.model if args.model is not None else configured_model()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.base is None:
        _load_dotenv_if_present()
        try:
            base = float(os.environ["CHAN_V2_INITIAL_BASE_USDT"])
            pool = float(os.environ["CHAN_V2_INITIAL_POOL_USDT"])
        except (KeyError, ValueError):
            parser.error("Set CHAN_V2_INITIAL_BASE_USDT and CHAN_V2_INITIAL_POOL_USDT or provide --base.")
        if pool != 4 * base:
            parser.error("Initial virtual pool must be four times the initial trading equity.")
    else:
        base = args.base
    ledger, checked, mismatches, examples = replay(args.fixture, model_path, base=base, prefix_path=args.prefix)
    for field, count in sorted(checked.items()):
        print(f"{field}: {count - mismatches[field]}/{count} matched")
        if args.examples and field in examples:
            bar, message = examples[field]
            print(f"  first mismatch at {bar}: {message}")
    print(f"Offline only: {len(ledger.slots)} admitted, {ledger.rejected} rejected, "
          f"{len(ledger.milestones)} milestones, {len(ledger.liquidations)} liquidations, "
          f"{len(ledger.refills)} refills, minimum virtual pool {ledger.minimum_pool:.2f} USDT")
    raise SystemExit(1 if mismatches or ledger.minimum_pool < 0 else 0)
