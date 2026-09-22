from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chan.utils.feature_engineer as feature_engineer_module
from chan.config.settings import Config
from chan.models.feature_encoders import load_live_model_artifacts_from_config
from chan.trading_executor import TradingExecutor
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import StatusCode
from scripts.offline_simulation import INIT_BARS, OfflineRestApi


TRANS_NAME_BY_ABS = {1: "t3_t3", 2: "t1_t3", 3: "t3_t1"}
FX_BY_SIGN = {1: "top", -1: "bot"}


@contextmanager
def simulated_feature_clock(api: OfflineRestApi):
    original_current_timestamp = feature_engineer_module.CURRENT_TIMESTAMP

    def current_timestamp():
        if api.last_returned_bar is not None:
            return int(api.last_returned_bar["t"]) + 30
        return api.next_timestamp() + 30

    feature_engineer_module.CURRENT_TIMESTAMP = current_timestamp
    try:
        yield
    finally:
        feature_engineer_module.CURRENT_TIMESTAMP = original_current_timestamp


class TraceExecutor(TradingExecutor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace: list[dict[str, Any]] = []
        self.enter_ids: list[int] = []

    def evaluate_entry(self, feature_result):
        decision = super().evaluate_entry(feature_result)
        if feature_result.candidate_ids.numel() > 0:
            candidate_idx = int(feature_result.candidate_ids[0].item())
            timestamp = int(self.feature_container.timestamps[candidate_idx].item())
            row = {
                "idx": candidate_idx,
                "timestamp": timestamp,
                "features": feature_result.features[0].detach().cpu().numpy(),
                "transition_type": decision.transition_type,
                "fx_type": self._get_fx_type(feature_result) if feature_result.points else None,
                "should_enter": decision.should_enter,
                "entry_group": decision.entry_group,
                "logits": {task: pred.logit for task, pred in decision.predictions.items()},
                "probs": {task: pred.prob for task, pred in decision.predictions.items()},
            }
            self.trace.append(row)
            if decision.should_enter:
                self.enter_ids.append(timestamp)
        return decision


def load_json_bars(path: Path):
    bars = json.loads(path.read_text(encoding="utf-8"))
    return sorted(bars, key=lambda entry: int(entry["t"]))


def compare_prefix(label: str, expected: np.ndarray, actual: list[int], limit=12):
    actual_array = np.array(actual, dtype=np.int64)
    expected_set = set(map(int, expected.tolist()))
    actual_set = set(map(int, actual_array.tolist()))
    print(f"{label}: expected={len(expected_set)} actual={len(actual_set)} common={len(expected_set & actual_set)} only_expected={len(expected_set - actual_set)} only_actual={len(actual_set - expected_set)}")
    print("  first expected:", sorted(expected_set)[:limit])
    print("  first actual:  ", sorted(actual_set)[:limit])
    print("  first missing: ", sorted(expected_set - actual_set)[:limit])
    print("  first extra:   ", sorted(actual_set - expected_set)[:limit])


def compare_transitions(expected, feature_container, test_start, trading_bars):
    actual = np.zeros(trading_bars, dtype=np.int32)
    feature_result = feature_container.get_current_x()
    # The live feature container only exposes current candidate directly during streaming;
    # this summary compares rows observed by TraceExecutor instead.
    return actual


def expected_row(expected_results, timestamp, start_ts):
    rel = (int(timestamp) - start_ts) // 60
    row = {"timestamp": int(timestamp), "rel": rel}
    if 0 <= rel < len(expected_results["trans_types"]):
        trans_value = int(expected_results["trans_types"][rel])
        row["trans_value"] = trans_value
        row["transition_type"] = TRANS_NAME_BY_ABS.get(abs(trans_value))
        row["fx_type"] = FX_BY_SIGN.get(1 if trans_value > 0 else -1 if trans_value < 0 else 0)
        row["raw_features_head"] = expected_results["raw_features"][rel, :8].tolist()
        for task in ("if_succ", "sig_succ", "big_fail"):
            row[f"{task}_prob"] = float(expected_results[task]["probs"][rel])
    return row


def summarize_live_row(row, expected_results, start_ts):
    if not isinstance(row, dict):
        return row
    summary = {key: value for key, value in row.items() if key != "features"}
    features = row.get("features")
    rel = (int(row["timestamp"]) - start_ts) // 60
    if features is not None:
        summary["features_head"] = features[:8].tolist()
        if 0 <= rel < len(expected_results["raw_features"]):
            expected_features = expected_results["raw_features"][rel]
            diff = np.abs(features - expected_features)
            summary["feature_max_abs_diff"] = float(np.max(diff))
            summary["feature_bad_cols"] = np.where(diff > 1e-4)[0][:12].tolist()
    return summary


def build_feature_trace(bars, cfg, logger, trading_bars):
    feature_container = FeatureContainer(logger, cfg)
    init_status = feature_container.init_from_kline(bars[:INIT_BARS])
    if init_status != StatusCode.INIT:
        raise RuntimeError(f"Feature-only initialization failed: {init_status}")
    feature_container.init_features()

    rows = {}
    original_current_timestamp = feature_engineer_module.CURRENT_TIMESTAMP
    try:
        for bar in bars[INIT_BARS: INIT_BARS + trading_bars]:
            feature_engineer_module.CURRENT_TIMESTAMP = lambda bar=bar: int(bar["t"]) + 30
            update_status = feature_container.update_with_new_kline([bar])
            if update_status != StatusCode.SYNC_SUCCESS:
                raise RuntimeError(f"Feature-only update failed at {bar['t']}: {update_status}")
            feature_result = feature_container.get_current_x()
            if feature_result.features.shape[0] == 0:
                continue
            candidate_idx = int(feature_result.candidate_ids[0].item())
            timestamp = int(feature_container.timestamps[candidate_idx].item())
            rows[timestamp] = {
                "idx": candidate_idx,
                "timestamp": timestamp,
                "features": feature_result.features[0].detach().cpu().numpy(),
                "feature_result": feature_result,
            }
    finally:
        feature_engineer_module.CURRENT_TIMESTAMP = original_current_timestamp
    return rows


def build_full_indicator_feature_trace(bars, cfg, logger, trading_bars):
    full_container = FeatureContainer(logger, cfg)
    init_status = full_container.init_from_kline(bars[: INIT_BARS + trading_bars])
    if init_status != StatusCode.INIT:
        raise RuntimeError(f"Full-indicator initialization failed: {init_status}")
    full_container.init_features()

    init_container = FeatureContainer(logger, cfg)
    init_status = init_container.init_from_kline(bars[:INIT_BARS])
    if init_status != StatusCode.INIT:
        raise RuntimeError(f"Initial-state initialization failed: {init_status}")
    init_container.init_features()
    full_container.last_fx_prev_idx = init_container.last_fx_prev_idx
    full_container.last_fx_idx = init_container.last_fx_idx
    full_container.last_fx_row = init_container.last_fx_row
    full_container.last_fx_point = init_container.last_fx_point

    rows = {}
    for candidate_idx in range(INIT_BARS, INIT_BARS + trading_bars):
        point_idx = candidate_idx - 1
        is_top = full_container._is_ml_fx(point_idx, top=True)
        is_bottom = full_container._is_ml_fx(point_idx, top=False)
        if not is_top and not is_bottom:
            continue

        row = full_container._build_x_row(candidate_idx, is_top)
        point_type = full_container._get_point_type(point_idx, is_top)
        point = feature_engineer_module.FeaturePoint(index=point_idx, point_type=point_type, is_top=is_top)
        previous_features = None if full_container.last_fx_row is None else full_container.last_fx_row.unsqueeze(0)
        previous_points = () if full_container.last_fx_point is None else (full_container.last_fx_point,)
        previous_label_known = None
        if full_container.last_fx_point is not None:
            previous_label_known = torch.tensor(
                [full_container._get_previous_label_known(full_container.last_fx_point, point)],
                dtype=torch.float32,
            )
        feature_result = feature_engineer_module.FeatureCalculationResult(
            features=row.unsqueeze(0),
            candidate_ids=torch.tensor([candidate_idx], dtype=torch.long),
            points=(point,),
            previous_features=previous_features,
            previous_points=previous_points,
            previous_label_known=previous_label_known,
        )
        timestamp = int(full_container.timestamps[candidate_idx].item())
        rows[timestamp] = {
            "idx": candidate_idx,
            "timestamp": timestamp,
            "features": row.detach().cpu().numpy(),
            "feature_result": feature_result,
        }
        full_container.last_fx_prev_idx = full_container.last_fx_idx
        full_container.last_fx_idx = point_idx
        full_container.last_fx_row = row.clone()
        full_container.last_fx_point = point
    return rows


def compare_feature_rows(expected, feature_rows, start_ts, limit, tolerance=1e-4):
    expected_candidate_ids = {
        start_ts + rel * 60
        for rel, trans_value in enumerate(expected["trans_types"])
        if int(trans_value) != 0
    }
    actual_candidate_ids = set(feature_rows)
    common_ids = sorted(expected_candidate_ids & actual_candidate_ids)
    print("\nFeature-only FX candidate rows: expected=%s actual=%s common=%s only_expected=%s only_actual=%s" % (
        len(expected_candidate_ids),
        len(actual_candidate_ids),
        len(common_ids),
        len(expected_candidate_ids - actual_candidate_ids),
        len(actual_candidate_ids - expected_candidate_ids),
    ))
    print("  first expected candidates missing live:", sorted(expected_candidate_ids - actual_candidate_ids)[:limit])
    print("  first live candidates not in expected:", sorted(actual_candidate_ids - expected_candidate_ids)[:limit])

    if not common_ids:
        return False

    live_matrix = np.stack([feature_rows[timestamp]["features"] for timestamp in common_ids])
    expected_matrix = np.stack([expected["raw_features"][(timestamp - start_ts) // 60] for timestamp in common_ids])
    diff = np.abs(live_matrix - expected_matrix)
    finite_diff = diff[np.isfinite(diff)]
    print("\nRaw feature diff on common candidates:")
    print("  max_abs_diff:", float(np.max(diff)))
    print("  mean_abs_diff:", float(np.mean(finite_diff)) if finite_diff.size else float("nan"))
    bad_mask = diff > tolerance
    print("  rows_with_diff_gt_tol:", int(np.any(bad_mask, axis=1).sum()), "/", len(common_ids))
    col_max = np.nanmax(diff, axis=0)
    bad_cols = np.where(col_max > tolerance)[0]
    print("  bad_cols:", bad_cols.tolist())
    print("  top_col_diffs:", [(int(col), float(col_max[col])) for col in bad_cols[np.argsort(col_max[bad_cols])[-12:]][::-1]])

    if bad_cols.size:
        first_bad_row = int(np.where(np.any(bad_mask, axis=1))[0][0])
        timestamp = common_ids[first_bad_row]
        rel = (timestamp - start_ts) // 60
        print("  first_bad_timestamp:", timestamp, "rel:", rel)
        print("  expected_bad_cols:", expected_matrix[first_bad_row, bad_cols[:12]].tolist())
        print("  live_bad_cols:    ", live_matrix[first_bad_row, bad_cols[:12]].tolist())
    return len(expected_candidate_ids - actual_candidate_ids) == 0 and len(actual_candidate_ids - expected_candidate_ids) == 0 and not np.any(bad_mask)


def compare_logits(expected, feature_rows, executor, start_ts, limit, tolerance=1e-5):
    task_diffs = {task: {"logit": [], "prob": [], "rows": []} for task in ("if_succ", "sig_succ", "big_fail")}
    candidate_timestamps = sorted(feature_rows)
    for timestamp in candidate_timestamps:
        rel = (timestamp - start_ts) // 60
        trans_value = int(expected["trans_types"][rel]) if 0 <= rel < len(expected["trans_types"]) else 0
        transition_type = TRANS_NAME_BY_ABS.get(abs(trans_value))
        fx_type = FX_BY_SIGN.get(1 if trans_value > 0 else -1 if trans_value < 0 else 0)
        if transition_type is None or fx_type is None:
            continue
        predictions = executor._predict_tasks(feature_rows[timestamp]["feature_result"], transition_type, fx_type)
        for task, prediction in predictions.items():
            logit_diff = abs(float(prediction.logit) - float(expected[task]["logits"][rel]))
            prob_diff = abs(float(prediction.prob) - float(expected[task]["probs"][rel]))
            task_diffs[task]["logit"].append(logit_diff)
            task_diffs[task]["prob"].append(prob_diff)
            if logit_diff > tolerance or prob_diff > tolerance:
                task_diffs[task]["rows"].append((timestamp, rel, float(expected[task]["logits"][rel]), float(prediction.logit), float(expected[task]["probs"][rel]), float(prediction.prob)))

    print("\nLogit/prob diff on feature-only candidates:")
    all_clean = True
    for task, values in task_diffs.items():
        logit_diffs = np.array(values["logit"], dtype=np.float64)
        prob_diffs = np.array(values["prob"], dtype=np.float64)
        task_clean = len(values["rows"]) == 0
        all_clean = all_clean and task_clean
        print(f"  {task}: rows={len(logit_diffs)} max_logit_diff={float(logit_diffs.max()) if logit_diffs.size else float('nan')} max_prob_diff={float(prob_diffs.max()) if prob_diffs.size else float('nan')} bad_rows={len(values['rows'])}")
        for row in values["rows"][:limit]:
            timestamp, rel, expected_logit, live_logit, expected_prob, live_prob = row
            print(f"    first_bad timestamp={timestamp} rel={rel} expected_logit={expected_logit} live_logit={live_logit} expected_prob={expected_prob} live_prob={live_prob}")
    return all_clean


def main():
    parser = argparse.ArgumentParser(description="Compare live/offline executor decisions against saved notebook vectorized test_simu outputs.")
    parser.add_argument("--data", type=Path, default=Path("scripts/ETH_USDT_test-2355840-2363040.json"))
    parser.add_argument("--expected", type=Path, default=Path("scripts/ETH_USDT_test_expected_results-2355840-2363040.pkl"))
    parser.add_argument("--trading-bars", type=int, default=7200)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    bars = load_json_bars(args.data)
    start_ts = int(bars[INIT_BARS]["t"])
    expected = pickle.load(open(args.expected, "rb"))
    cfg = Config()
    cfg.gate_order_status_check_interval_seconds = 0
    logger = logging.getLogger("chan.compare_expected")
    logger.addHandler(logging.NullHandler())
    model_artifacts = load_live_model_artifacts_from_config(cfg)

    print("\n=== Causal incremental feature trace ===")
    causal_feature_rows = build_feature_trace(bars[: INIT_BARS + args.trading_bars], cfg, logger, args.trading_bars)
    causal_raw_features_match = compare_feature_rows(expected, causal_feature_rows, start_ts, args.limit)
    print("\nCausal raw features match: ", "YES" if causal_raw_features_match else "NO")

    print("\n=== Notebook-style full-indicator feature trace ===")
    feature_rows = build_full_indicator_feature_trace(bars[: INIT_BARS + args.trading_bars], cfg, logger, args.trading_bars)
    raw_features_match = compare_feature_rows(expected, feature_rows, start_ts, args.limit)
    if raw_features_match:
        prediction_executor = TradingExecutor(FeatureContainer(logger, cfg), model_artifacts, OfflineRestApi(bars[: INIT_BARS + args.trading_bars], Decimal("100"), cfg), cfg, logger)
        logits_match = compare_logits(expected, feature_rows, prediction_executor, start_ts, args.limit)
        print("\nNotebook-style raw features match: YES")
        print("Logits/probs match: ", "YES" if logits_match else "NO")
    else:
        print("\nNotebook-style raw features match: NO")
        print("Logits/probs comparison skipped because raw feature rows are not yet identical.")

    feature_container = FeatureContainer(logger, cfg)
    api = OfflineRestApi(bars[: INIT_BARS + args.trading_bars], Decimal("100"), cfg)
    executor = TraceExecutor(feature_container, model_artifacts, api, cfg, logger)

    with simulated_feature_clock(api):
        init_status = executor.initialize()
        if init_status != StatusCode.SYNC_SUCCESS:
            raise RuntimeError(f"Initialization failed: {init_status}")
        while api.cursor < INIT_BARS + args.trading_bars:
            executor.run_once()

    print("expected keys:", list(expected.keys()))
    print("expected shapes:", {key: getattr(value, "shape", None) for key, value in expected.items() if not isinstance(value, dict)})
    compare_prefix("entry ids", expected["test_enters"], executor.enter_ids, limit=args.limit)

    trace_by_timestamp = {row["timestamp"]: row for row in executor.trace}
    missing = [int(idx) for idx in expected["test_enters"] if int(idx) not in set(executor.enter_ids)]
    extra = [int(idx) for idx in executor.enter_ids if int(idx) not in set(map(int, expected["test_enters"].tolist()))]

    print("\nFirst missing expected entries:")
    for idx in missing[: args.limit]:
        print("EXPECTED", expected_row(expected, idx, start_ts))
        print("LIVE    ", summarize_live_row(trace_by_timestamp.get(idx, "not evaluated as live candidate"), expected, start_ts))

    print("\nFirst extra live entries:")
    for idx in extra[: args.limit]:
        print("EXPECTED", expected_row(expected, idx, start_ts))
        print("LIVE    ", summarize_live_row(trace_by_timestamp.get(idx, "not traced"), expected, start_ts))

    common_entry_timestamps = sorted(set(map(int, expected["test_enters"].tolist())) & set(executor.enter_ids))
    print("\nFirst common entries with feature/prob deltas:")
    for timestamp in common_entry_timestamps[: args.limit]:
        print("EXPECTED", expected_row(expected, timestamp, start_ts))
        print("LIVE    ", summarize_live_row(trace_by_timestamp[timestamp], expected, start_ts))

    expected_candidate_ids = set()
    for rel, trans_value in enumerate(expected["trans_types"]):
        if int(trans_value) != 0:
            expected_candidate_ids.add(start_ts + rel * 60)
    actual_candidate_ids = set(trace_by_timestamp)
    print("\nFX candidate rows: expected=%s actual=%s common=%s only_expected=%s only_actual=%s" % (
        len(expected_candidate_ids),
        len(actual_candidate_ids),
        len(expected_candidate_ids & actual_candidate_ids),
        len(expected_candidate_ids - actual_candidate_ids),
        len(actual_candidate_ids - expected_candidate_ids),
    ))
    print("  first expected candidates missing live:", sorted(expected_candidate_ids - actual_candidate_ids)[: args.limit])
    print("  first live candidates not in expected:", sorted(actual_candidate_ids - expected_candidate_ids)[: args.limit])


if __name__ == "__main__":
    main()
