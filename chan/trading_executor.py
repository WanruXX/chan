"""Live trading executor skeleton for FX-driven entries."""

import time
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable, cast

import torch

from chan.config.settings import Config
from chan.models.feature_encoders import LiveModelArtifact, load_live_model_artifacts_from_config
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import FEAT_NUM, SEC_IN_MIN, FeatureCalculationResult, StatusCode, TradeStatus, TradingPointType


ENTRY_TASKS = ("if_succ", "sig_succ", "big_fail")
STOP_TASKS = ("if_succ_flip", "big_fail")


class TradingRestApi(Protocol):
    def get_kline_data(self, limit=None) -> Any:
        """Return recent 1m kline payload accepted by FeatureContainer.update_with_new_kline."""
        ...

    def enter_long(self, decision: "TradeDecision") -> Any:
        ...

    def enter_short(self, decision: "TradeDecision") -> Any:
        ...

    def close_long(self, decision: "TradeDecision") -> Any:
        ...

    def close_short(self, decision: "TradeDecision") -> Any:
        ...


@runtime_checkable
class OrderQueryApi(Protocol):
    def get_futures_order(self, order_id):
        ...


@runtime_checkable
class AccountQueryApi(Protocol):
    def get_futures_account(self):
        ...


@dataclass(frozen=True)
class ModelPrediction:
    logit: float
    prob: float


@dataclass(frozen=True)
class TradeDecision:
    should_close: bool
    should_enter: bool
    trade_status: TradeStatus
    transition_type: str | None
    predictions: dict[str, ModelPrediction]
    thresholds: dict[str, float]
    feature_result: FeatureCalculationResult
    fx_extreme_price: float | None = None
    stop_loss_price: float | None = None
    close_reason: str | None = None
    passive_sl_trigger_idx: int | None = None
    account_balance: Decimal | None = None
    system_status: StatusCode = StatusCode.RUNNING


class TradingExecutor:
    def __init__(
        self,
        feature_container: FeatureContainer,
        model_artifacts: dict[str, LiveModelArtifact | dict[str, LiveModelArtifact]] | None,
        rest_api: TradingRestApi,
        cfg: Config,
        logger,
    ):
        self.feature_container = feature_container
        self.model_artifacts = model_artifacts or load_live_model_artifacts_from_config(cfg)
        self.rest_api = rest_api
        self.cfg = cfg
        self.logger = logger
        self.trade_status = TradeStatus.EMPTY
        self.active_order_id = None
        self.last_order_status_check_at = 0.0
        self.passive_sl_boundary = None
        self.passive_sl_entry_idx = None
        self.passive_sl_next_check_idx = None
        self.is_synced = False
        self.account_balance = None
        self.last_account_snapshot = None
        self.is_refreshing = False
        self.refresh_pending = False
        self.last_refresh_timestamp = None

    def initialize(self):
        while True:
            try:
                self.refresh_account_balance()
                kline_json = self.rest_api.get_kline_data(limit=self.cfg.gate_init_kline_limit)
                init_status = self.feature_container.init_from_kline(kline_json)
                if init_status == StatusCode.INIT:
                    self.feature_container.init_features()
                    self.is_synced = True
                    self.last_refresh_timestamp = int(self.feature_container.timestamps[-1].item())
                    self.logger.info("Initialized feature container with %s klines", len(self.feature_container.timestamps))
                    return StatusCode.SYNC_SUCCESS
                self.logger.warning("Initial kline sync returned %s; retrying", init_status)
            except Exception as exc:
                self.logger.warning("Initial kline sync failed: %s", exc)
            time.sleep(self.cfg.sync_retry_interval_seconds)

    def refresh_account_balance(self):
        if not isinstance(self.rest_api, AccountQueryApi):
            return self.account_balance
        account = self.rest_api.get_futures_account()
        self.last_account_snapshot = account
        if isinstance(account, dict):
            self.account_balance = Decimal(str(account[self.cfg.gate_account_balance_field]))
            self.logger.info("Updated futures account balance: %s", self.account_balance)
        return self.account_balance

    def run_once(self):
        refresh_decision = self._refresh_if_ready()
        if refresh_decision is not None:
            return refresh_decision

        self.sync_active_order_status()
        refresh_decision = self._refresh_if_ready()
        if refresh_decision is not None:
            return refresh_decision

        previous_len = len(self.feature_container.timestamps)
        kline_json = self.rest_api.get_kline_data()
        update_status = self.feature_container.update_with_new_kline(kline_json)
        if update_status != StatusCode.SYNC_SUCCESS:
            self.is_synced = False
            close_decision = self._handle_unsynced_runtime(update_status)
            if close_decision.should_close:
                self._execute_trade_decision(close_decision)
                return close_decision
            return self._empty_decision(None)
        self.is_synced = True
        if len(self.feature_container.timestamps) == previous_len:
            return self._empty_decision(None)

        refresh_decision = self._refresh_if_ready()
        if refresh_decision is not None:
            return refresh_decision

        passive_stop_decision = self.evaluate_passive_stop()
        if passive_stop_decision.should_close:
            self._execute_trade_decision(passive_stop_decision)
            return passive_stop_decision

        feature_result = self.feature_container.get_current_x()
        if feature_result.features.shape[0] == 0:
            return self._empty_decision(feature_result)

        decision = self.evaluate_entry(feature_result)
        if decision.should_close or decision.should_enter:
            self._execute_trade_decision(decision)
        return decision

    def _handle_unsynced_runtime(self, update_status):
        if self.trade_status == TradeStatus.EMPTY:
            self.logger.warning("Kline sync failed while flat: %s; trading paused until sync recovers", update_status)
            return self._empty_decision(None)

        deadline = time.monotonic() + self.cfg.sync_holding_retry_seconds
        while time.monotonic() < deadline:
            time.sleep(self.cfg.sync_retry_interval_seconds)
            try:
                status = self._attempt_runtime_resync()
            except Exception as exc:
                self.logger.warning("Runtime kline resync attempt failed while holding %s: %s", self.trade_status.name, exc)
                continue
            if status == StatusCode.SYNC_SUCCESS:
                self.is_synced = True
                self.logger.info("Runtime kline resync recovered while holding %s", self.trade_status.name)
                return self._empty_decision(None)

        self.logger.warning("Runtime kline resync failed for %s seconds while holding %s; closing position", self.cfg.sync_holding_retry_seconds, self.trade_status.name)
        return self._emergency_sync_close_decision()

    def _attempt_runtime_resync(self):
        missed_minutes = self._get_missed_minutes()
        limit = max(self.cfg.gate_kline_limit, missed_minutes + 2)
        if missed_minutes > 1:
            limit = max(limit, self.cfg.sync_resync_extra_kline_limit)
        kline_json = self.rest_api.get_kline_data(limit=limit)
        return self.feature_container.update_with_new_kline(kline_json)

    def _get_missed_minutes(self):
        if len(self.feature_container.timestamps) == 0:
            return self.cfg.gate_init_kline_limit
        elapsed_seconds = max(0, int(time.time()) - int(self.feature_container.timestamps[-1].item()))
        return max(1, elapsed_seconds // 60)

    def _emergency_sync_close_decision(self):
        return TradeDecision(
            should_close=True,
            should_enter=False,
            trade_status=TradeStatus.EMPTY,
            transition_type=None,
            predictions={},
            thresholds={},
            feature_result=FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            ),
            close_reason="sync_lost",
            account_balance=self.account_balance,
        )

    def _refresh_if_ready(self):
        if not self._is_refresh_due():
            return None
        self.refresh_pending = True
        if self.trade_status != TradeStatus.EMPTY:
            return None
        return self._refresh_feature_state()

    def _is_refresh_due(self):
        if self.refresh_pending:
            return True
        if self.last_refresh_timestamp is None or len(self.feature_container.timestamps) == 0:
            return False
        latest_timestamp = int(self.feature_container.timestamps[-1].item())
        refresh_seconds = self.cfg.daily_refresh_interval_minutes * SEC_IN_MIN
        return latest_timestamp - self.last_refresh_timestamp >= refresh_seconds

    def _refresh_feature_state(self):
        self.is_refreshing = True
        try:
            before_len = len(self.feature_container.timestamps)
            offset = self.feature_container.trim_to_recent(self.cfg.daily_refresh_retain_kline_limit)
            after_len = len(self.feature_container.timestamps)
            self._clear_passive_stop_state()
            self.active_order_id = None
            self.last_order_status_check_at = 0.0
            self.is_synced = False
            self.refresh_pending = False
            if after_len > 0:
                self.last_refresh_timestamp = int(self.feature_container.timestamps[-1].item())
            self.logger.info(
                "Refreshed feature tensors from %s to %s rows with offset=%s; next run will resync",
                before_len,
                after_len,
                offset,
            )
            return self._empty_decision(None, system_status=StatusCode.REFRESHING)
        finally:
            self.is_refreshing = False

    def evaluate_passive_stop(self):
        if self.trade_status == TradeStatus.EMPTY or self.passive_sl_boundary is None:
            return self._empty_decision(None)
        if self.passive_sl_next_check_idx is None:
            return self._empty_decision(None)

        start_idx = max(self.passive_sl_next_check_idx, 0)
        end_idx = len(self.feature_container.timestamps)
        if start_idx >= end_idx:
            return self._empty_decision(None)

        for idx in range(start_idx, end_idx):
            macd_value = float(self.feature_container.cal_ml.macd_hist[idx].item())
            if self.trade_status == TradeStatus.LONG:
                if macd_value > 0:
                    self._clear_passive_stop_state()
                    return self._empty_decision(None)
                if float(self.feature_container.lows[idx].item()) < self.passive_sl_boundary:
                    self.passive_sl_next_check_idx = idx + 1
                    return self._passive_stop_decision(idx)
            elif self.trade_status == TradeStatus.SHORT:
                if macd_value < 0:
                    self._clear_passive_stop_state()
                    return self._empty_decision(None)
                if float(self.feature_container.highs[idx].item()) > self.passive_sl_boundary:
                    self.passive_sl_next_check_idx = idx + 1
                    return self._passive_stop_decision(idx)

        self.passive_sl_next_check_idx = end_idx
        return self._empty_decision(None)

    def _passive_stop_decision(self, trigger_idx):
        return TradeDecision(
            should_close=True,
            should_enter=False,
            trade_status=TradeStatus.EMPTY,
            transition_type=None,
            predictions={},
            thresholds={},
            feature_result=FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            ),
            close_reason="passive_sl",
            stop_loss_price=self.passive_sl_boundary,
            passive_sl_trigger_idx=trigger_idx,
            account_balance=self.account_balance,
        )

    def evaluate_entry(self, feature_result: FeatureCalculationResult):
        if not feature_result.points or not feature_result.previous_points:
            return self._empty_decision(feature_result)
        if feature_result.previous_features is None or feature_result.previous_label_known is None:
            return self._empty_decision(feature_result)

        transition_type = self._get_transition_type(feature_result)
        enter_thresholds = self.cfg.enter_threshold.get(transition_type)
        if self.trade_status == TradeStatus.EMPTY and enter_thresholds is None:
            return self._empty_decision(feature_result, transition_type=transition_type)

        predictions = self._predict_tasks(feature_result, transition_type)
        if self.trade_status != TradeStatus.EMPTY:
            return self._evaluate_position_management(feature_result, transition_type, predictions, enter_thresholds)

        assert enter_thresholds is not None
        should_enter = self._is_entry_signal(predictions, enter_thresholds)
        trade_status = TradeStatus.EMPTY
        fx_extreme_price = None
        stop_loss_price = None
        if should_enter:
            trade_status = self._get_entry_trade_status(feature_result)
            fx_extreme_price = self._get_fx_extreme_price(feature_result)
            stop_loss_price = self._get_stop_loss_price(trade_status, fx_extreme_price)
        return TradeDecision(
            should_close=False,
            should_enter=should_enter,
            trade_status=trade_status,
            transition_type=transition_type,
            predictions=predictions,
            thresholds=enter_thresholds,
            feature_result=feature_result,
            fx_extreme_price=fx_extreme_price,
            stop_loss_price=stop_loss_price,
            account_balance=self.account_balance,
        )

    def _evaluate_position_management(self, feature_result, transition_type, predictions, enter_thresholds):
        if not self._is_relevant_exit_point(feature_result):
            return self._empty_decision(feature_result, transition_type=transition_type)

        if enter_thresholds is not None and self._is_entry_signal(predictions, enter_thresholds):
            trade_status = self._get_entry_trade_status(feature_result)
            fx_extreme_price = self._get_fx_extreme_price(feature_result)
            return TradeDecision(
                should_close=True,
                should_enter=True,
                trade_status=trade_status,
                transition_type=transition_type,
                predictions=predictions,
                thresholds=enter_thresholds,
                feature_result=feature_result,
                fx_extreme_price=fx_extreme_price,
                stop_loss_price=self._get_stop_loss_price(trade_status, fx_extreme_price),
                close_reason="reverse_entry",
                account_balance=self.account_balance,
            )

        stop_thresholds = self.cfg.stop_loss_thresholds.get(transition_type)
        if stop_thresholds is not None and self._is_stop_signal(predictions, stop_thresholds):
            return TradeDecision(
                should_close=True,
                should_enter=False,
                trade_status=TradeStatus.EMPTY,
                transition_type=transition_type,
                predictions=predictions,
                thresholds=stop_thresholds,
                feature_result=feature_result,
                close_reason="model_stop",
                account_balance=self.account_balance,
            )

        return self._empty_decision(feature_result, transition_type=transition_type)

    def _is_entry_signal(self, predictions, thresholds):
        return all(task in predictions and predictions[task].prob >= thresholds[task] for task in ENTRY_TASKS)

    def _is_stop_signal(self, predictions, thresholds):
        return all(task in predictions and predictions[task].prob >= thresholds[task] for task in STOP_TASKS)

    def _is_relevant_exit_point(self, feature_result):
        current_point = feature_result.points[0]
        if self.trade_status == TradeStatus.LONG:
            return current_point.is_top
        if self.trade_status == TradeStatus.SHORT:
            return not current_point.is_top
        return False

    def _predict_tasks(self, feature_result: FeatureCalculationResult, transition_type: str):
        predictions = {}
        for task in ENTRY_TASKS:
            artifact = self._get_model_artifact(transition_type, task)
            if artifact is None:
                continue
            artifact = cast(LiveModelArtifact, artifact)
            if task == "if_succ" and artifact.is_transition_model:
                out = artifact.predict_transition(
                    prev_features=feature_result.previous_features,
                    prev_self_features=feature_result.previous_features,
                    curr_features=feature_result.features,
                    prev_label_known=feature_result.previous_label_known,
                )
                logit = out["curr_binary_logit"].detach().cpu().reshape(-1)[0]
            else:
                out = artifact.predict_single(feature_result.features)
                logit = out["logits"].detach().cpu().reshape(-1)[0]
            prob = torch.sigmoid(logit)
            predictions[task] = ModelPrediction(logit=float(logit.item()), prob=float(prob.item()))
        return predictions

    def _get_model_artifact(self, transition_type, task):
        transition_artifacts = self.model_artifacts.get(transition_type)
        if isinstance(transition_artifacts, dict):
            return transition_artifacts.get(task)
        return self.model_artifacts.get(task)

    def _execute_trade_decision(self, decision: TradeDecision):
        if decision.should_close:
            self._close_trade(decision)
        if decision.should_enter:
            self._enter_trade(decision)

    def _close_trade(self, decision: TradeDecision):
        closing_status = self.trade_status
        order = None
        if closing_status == TradeStatus.LONG:
            order = self.rest_api.close_long(decision)
        elif closing_status == TradeStatus.SHORT:
            order = self.rest_api.close_short(decision)
        self.trade_status = TradeStatus.EMPTY
        self.active_order_id = None
        self.last_order_status_check_at = 0.0
        self._clear_passive_stop_state()
        self.logger.info(
            "Closed %s on %s reason=%s close_order_id=%s",
            closing_status.name,
            decision.transition_type,
            decision.close_reason,
            self._extract_order_id(order),
        )
        self.refresh_account_balance()

    def _enter_trade(self, decision: TradeDecision):
        decision = replace(decision, account_balance=self.account_balance)
        order = None
        if decision.trade_status == TradeStatus.LONG:
            order = self.rest_api.enter_long(decision)
        elif decision.trade_status == TradeStatus.SHORT:
            order = self.rest_api.enter_short(decision)
        self.trade_status = decision.trade_status
        self.active_order_id = self._extract_order_id(order)
        self.last_order_status_check_at = 0.0
        self._set_passive_stop_state(decision)
        self.logger.info(
            "Entered %s on %s with order_id=%s probs=%s",
            decision.trade_status.name,
            decision.transition_type,
            self.active_order_id,
            {task: pred.prob for task, pred in decision.predictions.items()},
        )

    def sync_active_order_status(self, force=False):
        if self.trade_status == TradeStatus.EMPTY or self.active_order_id is None:
            return False
        if not isinstance(self.rest_api, OrderQueryApi):
            return False

        now = time.monotonic()
        if not force and now - self.last_order_status_check_at < self.cfg.gate_order_status_check_interval_seconds:
            return False
        self.last_order_status_check_at = now

        try:
            order = self.rest_api.get_futures_order(self.active_order_id)
        except Exception as exc:
            self.logger.warning("Failed to query active Gate.io order %s: %s", self.active_order_id, exc)
            return False

        if self._is_stop_loss_closed_order(order):
            self.logger.info("Active Gate.io order %s closed by stop loss; resetting trade state", self.active_order_id)
            self.trade_status = TradeStatus.EMPTY
            self.active_order_id = None
            self._clear_passive_stop_state()
            self.refresh_account_balance()
            return True
        return False

    def _set_passive_stop_state(self, decision: TradeDecision):
        self._clear_passive_stop_state()
        if not decision.feature_result.points:
            return
        current_point = decision.feature_result.points[0]
        if current_point.point_type != TradingPointType.T3:
            return
        if decision.feature_result.candidate_ids.numel() == 0:
            return
        candidate_idx = int(decision.feature_result.candidate_ids[0].item())
        if candidate_idx >= len(self.feature_container.cal_ml.dist2X):
            return
        dist_to_cross = int(self.feature_container.cal_ml.dist2X[candidate_idx].item())
        if dist_to_cross < 0:
            return
        start_idx = max(0, candidate_idx - dist_to_cross)
        end_idx = candidate_idx + 1
        macd_value = float(self.feature_container.cal_ml.macd_hist[candidate_idx].item())
        if decision.trade_status == TradeStatus.LONG and macd_value < 0:
            self.passive_sl_boundary = float(self.feature_container.lows[start_idx:end_idx].min().item())
        elif decision.trade_status == TradeStatus.SHORT and macd_value > 0:
            self.passive_sl_boundary = float(self.feature_container.highs[start_idx:end_idx].max().item())
        else:
            return
        self.passive_sl_entry_idx = candidate_idx
        self.passive_sl_next_check_idx = candidate_idx + 1

    def _clear_passive_stop_state(self):
        self.passive_sl_boundary = None
        self.passive_sl_entry_idx = None
        self.passive_sl_next_check_idx = None

    def _extract_order_id(self, order):
        if isinstance(order, dict):
            return order.get("id")
        return getattr(order, "id", None)

    def _is_stop_loss_closed_order(self, order):
        if not isinstance(order, dict):
            return False
        if str(order.get("status", "")).lower() != "finished":
            return False

        finish_as = str(order.get("finish_as", "")).lower()
        configured_stop_reasons = {reason.lower() for reason in self.cfg.gate_stop_loss_finish_reasons}
        if finish_as in configured_stop_reasons:
            return True

        is_close_order = bool(order.get("is_close") or order.get("is_reduce_only"))
        return is_close_order and finish_as in {"filled", "finished"}

    def _get_transition_type(self, feature_result: FeatureCalculationResult):
        previous_type = feature_result.previous_points[0].point_type.value
        current_type = feature_result.points[0].point_type.value
        return f"{previous_type}_{current_type}"

    def _get_entry_trade_status(self, feature_result: FeatureCalculationResult):
        current_point = feature_result.points[0]
        return TradeStatus.SHORT if current_point.is_top else TradeStatus.LONG

    def _get_fx_extreme_price(self, feature_result: FeatureCalculationResult):
        current_point = feature_result.points[0]
        if current_point.is_top:
            return float(self.feature_container.highs[current_point.index].item())
        return float(self.feature_container.lows[current_point.index].item())

    def _get_stop_loss_price(self, trade_status: TradeStatus, fx_extreme_price: float):
        if trade_status == TradeStatus.LONG:
            return fx_extreme_price * (1.0 - self.cfg.stop_loss_threshold)
        if trade_status == TradeStatus.SHORT:
            return fx_extreme_price * (1.0 + self.cfg.stop_loss_threshold)
        return None

    def _empty_decision(self, feature_result, transition_type=None, system_status=StatusCode.RUNNING):
        if feature_result is None:
            feature_result = FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            )
        return TradeDecision(
            should_close=False,
            should_enter=False,
            trade_status=TradeStatus.EMPTY,
            transition_type=transition_type,
            predictions={},
            thresholds={},
            feature_result=feature_result,
            account_balance=self.account_balance,
            system_status=system_status,
        )
