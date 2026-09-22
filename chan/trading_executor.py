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
STOP_TASKS = ("if_succ", "big_fail")
FIXED_ENTRY_TASKS = ("if_succ", "sig_succ")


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
    take_profit_price: float | None = None
    close_reason: str | None = None
    passive_sl_trigger_idx: int | None = None
    account_balance: Decimal | None = None
    position_id: str | None = None
    order_size: int | None = None
    entry_group: str | None = None
    close_fraction: float | None = None
    system_status: StatusCode = StatusCode.RUNNING


@dataclass(frozen=True)
class OpenPosition:
    position_id: str
    trade_status: TradeStatus
    transition_type: str | None
    entry_idx: int | None
    account_balance: Decimal | None
    order_size: int | None = None
    passive_sl_boundary: float | None = None
    passive_sl_next_check_idx: int | None = None
    active_macd_exit_sign: int | None = None
    active_macd_exit_next_check_idx: int | None = None
    entry_group: str | None = None
    first_tp_ratio: float | None = None
    first_tp_done: bool = False
    active_exit_thresholds: dict | None = None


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
        self.open_positions: list[OpenPosition] = []
        self.last_order_status_check_at = 0.0
        self.last_order_status_check_slot = None
        self.passive_sl_boundary = None
        self.passive_sl_entry_idx = None
        self.passive_sl_next_check_idx = None
        self.active_macd_exit_sign = None
        self.active_macd_exit_transition_type = None
        self.active_macd_exit_next_check_idx = None
        self.is_synced = False
        self.account_balance = None
        self.last_account_snapshot = None
        self.is_refreshing = False
        self.refresh_pending = False
        self.last_refresh_timestamp = None
        self.last_true_kline_decision_minute = None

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
        now = int(time.time())
        refresh_decision = self._refresh_if_ready()
        if refresh_decision is not None:
            return refresh_decision

        self.sync_active_order_status(now=now)
        refresh_decision = self._refresh_if_ready()
        if refresh_decision is not None:
            return refresh_decision

        if self._use_intraminute_true_kline():
            return self._run_intraminute_once(now)

        return self._run_kline_once()

    def _run_kline_once(self):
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

        return self._evaluate_after_feature_update()

    def _run_intraminute_once(self, now: int):
        second = now % SEC_IN_MIN
        if second in self.cfg.intraminute_true_kline_seconds:
            return self._evaluate_true_kline_at_minute_open(now)

        return self._empty_decision(None)

    def _use_intraminute_true_kline(self):
        return bool(self.cfg.intraminute_true_kline_enabled)

    def _evaluate_true_kline_at_minute_open(self, now: int):
        previous_minute_ts = now - (now % SEC_IN_MIN) - SEC_IN_MIN
        if self.last_true_kline_decision_minute == previous_minute_ts:
            return self._empty_decision(None)

        previous_len = len(self.feature_container.timestamps)
        kline_json = self.rest_api.get_kline_data(limit=self.cfg.gate_kline_limit)
        update_status = self.feature_container.update_with_new_kline(kline_json)
        if update_status != StatusCode.SYNC_SUCCESS:
            self.is_synced = False
            return self._empty_decision(None)

        self.is_synced = True
        if len(self.feature_container.timestamps) == previous_len:
            return self._empty_decision(None)
        latest_timestamp = int(self.feature_container.timestamps[-1].item())
        if latest_timestamp < previous_minute_ts:
            return self._empty_decision(None)

        self.last_true_kline_decision_minute = previous_minute_ts
        return self._evaluate_after_feature_update()

    def _evaluate_after_feature_update(self, allow_entry=True):
        refresh_decision = self._refresh_if_ready()
        if refresh_decision is not None:
            return refresh_decision

        max_hold_decision = self.evaluate_max_holding_time()
        if max_hold_decision.should_close:
            self._execute_trade_decision(max_hold_decision)
            return max_hold_decision

        active_macd_exit_decision = self.evaluate_active_macd_exit()
        if active_macd_exit_decision.should_close:
            self._execute_trade_decision(active_macd_exit_decision)
            return active_macd_exit_decision

        passive_stop_decision = self.evaluate_passive_stop()
        if passive_stop_decision.should_close:
            self._execute_trade_decision(passive_stop_decision)
            return passive_stop_decision

        if not allow_entry:
            return self._empty_decision(None)

        feature_result = self.feature_container.get_current_x()
        if feature_result.features.shape[0] == 0:
            return self._empty_decision(feature_result)

        active_threshold_exit_decision = self.evaluate_active_threshold_exit(feature_result)
        if active_threshold_exit_decision.should_close:
            self._execute_trade_decision(active_threshold_exit_decision)
            return active_threshold_exit_decision

        decision = self.evaluate_entry(feature_result)
        if decision.should_close or decision.should_enter:
            self._execute_trade_decision(decision)
        return decision

    def _handle_unsynced_runtime(self, update_status):
        if not self.open_positions:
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

        self.logger.warning("Runtime kline resync failed for %s seconds while holding %s position(s); closing first position", self.cfg.sync_holding_retry_seconds, len(self.open_positions))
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
        position = self.open_positions[0] if self.open_positions else None
        return TradeDecision(
            should_close=True,
            should_enter=False,
            trade_status=TradeStatus.EMPTY if position is None else position.trade_status,
            transition_type=None if position is None else position.transition_type,
            predictions={},
            thresholds={},
            feature_result=FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            ),
            close_reason="sync_lost",
            account_balance=self.account_balance,
            position_id=None if position is None else position.position_id,
            order_size=None if position is None else position.order_size,
        )

    def _refresh_if_ready(self):
        if not self._is_refresh_due():
            return None
        self.refresh_pending = True
        if self.open_positions:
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
            self._clear_active_macd_exit_state()
            self.open_positions.clear()
            self._sync_legacy_position_state()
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

    def evaluate_active_macd_exit(self):
        macd_l = self.feature_container.cal_ml.macd_hist
        end_idx = len(macd_l)
        updated_positions = []
        for position in self.open_positions:
            if position.active_macd_exit_sign is None or position.active_macd_exit_next_check_idx is None:
                updated_positions.append(position)
                continue

            start_idx = max(position.active_macd_exit_next_check_idx, 1)
            for idx in range(start_idx, end_idx):
                prev_sign = int(torch.sign(macd_l[idx - 1]).item())
                curr_sign = int(torch.sign(macd_l[idx]).item())
                if prev_sign == position.active_macd_exit_sign and curr_sign == -position.active_macd_exit_sign:
                    if position.first_tp_ratio is not None and position.first_tp_ratio < 1.0 and not position.first_tp_done:
                        partial_position = replace(position, first_tp_done=True, active_macd_exit_next_check_idx=idx + 1)
                        decision = self._first_take_profit_decision(position, idx)
                        updated_positions.append(partial_position)
                        self.open_positions = updated_positions + self.open_positions[len(updated_positions):]
                        self._sync_legacy_position_state()
                        return decision
                    self.open_positions = updated_positions + self.open_positions[len(updated_positions) + 1:]
                    self._sync_legacy_position_state()
                    return self._active_macd_exit_decision(position, idx)

            updated_positions.append(replace(position, active_macd_exit_next_check_idx=end_idx))
        self.open_positions = updated_positions
        self._sync_legacy_position_state()
        return self._empty_decision(None)

    def _first_take_profit_decision(self, position: OpenPosition, trigger_idx):
        close_order_size = self._partial_order_size(position.order_size, position.first_tp_ratio)
        close_fraction = 1.0 if close_order_size == position.order_size else float(position.first_tp_ratio or 1.0)
        return TradeDecision(
            should_close=True,
            should_enter=False,
            trade_status=position.trade_status,
            transition_type=position.transition_type,
            predictions={},
            thresholds={},
            feature_result=FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            ),
            close_reason="first_take_profit",
            passive_sl_trigger_idx=trigger_idx,
            account_balance=self.account_balance,
            position_id=position.position_id,
            order_size=close_order_size,
            entry_group=position.entry_group,
            close_fraction=close_fraction,
        )

    def _partial_order_size(self, order_size: int | None, ratio: float | None):
        if order_size is None or ratio is None or ratio >= 1.0:
            return order_size
        abs_size = abs(int(order_size))
        close_abs_size = max(1, int(abs_size * ratio))
        if close_abs_size >= abs_size:
            return order_size
        return close_abs_size if order_size > 0 else -close_abs_size

    def _active_macd_exit_decision(self, position: OpenPosition, trigger_idx):
        return TradeDecision(
            should_close=True,
            should_enter=False,
            trade_status=position.trade_status,
            transition_type=position.transition_type,
            predictions={},
            thresholds={},
            feature_result=FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            ),
            close_reason="macd_l_zero_cross",
            passive_sl_trigger_idx=trigger_idx,
            account_balance=self.account_balance,
            position_id=position.position_id,
            order_size=position.order_size,
            entry_group=position.entry_group,
        )

    def evaluate_active_threshold_exit(self, feature_result: FeatureCalculationResult):
        if not self.open_positions or feature_result.features.shape[0] == 0 or not feature_result.points or not feature_result.previous_points:
            return self._empty_decision(feature_result)
        transition_type = self._get_transition_type(feature_result)
        fx_type = self._get_fx_type(feature_result)
        for idx, position in enumerate(self.open_positions):
            if not position.first_tp_done or not position.active_exit_thresholds:
                continue
            if position.trade_status == TradeStatus.LONG and fx_type != "top":
                continue
            if position.trade_status == TradeStatus.SHORT and fx_type != "bot":
                continue
            thresholds = self._get_thresholds_for_current_fx(position.active_exit_thresholds, transition_type, fx_type, tasks=STOP_TASKS)
            if thresholds is None:
                continue
            predictions = self._predict_tasks(feature_result, transition_type, fx_type, tasks=STOP_TASKS)
            if any(task in predictions and predictions[task].prob >= thresholds[task] for task in STOP_TASKS):
                position = self.open_positions.pop(idx)
                self._sync_legacy_position_state()
                return TradeDecision(
                    should_close=True,
                    should_enter=False,
                    trade_status=position.trade_status,
                    transition_type=position.transition_type,
                    predictions=predictions,
                    thresholds=thresholds,
                    feature_result=feature_result,
                    close_reason="active_threshold_exit",
                    account_balance=self.account_balance,
                    position_id=position.position_id,
                    order_size=position.order_size,
                    entry_group=position.entry_group,
                )
        return self._empty_decision(feature_result)

    def evaluate_passive_stop(self):
        end_idx = len(self.feature_container.timestamps)
        updated_positions = []
        for position in self.open_positions:
            if position.passive_sl_boundary is None or position.passive_sl_next_check_idx is None:
                updated_positions.append(position)
                continue

            start_idx = max(position.passive_sl_next_check_idx, 0)
            for idx in range(start_idx, end_idx):
                macd_value = float(self.feature_container.cal_ml.macd_hist[idx].item())
                if position.trade_status == TradeStatus.LONG:
                    if macd_value > 0:
                        position = replace(position, passive_sl_boundary=None, passive_sl_next_check_idx=None)
                        break
                    if float(self.feature_container.lows[idx].item()) < position.passive_sl_boundary:
                        self.open_positions = updated_positions + self.open_positions[len(updated_positions) + 1:]
                        self._sync_legacy_position_state()
                        return self._passive_stop_decision(position, idx)
                elif position.trade_status == TradeStatus.SHORT:
                    if macd_value < 0:
                        position = replace(position, passive_sl_boundary=None, passive_sl_next_check_idx=None)
                        break
                    if float(self.feature_container.highs[idx].item()) > position.passive_sl_boundary:
                        self.open_positions = updated_positions + self.open_positions[len(updated_positions) + 1:]
                        self._sync_legacy_position_state()
                        return self._passive_stop_decision(position, idx)
            else:
                position = replace(position, passive_sl_next_check_idx=end_idx)
            updated_positions.append(position)

        self.open_positions = updated_positions
        self._sync_legacy_position_state()
        return self._empty_decision(None)

    def _passive_stop_decision(self, position: OpenPosition, trigger_idx):
        return TradeDecision(
            should_close=True,
            should_enter=False,
            trade_status=position.trade_status,
            transition_type=position.transition_type,
            predictions={},
            thresholds={},
            feature_result=FeatureCalculationResult(
                features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                candidate_ids=torch.empty(0, dtype=torch.long),
            ),
            close_reason="passive_sl",
            stop_loss_price=position.passive_sl_boundary,
            passive_sl_trigger_idx=trigger_idx,
            account_balance=self.account_balance,
            position_id=position.position_id,
            order_size=position.order_size,
        )

    def evaluate_max_holding_time(self):
        if not self.open_positions or len(self.feature_container.timestamps) == 0:
            return self._empty_decision(None)
        latest_idx = len(self.feature_container.timestamps) - 1
        for idx, position in enumerate(self.open_positions):
            if position.entry_idx is None:
                continue
            if latest_idx - position.entry_idx >= self.cfg.max_holding_minutes:
                self.open_positions.pop(idx)
                self._sync_legacy_position_state()
                return TradeDecision(
                    should_close=True,
                    should_enter=False,
                    trade_status=position.trade_status,
                    transition_type=position.transition_type,
                    predictions={},
                    thresholds={},
                    feature_result=FeatureCalculationResult(
                        features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
                        candidate_ids=torch.empty(0, dtype=torch.long),
                    ),
                    close_reason="max_holding_time",
                    account_balance=self.account_balance,
                    position_id=position.position_id,
                    order_size=position.order_size,
                )
        return self._empty_decision(None)

    def evaluate_entry(self, feature_result: FeatureCalculationResult):
        if not feature_result.points or not feature_result.previous_points:
            return self._empty_decision(feature_result)
        if feature_result.previous_features is None or feature_result.previous_label_known is None:
            return self._empty_decision(feature_result)

        transition_type = self._get_transition_type(feature_result)
        fx_type = self._get_fx_type(feature_result)
        enter_thresholds = self._get_thresholds_for_current_fx(self.cfg.enter_threshold, transition_type, fx_type)
        if enter_thresholds is None:
            return self._empty_decision(feature_result, transition_type=transition_type)

        predictions = self._predict_tasks(feature_result, transition_type, fx_type)
        if len(self.open_positions) >= self.cfg.gate_max_open_positions:
            return self._empty_decision(feature_result, transition_type=transition_type)

        should_enter = self._is_entry_signal(predictions, enter_thresholds, transition_type, fx_type, feature_result)
        entry_group = self._classify_grouped_bot_entry(predictions, transition_type, fx_type)
        if self._get_grouped_bot_entry_rule(transition_type, fx_type) is not None:
            should_enter = entry_group is not None
        trade_status = TradeStatus.EMPTY
        fx_extreme_price = None
        stop_loss_price = None
        take_profit_price = None
        if should_enter:
            trade_status = self._get_entry_trade_status(feature_result)
            fx_extreme_price = self._get_entry_reference_price(feature_result, transition_type, fx_type)
            stop_loss_price = self._get_stop_loss_price(trade_status, fx_extreme_price, transition_type, fx_type)
            take_profit_price = self._get_take_profit_price(trade_status, fx_extreme_price, transition_type, fx_type)
            if entry_group is not None:
                stop_loss_price = self._get_grouped_bot_stop_loss_price(feature_result, fx_extreme_price, transition_type, fx_type)
                take_profit_price = None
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
            take_profit_price=take_profit_price,
            account_balance=self.account_balance,
            entry_group=entry_group,
        )

    def _is_entry_signal(self, predictions, thresholds, transition_type, fx_type, feature_result):
        if self._get_grouped_bot_entry_rule(transition_type, fx_type) is not None:
            return self._classify_grouped_bot_entry(predictions, transition_type, fx_type) is not None
        fixed_rule = self._get_fixed_entry_rule(transition_type, fx_type)
        t3_t1_rule = self._get_t3_t1_entry_rule(transition_type, fx_type)
        tasks = FIXED_ENTRY_TASKS if fixed_rule is not None or t3_t1_rule is not None else ENTRY_TASKS
        if not all(task in predictions and predictions[task].prob >= thresholds[task] for task in tasks):
            return False
        if fixed_rule is not None:
            return self._is_entry_price_change_allowed(feature_result, fixed_rule)
        if t3_t1_rule is not None:
            return self._is_t3_t1_profit_space_allowed(feature_result, fx_type, t3_t1_rule)
        return True

    def _classify_grouped_bot_entry(self, predictions, transition_type, fx_type):
        if fx_type != "bot" or transition_type not in {"t1_t3", "t3_t3"}:
            return None
        if "if_succ" not in predictions or "sig_succ" not in predictions:
            return None
        if_threshold = self.cfg.enter_threshold["if_succ"][transition_type][fx_type]
        sig_threshold = self.cfg.enter_threshold["sig_succ"][transition_type][fx_type]
        if not isinstance(if_threshold, dict) or not isinstance(sig_threshold, dict):
            return None
        in_fixed = predictions["if_succ"].prob >= if_threshold["fixed"] and predictions["sig_succ"].prob >= sig_threshold["fixed"]
        in_const = predictions["if_succ"].prob >= if_threshold["const"] and predictions["sig_succ"].prob >= sig_threshold["const"]
        if in_fixed and in_const:
            return "A"
        if in_fixed and not in_const:
            return "B"
        if not in_fixed and in_const:
            return "C"
        return None

    def _is_entry_price_change_allowed(self, feature_result, fixed_rule):
        if feature_result.candidate_ids.numel() == 0 or not feature_result.points:
            return False
        current_idx = int(feature_result.candidate_ids[0].item())
        reference_idx = feature_result.points[0].index
        if reference_idx < 0 or current_idx < 0:
            return False
        if current_idx >= len(self.feature_container.closes) or reference_idx >= len(self.feature_container.closes):
            return False
        reference_close = float(self.feature_container.closes[reference_idx].item())
        current_close = float(self.feature_container.closes[current_idx].item())
        if reference_close <= 0:
            return False
        change_pct = abs(current_close - reference_close) * 100.0 / reference_close
        return change_pct < float(fixed_rule["max_price_change_pct"])

    def _is_t3_t1_profit_space_allowed(self, feature_result, fx_type, rule):
        if feature_result.candidate_ids.numel() == 0:
            return False
        current_idx = int(feature_result.candidate_ids[0].item())
        if current_idx < 0 or current_idx >= len(self.feature_container.closes):
            return False
        current_close = float(self.feature_container.closes[current_idx].item())
        if current_close <= 0:
            return False

        trade_status = TradeStatus.SHORT if fx_type == "top" else TradeStatus.LONG
        take_profit_price = self._get_t3_t1_take_profit_price(trade_status, current_idx)
        if take_profit_price is None:
            return False
        profit_space_pct = abs(current_close - take_profit_price) * 100.0 / current_close
        return profit_space_pct > float(rule["min_profit_space_pct"])

    def _predict_tasks(self, feature_result: FeatureCalculationResult, transition_type: str, fx_type: str, tasks=ENTRY_TASKS):
        predictions = {}
        for task in tasks:
            artifact = self._get_model_artifact(transition_type, task)
            if artifact is None:
                continue
            artifact = cast(LiveModelArtifact, artifact)
            out = artifact.predict_transition(
                prev_features=feature_result.previous_features,
                curr_features=feature_result.features,
                prev_label_known=feature_result.previous_label_known,
                current_fx_type=fx_type,
            )
            logit = out["curr_binary_logit"].detach().cpu().reshape(-1)[0]
            prob = torch.sigmoid(logit)
            predictions[task] = ModelPrediction(logit=float(logit.item()), prob=float(prob.item()))
        return predictions

    def _get_fx_type(self, feature_result: FeatureCalculationResult):
        return "top" if feature_result.points[0].is_top else "bot"

    def _get_thresholds_for_current_fx(self, thresholds_by_task, transition_type, fx_type, tasks=ENTRY_TASKS):
        if thresholds_by_task is None:
            return None
        selected = {}
        for task in tasks:
            task_thresholds = thresholds_by_task.get(task, {})
            transition_thresholds = task_thresholds.get(transition_type, {}) if isinstance(task_thresholds, dict) else {}
            threshold = transition_thresholds.get(fx_type) if isinstance(transition_thresholds, dict) else None
            if isinstance(threshold, dict):
                threshold = threshold.get("fixed", threshold.get("const"))
            if threshold is not None:
                selected[task] = threshold
        return selected or None

    def _get_model_artifact(self, transition_type, task):
        transition_artifacts = self.model_artifacts.get(transition_type)
        if isinstance(transition_artifacts, dict):
            return transition_artifacts.get(task)
        return None

    def _execute_trade_decision(self, decision: TradeDecision):
        if decision.should_close:
            self._close_trade(decision)
        if decision.should_enter:
            self._enter_trade(decision)

    def _close_trade(self, decision: TradeDecision):
        closing_status = decision.trade_status
        order = None
        if closing_status == TradeStatus.LONG:
            order = self.rest_api.close_long(decision)
        elif closing_status == TradeStatus.SHORT:
            order = self.rest_api.close_short(decision)
        if decision.position_id is not None:
            if decision.close_fraction is not None and decision.close_fraction < 1.0:
                self._reduce_open_position_order_size(decision.position_id, decision.order_size)
            else:
                self._remove_open_position(decision.position_id)
        else:
            self.open_positions.clear()
        self.last_order_status_check_at = 0.0
        self._sync_legacy_position_state()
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
        order_id = self._extract_order_id(order)
        order_size = self._extract_order_size(order, decision.trade_status)
        self._add_open_position(decision, order_id, order_size)
        self.last_order_status_check_at = 0.0
        self.logger.info(
            "Entered %s on %s with order_id=%s probs=%s",
            decision.trade_status.name,
            decision.transition_type,
            order_id,
            {task: pred.prob for task, pred in decision.predictions.items()},
        )

    def sync_active_order_status(self, force=False, now=None):
        if not self.open_positions:
            return False
        if not isinstance(self.rest_api, OrderQueryApi):
            return False

        if now is None:
            now = int(time.time())
        if not force and not self._is_order_status_check_due(now):
            return False
        self.last_order_status_check_at = time.monotonic()
        self.last_order_status_check_slot = self._order_status_check_slot(now)

        closed_any = False
        retained_positions = []
        for position in self.open_positions:
            try:
                order = self.rest_api.get_futures_order(position.position_id)
            except Exception as exc:
                self.logger.warning("Failed to query active Gate.io order %s: %s", position.position_id, exc)
                retained_positions.append(position)
                continue

            if self._is_stop_loss_closed_order(order):
                self.logger.info("Active Gate.io order %s closed by Gate TP/SL; removing position slot", position.position_id)
                closed_any = True
                continue
            retained_positions.append(position)

        if closed_any:
            self.open_positions = retained_positions
            self._sync_legacy_position_state()
            self.refresh_account_balance()
        return closed_any

    def _is_order_status_check_due(self, now: int):
        interval = max(1, int(self.cfg.gate_order_status_check_interval_seconds))
        offset = int(self.cfg.gate_order_status_check_second_offset) % interval
        second = now % SEC_IN_MIN
        if second % interval != offset:
            return False
        slot = self._order_status_check_slot(now)
        return slot != self.last_order_status_check_slot

    def _order_status_check_slot(self, now: int):
        return int(now) // max(1, int(self.cfg.gate_order_status_check_interval_seconds))

    def _with_passive_stop_state(self, position: OpenPosition, decision: TradeDecision):
        if not decision.feature_result.points:
            return position
        current_point = decision.feature_result.points[0]
        if current_point.point_type != TradingPointType.T3:
            return position
        if decision.feature_result.candidate_ids.numel() == 0:
            return position
        candidate_idx = int(decision.feature_result.candidate_ids[0].item())
        if candidate_idx >= len(self.feature_container.cal_ml.dist2X):
            return position
        dist_to_cross = int(self.feature_container.cal_ml.dist2X[candidate_idx].item())
        if dist_to_cross < 0:
            return position
        start_idx = max(0, candidate_idx - dist_to_cross)
        end_idx = candidate_idx + 1
        macd_value = float(self.feature_container.cal_ml.macd_hist[candidate_idx].item())
        if decision.trade_status == TradeStatus.LONG and macd_value < 0:
            passive_sl_boundary = float(self.feature_container.lows[start_idx:end_idx].min().item())
        elif decision.trade_status == TradeStatus.SHORT and macd_value > 0:
            passive_sl_boundary = float(self.feature_container.highs[start_idx:end_idx].max().item())
        else:
            return position
        return replace(
            position,
            passive_sl_boundary=passive_sl_boundary,
            passive_sl_next_check_idx=candidate_idx + 1,
        )

    def _clear_passive_stop_state(self):
        self.passive_sl_boundary = None
        self.passive_sl_entry_idx = None
        self.passive_sl_next_check_idx = None

    def _with_active_macd_exit_state(self, position: OpenPosition, decision: TradeDecision):
        if decision.transition_type != "t3_t1" and decision.entry_group is None:
            return position
        if decision.feature_result.candidate_ids.numel() == 0:
            return position
        candidate_idx = int(decision.feature_result.candidate_ids[0].item())
        if candidate_idx < 0 or candidate_idx >= len(self.feature_container.cal_ml.macd_hist):
            return position
        macd_sign = int(torch.sign(self.feature_container.cal_ml.macd_hist[candidate_idx]).item())
        if macd_sign == 0:
            return position
        return replace(
            position,
            active_macd_exit_sign=macd_sign,
            active_macd_exit_next_check_idx=candidate_idx + 1,
        )

    def _with_grouped_bot_state(self, position: OpenPosition, decision: TradeDecision):
        if decision.entry_group is None or decision.transition_type is None:
            return position
        rule = self._get_grouped_bot_entry_rule(decision.transition_type, "bot")
        if rule is None:
            return position
        first_tp_ratio = float(rule["first_tp"].get(decision.entry_group, 1.0))
        exit_key = f"enter_{decision.transition_type}_bot"
        active_exit_thresholds = self.cfg.grouped_bot_active_exit_thresholds.get(exit_key, {}).get(decision.entry_group)
        return replace(
            position,
            first_tp_ratio=first_tp_ratio,
            active_exit_thresholds=active_exit_thresholds if isinstance(active_exit_thresholds, dict) else None,
        )

    def _clear_active_macd_exit_state(self):
        self.active_macd_exit_sign = None
        self.active_macd_exit_transition_type = None
        self.active_macd_exit_next_check_idx = None

    def _add_open_position(self, decision: TradeDecision, order_id, order_size):
        position_id = str(order_id or f"local-{time.time_ns()}")
        entry_idx = None
        if decision.feature_result.candidate_ids.numel() > 0:
            entry_idx = int(decision.feature_result.candidate_ids[0].item())

        position = OpenPosition(
            position_id=position_id,
            trade_status=decision.trade_status,
            transition_type=decision.transition_type,
            entry_idx=entry_idx,
            account_balance=decision.account_balance,
            order_size=order_size,
            entry_group=decision.entry_group,
        )
        position = self._with_passive_stop_state(position, decision)
        position = self._with_grouped_bot_state(position, decision)
        position = self._with_active_macd_exit_state(position, decision)
        self.open_positions.append(position)
        self._sync_legacy_position_state()

    def _remove_open_position(self, position_id):
        self.open_positions = [position for position in self.open_positions if position.position_id != position_id]
        self._sync_legacy_position_state()

    def _reduce_open_position_order_size(self, position_id, closed_order_size):
        if closed_order_size is None:
            self._remove_open_position(position_id)
            return
        updated_positions = []
        for position in self.open_positions:
            if position.position_id != position_id or position.order_size is None:
                updated_positions.append(position)
                continue
            remaining_size = position.order_size - closed_order_size
            if remaining_size != 0:
                updated_positions.append(replace(position, order_size=remaining_size, first_tp_done=True))
        self.open_positions = updated_positions
        self._sync_legacy_position_state()

    def _sync_legacy_position_state(self):
        if not self.open_positions:
            self.trade_status = TradeStatus.EMPTY
            self.active_order_id = None
            self._clear_passive_stop_state()
            self._clear_active_macd_exit_state()
            return

        first_position = self.open_positions[0]
        self.trade_status = first_position.trade_status
        self.active_order_id = first_position.position_id
        self.passive_sl_boundary = first_position.passive_sl_boundary
        self.passive_sl_next_check_idx = first_position.passive_sl_next_check_idx
        self.active_macd_exit_sign = first_position.active_macd_exit_sign
        self.active_macd_exit_transition_type = first_position.transition_type if first_position.active_macd_exit_sign is not None else None
        self.active_macd_exit_next_check_idx = first_position.active_macd_exit_next_check_idx

    def _extract_order_id(self, order):
        if isinstance(order, dict):
            return order.get("id")
        return getattr(order, "id", None)

    def _extract_order_size(self, order, trade_status):
        raw_size = order.get("size") if isinstance(order, dict) else getattr(order, "size", None)
        if raw_size is None:
            return None
        try:
            return int(raw_size)
        except (TypeError, ValueError):
            return None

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

    def _get_entry_reference_price(self, feature_result: FeatureCalculationResult, transition_type: str, fx_type: str):
        if self._get_fixed_entry_rule(transition_type, fx_type) is not None or self._get_t3_t1_entry_rule(transition_type, fx_type) is not None or self._get_grouped_bot_entry_rule(transition_type, fx_type) is not None:
            return float(self.feature_container.closes[feature_result.points[0].index].item())
        return self._get_fx_extreme_price(feature_result)

    def _get_fixed_entry_rule(self, transition_type: str, fx_type: str):
        transition_rules = self.cfg.fixed_entry_rules.get(transition_type, {}) if isinstance(self.cfg.fixed_entry_rules, dict) else {}
        rule = transition_rules.get(fx_type) if isinstance(transition_rules, dict) else None
        return rule if isinstance(rule, dict) else None

    def _get_t3_t1_entry_rule(self, transition_type: str, fx_type: str):
        if transition_type != "t3_t1" or not isinstance(self.cfg.t3_t1_entry_rules, dict):
            return None
        rule = self.cfg.t3_t1_entry_rules.get(fx_type)
        return rule if isinstance(rule, dict) else None

    def _get_grouped_bot_entry_rule(self, transition_type: str, fx_type: str):
        transition_rules = self.cfg.grouped_bot_entry_rules.get(transition_type, {}) if isinstance(self.cfg.grouped_bot_entry_rules, dict) else {}
        rule = transition_rules.get(fx_type) if isinstance(transition_rules, dict) else None
        return rule if isinstance(rule, dict) else None

    def _get_stop_loss_price(self, trade_status: TradeStatus, fx_extreme_price: float, transition_type: str | None = None, fx_type: str | None = None):
        fixed_rule = None if transition_type is None or fx_type is None else self._get_fixed_entry_rule(transition_type, fx_type)
        t3_t1_rule = None if transition_type is None or fx_type is None else self._get_t3_t1_entry_rule(transition_type, fx_type)
        grouped_bot_rule = None if transition_type is None or fx_type is None else self._get_grouped_bot_entry_rule(transition_type, fx_type)
        if fixed_rule is not None:
            stop_loss_threshold = float(fixed_rule["stop_loss_pct"]) / 100.0
        elif t3_t1_rule is not None:
            stop_loss_threshold = float(t3_t1_rule["stop_loss_pct"]) / 100.0
        elif grouped_bot_rule is not None:
            stop_loss_threshold = float(grouped_bot_rule["hard_stop_loss_pct"]) / 100.0
        else:
            stop_loss_threshold = self.cfg.stop_loss_threshold
        if trade_status == TradeStatus.LONG:
            return fx_extreme_price * (1.0 - stop_loss_threshold)
        if trade_status == TradeStatus.SHORT:
            return fx_extreme_price * (1.0 + stop_loss_threshold)
        return None

    def _get_take_profit_price(self, trade_status: TradeStatus, fx_extreme_price: float, transition_type: str | None = None, fx_type: str | None = None):
        if transition_type is not None and fx_type is not None and self._get_grouped_bot_entry_rule(transition_type, fx_type) is not None:
            return None
        if transition_type == "t3_t1" and fx_type is not None:
            return self._get_t3_t1_take_profit_price(trade_status)
        fixed_rule = None if transition_type is None or fx_type is None else self._get_fixed_entry_rule(transition_type, fx_type)
        take_profit_threshold = float(fixed_rule["take_profit_pct"]) / 100.0 if fixed_rule is not None else self.cfg.take_profit_threshold
        if trade_status == TradeStatus.LONG:
            return fx_extreme_price * (1.0 + take_profit_threshold)
        if trade_status == TradeStatus.SHORT:
            return fx_extreme_price * (1.0 - take_profit_threshold)
        return None

    def _get_grouped_bot_stop_loss_price(self, feature_result: FeatureCalculationResult, reference_close: float, transition_type: str, fx_type: str):
        rule = self._get_grouped_bot_entry_rule(transition_type, fx_type)
        if rule is None or feature_result.candidate_ids.numel() == 0:
            return self._get_stop_loss_price(TradeStatus.LONG, reference_close, transition_type, fx_type)
        current_idx = int(feature_result.candidate_ids[0].item())
        start_idx = self._last_macd_l_cross_idx(current_idx)
        constrained_stop = float(self.feature_container.lows[start_idx:current_idx + 1].min().item())
        hard_stop = reference_close * (1.0 - float(rule["hard_stop_loss_pct"]) / 100.0)
        return max(constrained_stop, hard_stop)

    def _get_t3_t1_take_profit_price(self, trade_status: TradeStatus, current_idx: int | None = None):
        if current_idx is None:
            current_idx = len(self.feature_container.cal_ml.macd_hist) - 1
        if current_idx < 0:
            return None
        start_idx = self._last_macd_l_cross_idx(current_idx)
        if trade_status == TradeStatus.LONG:
            return float(self.feature_container.highs[start_idx:current_idx + 1].max().item())
        if trade_status == TradeStatus.SHORT:
            return float(self.feature_container.lows[start_idx:current_idx + 1].min().item())
        return None

    def _last_macd_l_cross_idx(self, current_idx: int):
        dist2x = self.feature_container.cal_ml.dist2X
        if current_idx < dist2x.numel() and int(dist2x[current_idx].item()) >= 0:
            return max(0, current_idx - int(dist2x[current_idx].item()))

        macd_l = self.feature_container.cal_ml.macd_hist
        for idx in range(min(current_idx, len(macd_l) - 1), 0, -1):
            prev_sign = int(torch.sign(macd_l[idx - 1]).item())
            curr_sign = int(torch.sign(macd_l[idx]).item())
            if prev_sign != 0 and curr_sign != 0 and prev_sign != curr_sign:
                return idx
        return 0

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
