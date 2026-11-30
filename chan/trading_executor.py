"""Fresh-kline entry decisions and per-order lifecycle management."""

import time
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

import torch

from chan.config.settings import Config
from chan.models.decision_model import DecisionModel, build_decision_input, get_tp_rate_grid
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import FEAT_NUM, SEC_IN_MIN, FeatureCalculationResult, StatusCode, TradeStatus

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
class TradeDecision:
    should_close: bool
    should_enter: bool
    trade_status: TradeStatus
    transition_type: str | None
    feature_result: FeatureCalculationResult
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    close_reason: str | None = None
    account_balance: Decimal | None = None
    position_id: str | None = None
    order_size: int | None = None
    system_status: StatusCode = StatusCode.RUNNING
    action_index: int | None = None
    entry_price: float | None = None


@dataclass(frozen=True)
class OpenPosition:
    position_id: str
    trade_status: TradeStatus
    transition_type: str | None
    entry_idx: int | None
    account_balance: Decimal | None
    order_size: int | None = None
    submitted_at: float | None = None
    entry_pending: bool = False
    exit_reason: str | None = None


class TradingExecutor:
    def __init__(
        self,
        feature_container: FeatureContainer,
        model: DecisionModel | None,
        rest_api: TradingRestApi,
        cfg: Config,
        logger,
    ):
        self.feature_container = feature_container
        self.model = model
        self.tp_rate_grid = None if model is None else get_tp_rate_grid(model)
        self.tp_num_thresholds = 0 if self.tp_rate_grid is None else self.tp_rate_grid.numel()
        self.rest_api = rest_api
        self.cfg = cfg
        self.logger = logger
        self.open_positions: list[OpenPosition] = []
        self.last_order_status_check_slot = None
        self.is_synced = False
        self.account_balance = None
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
        if isinstance(account, dict):
            self.account_balance = Decimal(str(account[self.cfg.gate_account_balance_field]))
            self.logger.info("Updated futures account balance: %s", self.account_balance)
        return self.account_balance

    def run_once(self):
        now = int(self._execution_time())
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
            self.sync_active_order_status(force=True, now=int(self._execution_time()))
            return self._empty_decision(None)

        return self._evaluate_after_feature_update(new_start_idx=previous_len)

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
            self.sync_active_order_status(force=True, now=int(self._execution_time()))
            return self._empty_decision(None)
        latest_timestamp = int(self.feature_container.timestamps[-1].item())
        if latest_timestamp < previous_minute_ts:
            return self._empty_decision(None)

        self.last_true_kline_decision_minute = previous_minute_ts
        return self._evaluate_after_feature_update(new_start_idx=previous_len)

    def _evaluate_after_feature_update(self, allow_entry=True, new_start_idx=None):
        self.sync_active_order_status(
            force=True,
            now=int(self._execution_time()),
            exit_signal=self._has_long_macd_zero_cross(new_start_idx),
        )
        refresh_decision = self._refresh_if_ready()
        if refresh_decision is not None:
            return refresh_decision

        if not allow_entry:
            return self._empty_decision(None)

        feature_result = self.feature_container.get_current_x()
        if feature_result.features.shape[0] == 0:
            return self._empty_decision(feature_result)

        decision = self.evaluate_entry(feature_result)
        if decision.should_close or decision.should_enter:
            self._execute_trade_decision(decision)
        return decision

    def _has_long_macd_zero_cross(self, new_start_idx=None):
        calculator = getattr(self.feature_container, "cal_ml", None)
        histogram = getattr(calculator, "macd_hist", None)
        if histogram is None or histogram.numel() < 2:
            return False
        start = histogram.numel() - 1 if new_start_idx is None else max(1, new_start_idx)
        signs = torch.sign(histogram[start - 1:])
        return bool(torch.any(torch.abs(signs[1:] - signs[:-1]) == 2))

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
        before_len = len(self.feature_container.timestamps)
        offset = self.feature_container.trim_to_recent(self.cfg.daily_refresh_retain_kline_limit)
        after_len = len(self.feature_container.timestamps)
        self.open_positions.clear()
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

    def evaluate_entry(self, feature_result: FeatureCalculationResult):
        if not feature_result.points or not feature_result.previous_points:
            return self._empty_decision(feature_result)
        if feature_result.previous_features is None or feature_result.macro_recent_4h is None:
            return self._empty_decision(feature_result)

        transition_type = self._get_transition_type(feature_result)
        if transition_type != "t3_t1":
            return self._empty_decision(feature_result, transition_type=transition_type)
        if self.model is None:
            return self._empty_decision(feature_result, transition_type=transition_type)
        with torch.inference_mode():
            action = self.model(build_decision_input(feature_result))
        if isinstance(action, torch.Tensor):
            if action.numel() != 1:
                raise ValueError("Model action_index must be a single integer")
            action = action.item()
        if type(action) is not int or not 0 <= action <= self.tp_num_thresholds:
            raise ValueError(f"Model action_index must be an integer between zero and {self.tp_num_thresholds}")
        decision = replace(
            self._empty_decision(feature_result, transition_type=transition_type),
            action_index=action,
        )
        if action == 0 or len(self.open_positions) >= self.cfg.gate_max_open_positions:
            return decision
        entry_price = Decimal(str(self.feature_container.closes[-1].item()))
        if not entry_price.is_finite() or entry_price <= 0:
            raise ValueError("Entry candle close must be positive and finite")
        tp_rate = Decimal(str(self.tp_rate_grid[action - 1].item()))
        sl_rate = Decimal(str(self.cfg.stop_loss_rate))
        is_long = not feature_result.points[0].is_top
        return replace(
            decision,
            should_enter=True,
            trade_status=TradeStatus.LONG if is_long else TradeStatus.SHORT,
            entry_price=float(entry_price),
            take_profit_price=float(entry_price * (1 + tp_rate if is_long else 1 - tp_rate)),
            stop_loss_price=float(entry_price * (1 - sl_rate if is_long else 1 + sl_rate)),
        )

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
            self._remove_open_position(decision.position_id)
        else:
            self.open_positions.clear()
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
        submitted_at = self._execution_time()
        order = None
        if decision.trade_status == TradeStatus.LONG:
            order = self.rest_api.enter_long(decision)
        elif decision.trade_status == TradeStatus.SHORT:
            order = self.rest_api.enter_short(decision)
        order_id = self._extract_order_id(order)
        order_size = self._extract_order_size(order)
        if self._is_finished_order(order):
            filled_size = self._filled_entry_size(order)
            if filled_size == 0:
                self.logger.info("Maker entry %s finished without a fill: %s", order_id, order.get("finish_as"))
                return
            if filled_size is not None:
                order_size = filled_size
        entry_pending = not self._is_finished_order(order)
        self._add_open_position(decision, order_id, order_size, submitted_at, entry_pending)
        self.logger.info(
            "Entered %s on %s with order_id=%s action_index=%s",
            decision.trade_status.name,
            decision.transition_type,
            order_id,
            decision.action_index,
        )

    def sync_active_order_status(self, force=False, now=None, exit_signal=False):
        if not self.open_positions:
            return False
        if not isinstance(self.rest_api, OrderQueryApi):
            return False

        if now is None:
            now = int(self._execution_time())
        deadline_due = any(
            position.submitted_at is not None and (
                now - position.submitted_at >= self.cfg.max_hold_len * SEC_IN_MIN
                or (position.entry_pending and now - position.submitted_at >= SEC_IN_MIN)
            )
            for position in self.open_positions
        )
        retry_due = any(position.exit_reason is not None for position in self.open_positions)
        if not force and not exit_signal and not retry_due and not deadline_due and not self._is_order_status_check_due(now):
            return False
        self.last_order_status_check_slot = self._order_status_check_slot(now)

        retained_positions = []
        for position in self.open_positions:
            retained = self._reconcile_position(position, now, exit_signal)
            if retained is not None:
                retained_positions.append(retained)
        changed = len(retained_positions) != len(self.open_positions) or any(
            (before.order_size, before.entry_pending) != (after.order_size, after.entry_pending)
            for before, after in zip(self.open_positions, retained_positions)
        )
        self.open_positions = retained_positions
        if changed:
            self.refresh_account_balance()
        return changed

    def _reconcile_position(self, position: OpenPosition, now, exit_signal):
        if exit_signal and not position.entry_pending:
            position = replace(position, exit_reason="macd_l_zero_cross")
        age = None if position.submitted_at is None else now - position.submitted_at
        try:
            order = self.rest_api.get_futures_order(position.position_id)
            if exit_signal and isinstance(order, dict) and self._filled_entry_size(order) not in (None, 0):
                position = replace(position, exit_reason="macd_l_zero_cross")
            if isinstance(order, dict) and str(order.get("status", "")).lower() == "open" and (
                (age is not None and age >= SEC_IN_MIN) or position.exit_reason is not None
            ):
                order = self.rest_api.cancel_futures_order(position.position_id)
                if not self._is_finished_order(order):
                    raise RuntimeError("Maker cancellation has not been confirmed")
        except Exception as exc:
            self.logger.warning("Failed to reconcile order %s: %s", position.position_id, exc)
            return position

        if self._is_exchange_closed_order(order):
            self.logger.info("Order %s closed by exchange TP/SL; releasing slot", position.position_id)
            return None
        if not self._is_finished_order(order):
            return position
        filled_size = self._filled_entry_size(order)
        if filled_size is None:
            return position
        if not position.entry_pending and position.order_size is not None:
            remaining = min(abs(filled_size), abs(position.order_size))
            filled_size = remaining if filled_size >= 0 else -remaining
        if filled_size == 0:
            self.logger.info("Maker order %s finished unfilled; releasing slot", position.position_id)
            return None
        position = replace(position, order_size=filled_size, entry_pending=False)
        if exit_signal:
            position = replace(position, exit_reason="macd_l_zero_cross")
        if age is not None and age >= self.cfg.max_hold_len * SEC_IN_MIN and position.exit_reason is None:
            position = replace(position, exit_reason="max_hold_len")
        return self._market_close_position(position) if position.exit_reason else position

    def _market_close_position(self, position: OpenPosition):
        decision = replace(
            self._empty_decision(None, transition_type=position.transition_type),
            should_close=True,
            trade_status=position.trade_status,
            position_id=position.position_id,
            order_size=position.order_size,
            close_reason=position.exit_reason,
        )
        try:
            close = self.rest_api.close_long if position.trade_status == TradeStatus.LONG else self.rest_api.close_short
            order = close(decision)
            if isinstance(order, dict):
                if not self._is_finished_order(order):
                    raise RuntimeError("Market close has not finished")
                remaining = abs(int(order.get("left", 0)))
                if remaining:
                    position = replace(position, order_size=remaining if position.order_size > 0 else -remaining)
                    raise RuntimeError("Market close left unfilled quantity")
                if str(order.get("finish_as", "")).lower() != "filled":
                    raise RuntimeError("Market close was not filled")
        except Exception as exc:
            self.logger.warning("Market close failed for %s reason=%s: %s", position.position_id, position.exit_reason, exc)
            return position
        self.logger.info("Market closed %s reason=%s", position.position_id, position.exit_reason)
        return None

    @staticmethod
    def _is_finished_order(order):
        return isinstance(order, dict) and str(order.get("status", "")).lower() == "finished"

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

    def _execution_time(self):
        clock = getattr(self.rest_api, "get_execution_time", time.time)
        return clock()

    def _add_open_position(self, decision: TradeDecision, order_id, order_size, submitted_at=None, entry_pending=False):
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
            submitted_at=submitted_at,
            entry_pending=entry_pending,
        )
        self.open_positions.append(position)

    def _remove_open_position(self, position_id):
        self.open_positions = [position for position in self.open_positions if position.position_id != position_id]

    @property
    def trade_status(self):
        return self.open_positions[0].trade_status if self.open_positions else TradeStatus.EMPTY

    def _extract_order_id(self, order):
        if isinstance(order, dict):
            return order.get("id")
        return getattr(order, "id", None)

    def _extract_order_size(self, order):
        raw_size = order.get("size") if isinstance(order, dict) else getattr(order, "size", None)
        if raw_size is None:
            return None
        try:
            return int(raw_size)
        except (TypeError, ValueError):
            return None

    def _filled_entry_size(self, order):
        size = self._extract_order_size(order)
        if size is None:
            return None
        if "left" in order:
            filled = max(0, abs(size) - abs(int(order["left"])))
            return filled if size >= 0 else -filled
        return size if str(order.get("finish_as", "")).lower() == "filled" else 0

    def _is_exchange_closed_order(self, order):
        if not self._is_finished_order(order):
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
            feature_result=feature_result,
            account_balance=self.account_balance,
            system_status=system_status,
        )
