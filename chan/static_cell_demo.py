"""Gate.io execution for the static-cell policy."""

from __future__ import annotations

import json
import os
import sys
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pickle import UnpicklingError
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from functools import partial
from pathlib import Path
from uuid import uuid4

import torch
from requests import HTTPError, RequestException
from requests.exceptions import JSONDecodeError

from chan.config.settings import Config
from chan.config.runtime import save_model
from chan.gate_funding import GateFundingVenue, futures_is_flat
from chan.gateio_api import GateIoFuturesRestApi, _load_dotenv_if_present
from chan.heartbeat import Heartbeat
from chan.live_milestone import LiveMilestone, MilestoneState, MilestoneStore
from chan.model_loader import load_static_cell_model
from chan.shutdown_control import ShutdownControl
from chan.static_cell_candles import DAY, TIMESTAMP_ORIGIN, decode_candles
from chan.static_cell_v2_replay import margin_coefficient
from chan.static_cell_v2_stream import StaticCellV2Stream
from chan.static_cell_stream import StaticCellStream
from chan.utils.logging_utils import setup_runtime_logger
from chan.utils.utilities import SEC_IN_MIN
from common.data_config import KCol
from policy.policy_v2 import ProductionStaticCellV2


DEMO_HOST = "https://api-testnet.gateapi.io"
LIVE_HOST = "https://api.gateio.ws"
POLL_SECONDS = 1
MEMORY_CHECK_SECONDS = 30
MEMORY_HEADROOM_KIB = 512 * 1024
REPEAT_LOG_SECONDS = 5 * SEC_IN_MIN
UTC_DAY_SECONDS = 24 * 60 * SEC_IN_MIN
LIQUIDATION_CHECK_UTC_SECOND = UTC_DAY_SECONDS - 5 * SEC_IN_MIN + 30
LIQUIDATION_RETRY_SECONDS = 5 * SEC_IN_MIN
LIQUIDATION_CANCEL_RETRY_SECONDS = 5
LIQUIDATION_LOOKUP_BALANCE = Decimal(50)
IMMEDIATE_LIQUIDATION_LOOKUP_BALANCE = Decimal(5)
MAX_ACTIVE_MARGIN_FRACTION = Decimal("0.75")
ENTRY_REJECTION_LABELS = {"FUTURES_BALANCE_NOT_ENOUGH", "SIZE_TOO_SMALL", "SIZE_TOO_LARGE"}
SLOT_ERRORS = (RequestException, RuntimeError, ValueError, TypeError, KeyError, ArithmeticError, IndexError)


@dataclass
class _Lot:
    bar: int
    size: Decimal
    entry_trade: dict
    quoted: bool = False
    exit_order: dict | None = None
    exit_reason: str = "take_profit"
    reported_size: Decimal = Decimal(0)
    reported_notional: Decimal = Decimal(0)
    pending_exit: str | None = None


@dataclass
class _Slot:
    index: int
    entry: dict
    margin_per_contract: Decimal
    hold_deadline: float
    lots: list[_Lot] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    accounted: Decimal = Decimal(0)
    entry_trades: list[dict] = field(default_factory=list)
    exits: list[dict] = field(default_factory=list)
    archived: bool = False
    forced_exit_reason: str | None = None
    emergency: _Lot | None = None
    last_issue_log: dict[str, float] = field(default_factory=dict)
    entry_lookup_missing: bool = False
    liquidation_cancel_retry_at: float = 0.

    def should_log_issue(self, issue: str) -> bool:
        now = time.monotonic()
        last = self.last_issue_log.get(issue)
        if last is not None and now - last < REPEAT_LOG_SECONDS:
            return False
        self.last_issue_log[issue] = now
        return True

    def active_margin(self) -> Decimal:
        if self.emergency is not None:
            order = self.emergency.exit_order
            return (self.emergency.size - (_filled(order) if order else Decimal(0))) * self.margin_per_contract
        pending = abs(Decimal(str(self.entry["left"]))) if self.entry["status"] == "open" else Decimal(0)
        # Reserve confirmed fills even if their trade timestamps have not arrived.
        unaccounted = max(Decimal(0), _filled(self.entry) - self.accounted)
        open_size = sum(
            lot.size - (_filled(lot.exit_order) if lot.exit_order is not None else Decimal(0))
            for lot in self.lots
        )
        return (pending + unaccounted + open_size) * self.margin_per_contract


@dataclass
class _Signal:
    plan: dict
    slots: list[_Slot] = field(default_factory=list)
    crosses: int = 0
    entry_deadline: int | None = None
    exit_deadline: int | None = None
    model: ProductionStaticCellV2 | None = None
    k5_cycle: int | None = None
    k5_deadline: int | None = None


def _filled(order: dict) -> Decimal:
    return abs(Decimal(str(order["size"]))) - abs(Decimal(str(order["left"])))


def _is_order_not_found(exc: HTTPError) -> bool:
    if exc.response is None or exc.response.status_code != 404:
        return False
    try:
        payload = exc.response.json()
    except JSONDecodeError:
        return False
    return isinstance(payload, dict) and payload.get("label") == "ORDER_NOT_FOUND"


def _checked_order(order, *, size: Decimal, order_id=None) -> dict:
    if (not isinstance(order, dict) or order.get("id") is None
            or (order_id is not None and str(order["id"]) != str(order_id))
            or order.get("status") not in ("open", "finished")
            or Decimal(str(order["size"])) != size
            or not 0 <= _filled(order) <= abs(size)):
        raise ValueError("Unconfirmed Gate.io order status or quantity")
    return order


class StaticCellExecutor:
    def __init__(self, api, model, logger, archive_path: Path | None = None, *, live: bool = False,
                 milestone: LiveMilestone | None = None):
        if api.cfg.gate_host != (LIVE_HOST if live else DEMO_HOST):
            raise ValueError("Gate.io host does not match the selected static-cell execution mode")
        self.api = api
        self.live = live
        self.model = model
        self.logger = logger
        self.archive_path = archive_path
        if api.cfg.max_hold_len <= 0:
            raise ValueError("max_hold_len must be positive")
        self.max_hold_seconds = api.cfg.max_hold_len * SEC_IN_MIN
        self.signals: dict[int, _Signal] = {}
        self.closes: dict[int, float] = {}
        self.scheduled_stop = False
        self.operator_entries_paused = False
        self.operator_cancel_pending = False
        self.operator_heartbeat_paused = False
        self.model_update_paused = False
        self.milestone = milestone
        self._milestone_check_failed = False
        self._milestone_error_log = 0.
        self._next_daily_liquidation_check = 0
        if milestone is not None:
            now = int(time.time())
            self._next_daily_liquidation_check = now - now % UTC_DAY_SECONDS + LIQUIDATION_CHECK_UTC_SECOND
            if self._next_daily_liquidation_check <= now:
                self._next_daily_liquidation_check += UTC_DAY_SECONDS
        self._liquidation_retry_at = 0.
        self._liquidation_check_failed = False
        self._low_post_close_balance = False
        self._low_live_equity = False
        self._critical_live_equity = False
        self._liquidation_lookup_requested = False
        self._hedge_recovery: dict[bool, _Lot | None] = {}
        self._shutdown_requested = False

    def poll(self):
        self._check_liquidation()
        for long in tuple(self._hedge_recovery):
            try:
                self._recover_hedge_leg(long)
            except (OSError, *SLOT_ERRORS):
                self._log_milestone_error()
        self._manage_exits(poll=True)
        if self._liquidation_lookup_requested:
            self._check_liquidation()
        if self.milestone is not None and not (
            self.scheduled_stop or self._shutdown_requested or self._liquidation_check_failed
        ):
            try:
                if self.milestone.state.liquidation_reconcile_required:
                    self._reconcile_liquidated_orders()
                if self.milestone.shutdown_ready(locally_flat=not self.signals):
                    self.logger.error("self_shutdown reason=%s", self.milestone.state.shutdown_reason)
                    return True
                refilling = self.milestone.state.liquidation_at is not None
                self.milestone.advance(locally_flat=not self.signals,
                                       exposure_reconciled=self._reconcile_funding_exposure)
                if refilling and self.milestone.state.liquidation_at is None:
                    self._low_post_close_balance = self._low_live_equity = False
                    self._critical_live_equity = self._liquidation_lookup_requested = False
            except (OSError, *SLOT_ERRORS):
                self._log_milestone_error()
        return False

    def _check_liquidation(self):
        milestone = self.milestone
        if (milestone is None or milestone.state.liquidation_since is None
                or milestone.state.shutdown_reason is not None or milestone.state.liquidation_at is not None):
            return
        now = int(time.time())
        daily_due = now >= self._next_daily_liquidation_check
        if daily_due:
            self._next_daily_liquidation_check = now - now % UTC_DAY_SECONDS + UTC_DAY_SECONDS + LIQUIDATION_CHECK_UTC_SECOND
        if not (self._liquidation_lookup_requested or self._liquidation_check_failed
                or (daily_due and (self._low_post_close_balance or self._low_live_equity))):
            return
        monotonic_now = time.monotonic()
        if monotonic_now < self._liquidation_retry_at:
            return
        self._liquidation_lookup_requested = False
        try:
            milestone.check_gate_liquidation(locally_flat=not self.signals)
        except (OSError, *SLOT_ERRORS):
            self._liquidation_check_failed = True
            self._liquidation_retry_at = monotonic_now + LIQUIDATION_RETRY_SECONDS
            self._log_milestone_error()
        else:
            self._liquidation_check_failed = False

    def _reconcile_liquidated_orders(self):
        milestone = self.milestone
        assert milestone is not None
        tracked = {"dual_long": Decimal(0), "dual_short": Decimal(0)}
        terminal = []
        surviving = []
        unresolved = set()
        for timestamp, signal in tuple(self.signals.items()):
            for slot in signal.slots:
                if slot.archived:
                    continue
                if slot.entry["status"] == "open" or slot.entry_lookup_missing:
                    slot.entry = self._refresh(slot.entry)
                    slot.entry_lookup_missing = False
                if slot.entry["status"] == "open":
                    now = time.monotonic()
                    if now >= slot.liquidation_cancel_retry_at:
                        slot.liquidation_cancel_retry_at = now + LIQUIDATION_CANCEL_RETRY_SECONDS
                        try:
                            slot.entry = self._cancel(slot.entry)
                        except SLOT_ERRORS:
                            slot.entry = self._refresh(slot.entry)
                            if slot.entry["status"] != "finished":
                                self.logger.warning("liquidation_entry_cancel_unconfirmed order=%s; will retry",
                                                    slot.entry["id"])
                    if slot.entry["status"] != "finished":
                        unresolved.add("dual_long" if Decimal(str(slot.entry["size"])) > 0 else "dual_short")
                        continue
                if slot.liquidation_cancel_retry_at or slot.entry.get("finish_as") == "liquidated":
                    self.logger.info("liquidation_entry_terminal order=%s finish_as=%s",
                                     slot.entry["id"], slot.entry.get("finish_as"))
                self._collect_fills(slot)
                mode = "dual_long" if Decimal(str(slot.entry["size"])) > 0 else "dual_short"
                if slot.entry["status"] != "finished" or slot.accounted != _filled(slot.entry):
                    unresolved.add(mode)
                    continue
                terminal.append((timestamp, slot, mode))
        positions = self._hedge_positions()
        for timestamp, slot, mode in terminal:
            if (mode == "dual_long") in self._hedge_recovery:
                continue
            for lot in ([slot.emergency] if slot.emergency is not None else slot.lots):
                if lot.pending_exit is not None:
                    lot.exit_order = _checked_order(self.api.get_futures_order(lot.pending_exit),
                                                    size=-lot.size if mode == "dual_long" else lot.size)
                    lot.pending_exit = None
                if lot.exit_order is not None:
                    if lot.exit_order["status"] == "open":
                        lot.exit_order = self._refresh(lot.exit_order)
                        if mode not in positions and lot.exit_order["status"] == "open":
                            lot.exit_order = self._cancel(lot.exit_order)
                    self._report_exit(slot, lot)
                tracked[mode] += lot.size - (_filled(lot.exit_order) if lot.exit_order else Decimal(0))
            if mode in positions:
                surviving.append((timestamp, slot, mode))
            else:
                self._archive_finished(timestamp, slot, liquidation_order_id=milestone.state.liquidation_order_id)
        eligible = set()
        for timestamp, slot, mode in surviving:
            if mode not in unresolved and tracked[mode] == positions[mode]:
                eligible.add((timestamp, slot.index))
            elif mode not in unresolved and 0 < positions[mode] < tracked[mode]:
                self._start_hedge_recovery(mode == "dual_long")
            elif slot.should_log_issue("liquidation_position_unreconciled"):
                self.logger.error("liquidation_position_unreconciled mode=%s gate_size=%s tracked_size=%s; "
                                  "operator review required", mode, positions[mode], tracked[mode])
        if eligible:
            self._manage_exits(poll=True, liquidation_slots=eligible)
        for timestamp, signal in tuple(self.signals.items()):
            if all(slot.archived for slot in signal.slots):
                del self.signals[timestamp]
        if not self.signals and not self._hedge_recovery and milestone.venue.flat_equity() is not None:
            milestone.finish_liquidation_reconciliation()

    def _hedge_positions(self) -> dict[str, Decimal]:
        positions: dict[str, Decimal] = {}
        for row in self.api.get_static_cell_positions():
            mode, size = row["mode"], Decimal(str(row["size"]))
            if not size.is_finite() or mode in positions or not (
                (mode == "dual_long" and size > 0) or (mode == "dual_short" and size < 0)
            ):
                raise ValueError("Invalid Gate Hedge exposure during exit reconciliation")
            positions[mode] = abs(size)
        return positions

    def _start_hedge_recovery(self, long: bool):
        if long not in self._hedge_recovery:
            self._hedge_recovery[long] = None
            self.logger.warning("hedge_exit_recovery side=%s; reconciling Gate size and remaining exit deadlines",
                                "long" if long else "short")

    def _recover_hedge_leg(self, long: bool):
        slots = [(timestamp, signal, slot) for timestamp, signal in self.signals.items()
                 for slot in signal.slots if not slot.archived and (Decimal(str(slot.entry["size"])) > 0) == long]
        mode = "dual_long" if long else "dual_short"
        close = self._hedge_recovery[long]
        if close is not None:
            if close.pending_exit is not None:
                close.exit_order = _checked_order(self.api.get_futures_order(close.pending_exit),
                                                  size=-close.size if long else close.size)
                close.pending_exit = None
            if close.exit_order is not None:
                if close.exit_order["status"] == "open":
                    close.exit_order = self._refresh(close.exit_order)
                    if close.exit_order["status"] == "open":
                        return
                self.logger.info("hedge_exit_terminal mode=%s order=%s filled=%s",
                                 mode, close.exit_order["id"], _filled(close.exit_order))
                self._hedge_recovery[long] = None

        ready = True
        for _, signal, slot in slots:
            if slot.entry["status"] == "open":
                slot.entry = self._refresh(slot.entry)
                if slot.entry["status"] == "open":
                    slot.entry = self._cancel(slot.entry)
            self._collect_fills(slot)
            if slot.accounted != _filled(slot.entry):
                return
            for lot in ([slot.emergency] if slot.emergency is not None else slot.lots):
                if lot.pending_exit is not None:
                    lot.exit_order = _checked_order(self.api.get_futures_order(lot.pending_exit),
                                                    size=-lot.size if long else lot.size)
                    lot.pending_exit = None
                if lot.exit_order is not None and lot.exit_order["status"] == "open":
                    lot.exit_order = self._refresh(lot.exit_order)
                self._report_exit(slot, lot)
                left = lot.size - (_filled(lot.exit_order) if lot.exit_order else Decimal(0))
                if left:
                    if (slot.forced_exit_reason is None and time.monotonic() < slot.hold_deadline
                            and not self._fallback_due(signal, lot)):
                        ready = False
        size = self._hedge_positions().get(mode, Decimal(0))
        if size and not ready:
            return
        remaining = Decimal(0)
        for _, _, slot in slots:
            for lot in ([slot.emergency] if slot.emergency is not None else slot.lots):
                self._reconcile_exit(slot, lot, long)
                remaining += lot.size - (_filled(lot.exit_order) if lot.exit_order else Decimal(0))
        # Maker fills during cancellation can reduce the leg again.
        size = self._hedge_positions().get(mode, Decimal(0))
        if size:
            if not ready or size > remaining:
                raise RuntimeError(f"Gate {mode} exposure cannot be reconciled for a position-sized exit")
            close = _Lot(0, size, {}, exit_reason="hedge_recovery")
            self._hedge_recovery[long] = close
            close.exit_order = self._submit_exit(close, long, Decimal(0))
            return
        order_id = (self.milestone.state.liquidation_order_id
                    if self.milestone is not None and self.milestone.state.liquidation_at is not None else None)
        for timestamp, _, slot in slots:
            self._archive_finished(timestamp, slot, liquidation_order_id=order_id)
        del self._hedge_recovery[long]

    def request_shutdown(self):
        self._shutdown_requested = True
        for signal in self.signals.values():
            for slot in signal.slots:
                if not slot.archived and slot.forced_exit_reason is None:
                    slot.forced_exit_reason = "shutdown"

    def _reconcile_funding_exposure(self) -> bool:
        assert self.milestone is not None
        if self._hedge_recovery:
            return False
        orders: dict[str, Decimal] = {}
        positions: dict[str, Decimal] = {}

        def reserve(order):
            if order["status"] == "open":
                orders[str(order["id"])] = abs(Decimal(str(order["left"])))

        for signal in self.signals.values():
            for slot in signal.slots:
                if slot.archived:
                    continue
                if (slot.entry_lookup_missing or slot.accounted != _filled(slot.entry)
                        or slot.forced_exit_reason is not None):
                    return False
                reserve(slot.entry)
                mode = "dual_long" if Decimal(str(slot.entry["size"])) > 0 else "dual_short"
                for lot in slot.lots:
                    if lot.pending_exit is not None:
                        return False
                    remaining = lot.size
                    if lot.exit_order is not None:
                        reserve(lot.exit_order)
                        remaining -= _filled(lot.exit_order)
                    if remaining:
                        positions[mode] = positions.get(mode, Decimal(0)) + remaining
        if not self.milestone.venue.exposure_matches(orders, positions):
            raise RuntimeError("Gate orders, positions, or equity are not reconciled for milestone funding")
        return True

    def on_bar(self, timestamp: int, close: float, *, crossed: bool, closed_k5_cycle: int | None = None,
               post: Callable[[], None] | None = None):
        self.closes[timestamp] = close
        if closed_k5_cycle is not None:
            for signal in self.signals.values():
                if signal.k5_cycle == closed_k5_cycle:
                    signal.k5_deadline = timestamp
        if crossed:
            for signal in self.signals.values():
                signal.crosses += 1
                if signal.crosses == 2:
                    signal.exit_deadline = timestamp
                if signal.crosses == 1:
                    signal.entry_deadline = timestamp
        self._manage_exits()
        if self.milestone is not None and not self.milestone.paused:
            try:
                account = self.api.get_futures_account()
                equity = self._equity(account)
                if equity.is_finite():
                    self._low_live_equity = equity < LIQUIDATION_LOOKUP_BALANCE
                    critical = equity <= IMMEDIATE_LIQUIDATION_LOOKUP_BALANCE
                    if critical and not self._critical_live_equity:
                        self._liquidation_lookup_requested = True
                    self._critical_live_equity = critical
                if self._liquidation_lookup_requested:
                    self._check_liquidation()
                if equity.is_finite() and equity <= 0 and self.milestone.state.liquidation_since is not None:
                    if not self._milestone_check_failed and not self.milestone.paused:
                        self.logger.warning("Nonpositive futures equity; awaiting Gate liquidation confirmation")
                    self._milestone_check_failed = True
                    return
                if not equity.is_finite() or equity <= 0:
                    self.milestone.observe_close(equity)
            except (OSError, *SLOT_ERRORS):
                self._milestone_check_failed = True
                self._log_milestone_error()
            else:
                self._milestone_check_failed = False
                if not (self.milestone.paused or self._liquidation_check_failed):
                    if post is not None:
                        post()
                    try:
                        self.milestone.observe_close(equity)
                    except (OSError, *SLOT_ERRORS):
                        self._milestone_check_failed = True
                        self._log_milestone_error()
        elif self.milestone is None and post is not None:
            post()

    def _log_milestone_error(self):
        now = time.monotonic()
        if now >= self._milestone_error_log:
            self.logger.exception("milestone_reconciliation_failed")
            self._milestone_error_log = now + REPEAT_LOG_SECONDS

    def trim_closes(self, timestamp: int):
        earliest = min(timestamp - 3 * DAY * 60, min(self.signals, default=timestamp))
        self.closes = {bar: close for bar, close in self.closes.items() if bar >= earliest}

    def _cancel(self, order: dict) -> dict:
        try:
            updated = self.api.cancel_futures_order(order["id"])
        except HTTPError as exc:
            if exc.response is None or exc.response.status_code != 404:
                raise
            updated = self.api.get_futures_order(order["id"])
        updated = _checked_order(updated, size=Decimal(str(order["size"])), order_id=order["id"])
        if updated["status"] != "finished":
            raise RuntimeError(f"Gate.io did not confirm cancellation of {order['id']}")
        return updated

    def _refresh(self, order: dict) -> dict:
        return _checked_order(self.api.get_futures_order(order["id"]), size=Decimal(str(order["size"])),
                              order_id=order["id"])

    def _collect_fills(self, slot: _Slot):
        confirmed = _filled(slot.entry)
        if confirmed <= slot.accounted:
            return
        for trade in self.api.get_contract_order_trades(slot.entry["id"]):
            trade_id = str(trade["id"])
            if trade_id in slot.seen:
                continue
            size = abs(Decimal(str(trade["size"])))
            if not size:
                continue
            millisecond = trade.get("create_time_ms")
            timestamp = Decimal(str(trade["create_time"])) if millisecond is None else Decimal(str(millisecond)) / 1000
            bar = int(timestamp // 60) * 60
            slot.lots.append(_Lot(bar, size, trade))
            slot.entry_trades.append(trade)
            slot.seen.add(trade_id)
            slot.accounted += size
            self.logger.info("entry_filled order=%s slot=%s trade=%s exchange_time=%s fill_bar=%s size=%s price=%s",
                             slot.entry["id"], slot.index, trade_id, timestamp, bar, size, trade.get("price"))
        if slot.accounted >= confirmed:
            slot.last_issue_log.pop("entry_fill_details_incomplete", None)
        elif slot.should_log_issue("entry_fill_details_incomplete"):
            self.logger.warning("entry_fill_details_incomplete order=%s confirmed_size=%s accounted_size=%s",
                                slot.entry["id"], confirmed, slot.accounted)

    def _manage_exits(self, *, poll: bool = False, liquidation_slots: set[tuple[int, int]] | None = None):
        if liquidation_slots is None and self.milestone is not None and self.milestone.state.liquidation_at is not None:
            return  # Reconcile terminal order records instead of trying to exit a liquidated position.
        for timestamp, signal in tuple(self.signals.items()):
            for slot in signal.slots:
                if slot.archived or (liquidation_slots is not None and (timestamp, slot.index) not in liquidation_slots):
                    continue
                if self._hedge_recovery and (Decimal(str(slot.entry["size"])) > 0) in self._hedge_recovery:
                    continue
                if slot.forced_exit_reason is None and time.monotonic() >= slot.hold_deadline:
                    slot.forced_exit_reason = "max_hold_len"
                    self.logger.info("max_hold_expired entry=%s slot=%s hold_seconds=%s",
                                     slot.entry["id"], slot.index, self.max_hold_seconds)
                if slot.forced_exit_reason is None:
                    try:
                        self._manage_slot(signal, slot, poll=poll)
                    except SLOT_ERRORS:
                        slot.forced_exit_reason = "emergency"
                        self.logger.exception("slot_recovery_started entry=%s slot=%s", slot.entry["id"], slot.index)
                if slot.forced_exit_reason is not None:
                    try:
                        self._recover_slot(slot, slot.forced_exit_reason)
                    except SLOT_ERRORS:
                        if slot.should_log_issue("emergency_close_unconfirmed"):
                            self.logger.exception("emergency_close_unconfirmed entry=%s slot=%s reason=%s; "
                                                  "will retry reconciliation",
                                                  slot.entry["id"], slot.index, slot.forced_exit_reason)
                        continue
                    slot.last_issue_log.pop("emergency_close_unconfirmed", None)
                lots = slot.lots if slot.emergency is None else [slot.emergency]
                if (slot.entry["status"] == "finished" and slot.accounted >= _filled(slot.entry)
                        and all(lot.pending_exit is None and (not lot.size or (
                            lot.exit_order is not None and _filled(lot.exit_order) == lot.size
                        )) for lot in lots)):
                    try:
                        self._archive_finished(timestamp, slot)
                    except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
                        if slot.should_log_issue("position_archive_failed"):
                            self.logger.exception("position_archive_failed entry=%s slot=%s", slot.entry["id"],
                                                  slot.index)
            if all(slot.archived for slot in signal.slots):
                del self.signals[timestamp]

    def _manage_slot(self, signal: _Signal, slot: _Slot, *, poll: bool):
        long = Decimal(str(slot.entry["size"])) > 0
        draining = self.milestone is not None and self.milestone.cancel_entries
        if slot.entry["status"] == "open" and signal.entry_deadline is not None and not self.operator_cancel_pending:
            slot.entry = self._cancel(slot.entry)
            if Decimal(str(slot.entry["left"])):
                self.logger.info("entry_cancelled order=%s slot=%s t2_bar=%s unfilled=%s exchange_time=%s",
                                 slot.entry["id"], slot.index, signal.entry_deadline, slot.entry["left"],
                                 slot.entry.get("finish_time"))
            self._collect_fills(slot)
        elif poll and (self.operator_cancel_pending or self.scheduled_stop or draining) and slot.entry["status"] == "open":
            reason = ("operator_pause" if self.operator_cancel_pending else
                      "scheduled_stop" if self.scheduled_stop else "funding_shutdown")
            try:
                if self.operator_cancel_pending:
                    slot.entry = self._refresh(slot.entry)
                    slot.entry_lookup_missing = False
                if slot.entry["status"] == "open":
                    slot.entry = self._cancel(slot.entry)
            except SLOT_ERRORS:
                if slot.should_log_issue("scheduled_entry_cancel_unconfirmed"):
                    self.logger.exception("scheduled_entry_cancel_unconfirmed order=%s; will retry",
                                          slot.entry["id"])
            else:
                self.logger.info("entry_cancelled order=%s slot=%s reason=%s unfilled=%s",
                                 slot.entry["id"], slot.index, reason, slot.entry["left"])
            if self.operator_cancel_pending or slot.entry["status"] == "finished":
                self._collect_fills(slot)
        elif poll:
            if slot.entry["status"] == "open":
                try:
                    slot.entry = self._refresh(slot.entry)
                except HTTPError as exc:
                    if slot.entry_lookup_missing or not _is_order_not_found(exc):
                        raise
                    slot.entry_lookup_missing = True
                    if slot.should_log_issue("entry_lookup_not_found"):
                        self.logger.warning("entry_lookup_not_found order=%s; retrying on next poll",
                                            slot.entry["id"])
                else:
                    slot.entry_lookup_missing = False
            if not slot.entry_lookup_missing:
                self._collect_fills(slot)
        for lot in slot.lots:
            if poll and lot.exit_order is not None:
                if lot.exit_order["status"] == "open":
                    lot.exit_order = self._refresh(lot.exit_order)
                self._report_exit(slot, lot)
            if not lot.size:
                continue
            overlay = self._overlay_at_fill(signal, lot)
            deadline = signal.k5_deadline if overlay else signal.exit_deadline
            late_entry = signal.entry_deadline is not None and lot.bar > signal.entry_deadline
            if deadline is not None or late_entry:
                self._fallback(slot, lot, long, deadline)
                if long in self._hedge_recovery:
                    return
            elif not lot.quoted and lot.bar in self.closes:
                self._quote(signal, slot, lot, long)

    def _reconcile_exit(self, slot: _Slot, lot: _Lot, long: bool):
        if lot.pending_exit is not None:
            order = self.api.get_futures_order(lot.pending_exit)
            lot.exit_order = _checked_order(order, size=-lot.size if long else lot.size)
            lot.pending_exit = None
        if lot.exit_order is not None:
            if lot.exit_order["status"] == "open":
                lot.exit_order = self._cancel(lot.exit_order)
            self._report_exit(slot, lot)

    def _recover_slot(self, slot: _Slot, reason: str):
        long = Decimal(str(slot.entry["size"])) > 0
        if slot.emergency is None:
            if slot.entry["status"] == "open":
                slot.entry = self._cancel(slot.entry)
            for lot in slot.lots:
                self._reconcile_exit(slot, lot, long)
            filled = _filled(slot.entry)
            remaining = filled - sum(_filled(item["order"]) for item in slot.exits)
            if remaining < 0:
                raise ValueError("Confirmed exit fills exceed entry fills")
            # The order status confirms quantity even when entry trade details are unavailable.
            slot.accounted = filled
            slot.emergency = _Lot(0, remaining, {}, exit_reason=reason)
        lot = slot.emergency
        self._reconcile_exit(slot, lot, long)
        if lot.exit_order is not None:
            lot.size -= _filled(lot.exit_order)
            lot.exit_order = None
            lot.reported_size = lot.reported_notional = Decimal(0)
        if lot.size:
            if slot.should_log_issue("emergency_close_submitting"):
                self.logger.warning("emergency_close_submitting entry=%s slot=%s size=%s reason=%s",
                                    slot.entry["id"], slot.index, lot.size, reason)
            lot.exit_order = self._submit_exit(lot, long, Decimal(0))
            self._report_exit(slot, lot)

    @torch.inference_mode()
    def _quote(self, signal: _Signal, slot: _Slot, lot: _Lot, long: bool):
        filled = torch.zeros_like(signal.plan["active"])
        filled[0, slot.index] = True
        close = torch.full_like(signal.plan["entry_price"], torch.nan)
        close[0, slot.index] = self.closes[lot.bar]
        model = self.model if signal.model is None else signal.model
        overlay = filled if self._overlay_at_fill(signal, lot) else torch.zeros_like(filled)
        update = model.policy_update_t1(signal.plan, close, filled, k5_overlay_on_time=overlay)
        if bool(update["post_exit"][0, slot.index]):
            price = self._round_price(float(update["exit_price"][0, slot.index]), buy=not long)
            lot.exit_order = self._submit_exit(lot, long, price)
            if lot.exit_order is None:
                lot.exit_reason = "take_profit_taker"
                self.logger.info("take_profit_market_fallback entry=%s slot=%s target=%s size=%s",
                                 slot.entry["id"], slot.index, price, lot.size)
                lot.exit_order = self._submit_exit(lot, long, Decimal(0))
            else:
                self.logger.info("take_profit_posted entry=%s slot=%s exit=%s fill_bar=%s target=%s size=%s",
                                 slot.entry["id"], slot.index, lot.exit_order["id"], lot.bar, price, lot.size)
            self._report_exit(slot, lot)
        if lot.exit_order is None:
            self.logger.info("take_profit_not_posted entry=%s slot=%s fill_bar=%s", slot.entry["id"], slot.index, lot.bar)
        lot.quoted = True

    @staticmethod
    def _overlay_at_fill(signal: _Signal, lot: _Lot) -> bool:
        return (signal.k5_cycle is not None
                and (signal.k5_deadline is None or lot.bar <= signal.k5_deadline))

    def _fallback_due(self, signal: _Signal, lot: _Lot) -> bool:
        deadline = signal.k5_deadline if self._overlay_at_fill(signal, lot) else signal.exit_deadline
        return deadline is not None or (signal.entry_deadline is not None and lot.bar > signal.entry_deadline)

    def _fallback(self, slot: _Slot, lot: _Lot, long: bool, t3_bar: int | None):
        order = lot.exit_order
        if order is not None:
            if order["status"] == "open":
                # Confirm the maker's last fills before closing the remainder.
                order = self._cancel(order)
            lot.exit_order = order
            self._report_exit(slot, lot)
            lot.size -= _filled(order)
            lot.exit_order = None
            lot.reported_size = lot.reported_notional = Decimal(0)
        if lot.size:
            lot.exit_reason = "t3" if t3_bar is not None else "late_entry"
            try:
                lot.exit_order = self._submit_exit(lot, long, Decimal(0))
            except HTTPError:
                if self.live and lot.pending_exit is None:
                    self.logger.warning("fallback_rejected entry=%s slot=%s size=%s", slot.entry["id"],
                                        slot.index, lot.size, exc_info=True)
                    self._start_hedge_recovery(long)
                    return
                raise
            if lot.exit_order is not None:
                self.logger.info("fallback_posted reason=%s entry=%s slot=%s exit=%s t3_bar=%s size=%s",
                                 lot.exit_reason, slot.entry["id"], slot.index, lot.exit_order["id"], t3_bar, lot.size)
            self._report_exit(slot, lot)

    def _report_exit(self, slot: _Slot, lot: _Lot):
        order = lot.exit_order
        if order is None:
            return
        size = _filled(order)
        if size > lot.reported_size:
            average = order.get("fill_price")
            average = Decimal(str(average)) if average else None
            entry = lot.entry_trade.get("price")
            delta = size - lot.reported_size
            notional = size * average if average else None
            price = ((notional - lot.reported_notional) / delta
                     if notional is not None and (not lot.reported_size or lot.reported_notional) else None)
            gross_return = None
            if price and entry:
                sign = 1 if Decimal(str(slot.entry["size"])) > 0 else -1
                entry_price = Decimal(str(entry))
                gross_return = sign * (price - entry_price) / entry_price
            self.logger.info("exit_filled reason=%s entry=%s slot=%s exit=%s exchange_time=%s size=%s price=%s "
                             "gross_price_return=%s", lot.exit_reason, slot.entry["id"], slot.index, order["id"],
                             order.get("finish_time") or order.get("update_time"), delta, price, gross_return)
            lot.reported_size = size
            lot.reported_notional = notional if notional is not None else lot.reported_notional
        if order["status"] == "finished" and not any(item["order"]["id"] == order["id"] for item in slot.exits):
            slot.exits.append({"reason": lot.exit_reason, "order": order.copy()})

    def _archive_finished(self, timestamp: int, slot: _Slot, *, liquidation_order_id: str | None = None):
        balance = None
        if slot.accounted:
            try:
                account = self.api.get_futures_account()
                balance = account[self.api.cfg.gate_account_balance_field]
                if self.milestone is not None and liquidation_order_id is None:
                    amount = Decimal(str(balance))
                    if not amount.is_finite():
                        raise ValueError("Invalid post-close futures balance")
                    self._low_post_close_balance = amount < LIQUIDATION_LOOKUP_BALANCE
                    if amount <= IMMEDIATE_LIQUIDATION_LOOKUP_BALANCE:
                        self._liquidation_lookup_requested = True
            except RequestException as exc:
                self.logger.warning("Post-close balance unavailable for entry %s: %s", slot.entry["id"], exc)
            self.logger.info("position_closed entry=%s slot=%s account_balance=%s liquidation_order=%s",
                             slot.entry["id"], slot.index, balance, liquidation_order_id)
        if self.archive_path is not None:
            record = {"signal_timestamp": timestamp, "slot": slot.index, "entry": slot.entry,
                      "entry_trades": slot.entry_trades, "exits": slot.exits, "account_balance": balance}
            if liquidation_order_id is not None:
                record["account_liquidation_order_id"] = liquidation_order_id
            with self.archive_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, default=str) + "\n")
        slot.archived = True

    def _submit_exit(self, lot: _Lot, long: bool, price: Decimal) -> dict | None:
        text = f"t-csc-{uuid4().hex[:16]}"
        lot.pending_exit = text
        try:
            order = self._submit(-lot.size if long else lot.size, price, reduce_only=True, text=text)
        except HTTPError as exc:
            # A rejected request is safe to replace; an unknown outcome is not.
            if exc.response is not None and exc.response.status_code == 400:
                try:
                    payload = exc.response.json()
                except JSONDecodeError:
                    payload = None
                if isinstance(payload, dict) and payload.get("label"):
                    lot.pending_exit = None
            raise
        lot.pending_exit = None
        return order

    def _submit(self, size: Decimal, price: Decimal, *, reduce_only: bool, text: str | None = None) -> dict | None:
        if text is None:
            text = f"t-csc-{uuid4().hex[:16]}"
        self.logger.info("Submitting Gate.io order %s size=%s price=%s reduce_only=%s", text, size, price, reduce_only)
        try:
            order = self.api.submit_static_cell_order(size, price, text, reduce_only=reduce_only)
        except HTTPError as exc:
            if price and exc.response is not None and exc.response.status_code == 400:
                try:
                    payload = exc.response.json()
                except JSONDecodeError:
                    payload = None
                label = payload.get("label") if isinstance(payload, dict) else None
                if label in ("ORDER_POC_IMMEDIATE", "POC_FILL_IMMEDIATELY"):
                    self.logger.info("Gate.io rejected marketable post-only order %s label=%s", text, label)
                    return None
                if not reduce_only and isinstance(label, str) and label in ENTRY_REJECTION_LABELS:
                    self.logger.warning("entry_rejected client_id=%s label=%s size=%s price=%s; not retried",
                                        text, label, size, price)
                    return None
            raise
        return _checked_order(order, size=size)

    def _round_price(self, price: float, *, buy: bool) -> Decimal:
        tick = Decimal(str(self.api._get_contract_spec()["order_price_round"]))
        return (Decimal(str(price)) / tick).to_integral_value(
            rounding=ROUND_FLOOR if buy else ROUND_CEILING,
        ) * tick

    def _equity(self, account: dict) -> Decimal:
        balance = Decimal(str(account[self.api.cfg.gate_account_balance_field]))
        if self.live:
            balance += Decimal(str(account["unrealised_pnl"]))
        return balance

    def enter(self, timestamp: int, plan: dict):
        if (self.operator_entries_paused or self.model_update_paused
                or self._milestone_check_failed or self._liquidation_check_failed
                or (self.milestone is not None and self.milestone.paused)):
            return
        long = bool(plan["is_long"][0])
        if long in self._hedge_recovery:
            self.logger.info("Skipping entries on Hedge leg with exit recovery pending")
            return
        active = plan["active"][0].nonzero(as_tuple=True)[0].tolist()
        if not active:
            return
        spec = self.api._get_contract_spec()
        minimum = Decimal(str(spec["order_size_min"]))
        maximum = Decimal(str(spec["order_size_max"]))
        multiplier = Decimal(str(spec["quanto_multiplier"]))
        if not minimum.is_finite() or not maximum.is_finite() or not 0 < minimum <= maximum:
            raise ValueError("Invalid Gate.io contract size limits")
        # Gate exposes decimal support and the minimum, but no separate size increment.
        fractional_sizes = spec.get("enable_decimal") is True and minimum < 1
        size_precision = minimum.normalize() if fractional_sizes else Decimal(1)
        size_rounding = ROUND_HALF_UP if fractional_sizes else ROUND_FLOOR
        account = self.api.get_futures_account()
        _require_hedge_mode(account)
        equity = self._equity(account)
        available = Decimal(str(account["available"]))
        leverage = Decimal(self.api.cfg.gate_leverage)
        if not equity.is_finite() or not available.is_finite() or equity <= 0 or available <= 0:
            self.logger.warning("Skipping entries: Gate equity or available collateral is not positive and finite")
            return
        if self.milestone is not None:
            base = self.milestone.state.base
        else:
            # Testnet has no wallet funding; keep its first observed equity as the stage base.
            if not hasattr(self, "_demo_base"):
                self._demo_base = equity
            base = self._demo_base
        margin_limit = equity * MAX_ACTIVE_MARGIN_FRACTION
        active_margin = sum(slot.active_margin() for s in self.signals.values() for slot in s.slots)
        window = plan["long_window"][0] if long else None
        signal = _Signal(plan, model=self.model, k5_cycle=window.cycle if window is not None else None)
        self.signals[timestamp] = signal
        for index in active:
            margin = min(base, equity) * Decimal(str(margin_coefficient(plan, index)))
            price = self._round_price(float(plan["entry_price"][0, index]), buy=long)
            if not price.is_finite() or price <= 0:
                self.logger.warning("Skipping slot %d: order price is not positive and finite", index)
                continue
            margin_per_contract = price * multiplier / leverage
            size = (margin / margin_per_contract).quantize(size_precision, rounding=size_rounding)
            reserved = max(margin, size * margin_per_contract)
            if not minimum <= size <= maximum or reserved > available:
                self.logger.info("Skipping slot %d: order size or account limit", index)
                continue
            if active_margin + reserved > margin_limit:
                self.logger.info("Skipping slot %d: pending entries and open positions would exceed 75%% margin", index)
                continue
            hold_deadline = time.monotonic() + self.max_hold_seconds
            order = self._submit(size if long else -size, price, reduce_only=False)
            if order is None:
                continue
            slot = _Slot(index, order, reserved / size, hold_deadline)
            signal.slots.append(slot)
            self.logger.info("entry_posted signal=%s slot=%s order=%s price=%s margin=%s size=%s exchange_time=%s",
                             timestamp, index, order["id"], price, reserved, size, order.get("create_time"))
            active_margin += reserved
            available -= reserved
        if not signal.slots:
            del self.signals[timestamp]


def _load_history(api, start: int, end: int, *, minutes: int = 1) -> list[dict]:
    candles = {}
    page_seconds = 1000 * minutes * 60
    for first in range(start, end, page_seconds):
        last = min(first + page_seconds, end)
        page = api.get_kline_data(start=first, end=last - 1, interval=f"{minutes}m")
        candles.update({bar["t"]: bar for bar in page if first <= bar["t"] < last})
    return [candles[timestamp] for timestamp in sorted(candles)]


def _warm_stream(api, model, cfg, end):
    stream = StaticCellV2Stream(model, cfg)
    k1_stop = (end - TIMESTAMP_ORIGIN) // 60
    k5_stop = k1_stop // 5
    k1_start = k5_stop * 5 - 2 * DAY
    k5_start, k5_seed_end = k5_stop - 2 * DAY, k1_start // 5
    split = TIMESTAMP_ORIGIN + k1_start * 60
    older = _load_history(api, TIMESTAMP_ORIGIN + k5_start * 300, split, minutes=5)
    recent = _load_history(api, split, end)
    k5 = decode_candles(older, TIMESTAMP_ORIGIN, k5_start, k5_seed_end,
                        log_volume=False, interval_seconds=300)
    k1 = decode_candles(recent, TIMESTAMP_ORIGIN, k1_start, k1_stop, log_volume=False)
    # Native k5 seeds features only; an observed cross in the k1 window starts overlay coverage.
    for index, candle in enumerate(k5, start=k5_start):
        stream.seed_k5(index, candle)
    for index, candle in enumerate(k1, start=k1_start):
        stream.append(index, candle)
    return stream


def _prepare_update(path, cfg, end):
    model = load_static_cell_model(path)
    api = GateIoFuturesRestApi(cfg)
    try:
        return model, _warm_stream(api, model, cfg, end)
    finally:
        api.session.close()


class _ModelUpdate:
    def __init__(self, runner, logger):
        self.runner, self.logger = runner, logger
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chan-model")
        self.future = None
        self.candidate = None
        self.pending = deque()
        self.next_verify = 0.

    def queue(self, path: Path, end: int):
        if self.future is not None or self.candidate is not None:
            raise RuntimeError("A model update is already in progress")
        if not path.is_absolute() or not path.is_file():
            raise ValueError("Model update requires an existing absolute path")
        self.path = path
        self.future = self.worker.submit(_prepare_update, path, self.runner.api.cfg, end)
        self.logger.info("model_update_started path=%s", path)

    def append(self, native_id, candle):
        if self.future is not None or self.candidate is not None:
            if len(self.pending) < 3 * DAY + 1:
                self.pending.append((native_id, candle.clone()))

    def step(self, end: int):
        try:
            if self.future is not None:
                if not self.future.done():
                    return None
                completed, self.future = self.future, None
                self.candidate = completed.result()
            if self.candidate is None:
                return None
            if len(self.pending) > 3 * DAY:
                raise RuntimeError("Replacement stream fell too far behind")
            model, stream = self.candidate
            for _ in range(min(len(self.pending), 20)):
                index, candle = self.pending.popleft()
                stream.append(index, candle)
            if self.pending or self.runner.signals or int(time.time()) // 60 * 60 != end:
                return None
            now = time.monotonic()
            if now < self.next_verify:
                return None
            try:
                if not futures_is_flat(self.runner.api):
                    return None
            except SLOT_ERRORS:
                self.next_verify = now + REPEAT_LOG_SECONDS
                self.logger.exception("model_update_waiting_for_flat_account")
                return None
            if int(time.time()) // 60 * 60 != end:
                return None
            self.runner.model_update_paused = True
            save_model(self.path)
        except (OSError, EOFError, ImportError, AttributeError, UnpicklingError, *SLOT_ERRORS):
            self.logger.exception("model_update_failed; keeping the previous model")
            self._clear()
            return None
        self.runner.model = model
        self.logger.info("model_update_activated path=%s", self.path)
        self._clear()
        return stream

    def _clear(self):
        self.candidate = None
        self.pending.clear()
        self.next_verify = 0.
        self.runner.model_update_paused = False


def _require_hedge_mode(account: dict):
    mode = account.get("position_mode")
    if mode != "dual" and not (mode is None and account.get("in_dual_mode") is True):
        raise RuntimeError("Static-cell execution requires standard Hedge mode, not One-Way or Hedge Split")


def _require_flat_contract(api: GateIoFuturesRestApi, mode: str):
    orders = api.get_open_contract_orders()
    if not isinstance(orders, list):
        raise ValueError("Expected Gate.io open orders")
    if orders or any(Decimal(str(position["size"])) != 0 for position in api.get_static_cell_positions()):
        raise RuntimeError(f"Start with no open {api.cfg.gate_contract} {mode} orders or positions on either side")


def _available_memory_kib() -> int:
    with Path("/proc/meminfo").open(encoding="ascii") as info:
        for line in info:
            if line.startswith("MemAvailable:"):
                _, value, unit = line.split()
                if unit == "kB" and int(value) >= 0:
                    return int(value)
                break
    raise ValueError("Missing or invalid MemAvailable in /proc/meminfo")


def _trim_under_memory_pressure(stream: StaticCellStream, runner: StaticCellExecutor, logger,
                                available: int, *, seconds: int = 60) -> bool:
    if available >= MEMORY_HEADROOM_KIB:
        return False
    before = len(stream.local.closes)
    if stream.last_id is not None and stream.trim_history():
        if seconds == 60:
            runner.trim_closes(TIMESTAMP_ORIGIN + stream.last_id * SEC_IN_MIN)
        logger.warning("Low host memory (%.0f MiB available): trimmed candle history from %d to %d bars",
                       available / 1024, before, len(stream.local.closes))
    else:
        logger.warning("Low host memory (%.0f MiB available): no safe candle history trim (%d bars)",
                       available / 1024, before)
    return True


def _initial_live_state(env_path: Path) -> MilestoneState:
    if not env_path.is_file():
        raise RuntimeError("Live V2 requires a writable .env for the funding checkpoint")
    _load_dotenv_if_present(env_path)
    if os.environ.get("CHAN_V2_ENABLE_LIVE") != "1":
        raise RuntimeError("Set CHAN_V2_ENABLE_LIVE=1 to opt into supervised live V2 trading")
    try:
        base = Decimal(os.environ["CHAN_V2_INITIAL_BASE_USDT"])
        pool = Decimal(os.environ["CHAN_V2_INITIAL_POOL_USDT"])
        initial = MilestoneState.initial(base)
        if not pool.is_finite() or pool != initial.pool:
            raise ValueError("Invalid initial pool")
    except (KeyError, ArithmeticError, ValueError) as exc:
        raise ValueError("Set a positive CHAN_V2_INITIAL_BASE_USDT and a CHAN_V2_INITIAL_POOL_USDT four times that base") from exc
    return initial


def _start_live_milestone(api, logger, initial: MilestoneState, env_path: Path) -> LiveMilestone:
    venue = GateFundingVenue(api)
    store = MilestoneStore(env_path)
    milestone = LiveMilestone(initial, store, venue, logger)
    equity = venue.flat_equity()
    if equity is None:
        raise RuntimeError("Start live V2 only when the entire USDT futures account has no positions or open orders")
    state = milestone.state
    if state is initial:  # No checkpoint exists yet.
        if equity != initial.base:
            raise RuntimeError("Initial flat futures balance must equal CHAN_V2_INITIAL_BASE_USDT")
        if venue.available_spot() < initial.pool:
            raise RuntimeError("Initial available spot USDT is below CHAN_V2_INITIAL_POOL_USDT")
    if state.liquidation_since is not None:
        if state.liquidation_reconcile_required:
            raise RuntimeError("Restart interrupted liquidation order reconciliation; operator review required")
        if equity < LIQUIDATION_LOOKUP_BALANCE:
            milestone.check_gate_liquidation(locally_flat=True)
    if equity <= 0 and not milestone.paused:
        raise RuntimeError("Cannot resume live V2 with zero futures equity; reconcile funding before restarting")
    milestone.start_liquidation_monitor(int(time.time()))
    state = milestone.state
    logger.info("Live V2 funding checkpoint stage=%s base=%s pool=%s target=%s paused=%s",
                state.stage, state.base, state.pool, state.target, milestone.paused)
    return milestone


def run_static_cell(model_path: Path, *, live: bool = False, shutdown_socket: Path | None = None):
    env_path = Path.cwd() / ".env"
    initial = _initial_live_state(env_path) if live else None
    mode = "live" if live else "demo"
    cfg = (Config(gate_host=LIVE_HOST) if live else
           Config(gate_host=DEMO_HOST, gate_api_key_env="GATE_DEMO_API_KEY",
                  gate_api_secret_env="GATE_DEMO_API_SECRET"))
    logger = setup_runtime_logger(cfg, name=f"chan.static_cell.{mode}")
    model = load_static_cell_model(model_path)
    api = GateIoFuturesRestApi(cfg, logger=logger, decimal_sizes=True)
    _require_hedge_mode(api.get_futures_account())
    _require_flat_contract(api, mode)
    end = int(time.time()) // 60 * 60
    stream = _warm_stream(api, model, cfg, end)
    _require_hedge_mode(api.get_futures_account())
    milestone = None
    if initial is None:
        _require_flat_contract(api, mode)
    else:
        milestone = _start_live_milestone(api, logger, initial, env_path)
    runner = StaticCellExecutor(api, model, logger, Path(cfg.log_dir) / f"{mode}_finished_orders.jsonl",
                                live=live, milestone=milestone)
    api.set_static_cell_leverage()
    heartbeat_url = os.environ.get("CHAN_HEARTBEAT_URL") if live else None
    heartbeat = Heartbeat(heartbeat_url, logger) if heartbeat_url else None
    control = ShutdownControl(shutdown_socket, logger) if shutdown_socket is not None else None
    update = _ModelUpdate(runner, logger) if control is not None else None
    logger.info("Gate.io %s ready: V2 k1/k5 warmup complete", mode)
    next_memory_check = time.monotonic() if sys.platform == "linux" else float("inf")
    next_pressure_trim = 0.0
    next_memory_error_log = 0.0
    try:
        while True:
            began = time.monotonic()
            if runner.poll():
                return 1
            queue_update = None if update is None else lambda path: update.queue(path, end)
            if control is not None and control.step(runner, queue_update):
                return 0
            if began >= next_memory_check:
                next_memory_check = began + MEMORY_CHECK_SECONDS
                try:
                    available = _available_memory_kib()
                except (OSError, ValueError) as exc:
                    if began >= next_memory_error_log:
                        logger.warning("Could not check host memory: %s", exc)
                        next_memory_error_log = began + REPEAT_LOG_SECONDS
                else:
                    if began >= next_pressure_trim:
                        trimmed = [_trim_under_memory_pressure(clock, runner, logger, available, seconds=seconds)
                                   for clock, seconds in ((stream.k1, 60), (stream.k5, 300))]
                        if any(trimmed):
                            next_pressure_trim = began + REPEAT_LOG_SECONDS
            if control is not None and control.approved:
                if heartbeat is not None:
                    heartbeat.step(time.monotonic(), ready=False)
                time.sleep(max(0, POLL_SECONDS - (time.monotonic() - began)))
                continue
            now = int(time.time()) // 60 * 60
            if now > end:
                new = _load_history(api, end, now)
                if new and new[0]["t"] == end:
                    latest = new[-1]["t"] + 60
                    next_id = (end - TIMESTAMP_ORIGIN) // 60
                    market = decode_candles(new, TIMESTAMP_ORIGIN, next_id,
                                            (latest - TIMESTAMP_ORIGIN) // 60, log_volume=False)
                    for index, (bar, candle) in enumerate(zip(new, market), start=next_id):
                        observation = stream.append(index, candle)
                        signal = observation.k1_signal
                        post = None
                        if (signal is not None and signal.ready and bar["t"] + 60 == latest == now
                                and int(time.time()) - latest < 60 and not runner.operator_entries_paused
                                and (control is None or not control.paused)):
                            post = partial(_enter_latest, runner, runner.model, signal.model_inputs(),
                                           candle[KCol.CLOSE].reshape(1), bar["t"], observation.posting)
                        runner.on_bar(bar["t"], float(bar["c"]), crossed=observation.k1_cross,
                                      closed_k5_cycle=observation.closed_k5_cycle, post=post)
                        if update is not None:
                            update.append(index, candle)
                        if stream.k1.trimmed:
                            runner.trim_closes(bar["t"])
                        for label, clock in (("k1", stream.k1), ("k5", stream.k5)):
                            if clock.trimmed:
                                logger.info("Trimmed %s history to %s completed bars", label, len(clock.local.closes))
                    end = latest
            if update is not None and not control.paused:
                replacement = update.step(end)
                if replacement is not None:
                    stream = replacement
                    model = runner.model
            if heartbeat is not None:
                needs_review = (runner._liquidation_check_failed or runner._milestone_check_failed
                                or (milestone is not None and milestone.needs_review))
                heartbeat.step(time.monotonic(), ready=not runner.operator_heartbeat_paused
                               and not needs_review and int(time.time()) - end < 120)
            time.sleep(max(0, POLL_SECONDS - (time.monotonic() - began)))
    except KeyboardInterrupt:
        logger.info("Gate.io %s runner interrupted", mode)
        return 130
    finally:
        if heartbeat is not None:
            heartbeat.close()
        if control is not None:
            control.close()
        if update is not None:
            update.worker.shutdown(wait=False, cancel_futures=True)
        if runner.signals:
            logger.warning("%s runner stopped with tracked orders; check and reconcile the account", mode)


@torch.inference_mode()
def _enter_latest(runner, model, inputs, close, timestamp: int, posting):
    forecasts = model.k1(**inputs)
    runner.enter(timestamp, model.policy_entry_t0(
        forecasts, t0_close=close, is_long=inputs["is_long"], k5_states=[posting],
    ))
