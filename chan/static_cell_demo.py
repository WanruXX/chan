"""Gate.io execution for the static-cell policy."""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pickle import UnpicklingError
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from uuid import uuid4

import torch
from requests import HTTPError, RequestException
from requests.exceptions import JSONDecodeError

from chan.config.settings import Config
from chan.config.runtime import save_model
from chan.gateio_api import GateIoFuturesRestApi
from chan.heartbeat import Heartbeat
from chan.live_milestone import LiveMilestone
from chan.models.model_loader import load_static_cell_model
from chan.shutdown_control import ShutdownControl
from chan.static_cell_candles import DAY, TIMESTAMP_ORIGIN, decode_candles
from chan.static_cell_executor import StaticCellModel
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
MAX_ACTIVE_MARGIN_FRACTION = Decimal("0.70")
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
    plan: dict[str, torch.Tensor]
    slots: list[_Slot] = field(default_factory=list)
    crosses: int = 0
    entry_deadline: int | None = None
    exit_deadline: int | None = None
    model: StaticCellModel | None = None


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
        self.model = model
        self.logger = logger
        self.archive_path = archive_path
        if api.cfg.max_hold_len <= 0:
            raise ValueError("max_hold_len must be positive")
        self.max_hold_seconds = api.cfg.max_hold_len * SEC_IN_MIN
        self.signals: dict[int, _Signal] = {}
        self.closes: dict[int, float] = {}
        self.scheduled_stop = False
        self.model_update_paused = False
        self.model_update_draining = False
        self.milestone = milestone
        self._milestone_check_failed = False
        self._milestone_error_log = 0.
        self._shutdown_requested = False

    def poll(self):
        self._manage_exits(poll=True)
        if self.milestone is not None and not (self.scheduled_stop or self._shutdown_requested):
            try:
                if self.milestone.shutdown_ready(locally_flat=not self.signals):
                    self.logger.error("self_shutdown reason=%s", self.milestone.state.shutdown_reason)
                    return True
                self.milestone.advance(locally_flat=not self.signals)
            except (OSError, *SLOT_ERRORS):
                self._log_milestone_error()
        return False

    def request_shutdown(self):
        self._shutdown_requested = True
        for signal in self.signals.values():
            for slot in signal.slots:
                if not slot.archived and slot.forced_exit_reason is None:
                    slot.forced_exit_reason = "shutdown"

    def on_bar(self, timestamp: int, close: float, *, crossed: bool):
        self.closes[timestamp] = close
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
                equity = Decimal(str(account[self.api.cfg.gate_account_balance_field]))
                self.milestone.observe_close(equity)
            except (OSError, *SLOT_ERRORS):
                self._milestone_check_failed = True
                self._log_milestone_error()
            else:
                self._milestone_check_failed = False

    def _log_milestone_error(self):
        now = time.monotonic()
        if now >= self._milestone_error_log:
            self.logger.exception("milestone_reconciliation_failed; new entries remain blocked")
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

    def _manage_exits(self, *, poll: bool = False):
        for timestamp, signal in tuple(self.signals.items()):
            for slot in signal.slots:
                if slot.archived:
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
                    except (OSError, KeyError, TypeError, ValueError):
                        if slot.should_log_issue("position_archive_failed"):
                            self.logger.exception("position_archive_failed entry=%s slot=%s", slot.entry["id"],
                                                  slot.index)
            if all(slot.archived for slot in signal.slots):
                del self.signals[timestamp]

    def _manage_slot(self, signal: _Signal, slot: _Slot, *, poll: bool):
        long = Decimal(str(slot.entry["size"])) > 0
        draining = self.milestone is not None and self.milestone.paused
        if slot.entry["status"] == "open" and signal.entry_deadline is not None:
            slot.entry = self._cancel(slot.entry)
            if Decimal(str(slot.entry["left"])):
                self.logger.info("entry_cancelled order=%s slot=%s t2_bar=%s unfilled=%s exchange_time=%s",
                                 slot.entry["id"], slot.index, signal.entry_deadline, slot.entry["left"],
                                 slot.entry.get("finish_time"))
            self._collect_fills(slot)
        elif poll and (self.scheduled_stop or draining or self.model_update_draining) and slot.entry["status"] == "open":
            reason = ("scheduled_stop" if self.scheduled_stop else
                      "milestone_drain" if draining else "model_update")
            try:
                slot.entry = self._cancel(slot.entry)
            except SLOT_ERRORS:
                if slot.should_log_issue("scheduled_entry_cancel_unconfirmed"):
                    self.logger.exception("scheduled_entry_cancel_unconfirmed order=%s; will retry",
                                          slot.entry["id"])
            else:
                self.logger.info("entry_cancelled order=%s slot=%s reason=%s unfilled=%s",
                                 slot.entry["id"], slot.index, reason, slot.entry["left"])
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
            if signal.crosses >= 2 or (signal.entry_deadline is not None and lot.bar > signal.entry_deadline):
                self._fallback(slot, lot, long, signal.exit_deadline)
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
        update = model.policy_update_t1(signal.plan, close, filled)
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
            lot.exit_order = self._submit_exit(lot, long, Decimal(0))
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

    def _archive_finished(self, timestamp: int, slot: _Slot):
        balance = None
        if slot.accounted:
            try:
                account = self.api.get_futures_account()
                balance = account[self.api.cfg.gate_account_balance_field]
            except RequestException as exc:
                self.logger.warning("Post-close balance unavailable for entry %s: %s", slot.entry["id"], exc)
            self.logger.info("position_closed entry=%s slot=%s account_balance=%s", slot.entry["id"], slot.index, balance)
        if self.archive_path is not None:
            record = {"signal_timestamp": timestamp, "slot": slot.index, "entry": slot.entry,
                      "entry_trades": slot.entry_trades, "exits": slot.exits, "account_balance": balance}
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
            raise
        return _checked_order(order, size=size)

    def _round_price(self, price: float, *, buy: bool) -> Decimal:
        tick = Decimal(str(self.api._get_contract_spec()["order_price_round"]))
        return (Decimal(str(price)) / tick).to_integral_value(
            rounding=ROUND_FLOOR if buy else ROUND_CEILING,
        ) * tick

    def enter(self, timestamp: int, plan: dict[str, torch.Tensor]):
        if (self.model_update_paused or self._milestone_check_failed
                or (self.milestone is not None and self.milestone.paused)):
            return
        long = bool(plan["is_long"][0])
        active = plan["active"][0].nonzero(as_tuple=True)[0].tolist()
        if not active:
            return
        spec = self.api._get_contract_spec()
        minimum = Decimal(str(spec["order_size_min"]))
        maximum = Decimal(str(spec["order_size_max"]))
        multiplier = Decimal(str(spec["quanto_multiplier"]))
        account = self.api.get_futures_account()
        _require_hedge_mode(account)
        equity = Decimal(str(account[self.api.cfg.gate_account_balance_field]))
        available = Decimal(str(account["available"]))
        leverage = Decimal(self.api.cfg.gate_leverage)
        margin_limit = equity * MAX_ACTIVE_MARGIN_FRACTION
        active_margin = sum(slot.active_margin() for s in self.signals.values() for slot in s.slots)
        signal = _Signal(plan, model=self.model)
        self.signals[timestamp] = signal
        for index in active:
            fraction = Decimal(str(float(plan["margin"][0, index])))
            price = self._round_price(float(plan["entry_price"][0, index]), buy=long)
            margin_per_contract = price * multiplier / leverage
            size = (equity * fraction / margin_per_contract).to_integral_value(rounding=ROUND_FLOOR)
            margin = size * margin_per_contract
            if not minimum <= size <= maximum or margin > available:
                self.logger.info("Skipping slot %d: order size or account limit", index)
                continue
            if active_margin + margin > margin_limit:
                self.logger.info("Skipping slot %d: pending entries and open positions would exceed 70%% margin", index)
                continue
            hold_deadline = time.monotonic() + self.max_hold_seconds
            order = self._submit(size if long else -size, price, reduce_only=False)
            if order is None:
                continue
            slot = _Slot(index, order, margin_per_contract, hold_deadline)
            signal.slots.append(slot)
            self.logger.info("entry_posted signal=%s slot=%s order=%s price=%s margin=%s size=%s exchange_time=%s",
                             timestamp, index, order["id"], price, margin, size, order.get("create_time"))
            reserved = slot.active_margin()
            active_margin += reserved
            available -= reserved
        if not signal.slots:
            del self.signals[timestamp]


def _load_history(api, start: int, end: int) -> list[dict]:
    candles = {}
    for first in range(start, end, 1000 * 60):
        last = min(first + 1000 * 60, end)
        candles.update({bar["t"]: bar for bar in api.get_kline_data(start=first, end=last - 1)
                        if first <= bar["t"] < last})
    return [candles[timestamp] for timestamp in sorted(candles)]


def _warm_stream(api, model, cfg, end):
    bootstrap = 3 * DAY
    candles = _load_history(api, end - bootstrap * 60, end)
    start = (end - bootstrap * 60 - TIMESTAMP_ORIGIN) // 60
    market = decode_candles(candles, TIMESTAMP_ORIGIN, start, start + bootstrap, log_volume=False)
    stream = StaticCellStream(model, cfg)
    for index, candle in enumerate(market, start=start):
        stream.append(index, candle)
    return stream


def _prepare_update(path, cfg, end):
    model = load_static_cell_model(path)
    if isinstance(model, ProductionStaticCellV2):
        raise ValueError("Gate execution for policy V2 is disabled pending replay and funding reconciliation")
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
        self.runner.model_update_paused = True
        self.logger.info("model_update_started path=%s", path)

    def append(self, native_id, candle):
        if self.runner.model_update_paused:
            if len(self.pending) < 3 * DAY + 1:
                self.pending.append((native_id, candle.clone()))

    def step(self):
        try:
            if self.future is not None:
                if not self.future.done():
                    return None
                completed, self.future = self.future, None
                self.candidate = completed.result()
                self.runner.model_update_draining = True
            if self.candidate is None:
                return None
            if len(self.pending) > 3 * DAY:
                raise RuntimeError("Replacement stream fell too far behind")
            model, stream = self.candidate
            for _ in range(min(len(self.pending), 20)):
                index, candle = self.pending.popleft()
                stream.append(index, candle)
            if self.pending or any(
                not slot.archived and (slot.entry["status"] == "open" or slot.accounted < _filled(slot.entry))
                for signal in self.runner.signals.values() for slot in signal.slots
            ):
                return None
            now = time.monotonic()
            if now < self.next_verify:
                return None
            try:
                orders = self.runner.api.get_open_contract_orders()
                if not isinstance(orders, list) or any(
                    order.get("reduce_only", order.get("is_reduce_only")) is not True for order in orders
                ):
                    raise ValueError("Cannot verify that all Gate entry orders were cancelled")
            except SLOT_ERRORS:
                self.next_verify = now + REPEAT_LOG_SECONDS
                self.logger.exception("model_update_waiting_for_entry_reconciliation")
                return None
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
        self.runner.model_update_draining = False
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
                                available: int) -> bool:
    if available >= MEMORY_HEADROOM_KIB:
        return False
    before = len(stream.local.closes)
    if stream.last_id is not None and stream.trim_history():
        runner.trim_closes(TIMESTAMP_ORIGIN + stream.last_id * SEC_IN_MIN)
        logger.warning("Low host memory (%.0f MiB available): trimmed candle history from %d to %d bars",
                       available / 1024, before, len(stream.local.closes))
    else:
        logger.warning("Low host memory (%.0f MiB available): no safe candle history trim (%d bars)",
                       available / 1024, before)
    return True


def run_static_cell(model_path: Path, *, live: bool = False, shutdown_socket: Path | None = None):
    mode = "live" if live else "demo"
    cfg = (Config(gate_host=LIVE_HOST) if live else
           Config(gate_host=DEMO_HOST, gate_api_key_env="GATE_DEMO_API_KEY",
                  gate_api_secret_env="GATE_DEMO_API_SECRET"))
    logger = setup_runtime_logger(cfg, name=f"chan.static_cell.{mode}")
    model = load_static_cell_model(model_path)
    if isinstance(model, ProductionStaticCellV2):
        raise RuntimeError("Gate execution for policy V2 is disabled pending replay and funding reconciliation")
    api = GateIoFuturesRestApi(cfg, logger=logger, decimal_sizes=True)
    _require_hedge_mode(api.get_futures_account())
    _require_flat_contract(api, mode)
    runner = StaticCellExecutor(api, model, logger, Path(cfg.log_dir) / f"{mode}_finished_orders.jsonl", live=live)
    # Keep one extra day for EMA/feature startup before collecting 24-hour donors.
    end = int(time.time()) // 60 * 60
    stream = _warm_stream(api, model, cfg, end)
    candle = None
    _require_hedge_mode(api.get_futures_account())
    _require_flat_contract(api, mode)
    api.set_static_cell_leverage()
    heartbeat_url = os.environ.get("CHAN_HEARTBEAT_URL") if live else None
    heartbeat = Heartbeat(heartbeat_url, logger) if heartbeat_url else None
    control = ShutdownControl(shutdown_socket, logger) if shutdown_socket is not None else None
    update = _ModelUpdate(runner, logger) if control is not None else None
    logger.info("Gate.io %s ready: %d completed one-minute candles", mode, len(stream.local.closes))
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
                    if began >= next_pressure_trim and _trim_under_memory_pressure(stream, runner, logger, available):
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
                        crossed, signal = stream.append(index, candle)
                        runner.on_bar(bar["t"], float(bar["c"]), crossed=crossed)
                        if update is not None:
                            update.append(index, candle)
                        if stream.trimmed:
                            runner.trim_closes(bar["t"])
                            logger.info("Trimmed %s candle history to %s completed bars", mode, len(stream.local.closes))
                    end = latest
                    if (signal is not None and signal.ready and latest == now and int(time.time()) - latest < 60
                            and (control is None or not control.paused)):
                        _enter_latest(runner, runner.model, signal.model_inputs(),
                                      candle[KCol.CLOSE].reshape(1), new[-1]["t"])
            if update is not None and not control.paused:
                replacement = update.step()
                if replacement is not None:
                    stream = replacement
                    model = runner.model
            if heartbeat is not None:
                heartbeat.step(time.monotonic(), ready=int(time.time()) - end < 120)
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
def _enter_latest(runner, model, inputs, close, timestamp: int):
    forecasts = model(**inputs)
    runner.enter(timestamp, model.policy_entry_t0(forecasts, t0_close=close, is_long=inputs["is_long"]))
