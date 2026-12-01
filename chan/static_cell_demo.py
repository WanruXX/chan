"""Gate.io execution for the static-cell policy."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from uuid import uuid4

import torch
from requests import HTTPError, RequestException

from chan.config.settings import Config
from chan.gateio_api import GateIoFuturesRestApi
from chan.models.model_loader import load_static_cell_model
from chan.static_cell_candles import DAY, TIMESTAMP_ORIGIN, decode_candles
from chan.static_cell_stream import StaticCellStream
from chan.utils.logging_utils import setup_runtime_logger
from jiushu.hsvcm_config import KCol


DEMO_HOST = "https://api-testnet.gateapi.io"
LIVE_HOST = "https://api.gateio.ws"
POLL_SECONDS = 1
MAX_ACTIVE_MARGIN_FRACTION = Decimal("0.70")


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


@dataclass
class _Slot:
    index: int
    entry: dict
    margin_per_contract: Decimal
    lots: list[_Lot] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    accounted: Decimal = Decimal(0)
    entry_trades: list[dict] = field(default_factory=list)
    exits: list[dict] = field(default_factory=list)
    archived: bool = False

    def active_margin(self) -> Decimal:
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


def _filled(order: dict) -> Decimal:
    return abs(Decimal(str(order["size"]))) - abs(Decimal(str(order["left"])))


class StaticCellExecutor:
    def __init__(self, api, model, logger, archive_path: Path | None = None, *, live: bool = False):
        if api.cfg.gate_host != (LIVE_HOST if live else DEMO_HOST):
            raise ValueError("Gate.io host does not match the selected static-cell execution mode")
        self.api = api
        self.model = model
        self.logger = logger
        self.archive_path = archive_path
        self.signals: dict[int, _Signal] = {}
        self.closes: dict[int, float] = {}

    def poll(self):
        for signal in self.signals.values():
            for slot in signal.slots:
                if slot.entry["status"] == "open":
                    slot.entry = self.api.get_futures_order(slot.entry["id"])
                self._collect_fills(slot)
                for lot in slot.lots:
                    if lot.exit_order is not None and lot.exit_order["status"] == "open":
                        lot.exit_order = self.api.get_futures_order(lot.exit_order["id"])
                    self._report_exit(slot, lot)
        self._manage_exits()

    def on_bar(self, timestamp: int, close: float, *, crossed: bool):
        self.closes[timestamp] = close
        if crossed:
            for signal in self.signals.values():
                signal.crosses += 1
                if signal.crosses == 2:
                    signal.exit_deadline = timestamp
                if signal.crosses == 1:
                    signal.entry_deadline = timestamp
                    for slot in signal.slots:
                        if slot.entry["status"] == "open":
                            slot.entry = self._cancel(slot.entry)
                            if Decimal(str(slot.entry["left"])):
                                self.logger.info("entry_cancelled order=%s slot=%s t2_bar=%s unfilled=%s exchange_time=%s",
                                                 slot.entry["id"], slot.index, timestamp, slot.entry["left"],
                                                 slot.entry.get("finish_time"))
                            self._collect_fills(slot)
        self._manage_exits()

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
        if not isinstance(updated, dict) or updated["status"] != "finished":
            raise RuntimeError(f"Gate.io did not confirm cancellation of {order['id']}")
        return updated

    def _collect_fills(self, slot: _Slot):
        confirmed = _filled(slot.entry)
        if confirmed <= slot.accounted:
            return
        for trade in self.api.get_contract_order_trades(slot.entry["id"]):
            trade_id = str(trade["id"])
            if trade_id in slot.seen:
                continue
            size = abs(Decimal(str(trade["size"])))
            millisecond = trade.get("create_time_ms")
            timestamp = Decimal(str(trade["create_time"])) if millisecond is None else Decimal(str(millisecond)) / 1000
            bar = int(timestamp // 60) * 60
            slot.lots.append(_Lot(bar, size, trade))
            slot.entry_trades.append(trade)
            slot.seen.add(trade_id)
            slot.accounted += size
            self.logger.info("entry_filled order=%s slot=%s trade=%s exchange_time=%s fill_bar=%s size=%s price=%s",
                             slot.entry["id"], slot.index, trade_id, timestamp, bar, size, trade.get("price"))
        if slot.accounted < confirmed:
            self.logger.warning("Waiting for trade timestamps for order %s", slot.entry["id"])

    def _manage_exits(self):
        for timestamp, signal in tuple(self.signals.items()):
            long = bool(signal.plan["is_long"][0])
            for slot in signal.slots:
                for lot in slot.lots:
                    if not lot.size:
                        continue
                    if signal.crosses >= 2 or (
                        signal.entry_deadline is not None and lot.bar > signal.entry_deadline
                    ):
                        self._fallback(slot, lot, long, signal.exit_deadline)
                    elif not lot.quoted and lot.bar in self.closes:
                        self._quote(signal, slot, lot, long)
                if (not slot.archived and slot.entry["status"] == "finished" and slot.accounted >= _filled(slot.entry)
                        and all(not lot.size or (lot.exit_order is not None and _filled(lot.exit_order) == lot.size)
                                for lot in slot.lots)):
                    self._archive_finished(timestamp, slot)
            if all(slot.archived for slot in signal.slots):
                del self.signals[timestamp]

    @torch.inference_mode()
    def _quote(self, signal: _Signal, slot: _Slot, lot: _Lot, long: bool):
        filled = torch.zeros_like(signal.plan["active"])
        filled[0, slot.index] = True
        close = torch.full_like(signal.plan["entry_price"], torch.nan)
        close[0, slot.index] = self.closes[lot.bar]
        update = self.model.policy_update_t1(signal.plan, close, filled)
        if bool(update["post_exit"][0, slot.index]):
            price = self._round_price(float(update["exit_price"][0, slot.index]), buy=not long)
            lot.exit_order = self._submit(-lot.size if long else lot.size, price, reduce_only=True)
            if lot.exit_order is not None:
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
            lot.exit_order = self._submit(-lot.size if long else lot.size, Decimal(0), reduce_only=True)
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

    def _submit(self, size: Decimal, price: Decimal, *, reduce_only: bool) -> dict | None:
        text = f"t-csc-{uuid4().hex[:16]}"
        self.logger.info("Submitting Gate.io order %s size=%s price=%s reduce_only=%s", text, size, price, reduce_only)
        try:
            order = self.api.submit_static_cell_order(size, price, text, reduce_only=reduce_only)
        except HTTPError as exc:
            if price and exc.response is not None and exc.response.status_code == 400:
                payload = exc.response.json()
                if isinstance(payload, dict) and payload.get("label") == "POC_FILL_IMMEDIATELY":
                    self.logger.info("Gate.io rejected marketable post-only order %s", text)
                    return None
            raise
        if not isinstance(order, dict) or not {"id", "status", "size", "left"} <= order.keys():
            raise RuntimeError(f"Unconfirmed Gate.io submission {text}; inspect the account before restarting")
        return order

    def _round_price(self, price: float, *, buy: bool) -> Decimal:
        tick = Decimal(str(self.api._get_contract_spec()["order_price_round"]))
        return (Decimal(str(price)) / tick).to_integral_value(
            rounding=ROUND_FLOOR if buy else ROUND_CEILING,
        ) * tick

    def enter(self, timestamp: int, plan: dict[str, torch.Tensor]):
        long = bool(plan["is_long"][0])
        if any(bool(signal.plan["is_long"][0]) != long for signal in self.signals.values()):
            self.logger.info("Skipping opposite-side signal on the account's net position")
            return
        active = plan["active"][0].nonzero(as_tuple=True)[0].tolist()
        if not active:
            return
        spec = self.api._get_contract_spec()
        minimum = Decimal(str(spec["order_size_min"]))
        maximum = Decimal(str(spec["order_size_max"]))
        multiplier = Decimal(str(spec["quanto_multiplier"]))
        account = self.api.get_futures_account()
        _require_single_position_mode(account)
        equity = Decimal(str(account[self.api.cfg.gate_account_balance_field]))
        available = Decimal(str(account["available"]))
        leverage = Decimal(self.api.cfg.gate_leverage)
        margin_limit = equity * MAX_ACTIVE_MARGIN_FRACTION
        active_margin = sum(slot.active_margin() for s in self.signals.values() for slot in s.slots)
        signal = _Signal(plan)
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
            order = self._submit(size if long else -size, price, reduce_only=False)
            if order is None:
                continue
            slot = _Slot(index, order, margin_per_contract)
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


def _require_single_position_mode(account: dict):
    if account.get("in_dual_mode") or account.get("position_mode") in {"dual", "dual_plus"}:
        raise RuntimeError("Static-cell execution requires single-position mode")


def run_static_cell(model_path: Path, *, live: bool = False):
    mode = "live" if live else "demo"
    cfg = (Config(gate_host=LIVE_HOST) if live else
           Config(gate_host=DEMO_HOST, gate_api_key_env="GATE_DEMO_API_KEY",
                  gate_api_secret_env="GATE_DEMO_API_SECRET"))
    logger = setup_runtime_logger(cfg, name=f"chan.static_cell.{mode}")
    api = GateIoFuturesRestApi(cfg, logger=logger)
    model = load_static_cell_model(model_path)
    _require_single_position_mode(api.get_futures_account())
    if api.get_open_contract_orders() or api.get_futures_position():
        raise RuntimeError(f"Start with no open {cfg.gate_contract} {mode} orders or positions")
    runner = StaticCellExecutor(api, model, logger, Path(cfg.log_dir) / f"{mode}_finished_orders.jsonl", live=live)
    # Keep one extra day for EMA/feature startup before collecting 24-hour donors.
    bootstrap = 3 * DAY
    end = int(time.time()) // 60 * 60
    candles = _load_history(api, end - bootstrap * 60, end)
    start_id = (end - bootstrap * 60 - TIMESTAMP_ORIGIN) // 60
    market = decode_candles(candles, TIMESTAMP_ORIGIN, start_id, start_id + bootstrap, log_volume=False)
    stream = StaticCellStream(model, cfg)
    for i, candle in enumerate(market, start=start_id):
        stream.append(i, candle)
    _require_single_position_mode(api.get_futures_account())
    if api.get_open_contract_orders() or api.get_futures_position():
        raise RuntimeError(f"{cfg.gate_contract} {mode} account is no longer flat after warmup")
    api._set_leverage()
    logger.info("Gate.io %s ready: %d completed one-minute candles", mode, len(candles))
    try:
        while True:
            began = time.monotonic()
            runner.poll()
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
                        if stream.trimmed:
                            runner.trim_closes(bar["t"])
                            logger.info("Trimmed %s candle history to %s completed bars", mode, len(stream.local.closes))
                    end = latest
                    if signal is not None and signal.ready and latest == now and int(time.time()) - latest < 60:
                        _enter_latest(runner, model, signal.model_inputs(),
                                      candle[KCol.CLOSE].reshape(1), new[-1]["t"])
            time.sleep(max(0, POLL_SECONDS - (time.monotonic() - began)))
    except KeyboardInterrupt:
        logger.info("Gate.io %s runner interrupted", mode)
        return 130
    finally:
        if runner.signals:
            logger.warning("%s runner stopped with tracked orders; check and reconcile the account", mode)


@torch.inference_mode()
def _enter_latest(runner, model, inputs, close, timestamp: int):
    forecasts = model(**inputs)
    runner.enter(timestamp, model.policy_entry_t0(forecasts, t0_close=close, is_long=inputs["is_long"]))
