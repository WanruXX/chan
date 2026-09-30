"""Offline two-day simulation using recorded Gate.io kline responses."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chan.utils.feature_engineer as feature_engineer_module
from chan.config.settings import Config
from chan.models.model_loader import load_decision_model
from chan.trading_executor import TradeDecision, TradingExecutor
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.utilities import StatusCode, TradeStatus


INIT_BARS = 1440
DEFAULT_TRADING_BARS = 1440 * 2


@dataclass
class SimulatedPosition:
    side: TradeStatus
    quantity: Decimal
    order_size: int
    entry_price: Decimal
    entry_timestamp: int
    entry_balance: Decimal
    entry_fee: Decimal
    stop_loss_price: Decimal | None
    take_profit_price: Decimal | None
    transition_type: str | None
    order_id: str


@dataclass
class SimulatedTrade:
    side: str
    entry_time: int
    exit_time: int
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal
    gross_pnl: Decimal
    entry_fee: Decimal
    exit_fee: Decimal
    net_pnl: Decimal
    balance_after: Decimal
    reason: str
    transition_type: str | None


@dataclass
class SimulationStats:
    fx_events: int = 0
    model_events: int = 0
    entries: int = 0
    exits: Counter = field(default_factory=Counter)
    refreshes: int = 0
    prediction_events: Counter = field(default_factory=Counter)


class OfflineRestApi:
    def __init__(self, bars: list[dict[str, Any]], initial_balance: Decimal, cfg: Config):
        self.bars = bars
        self.cfg = cfg
        self.cursor = INIT_BARS
        self.balance = initial_balance
        self.positions: dict[str, SimulatedPosition] = {}
        self.order_seq = 0
        self.trade_log: list[SimulatedTrade] = []
        self.last_returned_bar: dict[str, Any] | None = None

    def get_kline_data(self, limit=None):
        if limit is not None:
            return self.bars[:limit]
        if self.cursor >= len(self.bars):
            return []
        bar = self.bars[self.cursor]
        self.cursor += 1
        self.last_returned_bar = bar
        return [bar]

    def get_futures_account(self):
        return {self.cfg.gate_account_balance_field: str(self.balance)}

    def get_execution_time(self):
        return self._current_timestamp()

    def get_futures_order(self, order_id):
        position = self.positions.get(order_id)
        if position is None:
            return {"id": order_id, "status": "finished", "finish_as": "filled", "is_close": True}
        filled_order = {"id": order_id, "status": "finished", "finish_as": "filled", "size": str(position.order_size), "left": "0"}
        if self.last_returned_bar is None:
            return filled_order
        stop_loss_price = position.stop_loss_price
        take_profit_price = position.take_profit_price
        if stop_loss_price is None and take_profit_price is None:
            return filled_order

        bar_low = Decimal(str(self.last_returned_bar["l"]))
        bar_high = Decimal(str(self.last_returned_bar["h"]))
        if stop_loss_price is not None and position.side == TradeStatus.LONG and bar_low <= stop_loss_price:
            self._close_position(order_id, stop_loss_price, "gate_stop_loss")
            return {"id": order_id, "status": "finished", "finish_as": "stop_loss", "is_close": True}
        if stop_loss_price is not None and position.side == TradeStatus.SHORT and bar_high >= stop_loss_price:
            self._close_position(order_id, stop_loss_price, "gate_stop_loss")
            return {"id": order_id, "status": "finished", "finish_as": "stop_loss", "is_close": True}
        if take_profit_price is not None and position.side == TradeStatus.LONG and bar_high >= take_profit_price:
            self._close_position(order_id, take_profit_price, "gate_take_profit")
            return {"id": order_id, "status": "finished", "finish_as": "take_profit", "is_close": True}
        if take_profit_price is not None and position.side == TradeStatus.SHORT and bar_low <= take_profit_price:
            self._close_position(order_id, take_profit_price, "gate_take_profit")
            return {"id": order_id, "status": "finished", "finish_as": "take_profit", "is_close": True}
        return filled_order

    def enter_long(self, decision: TradeDecision):
        return self._enter_position(TradeStatus.LONG, decision)

    def enter_short(self, decision: TradeDecision):
        return self._enter_position(TradeStatus.SHORT, decision)

    def close_long(self, decision: TradeDecision):
        return self._close_from_decision(decision)

    def close_short(self, decision: TradeDecision):
        return self._close_from_decision(decision)

    def force_close_end(self):
        for order_id in list(self.positions):
            self._close_position(order_id, self._current_close_price(), "end_of_simulation")

    def mark_to_market_equity(self):
        exit_price = self._current_close_price()
        equity = self.balance
        for position in self.positions.values():
            equity += self._unrealized_pnl(position, exit_price) - self._fee_for(position.quantity, exit_price)
        return equity

    def next_timestamp(self):
        if self.cursor >= len(self.bars):
            return int(self.bars[-1]["t"])
        return int(self.bars[self.cursor]["t"])

    def _enter_position(self, side: TradeStatus, decision: TradeDecision):
        rate = Decimal(str(self.cfg.stop_loss_rate))
        if not rate.is_finite() or not Decimal("0") < rate < Decimal("1"):
            raise ValueError("stop_loss_rate must be a fraction strictly between zero and one")
        if decision.entry_price is None or decision.take_profit_price is None:
            raise ValueError("Maker entry requires entry_price and take_profit_price")
        price = Decimal(str(decision.entry_price))
        if not price.is_finite() or price <= 0:
            raise ValueError("entry_price must be positive and finite")
        notional = self.balance * Decimal(str(self.cfg.gate_entry_balance_fraction)) * Decimal(str(self.cfg.gate_leverage))
        quantity = notional / price
        entry_fee = abs(quantity * price) * Decimal(str(self.cfg.gate_maker_fee_rate))
        self.balance -= entry_fee
        self.order_seq += 1
        order_id = f"sim-{self.order_seq}"
        order_size = 1000 if side == TradeStatus.LONG else -1000
        self.positions[order_id] = SimulatedPosition(
            side=side,
            quantity=quantity,
            order_size=order_size,
            entry_price=price,
            entry_timestamp=self._current_timestamp(),
            entry_balance=self.balance,
            entry_fee=entry_fee,
            stop_loss_price=price * (1 - rate if side == TradeStatus.LONG else 1 + rate),
            take_profit_price=None if decision.take_profit_price is None else Decimal(str(decision.take_profit_price)),
            transition_type=decision.transition_type,
            order_id=order_id,
        )
        return {"id": order_id, "status": "finished", "finish_as": "filled", "size": str(order_size)}

    def _close_from_decision(self, decision: TradeDecision):
        order_id = decision.position_id
        if order_id is None or order_id not in self.positions:
            return {"id": None, "status": "finished", "finish_as": "filled", "is_close": True}
        exit_price = self._current_close_price()
        self._close_position(order_id, exit_price, decision.close_reason or "strategy_close", self._close_fraction_for(decision, self.positions[order_id]))
        self.order_seq += 1
        return {"id": f"sim-{self.order_seq}", "status": "finished", "finish_as": "filled", "is_close": True}

    def _close_fraction_for(self, decision: TradeDecision, position: SimulatedPosition):
        if decision.order_size is not None and position.order_size:
            return min(Decimal("1"), abs(Decimal(decision.order_size) / Decimal(position.order_size)))
        return Decimal("1")

    def _close_position(self, order_id: str, exit_price: Decimal, reason: str, fraction: Decimal = Decimal("1")):
        position = self.positions.get(order_id)
        if position is None:
            return
        fraction = max(Decimal("0"), min(Decimal("1"), fraction))
        closing_quantity = position.quantity * fraction
        closing_entry_fee = position.entry_fee * fraction
        gross_pnl = self._unrealized_pnl(position, exit_price, closing_quantity)
        exit_fee = self._fee_for(closing_quantity, exit_price)
        net_pnl = gross_pnl - closing_entry_fee - exit_fee
        self.balance += gross_pnl - exit_fee
        self.trade_log.append(
            SimulatedTrade(
                side=position.side.name,
                entry_time=position.entry_timestamp,
                exit_time=self._current_timestamp(),
                entry_price=position.entry_price,
                exit_price=exit_price,
                quantity=closing_quantity,
                gross_pnl=gross_pnl,
                entry_fee=closing_entry_fee,
                exit_fee=exit_fee,
                net_pnl=net_pnl,
                balance_after=self.balance,
                reason=reason,
                transition_type=position.transition_type,
            )
        )
        if fraction >= 1:
            self.positions.pop(order_id, None)
            return
        self.positions[order_id] = SimulatedPosition(
            side=position.side,
            quantity=position.quantity - closing_quantity,
            order_size=int(position.order_size * (Decimal("1") - fraction)),
            entry_price=position.entry_price,
            entry_timestamp=position.entry_timestamp,
            entry_balance=position.entry_balance,
            entry_fee=position.entry_fee - closing_entry_fee,
            stop_loss_price=position.stop_loss_price,
            take_profit_price=position.take_profit_price,
            transition_type=position.transition_type,
            order_id=position.order_id,
        )

    def _unrealized_pnl(self, position: SimulatedPosition, exit_price: Decimal, quantity: Decimal | None = None):
        quantity = position.quantity if quantity is None else quantity
        if position.side == TradeStatus.LONG:
            return (exit_price - position.entry_price) * quantity
        return (position.entry_price - exit_price) * quantity

    def _fee_for(self, quantity: Decimal, price: Decimal):
        return abs(quantity * price) * Decimal(str(self.cfg.gate_taker_fee_rate))

    def _current_close_price(self):
        if self.last_returned_bar is not None:
            return Decimal(str(self.last_returned_bar["c"]))
        return Decimal(str(self.bars[self.cursor - 1]["c"]))

    def _current_timestamp(self):
        if self.last_returned_bar is not None:
            return int(self.last_returned_bar["t"])
        return int(self.bars[self.cursor - 1]["t"])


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


def build_logger(verbose=False):
    logger = logging.getLogger("chan.offline_simulation")
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO if verbose else logging.WARNING)
    return logger


def format_ts(timestamp: int):
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def load_bars(path: Path):
    with path.open("r", encoding="utf-8") as file:
        bars = json.load(file)
    if not isinstance(bars, list):
        raise TypeError("Expected top-level JSON list of kline dictionaries.")
    bars = sorted(bars, key=lambda entry: int(entry["t"]))
    expected_step = 60
    gaps = [idx for idx in range(1, len(bars)) if int(bars[idx]["t"]) - int(bars[idx - 1]["t"]) != expected_step]
    if gaps:
        raise ValueError(f"Kline timestamps are not continuous at indices: {gaps[:5]}")
    return bars


def run_simulation(data_path: Path, trading_bars: int, initial_balance: Decimal, taker_fee_rate: Decimal | None, verbose=False):
    bars = load_bars(data_path)
    required_bars = INIT_BARS + trading_bars
    if len(bars) < required_bars:
        raise ValueError(f"Need at least {required_bars} bars, found {len(bars)}")

    cfg = Config()
    cfg.gate_order_status_check_interval_seconds = 0
    if taker_fee_rate is not None:
        cfg.gate_taker_fee_rate = float(taker_fee_rate)
    logger = build_logger(verbose=verbose)
    model = load_decision_model(cfg)
    feature_container = FeatureContainer(logger, cfg)
    api = OfflineRestApi(bars[:required_bars], initial_balance, cfg)
    executor = TradingExecutor(feature_container, model, api, cfg, logger)
    stats = SimulationStats()

    with simulated_feature_clock(api):
        init_status = executor.initialize()
        if init_status != StatusCode.SYNC_SUCCESS:
            raise RuntimeError(f"Initialization failed with status {init_status}")

        while api.cursor < required_bars:
            decision = executor.run_once()
            if decision.system_status == StatusCode.REFRESHING:
                stats.refreshes += 1
                continue
            if decision.feature_result.points:
                stats.fx_events += 1
            if decision.action_index is not None:
                stats.model_events += 1
                if decision.transition_type is not None:
                    stats.prediction_events[decision.transition_type] += 1
            if decision.should_enter:
                stats.entries += 1
            if decision.should_close:
                stats.exits[decision.close_reason or "strategy_close"] += 1

        open_equity = api.mark_to_market_equity()
        had_open_position = bool(api.positions)
        api.force_close_end()
        if had_open_position:
            stats.exits["end_of_simulation"] += 1

    return {
        "bars_loaded": len(bars),
        "init_bars": INIT_BARS,
        "trading_bars": trading_bars,
        "start_time": int(bars[INIT_BARS]["t"]),
        "end_time": int(bars[required_bars - 1]["t"]),
        "initial_balance": initial_balance,
        "final_balance": api.balance,
        "open_equity_before_forced_close": open_equity,
        "position_fraction": Decimal(str(cfg.gate_entry_balance_fraction)),
        "leverage": cfg.gate_leverage,
        "maker_fee_rate": Decimal(str(cfg.gate_maker_fee_rate)),
        "taker_fee_rate": Decimal(str(cfg.gate_taker_fee_rate)),
        "stats": stats,
        "trades": api.trade_log,
    }


def print_report(result):
    initial_balance = result["initial_balance"]
    final_balance = result["final_balance"]
    pnl = final_balance - initial_balance
    return_pct = (pnl / initial_balance) * Decimal("100")
    stats = result["stats"]

    print("Offline simulation report")
    print(f"Data bars loaded: {result['bars_loaded']}")
    print(f"Initialization bars: {result['init_bars']}")
    print(f"Trading bars: {result['trading_bars']}")
    print(f"Trading window: {format_ts(result['start_time'])} -> {format_ts(result['end_time'])}")
    print(f"Initial balance: {initial_balance:.6f} USDT")
    print(f"Final balance: {final_balance:.6f} USDT")
    print(f"PnL: {pnl:.6f} USDT ({return_pct:.4f}%)")
    print(f"Position fraction: {(result['position_fraction'] * Decimal('100')):.2f}%")
    print(f"Leverage: {result['leverage']}x")
    print(f"Maker fee rate: {(result['maker_fee_rate'] * Decimal('100')):.4f}% per fill")
    print(f"Taker fee rate: {(result['taker_fee_rate'] * Decimal('100')):.4f}% per fill")
    print(f"Refreshes: {stats.refreshes}")
    print(f"FX events: {stats.fx_events}")
    print(f"Model inference events: {stats.model_events}")
    print(f"Entries: {stats.entries}")
    print(f"Closed trades: {len(result['trades'])}")
    print(f"Exit reasons: {dict(stats.exits)}")
    print(f"Prediction transition counts: {dict(stats.prediction_events)}")

    if not result["trades"]:
        print("No trades were opened. Action decoding is not connected yet.")
        return

    print("Trades:")
    for idx, trade in enumerate(result["trades"], start=1):
        print(
            f"  {idx}. {trade.side} {trade.transition_type} "
            f"{format_ts(trade.entry_time)} @ {trade.entry_price:.2f} -> "
            f"{format_ts(trade.exit_time)} @ {trade.exit_price:.2f}; "
            f"gross_pnl={trade.gross_pnl:.6f}, fees={(trade.entry_fee + trade.exit_fee):.6f}, "
            f"net_pnl={trade.net_pnl:.6f}, balance={trade.balance_after:.6f}, reason={trade.reason}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Run an offline Chan executor simulation from recorded kline JSON.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("scripts") / "ETH_USDT-test_3_days.json",
        help="Path to the recorded Gate.io kline JSON response.",
    )
    parser.add_argument("--initial-balance", type=Decimal, default=Decimal("100"), help="Starting simulated futures balance in USDT.")
    parser.add_argument("--taker-fee-rate", type=Decimal, default=None, help="Override taker fee rate per market fill. Defaults to Config.gate_taker_fee_rate.")
    parser.add_argument("--trading-bars", type=int, default=DEFAULT_TRADING_BARS, help="Number of post-init one-minute bars to trade.")
    parser.add_argument("--verbose", action="store_true", help="Show executor logs while running.")
    return parser.parse_args()


def main():
    args = parse_args()
    result = run_simulation(args.data, args.trading_bars, args.initial_balance, args.taker_fee_rate, verbose=args.verbose)
    print_report(result)


if __name__ == "__main__":
    main()