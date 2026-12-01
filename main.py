"""Terminal entrypoint for the live Chan trading system."""

import argparse
import os
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

from chan.config.settings import Config
from chan.gateio_api import GateIoFuturesRestApi
from chan.models.model_loader import load_decision_model
from chan.trading_executor import TradingExecutor
from chan.utils.feature_engineer import FeatureContainer
from chan.utils.logging_utils import setup_runtime_logger
from chan.utils.utilities import SEC_IN_MIN, TradeStatus


def main():
	cfg = _load_runtime_config()
	logger = setup_runtime_logger(cfg)
	model = load_decision_model(cfg)
	rest_api = GateIoFuturesRestApi(cfg, logger=logger)
	feature_container = FeatureContainer(logger, cfg)
	executor = TradingExecutor(feature_container, model, rest_api, cfg, logger)

	print(f"Starting live trader for {cfg.gate_contract} on Gate.io futures.")
	print(f"Runtime environment: {_runtime_env_name()}")
	print("Press Ctrl+C to request manual shutdown.")
	logger.info("Starting terminal live trader for %s", cfg.gate_contract)

	initialized = False
	while True:
		try:
			if not initialized:
				executor.initialize()
				_print_initial_balance(executor, cfg)
				initialized = True
			started_at = time.monotonic()
			decision = executor.run_once()
			_print_decision(decision, executor)
			sleep_seconds = max(1.0, SEC_IN_MIN - (time.monotonic() - started_at))
			time.sleep(sleep_seconds)
		except KeyboardInterrupt:
			logger.warning("Manual shutdown requested from terminal")
			if _confirm_shutdown_twice(executor, executor.rest_api, executor.cfg):
				logger.warning("Manual shutdown confirmed")
				print("Shutdown confirmed. Exiting terminal runner.")
				return 0
			logger.info("Manual shutdown cancelled")
			print("Shutdown cancelled. Resuming live runner.")


def _runtime_env_name():
	return os.environ.get("CHAN_GATE_ENV", "live").strip().lower() or "live"


def _load_runtime_config():
	env_name = _runtime_env_name()
	if env_name in {"demo", "testnet"}:
		return Config(
			gate_host=os.environ.get("GATE_DEMO_HOST", "https://api-testnet.gateapi.io"),
			gate_api_key_env="GATE_DEMO_API_KEY",
			gate_api_secret_env="GATE_DEMO_API_SECRET",
		)
	if env_name == "live":
		return Config()
	raise ValueError("Unsupported CHAN_GATE_ENV. Use 'live' or 'demo'.")


def _print_initial_balance(executor, cfg):
	balance = executor.account_balance
	if balance is None:
		print(f"Initial futures account balance ({cfg.gate_account_balance_field}): unknown")
		return
	print(f"Initial futures account balance ({cfg.gate_account_balance_field}): {_format_optional_decimal(balance)}")


def _print_decision(decision, executor):
	timestamp = _latest_timestamp_text(executor)
	if decision.system_status.name != "RUNNING":
		print(f"[{timestamp}] system_status={decision.system_status.name}")
		return
	if decision.action_index is not None:
		print(
			f"[{timestamp}] transition={decision.transition_type} action_index={decision.action_index} "
			f"enter_requested={decision.should_enter} status={decision.trade_status.name} "
			f"limit={decision.entry_price} tp={decision.take_profit_price} sl={decision.stop_loss_price}"
		)
		return
	if decision.should_close or decision.should_enter:
		print(
			f"[{timestamp}] close={decision.should_close} enter={decision.should_enter} "
			f"status={decision.trade_status.name} transition={decision.transition_type} reason={decision.close_reason}"
		)
		return
	print(f"[{timestamp}] running status={executor.trade_status.name} synced={executor.is_synced}")


def _latest_timestamp_text(executor):
	timestamps = executor.feature_container.timestamps
	if len(timestamps) == 0:
		return "no-kline"
	return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(timestamps[-1].item())))


def _confirm_shutdown_twice(executor, rest_api, cfg):
	_report_open_position(executor, rest_api, cfg)
	first = input("Confirm shutdown? Type YES: ").strip()
	if first != "YES":
		return False
	second = input("Confirm again. Type SHUTDOWN: ").strip()
	return second == "SHUTDOWN"


def _report_open_position(executor, rest_api, cfg):
	position = _safe_get_position(rest_api)
	position_size = _position_size(position)
	if position_size == 0 and executor.trade_status == TradeStatus.EMPTY:
		print("No open position is currently held.")
		return

	last_price = _last_minute_price(executor)
	entry_price = _entry_price(position)
	side = _position_side(position_size, executor.trade_status)
	price_diff = None if entry_price is None or last_price is None else last_price - entry_price
	expected_return = None
	if price_diff is not None and entry_price and entry_price != 0:
		direction = Decimal("1") if side == "LONG" else Decimal("-1")
		expected_return = price_diff * direction / entry_price

	print("Open position detected during shutdown request:")
	print(f"  side: {side}")
	print(f"  position size: {position_size}")
	print(f"  entry price: {_format_optional_decimal(entry_price)}")
	print(f"  last minute close: {_format_optional_decimal(last_price)}")
	print(f"  price difference vs open: {_format_optional_decimal(price_diff)}")
	print(f"  expected return: {_format_percent(expected_return)}")


def _safe_get_position(rest_api):
	try:
		if hasattr(rest_api, "get_futures_position"):
			position = rest_api.get_futures_position()
			return position if isinstance(position, dict) else None
	except Exception as exc:
		if _is_empty_position_error(exc):
			return None
		print(f"Could not query live position for shutdown report: {exc}")
	return None


def _is_empty_position_error(exc):
	response = getattr(exc, "response", None)
	if response is None:
		return False
	try:
		payload = response.json()
	except ValueError:
		return False
	label = str(payload.get("label", "")).upper() if isinstance(payload, dict) else ""
	return label in {"POSITION_EMPTY", "POSITION_NOT_FOUND"}


def _position_size(position):
	if not isinstance(position, dict):
		return Decimal("0")
	for key in ("size", "value", "contracts"):
		value = position.get(key)
		if value is not None:
			parsed = _to_decimal(value)
			if parsed is not None:
				return parsed
	return Decimal("0")


def _entry_price(position):
	if not isinstance(position, dict):
		return None
	for key in ("entry_price", "open_price", "history_entry_price"):
		value = position.get(key)
		parsed = _to_decimal(value)
		if parsed is not None and parsed != 0:
			return parsed
	return None


def _last_minute_price(executor):
	closes = executor.feature_container.closes
	if len(closes) == 0:
		return None
	return Decimal(str(float(closes[-1].item())))


def _position_side(position_size, trade_status):
	if position_size > 0:
		return "LONG"
	if position_size < 0:
		return "SHORT"
	if trade_status == TradeStatus.LONG:
		return "LONG"
	if trade_status == TradeStatus.SHORT:
		return "SHORT"
	return "UNKNOWN"


def _to_decimal(value):
	if value is None:
		return None
	try:
		return Decimal(str(value))
	except (InvalidOperation, ValueError):
		return None


def _format_optional_decimal(value):
	if value is None:
		return "unknown"
	return format(value.normalize(), "f")


def _format_percent(value):
	if value is None:
		return "unknown"
	return f"{(value * Decimal('100')).quantize(Decimal('0.0001'))}%"


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	mode = parser.add_mutually_exclusive_group()
	mode.add_argument("--static-cell-demo", action="store_true", help="Run the static-cell policy on Gate.io testnet")
	mode.add_argument("--static-cell-live", action="store_true", help="Trade real funds with the Gate.io static-cell policy")
	parser.add_argument("--model", default=None, type=Path, help="Trusted static-cell policy pickle")
	args = parser.parse_args()
	if args.static_cell_demo or args.static_cell_live:
		from chan.static_cell_demo import run_static_cell

		raise SystemExit(run_static_cell(args.model or Path("chan", "models", "ETH_policy_v1.pkl"),
		                               live=args.static_cell_live))
	if args.model is not None:
		parser.error("--model requires --static-cell-demo or --static-cell-live")
	raise SystemExit(main())
