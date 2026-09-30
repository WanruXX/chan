import logging
from decimal import Decimal

import torch

from chan.config.settings import Config
from chan.trading_executor import OpenPosition, TradingExecutor
from chan.utils.utilities import FEAT_NUM, FeatureCalculationResult, StatusCode, TradeStatus


class FeatureContainerStub:
    def __init__(self):
        self.timestamps = torch.tensor([0], dtype=torch.long)
        self.closes = torch.tensor([100.0], dtype=torch.float32)
        self.cal_ml = type("MacdStub", (), {"macd_hist": torch.empty(0, dtype=torch.float32)})()
        self.true_updates = []

    def update_with_new_kline(self, klines):
        self.true_updates.append(klines)
        latest = klines[-1]
        timestamp = int(latest["t"])
        if timestamp > int(self.timestamps[-1].item()):
            self.timestamps = torch.cat((self.timestamps, torch.tensor([timestamp], dtype=torch.long)))
            self.closes = torch.cat((self.closes, torch.tensor([float(latest["c"])], dtype=torch.float32)))
        return StatusCode.SYNC_SUCCESS

    def get_current_x(self):
        return FeatureCalculationResult(
            features=torch.zeros((0, FEAT_NUM), dtype=torch.float32),
            candidate_ids=torch.empty(0, dtype=torch.long),
        )


class RestApiStub:
    def __init__(self):
        self.ticker_prices = []
        self.order_checks = []
        self.kline_calls = []

    def get_futures_ticker(self):
        price = self.ticker_prices.pop(0) if self.ticker_prices else "101"
        return {"contract": "ETH_USDT", "mark_price": str(price)}

    def get_kline_data(self, limit=None):
        self.kline_calls.append(limit)
        return [{"t": 60, "o": "100", "h": "102", "l": "99", "c": "101", "v": "0"}]

    def get_futures_order(self, order_id):
        self.order_checks.append(order_id)
        return {"id": order_id, "status": "open"}

    def get_futures_account(self):
        return {"total": "100"}

    def enter_long(self, decision):
        return None

    def enter_short(self, decision):
        return None

    def close_long(self, decision):
        return None

    def close_short(self, decision):
        return None


def _executor(rest_api, feature_container=None):
    cfg = Config()
    return TradingExecutor(
        feature_container or FeatureContainerStub(),
        None,
        rest_api,
        cfg,
        logging.getLogger("test.intraminute_timing"),
    )


def test_order_status_checks_only_on_configured_five_second_slots():
    rest_api = RestApiStub()
    executor = _executor(rest_api)
    executor.open_positions = [
        OpenPosition(
            position_id="order-1",
            trade_status=TradeStatus.SHORT,
            transition_type="t3_t3",
            entry_idx=0,
            account_balance=Decimal("100"),
            order_size=-5,
        )
    ]

    executor.sync_active_order_status(now=65)
    assert not executor.sync_active_order_status(now=65)
    assert not executor.sync_active_order_status(now=66)
    executor.sync_active_order_status(now=75)
    assert rest_api.order_checks == ["order-1", "order-1"]


def test_first_second_queries_and_consumes_true_kline():
    rest_api = RestApiStub()
    feature_container = FeatureContainerStub()
    executor = _executor(rest_api, feature_container)

    decision = executor._run_intraminute_once(119)

    assert not decision.should_enter
    assert feature_container.true_updates == []

    executor._run_intraminute_once(121)

    assert rest_api.kline_calls == [5]
    assert feature_container.true_updates == [[{"t": 60, "o": "100", "h": "102", "l": "99", "c": "101", "v": "0"}]]
    assert int(feature_container.timestamps[-1].item()) == 60


def test_first_minute_true_kline_poll_is_not_duplicated_on_retry_seconds():
    rest_api = RestApiStub()
    feature_container = FeatureContainerStub()
    executor = _executor(rest_api, feature_container)

    executor._run_intraminute_once(61)
    executor._run_intraminute_once(62)
    executor._run_intraminute_once(63)

    assert rest_api.kline_calls == [5]
    assert len(feature_container.true_updates) == 1


def test_run_once_queries_and_consumes_kline_before_zero_cross_exit():
    events = []
    class Container(FeatureContainerStub):
        def update_with_new_kline(self, klines):
            events.append("consume_kline")
            status = super().update_with_new_kline(klines)
            self.cal_ml.macd_hist = torch.tensor([-1.0, 1.0])
            return status

        def get_current_x(self):
            events.append("entry_detection")
            return super().get_current_x()

    class Api(RestApiStub):
        def get_execution_time(self):
            return 121

        def get_kline_data(self, limit=None):
            events.append("query_kline")
            return super().get_kline_data(limit)

        def get_futures_order(self, order_id):
            events.append("check_fill")
            return {"status": "finished", "finish_as": "filled", "size": "5", "left": "0"}

        def close_long(self, decision):
            events.append("market_close")
            assert decision.close_reason == "macd_l_zero_cross"
            return {"status": "finished", "finish_as": "filled", "left": "0"}

    executor = _executor(Api(), Container())
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5)]
    executor.run_once()
    assert events == ["query_kline", "consume_kline", "check_fill", "market_close", "entry_detection"]
    assert not executor.open_positions


def test_run_once_without_kline_query_does_not_check_or_act_on_orders():
    api = RestApiStub()
    api.get_execution_time = lambda: 119
    executor = _executor(api)
    executor.open_positions = [OpenPosition("order-1", TradeStatus.LONG, "t3_t1", 0, None, 5, 0, True)]
    executor.run_once()
    assert not api.kline_calls
    assert not api.order_checks
    assert len(executor.open_positions) == 1
