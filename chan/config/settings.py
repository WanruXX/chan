"""Configuration settings for the Chan framework."""

import os
from dataclasses import dataclass
from typing import Tuple


# {
#     "model": final_inference_model,
#     "feature_config": {
#         "macd_s_param": (8, 17, 9),
#         "macd_l_param": (24, 50, 27),
#         "macd_q_param": (72, 150, 81),
#         "boll_l_param": (20, 2.0),
#         "max_lookup_len": 1440,
#         "stop_loss_rate": 0.0139,
#         "position_fraction": 0.1,
#         "maker_fee_rate": 0.0002,
#         "taker_fee_rate": 0.0005,
#         "max_hold_len": 120,
#         "leverage": 50,
#     },
# }

@dataclass
class Config:
    macd_s_param: Tuple[int, int, int] = (8, 17, 9)
    macd_l_param: Tuple[int, int, int] = (24, 50, 27)
    macd_q_param: Tuple[int, int, int] = (72, 150, 81)
    boll_l_param: Tuple[int, float] = (20, 2)
    max_lookup_len: int = 60 * 24
    stop_loss_rate: float = 0.26
    max_hold_len: int = 60 * 3  # Minutes from order submission.
    model_pickle_path: str = os.path.join("chan", "models", "ETH_policy_v1.pkl")

    gate_host: str = "https://api.gateio.ws"
    gate_prefix: str = "/api/v4"
    gate_settle: str = "usdt"
    gate_contract: str = "ETH_USDT"
    gate_kline_interval: str = "1m"
    gate_kline_limit: int = 5
    gate_init_kline_limit: int = 1440
    daily_refresh_interval_minutes: int = 1440
    daily_refresh_retain_kline_limit: int = 1440
    sync_retry_interval_seconds: int = 2
    sync_holding_retry_seconds: int = 60
    sync_resync_extra_kline_limit: int = 1440
    gate_api_key_env: str = "GATE_API_KEY"
    gate_api_secret_env: str = "GATE_API_SECRET"
    gate_account_balance_field: str = "total"
    gate_entry_balance_fraction: float = 0.10
    gate_max_open_positions: int = 7
    gate_leverage: int = 50
    gate_maker_fee_rate: float = 0.0002
    gate_taker_fee_rate: float = 0.0005
    gate_market_order_slip_ratio: str = "0.03"
    gate_pos_margin_mode: str = "cross"
    gate_contract_multiplier: float = 1.0
    gate_min_order_size: int = 1
    gate_order_text_prefix: str = "t-chan-live"
    gate_order_status_check_interval_seconds: int = 10
    gate_order_status_check_second_offset: int = 5
    gate_stop_loss_finish_reasons: Tuple[str, ...] = ("stop_loss", "stopped", "tpsl", "tp_sl", "take_profit", "tp")
    intraminute_true_kline_enabled: bool = True
    intraminute_true_kline_seconds: Tuple[int, ...] = (1, 2, 3)
    log_dir: str = os.path.join("chan", "logs")
    runtime_log_file: str = "runtime.log"
    error_log_file: str = "error.log"
    log_level: str = "INFO"
    
