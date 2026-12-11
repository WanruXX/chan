"""Configuration settings for the Chan framework."""

import os
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    macd_s_param: Tuple[int, int, int] = (8, 17, 9)
    macd_l_param: Tuple[int, int, int] = (24, 50, 27)
    macd_q_param: Tuple[int, int, int] = (72, 150, 81)
    boll_l_param: Tuple[int, float] = (20, 2)
    max_lookup_len: int = 60 * 24
    max_hold_len: int = 60 * 3  # Minutes from order submission.
    model_pickle_path: str = os.path.join("chan", "models", "ETH_policy_v2.pkl")

    gate_host: str = "https://api.gateio.ws"
    gate_prefix: str = "/api/v4"
    gate_settle: str = "usdt"
    gate_contract: str = "ETH_USDT"
    gate_kline_interval: str = "1m"
    gate_kline_limit: int = 5
    gate_api_key_env: str = "GATE_API_KEY"
    gate_api_secret_env: str = "GATE_API_SECRET"
    gate_account_balance_field: str = "total"
    gate_leverage: int = 50
    gate_pos_margin_mode: str = "cross"
    log_dir: str = os.path.join("chan", "logs")
    runtime_log_file: str = "runtime.log"
    error_log_file: str = "error.log"
    log_level: str = "INFO"
    
