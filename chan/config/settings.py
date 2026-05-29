"""Configuration settings for the Chan framework."""

import os
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    macd_s_param: Tuple[int, int, int] = (8, 17, 9)
    macd_l_param: Tuple[int, int, int] = (24, 50, 27)
    macd_q_param: Tuple[int, int, int] = (72, 150, 81)

    volume_scalar: float = 1e6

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
    gate_leverage: int = 10
    gate_market_order_slip_ratio: str = "0.03"
    gate_pos_margin_mode: str = "isolated"
    gate_contract_multiplier: float = 1.0
    gate_min_order_size: int = 1
    gate_order_text_prefix: str = "t-chan-live"
    gate_order_status_check_interval_seconds: int = 30
    gate_stop_loss_finish_reasons: Tuple[str, ...] = ("stop_loss", "stopped", "tpsl", "tp_sl")
    log_dir: str = os.path.join("chan", "logs")
    runtime_log_file: str = "runtime.log"
    error_log_file: str = "error.log"
    log_level: str = "INFO"
    
    model_pkl_path: dict = field(
        default_factory=lambda: {
            "t1_t3": {
                "if_succ": os.path.join("models", "checkpoints", "t1_t3_[if_succ]_8_cse_mtl_fullfusion.pkl"),
                "if_succ_flip": os.path.join("models", "checkpoints", "t1_t3_[if_succ_flip]_8_cse_baseline.pkl"),
                "sig_succ": os.path.join("models", "checkpoints", "t1_t3_[sig_succ]_8_cse.pkl"),
                "big_fail": os.path.join("models", "checkpoints", "t1_t3_[big_fail]_8_cse.pkl"),
            },
            "t3_t3": {
                "if_succ": os.path.join("models", "checkpoints", "t3_t3_[if_succ]_8_cse_mtl_fullfusion.pkl"),
                "if_succ_flip": os.path.join("models", "checkpoints", "t3_t3_[if_succ_flip]_8_cse_baseline.pkl"),
                "sig_succ": os.path.join("models", "checkpoints", "t3_t3_[sig_succ]_8_cse.pkl"),
                "big_fail": os.path.join("models", "checkpoints", "t3_t3_[big_fail]_8_cse.pkl"),
            },
            "t3_t1": {
                "if_succ": os.path.join("models", "checkpoints", "t3_t1_[if_succ]_8_cse_mtl_fullfusion.pkl"),
                "if_succ_flip": os.path.join("models", "checkpoints", "t3_t1_[if_succ_flip]_8_cse_baseline.pkl"),
                "sig_succ": os.path.join("models", "checkpoints", "t3_t1_[sig_succ]_8_cse.pkl"),
                "big_fail": os.path.join("models", "checkpoints", "t3_t1_[big_fail]_8_cse.pkl"),
            },
        }
    )

    stop_loss_threshold: float = 0.01
    take_profit_threshold: float = 0.01
    max_holding_minutes: int = 60

    enter_threshold: dict = field(
        default_factory=lambda: {
            "t1_t3": {
                "if_succ": 0.76,
                "if_succ_flip": 0.3322,
                "sig_succ": 0.4,
                "big_fail": 0.3282,
            },
            "t3_t3": {
                "if_succ": 0.93,
                "if_succ_flip": 0.3352,
                "sig_succ": 0.53,
                "big_fail": 0.3334,
            },
            "t3_t1": None,
        }
    )
    
    stop_loss_thresholds: dict = field(
        default_factory=lambda: {
            "t1_t3": {
                "if_succ": 0.3326,
                "if_succ_flip": 0.3322,
                "sig_succ": 0.3269,
                "big_fail": 0.3282,
            },
            "t3_t3": {
                "if_succ": 0.3363,
                "if_succ_flip": 0.3352,
                "sig_succ": 0.3297,
                "big_fail": 0.3334,
            },
            "t3_t1": {
                "if_succ": 0.3389,
                "if_succ_flip": 0.3356,
                "sig_succ": 0.3312,
                "big_fail": 0.3333,
            },
        }
    )
