"""Configuration settings for the Chan framework."""

import os
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    macd_s_param: Tuple[int, int, int] = (8, 17, 9)
    macd_l_param: Tuple[int, int, int] = (24, 50, 27)
    macd_q_param: Tuple[int, int, int] = (72, 150, 81)
    boll_l_param: Tuple[int, float] = (20, 2)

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
    gate_max_open_positions: int = 5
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
    
    model_pkl_path: dict = field(
        default_factory=lambda: {
            "t1_t3": {
                "if_succ": os.path.join("models", "checkpoints", "[if_succ]_t1_t3_20260702.pkl"),
                "sig_succ": os.path.join("models", "checkpoints", "[sig_succ]_t1_t3_20260702.pkl"),
                "big_fail": os.path.join("models", "checkpoints", "[big_fail]_t1_t3_20260702.pkl"),
            },
            "t3_t3": {
                "if_succ": os.path.join("models", "checkpoints", "[if_succ]_t3_t3_20260702.pkl"),
                "sig_succ": os.path.join("models", "checkpoints", "[sig_succ]_t3_t3_20260702.pkl"),
                "big_fail": os.path.join("models", "checkpoints", "[big_fail]_t3_t3_20260702.pkl"),
            },
            "t3_t1": {
                "if_succ": os.path.join("models", "checkpoints", "[if_succ]_t3_t1_20260702.pkl"),
                "sig_succ": os.path.join("models", "checkpoints", "[sig_succ]_t3_t1_20260702.pkl"),
                "big_fail": os.path.join("models", "checkpoints", "[big_fail]_t3_t1_20260702.pkl"),
            },
        }
    )

    stop_loss_threshold: float = 0.01
    take_profit_threshold: float = 0.01
    max_holding_minutes: int = 300

    fixed_entry_rules: dict = field(
        default_factory=lambda: {
            "t1_t3": {
                "top": {
                    "max_price_change_pct": 0.8,
                    "stop_loss_pct": 1.3,
                    "take_profit_pct": 1.3,
                }
            },
            "t3_t3": {
                "top": {
                    "max_price_change_pct": 0.8,
                    "stop_loss_pct": 1.8,
                    "take_profit_pct": 1.8,
                }
            },
        }
    )
    t3_t1_entry_rules: dict = field(
        default_factory=lambda: {
            "top": {
                "min_profit_space_pct": 0.2,
                "stop_loss_pct": 1.0,
            },
            "bot": {
                "min_profit_space_pct": 0.2,
                "stop_loss_pct": 1.0,
            },
        }
    )
    grouped_bot_entry_rules: dict = field(
        default_factory=lambda: {
            "t1_t3": {
                "bot": {
                    "hard_stop_loss_pct": 1.0,
                    "first_tp": {"A": 0.5, "B": 0.4, "C": 1.0},
                }
            },
            "t3_t3": {
                "bot": {
                    "hard_stop_loss_pct": 1.0,
                    "first_tp": {"A": 0.4, "B": 0.4, "C": 1.0},
                }
            },
        }
    )
    grouped_bot_active_exit_thresholds: dict = field(
        default_factory=lambda: {
            "enter_t1_t3_bot": {
                "A": {
                    "if_succ": {"t1_t3": {"top": 0.3395}, "t3_t1": {"top": 1}, "t3_t3": {"top": 0.1632}},
                    "big_fail": {"t1_t3": {"top": 1}, "t3_t1": {"top": 1}, "t3_t3": {"top": 0.9053}},
                },
                "B": {
                    "if_succ": {"t1_t3": {"top": 0.4}, "t3_t1": {"top": 1}, "t3_t3": {"top": 1}},
                    "big_fail": {"t1_t3": {"top": 0.45}, "t3_t1": {"top": 1}, "t3_t3": {"top": 0.9684}},
                },
            },
            "enter_t3_t3_bot": {
                "A": {
                    "if_succ": {"t1_t3": {"top": 0}, "t3_t1": {"top": 1}, "t3_t3": {"top": 1}},
                    "big_fail": {"t1_t3": {"top": 1}, "t3_t1": {"top": 0.9222}, "t3_t3": {"top": 1}},
                },
                "B": {
                    "if_succ": {"t1_t3": {"top": 0.2684}, "t3_t1": {"top": 1}, "t3_t3": {"top": 1}},
                    "big_fail": {"t1_t3": {"top": 0.14}, "t3_t1": {"top": 1}, "t3_t3": {"top": 0.8316}},
                },
            },
        }
    )

    enter_threshold: dict = field(
        default_factory=lambda: {
            "if_succ": {
                "t1_t3": {"top": 0.77, "bot": {"fixed": 0.836, "const": 0.930526}},
                "t3_t3": {"top": 0.935789, "bot": {"fixed": 0.659, "const": 0.754}},
                "t3_t1": {"top": 0.885, "bot": 0.976},
            },
            "sig_succ": {
                "t1_t3": {"top": 0.83, "bot": {"fixed": 0.041, "const": 0.031}},
                "t3_t3": {"top": 0.373, "bot": {"fixed": 0.159, "const": 0.123}},
                "t3_t1": {"top": 0.025789, "bot": 0.046},
            },
            "big_fail": {
                "t1_t3": {"top": 0.0, "bot": 0.0},
                "t3_t3": {"top": 0.0, "bot": 0.0},
                "t3_t1": {"top": 0.0, "bot": 0.0},
            },
        }
    )
    
    stop_loss_thresholds: dict = field(
        default_factory=lambda: {
            "if_succ": {},
            "big_fail": {},
        }
    )
