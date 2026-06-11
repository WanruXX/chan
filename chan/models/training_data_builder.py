"""Notebook-facing raw data preparation for model training.

This module keeps the original notebook calculation path available while presenting a
small explicit API for new experiments. MACD tensors, scores, feature tensors, and
metadata are recalculated from raw kline data in memory so different MACD settings can
be tried without saving intermediate tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from chan.models import notebook_legacy_utils as legacy
from chan.models.training_config import TrainingContext


K_T = legacy.K_T
K_LOW = legacy.K_LOW
K_HIGH = legacy.K_HIGH
K_OPEN = legacy.K_OPEN
K_CLOSE = legacy.K_CLOSE
K_VOLUME = legacy.K_VOLUME


@dataclass
class RawTrainingDataConfig:
    kline_path: str | Path
    macd_s_path: str | Path | None = None
    macd_l_path: str | Path | None = None
    macd_q_path: str | Path | None = None
    macd_s_param: tuple[int, int, int] = (8, 17, 9)
    macd_l_param: tuple[int, int, int] = (24, 50, 27)
    macd_q_param: tuple[int, int, int] = (72, 150, 81)
    calculate_macd_s: bool = False
    calculate_macd_l: bool = False
    calculate_macd_q: bool = False
    start_kid: int = 1440
    train_days: int = 1560
    test_lookahead_bars: int = 1440
    volume_scalar: float = 1e6
    drawback_tolerance: float = 1.0
    device: str | torch.device | None = None

    @property
    def end_kid(self) -> int:
        return self.start_kid + self.train_days * 1440


def load_kline_tensor(path: str | Path, device: str | torch.device, volume_scalar: float = 1e6) -> torch.Tensor:
    kline_pt = torch.load(Path(path), map_location=device).to(device=device, dtype=torch.float32)
    kline_pt = kline_pt.clone()
    kline_pt[:, K_VOLUME] /= volume_scalar
    return kline_pt


def _default_macd_path(kline_path: str | Path, params: tuple[int, int, int], level_name: str) -> Path:
    kline_path = Path(kline_path)
    fast, slow, signal = params
    return kline_path.with_name(f"macd_{level_name}_{fast}_{slow}_{signal}_{kline_path.stem}.pt")


def _resolve_macd_path(configured_path: str | Path | None, kline_path: str | Path, params: tuple[int, int, int], level_name: str) -> Path:
    return Path(configured_path) if configured_path is not None else _default_macd_path(kline_path, params, level_name)


def _load_or_calculate_macd(kline_pt: torch.Tensor, kline_path: str | Path, path: str | Path | None, params: tuple[int, int, int], calculate: bool, level_name: str) -> torch.Tensor:
    macd_path = _resolve_macd_path(path, kline_path, params, level_name)
    if calculate:
        macd_full = legacy.MacdCalculator(params).calculate(kline_pt[:, K_CLOSE])
        macd_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(macd_full.detach().cpu(), macd_path)
        return macd_full
    if not macd_path.exists():
        raise FileNotFoundError(f"MACD cache not found for {level_name}: {macd_path}. Set calculate_macd_{level_name}=True to generate it.")
    return torch.load(macd_path, map_location=kline_pt.device).to(device=kline_pt.device, dtype=torch.float32)


def calculate_macd_histories(kline_pt: torch.Tensor, cfg: RawTrainingDataConfig) -> dict[str, torch.Tensor]:
    legacy.device = kline_pt.device
    return {
        "macd_s_full": _load_or_calculate_macd(kline_pt, cfg.kline_path, cfg.macd_s_path, cfg.macd_s_param, cfg.calculate_macd_s, "s"),
        "macd_l_full": _load_or_calculate_macd(kline_pt, cfg.kline_path, cfg.macd_l_path, cfg.macd_l_param, cfg.calculate_macd_l, "l"),
        "macd_q_full": _load_or_calculate_macd(kline_pt, cfg.kline_path, cfg.macd_q_path, cfg.macd_q_param, cfg.calculate_macd_q, "q"),
    }


def build_training_context_from_raw(cfg: RawTrainingDataConfig):
    device = torch.device(cfg.device) if cfg.device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kline_pt = load_kline_tensor(cfg.kline_path, device=device, volume_scalar=cfg.volume_scalar)
    macds = calculate_macd_histories(kline_pt, cfg)
    macd_s = macds["macd_s_full"][:, -1]
    macd_l = macds["macd_l_full"][:, -1]
    macd_q = macds["macd_q_full"][:, -1]

    end_kid = cfg.end_kid
    test_start = end_kid
    test_end = kline_pt.shape[0] - cfg.test_lookahead_bars
    if end_kid >= test_end:
        raise ValueError(f"Not enough kline history: end_kid={end_kid}, test_end={test_end}.")

    legacy.set_notebook_globals(
        device=device,
        KLINE_PT=kline_pt,
        MACD_S=macd_s,
        MACD_L=macd_l,
        MACD_Q=macd_q,
        START_KID=cfg.start_kid,
        END_KID=end_kid,
        TEST_START=test_start,
        TEST_END=test_end,
    )
    scores_signed, top_fx_mask, bot_fx_mask, up_dir_mask, score_stop_ids, passive_stop_ids1, passive_stop_ids2 = legacy.generate_ml_fx_scores(
        drawback_tolarance=cfg.drawback_tolerance,
    )
    short_scores_signed = legacy.generate_ml_fx_short_scores()
    legacy.set_notebook_globals(
        ML_FX_SCORES_SIGNED=scores_signed,
        ML_FX_SHORT_SCORES_SIGNED=short_scores_signed,
        TOP_FX_MASK=top_fx_mask,
        BOT_FX_MASK=bot_fx_mask,
        UP_DIR_MASK=up_dir_mask,
        SCORE_STOP_IDS=score_stop_ids,
        PASSIVE_STOP_IDS1=passive_stop_ids1,
        passive_stop_ids2=passive_stop_ids2,
    )
    x_data, all_fx_ids = legacy.build_x_data()
    mask_succ = (up_dir_mask & bot_fx_mask) | ((~up_dir_mask) & top_fx_mask)
    mask_t1 = (top_fx_mask & (macd_l < 0)) | (bot_fx_mask & (macd_l > 0))
    mask_t3 = (top_fx_mask & (macd_l > 0)) | (bot_fx_mask & (macd_l < 0))
    legacy.set_notebook_globals(
        X_DATA=x_data,
        ALL_FX_IDS=all_fx_ids,
        MASK_SUCC=mask_succ,
        MASK_T1=mask_t1,
        MASK_T3=mask_t3,
    )
    metadata = legacy.create_metadata()
    legacy.set_notebook_globals(METADATA=metadata)

    context = TrainingContext(
        x_data=x_data,
        metadata=metadata,
        ml_fx_scores_signed=scores_signed,
        start_kid=cfg.start_kid,
        end_kid=end_kid,
        device=device,
    )
    extras = {
        "kline_pt": kline_pt,
        "macd_s": macd_s,
        "macd_l": macd_l,
        "macd_q": macd_q,
        "macd_s_full": macds["macd_s_full"],
        "macd_l_full": macds["macd_l_full"],
        "macd_q_full": macds["macd_q_full"],
        "x_data": x_data,
        "metadata": metadata,
        "ml_fx_scores_signed": scores_signed,
        "all_fx_ids": all_fx_ids,
        "top_fx_mask": top_fx_mask,
        "bot_fx_mask": bot_fx_mask,
        "up_dir_mask": up_dir_mask,
        "score_stop_ids": score_stop_ids,
        "passive_stop_ids1": passive_stop_ids1,
        "passive_stop_ids2": passive_stop_ids2,
        "mask_succ": mask_succ,
        "mask_t1": mask_t1,
        "mask_t3": mask_t3,
        "test_start": test_start,
        "test_end": test_end,
    }
    return context, extras


__all__ = [
    "K_T",
    "K_LOW",
    "K_HIGH",
    "K_OPEN",
    "K_CLOSE",
    "K_VOLUME",
    "RawTrainingDataConfig",
    "load_kline_tensor",
    "calculate_macd_histories",
    "build_training_context_from_raw",
]
