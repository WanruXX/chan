"""Legacy notebook experiment utilities.

This module preserves top-level functions and classes from ``notebooks/taueim_4_full_train.py``
for ad-hoc research notebooks. It intentionally does not execute the original notebook's
stateful top-level cells; set globals with ``set_notebook_globals`` or prefer the explicit
helpers in ``training_data_builder`` and the canonical training modules.
"""

from __future__ import annotations

import copy
import math
import os
import pickle
import random
import sys
import time
import warnings
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

try:
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Ellipse
    from matplotlib.ticker import MaxNLocator, MultipleLocator
except Exception:  # pragma: no cover - optional in headless training environments
    plt = None
    LineCollection = None
    ListedColormap = None
    Normalize = None
    Ellipse = None
    MaxNLocator = None
    MultipleLocator = None

try:
    from scipy.optimize import curve_fit
    from scipy.special import expit, logit
    from scipy.stats import spearmanr
except Exception:  # pragma: no cover - optional research helpers
    curve_fit = None
    expit = None
    logit = None
    spearmanr = None

try:
    from sklearn.calibration import calibration_curve
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import MinMaxScaler
except Exception:  # pragma: no cover - optional research helpers
    calibration_curve = None
    mutual_info_classif = None
    LogisticRegression = None
    Ridge = None
    KFold = None
    StratifiedKFold = None
    cross_val_predict = None
    MinMaxScaler = None

from chan.models.feature_lists import get_feature_list_for_type as repo_get_feature_list_for_type
from chan.models.ueim import MLPBlock as RepoMLPBlock
from chan.models.ueim import TransitionFusionTwoUEIM as RepoTransitionFusionTwoUEIM
from chan.models.ueim import UnifiedEvidenceInteractionModel as RepoUnifiedEvidenceInteractionModel
from chan.utils.utilities import FEAT_NUM as REPO_FEAT_NUM
from chan.utils.utilities import Ft as RepoFt

K_T = 0
K_LOW = 1
K_HIGH = 2
K_OPEN = 3
K_CLOSE = 4
K_VOLUME = 5
MAX_LOOKUP_LEN = 60 * 24
FEAT_NUM = REPO_FEAT_NUM

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
KLINE_PT = None
MACD_S = None
MACD_L = None
MACD_Q = None
START_KID = None
END_KID = None
TEST_START = None
TEST_END = None
ML_FX_SCORES_SIGNED = None
TOP_FX_MASK = None
BOT_FX_MASK = None
UP_DIR_MASK = None
SCORE_STOP_IDS = None
PASSIVE_STOP_IDS1 = None
ALL_FX_IDS = None
X_DATA = None
METADATA = None


def set_notebook_globals(**kwargs):
    """Set legacy global variables used by the original notebook helper functions."""
    globals().update(kwargs)
    return kwargs

class DataConfig:
    def __init__(self):
        self.kline_pt = "pre_0_time_successive_202201-020604.pt"

        self.macd_s = "macd_8_17_9_close_202201-202604.pt"
        self.macd_s_high = "macd_8_17_9_high_202201-202604.pt"
        self.macd_s_low = "macd_8_17_9_low_202201-202604.pt"

        self.macd_l = "macd_24_50_27_close_202201-202604.pt"
        self.macd_l_high = "macd_24_50_27_high_202201-202604.pt"
        self.macd_l_low = "macd_24_50_27_low_202201-202604.pt"

        self.macd_q = "macd_72_150_81_close_202201-202604.pt"
        self.macd_q_high = "macd_72_150_81_high_202201-202604.pt"
        self.macd_q_low = "macd_72_150_81_low_202201-202604.pt"

        self.macd_s_param = (8, 17, 9)
        self.macd_l_param = (24, 50, 27)
        self.macd_q_param = (72, 150, 81)

        self.price_scalar = 11
        self.volume_scalar = 1e6

def convert_kim_csv_to_pt(csv_file, save_pt_path=None):
    k1m_df = pd.read_csv(csv_file)
    k1m_np = k1m_df[['timestamp', 'low', 'high', 'open', 'close', 'size']].to_numpy()
    k1m_np[:, 0] /= 60
    print(f"First timestamp/60 = {k1m_np[0, 0]}")
    k1m_np[:, 0] -= k1m_np[0, 0]
    k1m_pt = torch.from_numpy(k1m_np).to(device).to(torch.float32)
    if save_pt_path is not None:
        torch.save(k1m_pt, save_pt_path)
    return k1m_pt

def ensure_kline_successive(k1m_pt, save_path):
    full_length = int(k1m_pt[-1,0] - k1m_pt[0,0]) + 1
    print("Number of missed klines:", full_length - k1m_pt.shape[0])

    k1m_suc = torch.zeros((full_length, k1m_pt.shape[1]), dtype=torch.float32, device=device)
    k1m_suc[:, 0] = torch.arange(full_length)
    k1m_suc[k1m_pt[:, 0].to(torch.int32), 1:] = k1m_pt[:, 1:]

    while True:
        missed_klines = torch.logical_and(k1m_suc[1:, K_LOW] == 0, k1m_suc[: -1, K_LOW] != 0).nonzero(as_tuple=True)[0]
        print("Remained:", missed_klines.numel())

        if missed_klines.numel() == 0:
          break
        k1m_suc[missed_klines + 1, K_LOW] = k1m_suc[missed_klines, K_CLOSE]
        k1m_suc[missed_klines + 1, K_HIGH] = k1m_suc[missed_klines, K_CLOSE]
        k1m_suc[missed_klines + 1, K_OPEN] = k1m_suc[missed_klines, K_CLOSE]
        k1m_suc[missed_klines + 1, K_CLOSE] = k1m_suc[missed_klines, K_CLOSE]

    torch.save(k1m_suc, save_path)
    return k1m_suc

def merge_kline_pt(pt_path1, pt_path2, merged_save_path):
    pt1 = torch.load(pt_path1)
    pt2_start = pt1.shape[0]
    pt2 = torch.load(pt_path2)
    pt2_len = pt2.shape[0]
    pt1 = torch.cat((pt1, pt2), dim=0)
    pt1[pt2_start:, K_T] = torch.arange(pt2_start, pt2_start + pt2_len)
    torch.save(pt1, merged_save_path)
    return pt1

class MacdCalculator:
    def __init__(self, window_params):
      fast, slow, signal = window_params
      self.fast_alpha = 2 / (fast + 1)
      self.slow_alpha = 2 / (slow + 1)
      self.signal_alpha = 2 / (signal + 1)

    @staticmethod
    def calculate_ema(prices, alpha):
        ema = torch.zeros_like(prices, device=device)
        ema[0] = prices[0]
        for i in range(1, len(prices)):
            ema[i] = alpha * prices[i] + (1 - alpha) * ema[i-1]
        return ema

    def calculate(self, prices):
        if len(prices) < 1:
            return torch.zeros(0, device=device)
        ema_fast = self.calculate_ema(prices, self.fast_alpha)
        ema_slow = self.calculate_ema(prices, self.slow_alpha)
        macd_line = ema_fast - ema_slow
        signal_line = self.calculate_ema(macd_line, self.signal_alpha)
        macd_hist = macd_line - signal_line
        return torch.stack([ema_fast,
                            ema_slow,
                            macd_line,
                            signal_line,
                            macd_hist], dim=1)

    def calculate_cur(self, last_macd, base_price):
        if len(last_macd) != 5:
            return torch.zeros(0, device=device)
        cur_ema_fast = self.fast_alpha * base_price + (1 - self.fast_alpha) * last_macd[0]
        cur_ema_slow = self.slow_alpha * base_price + (1 - self.slow_alpha) * last_macd[1]
        cur_macd_line = cur_ema_fast - cur_ema_slow
        cur_signal_line = self.signal_alpha * cur_macd_line + (1 - self.signal_alpha) * last_macd[3]
        cur_macd_hist = cur_macd_line - cur_signal_line
        return cur_macd_line, cur_signal_line, cur_macd_hist

class MacdCalculatorNumpy:
    def __init__(self, window_params):
        fast, slow, signal = window_params
        self.fast_alpha = 2 / (fast + 1)
        self.slow_alpha = 2 / (slow + 1)
        self.signal_alpha = 2 / (signal + 1)

    @staticmethod
    def calculate_ema(prices, alpha):
        prices = np.asarray(prices, dtype=np.float32)
        ema = np.zeros_like(prices, dtype=np.float32)
        if len(prices) == 0:
            return ema

        ema[0] = prices[0]
        for i in range(1, len(prices)):
            ema[i] = alpha * prices[i] + (1 - alpha) * ema[i - 1]
        return ema

    def calculate(self, prices):
        prices = np.asarray(prices, dtype=np.float32)
        if len(prices) < 1:
            return np.zeros((0, 5), dtype=np.float32)

        ema_fast = self.calculate_ema(prices, self.fast_alpha)
        ema_slow = self.calculate_ema(prices, self.slow_alpha)
        macd_line = ema_fast - ema_slow
        signal_line = self.calculate_ema(macd_line, self.signal_alpha)
        macd_hist = macd_line - signal_line

        return np.stack(
            [ema_fast, ema_slow, macd_line, signal_line, macd_hist],
            axis=1
        )

    def calculate_cur(self, last_macd, base_price):
        last_macd = np.asarray(last_macd, dtype=np.float32)
        base_price = np.float32(base_price)

        if len(last_macd) != 5:
            return np.zeros(0, dtype=np.float32)

        cur_ema_fast = self.fast_alpha * base_price + (1 - self.fast_alpha) * last_macd[0]
        cur_ema_slow = self.slow_alpha * base_price + (1 - self.slow_alpha) * last_macd[1]
        cur_macd_line = cur_ema_fast - cur_ema_slow
        cur_signal_line = self.signal_alpha * cur_macd_line + (1 - self.signal_alpha) * last_macd[3]
        cur_macd_hist = cur_macd_line - cur_signal_line

        return cur_macd_line, cur_signal_line, cur_macd_hist

def suppress_stdout():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

def print_statistics_with_plot(tensor, name="Tensor", bin_size=None, clip=(0, 100)):
    if clip is None:
        clip = (0, 100)
    if not (isinstance(clip, (tuple, list)) and len(clip) == 2):
        raise ValueError("clip must be a (low, high) tuple of percentiles, e.g. (0,100) or (1,99).")

    clip_lo, clip_hi = float(clip[0]), float(clip[1])
    if not (0 <= clip_lo <= 100 and 0 <= clip_hi <= 100 and clip_lo <= clip_hi):
        raise ValueError("clip percentiles must satisfy 0 <= low <= high <= 100.")

    if isinstance(tensor, torch.Tensor):
      tensor = tensor.detach().flatten().float()

      # Handle empty / all-nan edge cases lightly
      if tensor.numel() == 0:
          print(f"{name}: empty tensor")
          return

      # Convert once to numpy for percentiles & plotting
      tensor_np_all = tensor.cpu().numpy()

    else:
      tensor_np_all = tensor

    # Compute clip bounds from original data
    lo_val = np.percentile(tensor_np_all, clip_lo)
    hi_val = np.percentile(tensor_np_all, clip_hi)

    # Apply clipping mask (keep values within percentile bounds)
    mask = (tensor_np_all >= lo_val) & (tensor_np_all <= hi_val)
    tensor_np = tensor_np_all[mask]

    removed = int((~mask).sum())
    total_all = int(tensor_np_all.shape[0])
    total = int(tensor_np.shape[0])

    if total == 0:
        print(f"{name}: after clipping {clip}, no values remain (all were clipped).")
        print(f"Original N={total_all}, removed={removed}, lo={lo_val}, hi={hi_val}")
        return

    # Compute stats on the clipped data (to match plot)
    mean = float(tensor_np.mean())
    std = float(tensor_np.std(ddof=0))
    min_val = float(tensor_np.min())
    max_val = float(tensor_np.max())

    # Percentiles on clipped data
    p25 = float(np.percentile(tensor_np, 25))
    p50 = float(np.percentile(tensor_np, 50))
    p75 = float(np.percentile(tensor_np, 75))

    # Calculate percentages within ranges (on clipped data)
    ranges_data = []
    for label, lower, upper in [
        ('mean - 3σ to mean', mean - 3*std, mean),
        ('mean - 2σ to mean', mean - 2*std, mean),
        ('mean - σ to mean',   mean - std, mean),
        ('mean to mean + σ',   mean, mean + std),
        ('mean to mean + 2σ',  mean, mean + 2*std),
        ('mean to mean + 3σ',  mean, mean + 3*std),
    ]:
        count = int(((tensor_np >= lower) & (tensor_np <= upper)).sum())
        percentage = (count / total) * 100.0
        ranges_data.append((label, lower, upper, count, percentage))

    # Print statistics
    print(f"\n{'='*60}")
    print(f"Statistics for {name}")
    print(f"{'='*60}")
    print(f"Original sample size: {total_all}")
    print(f"Clip percentiles: {clip_lo:.2f}%..{clip_hi:.2f}%  -> value range [{lo_val:.6g}, {hi_val:.6g}]")
    print(f"Clipped sample size:  {total}  (removed {removed}, {removed/total_all*100:.2f}%)")

    print(f"\nBasic Statistics (on clipped data):")
    print(f"  Mean:      {mean:.6g}")
    print(f"  Std Dev:   {std:.6g}")
    print(f"  Min Val:   {min_val:.6g}")
    print(f"  Max Val:   {max_val:.6g}")

    print(f"\nPercentiles (on clipped data):")
    print(f"  25th:      {p25:.6g}")
    print(f"  50th:      {p50:.6g}")
    print(f"  75th:      {p75:.6g}")

    print(f"\nPercentage within ranges (on clipped data):")
    for label, lower, upper, count, pct in ranges_data:
        print(f"  {label:20s}  [{lower:10.4f}, {upper:10.4f}]  ->  {pct:6.2f}%  ({count} values)")
    print(f"{'='*60}\n")

    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 6))

    # Histogram bins based on clipped min/max
    if bin_size is None:
        bins = 50
    else:
        bins = np.arange(min_val, max_val + bin_size, bin_size)

    ax.hist(tensor_np, bins=bins, alpha=0.7, color='blue', edgecolor='black')

    # Mark mean
    ax.axvline(mean, color='red', linestyle='--', linewidth=2, label=f'Mean = {mean:.2f}')

    # Mark percentiles
    ax.axvline(p25, color='purple', linestyle='-.', label=f'25th percentile = {p25:.2f}')
    ax.axvline(p50, color='orange', linestyle='-.', label=f'50th percentile = {p50:.2f}')
    ax.axvline(p75, color='magenta', linestyle='-.', label=f'75th percentile = {p75:.2f}')

    # Mark std ranges (guard against std==0)
    if std > 0:
        colors = ['lightcoral', 'salmon', 'lightsalmon', 'lightgreen', 'lightblue', 'lightsteelblue']
        for i in range(1, 4):
            ax.axvline(mean - i*std, color=colors[3-i], linestyle=':', alpha=0.9, label=f'Mean - {i}σ')
            ax.axvline(mean + i*std, color=colors[2+i], linestyle=':', alpha=0.9, label=f'Mean + {i}σ')

    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Distribution of {name} (clipped to {clip_lo:.1f}-{clip_hi:.1f} percentiles)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def print_statistics_with_plot2(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    name1: str = "Dataset 1",
    name2: str = "Dataset 2",
    n_bins: Optional[int] = None,
    clip: Tuple[float, float] = (0.0, 100.0),
    color1: str = "blue",
    color2: str = "red",
    alpha: float = 0.6,
    save_path = None
):
    """
    Print statistics side-by-side and plot overlaid histograms for two datasets.
    Automatically scales the histogram of the larger dataset for visual comparison.
    Fully numpy-based for stability.

    Args:
        tensor1: First tensor
        tensor2: Second tensor
        name1: Name for first dataset
        name2: Name for second dataset
        n_bins: Number of bins for histogram (optional, defaults to 50)
        clip: Tuple of (low_percentile, high_percentile) for clipping the plot range.
              e.g., (1.0, 99.0) clips to 1st-99th percentile. (0.0, 100.0) uses full range.
        color1: Color for first dataset
        color2: Color for second dataset
        alpha: Transparency for overlapping histograms
        normalize: If True, normalize histograms to probability (each bin shows probability mass)
    """

    def calculate_stats(tensor_data, tensor_name):
        """Helper function to calculate all statistics for one dataset."""
        # Convert to numpy immediately for stability
        data_np = tensor_data.float().cpu().numpy().ravel() if isinstance(tensor_data, torch.Tensor) else tensor_data.ravel()

        mean = float(np.mean(data_np))
        std = float(np.std(data_np))
        min_val = float(np.min(data_np))
        max_val = float(np.max(data_np))
        total = len(data_np)

        # Percentiles
        p25, p50, p75 = np.percentile(data_np, [25, 50, 75])

        # Calculate percentages within std ranges
        ranges_data = []
        for label, lower, upper in [
            ('mean - 3σ to mean', mean - 3*std, mean),
            ('mean - 2σ to mean', mean - 2*std, mean),
            ('mean - σ to mean', mean - std, mean),
            ('mean to mean + σ', mean, mean + std),
            ('mean to mean + 2σ', mean, mean + 2*std),
            ('mean to mean + 3σ', mean, mean + 3*std)
        ]:
            count = int(np.sum((data_np >= lower) & (data_np <= upper)))
            percentage = (count / total) * 100
            ranges_data.append((label, lower, upper, count, percentage))

        return {
            'name': tensor_name,
            'data': data_np,
            'mean': mean,
            'std': std,
            'min': min_val,
            'max': max_val,
            'total': total,
            'p25': float(p25),
            'p50': float(p50),
            'p75': float(p75),
            'ranges': ranges_data
        }

    # Validate clip parameter
    lo_p, hi_p = clip
    if not (0.0 <= lo_p < hi_p <= 100.0):
        raise ValueError(f"clip must satisfy 0 <= lo < hi <= 100, got {clip}")

    # Calculate statistics for both datasets
    print("Converting to numpy and calculating statistics...")
    stats_start = time.time()
    stats1 = calculate_stats(tensor1, name1)
    stats2 = calculate_stats(tensor2, name2)
    stats_time = time.time() - stats_start
    print(f"  Stats calculation time: {stats_time*1000:.2f} ms\n")

    # Print statistics side-by-side
    print(f"{'='*120}")
    print(f"{'Statistics Comparison':^120}")
    print(f"{'='*120}")
    print(f"{name1:^60}|{name2:^60}")
    print(f"{'-'*60}+{'-'*60}")

    # Sample size
    line1 = f"Sample size: {stats1['total']}"
    line2 = f"Sample size: {stats2['total']}"
    print(f"{line1:^60}|{line2:^60}")

    # Basic statistics
    print(f"\n{'Basic Statistics':^60}|{'Basic Statistics':^60}")
    print(f"{'-'*60}+{'-'*60}")

    line1 = f"Mean: {stats1['mean']:.4f}"
    line2 = f"Mean: {stats2['mean']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"Std Dev: {stats1['std']:.4f}"
    line2 = f"Std Dev: {stats2['std']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"Min Val: {stats1['min']:.4f}"
    line2 = f"Min Val: {stats2['min']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"Max Val: {stats1['max']:.4f}"
    line2 = f"Max Val: {stats2['max']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    # Percentiles
    print(f"\n{'Percentiles':^60}|{'Percentiles':^60}")
    print(f"{'-'*60}+{'-'*60}")

    line1 = f"25th: {stats1['p25']:.4f}"
    line2 = f"25th: {stats2['p25']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"50th: {stats1['p50']:.4f}"
    line2 = f"50th: {stats2['p50']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"75th: {stats1['p75']:.4f}"
    line2 = f"75th: {stats2['p75']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    # Percentage within ranges
    print(f"\n{'Percentage within ranges':^60}|{'Percentage within ranges':^60}")
    print(f"{'-'*60}+{'-'*60}")
    for (label1, lower1, upper1, count1, pct1), (label2, lower2, upper2, count2, pct2) in zip(stats1['ranges'], stats2['ranges']):
        line1 = f"{label1}: [{lower1:.2f}, {upper1:.2f}] {pct1:5.2f}%"
        line2 = f"{label2}: [{lower2:.2f}, {upper2:.2f}] {pct2:5.2f}%"
        print(f"{line1:^60}|{line2:^60}")

    print(f"{'='*120}\n")

    # Calculate clip boundaries from both datasets
    if lo_p > 0.0 or hi_p < 100.0:
        print(f"Calculating clip range (percentiles {lo_p:.1f}% - {hi_p:.1f}%)...")
        clip_start = time.time()

        # Use numpy percentile (fast and stable)
        clip1_lo, clip1_hi = np.percentile(stats1['data'], [lo_p, hi_p])
        clip2_lo, clip2_hi = np.percentile(stats2['data'], [lo_p, hi_p])

        # Use the common range that covers both
        clip_min = float(min(clip1_lo, clip2_lo))
        clip_max = float(max(clip1_hi, clip2_hi))

        clip_time = time.time() - clip_start
        print(f"  Percentile calculation time: {clip_time*1000:.2f} ms")

        # OPTIMIZATION 1: Filter data to clip range BEFORE histogram
        print(f"Filtering data to clip range [{clip_min:.4f}, {clip_max:.4f}]...")
        filter_start = time.time()

        # Boolean indexing is very fast in numpy
        mask1 = (stats1['data'] >= clip_min) & (stats1['data'] <= clip_max)
        mask2 = (stats2['data'] >= clip_min) & (stats2['data'] <= clip_max)

        data1_filtered = stats1['data'][mask1]
        data2_filtered = stats2['data'][mask2]

        # Count clipped points
        clipped1_low = int(np.sum(stats1['data'] < clip_min))
        clipped1_high = int(np.sum(stats1['data'] > clip_max))
        clipped2_low = int(np.sum(stats2['data'] < clip_min))
        clipped2_high = int(np.sum(stats2['data'] > clip_max))

        filter_time = time.time() - filter_start
        print(f"  Data filtering time: {filter_time*1000:.2f} ms")

        print(f"\nClipping Results:")
        print(f"  {name1}: {clipped1_low:,} clipped below, {clipped1_high:,} clipped above, {len(data1_filtered):,} kept ({100*len(data1_filtered)/stats1['total']:.1f}%)")
        print(f"  {name2}: {clipped2_low:,} clipped below, {clipped2_high:,} clipped above, {len(data2_filtered):,} kept ({100*len(data2_filtered)/stats2['total']:.1f}%)")

        global_min = clip_min
        global_max = clip_max
    else:
        # No clipping, use full range
        data1_filtered = stats1['data']
        data2_filtered = stats2['data']
        global_min = min(stats1['min'], stats2['min'])
        global_max = max(stats1['max'], stats2['max'])
        print(f"Plot Range: Full range (no clipping)")

    # Create overlaid histogram
    fig, ax = plt.subplots(figsize=(14, 7))

    # OPTIMIZATION 2: Create bins efficiently
    if n_bins is None:
        # Default to 50 bins
        n_bins = 50

    # Create bins spanning the entire range
    bins = np.linspace(global_min, global_max, n_bins + 1)

    # Calculate actual bin size
    bin_size = (global_max - global_min) / n_bins

    # Print bin info
    print(f"\nHistogram Configuration:")
    print(f"  Bins: {n_bins} bins from {global_min:.4f} to {global_max:.4f}")
    print(f"  Bin size: {bin_size:.6f}")

    # Calculate histogram scaling factor
    size_ratio = stats1['total'] / stats2['total']

    # OPTIMIZATION 3: Compute histograms on filtered data
    print(f"Computing histograms...")
    hist_start = time.time()

    # numpy histogram is optimized C code - very fast on filtered data
    counts1, _ = np.histogram(data1_filtered, bins=bins)
    counts2, _ = np.histogram(data2_filtered, bins=bins)

    hist_time = time.time() - hist_start
    print(f"  Histogram computation time: {hist_time*1000:.2f} ms")

    if lo_p > 0.0 or hi_p < 100.0:
        reduction_factor = stats1['total'] / max(len(data1_filtered), 1)
        print(f"  Speedup from filtering: processing {100/reduction_factor:.1f}% of original data (~{reduction_factor:.1f}x faster)")

    # Calculate bin widths
    bin_widths = np.diff(bins)

    # Convert counts to probabilities
    print(f"\nNormalization: Converting to probability (sum = 1.0)")

    # IMPORTANT: Normalize by TOTAL count (not filtered count) to show true probability
    prob1 = counts1.astype(np.float64) / stats1['total']
    prob2 = counts2.astype(np.float64) / stats2['total']

    # Plot as bar chart with probabilities
    ax.bar(bins[:-1], prob1, width=bin_widths, alpha=alpha, color=color1,
           edgecolor='black', label=f"{name1} (n={stats1['total']:,})", align='edge')
    ax.bar(bins[:-1], prob2, width=bin_widths, alpha=alpha, color=color2,
           edgecolor='black', label=f"{name2} (n={stats2['total']:,})", align='edge')

    ylabel = 'Probability'
    scale_note = None

    # Print total probability in the visible range
    print(f"  Probability in visible range:")
    print(f"    {name1}: {prob1.sum():.6f} ({prob1.sum()*100:.2f}% of total)")
    print(f"    {name2}: {prob2.sum():.6f} ({prob2.sum()*100:.2f}% of total)")


    print()  # blank line before plot

    # Mark means with dashed lines (only if within plot range)
    if global_min <= stats1['mean'] <= global_max:
        ax.axvline(stats1['mean'], color=color1, linestyle='--', linewidth=2.5,
                   alpha=0.9, label=f"{name1} mean = {stats1['mean']:.3f}")
    if global_min <= stats2['mean'] <= global_max:
        ax.axvline(stats2['mean'], color=color2, linestyle='--', linewidth=2.5,
                   alpha=0.9, label=f"{name2} mean = {stats2['mean']:.3f}")

    # Mark medians with dash-dot lines (only if within plot range)
    if global_min <= stats1['p50'] <= global_max:
        ax.axvline(stats1['p50'], color=color1, linestyle='-.', linewidth=2,
                   alpha=0.7, label=f"{name1} median = {stats1['p50']:.3f}")
    if global_min <= stats2['p50'] <= global_max:
        ax.axvline(stats2['p50'], color=color2, linestyle='-.', linewidth=2,
                   alpha=0.7, label=f"{name2} median = {stats2['p50']:.3f}")

    # Mark ±1σ ranges with shaded regions (only if overlapping with plot range)
    span1_lo = max(stats1['mean'] - stats1['std'], global_min)
    span1_hi = min(stats1['mean'] + stats1['std'], global_max)
    if span1_lo < span1_hi:
        ax.axvspan(span1_lo, span1_hi, alpha=0.1, color=color1, label=f"{name1} ±1σ")

    span2_lo = max(stats2['mean'] - stats2['std'], global_min)
    span2_hi = min(stats2['mean'] + stats2['std'], global_max)
    if span2_lo < span2_hi:
        ax.axvspan(span2_lo, span2_hi, alpha=0.1, color=color2, label=f"{name2} ±1σ")

    ax.set_xlabel('Value', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    title = f'Distribution Comparison: {name1} vs {name2}'
    if lo_p > 0.0 or hi_p < 100.0:
        title += f'\n(Clipped to {lo_p:.1f}%-{hi_p:.1f}% percentile range)'
    if scale_note and not normalize:
        title += f'\n{scale_note}'
    ax.set_title(title, fontsize=14, fontweight='bold')

    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path)
        plt.close()

def calculate_histogram_data(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    n_bins: Optional[int] = None,
    clip: Tuple[float, float] = (0.0, 100.0),
):
    # Validate clip parameter
    lo_p, hi_p = clip
    if not (0.0 <= lo_p < hi_p <= 100.0):
        raise ValueError(f"clip must satisfy 0 <= lo < hi <= 100, got {clip}")

    # Convert to numpy
    data1 = tensor1.float().cpu().numpy().ravel() if isinstance(tensor1, torch.Tensor) else tensor1.ravel()
    data2 = tensor2.float().cpu().numpy().ravel() if isinstance(tensor2, torch.Tensor) else tensor2.ravel()

    total1 = len(data1)
    total2 = len(data2)

    # Calculate clip boundaries from both datasets
    if lo_p > 0.0 or hi_p < 100.0:
        # Use numpy percentile (fast and stable)
        clip1_lo, clip1_hi = np.percentile(data1, [lo_p, hi_p])
        clip2_lo, clip2_hi = np.percentile(data2, [lo_p, hi_p])

        # Use the common range that covers both
        clip_min = float(min(clip1_lo, clip2_lo))
        clip_max = float(max(clip1_hi, clip2_hi))

        # Filter data to clip range
        mask1 = (data1 >= clip_min) & (data1 <= clip_max)
        mask2 = (data2 >= clip_min) & (data2 <= clip_max)

        data1_filtered = data1[mask1]
        data2_filtered = data2[mask2]

        global_min = clip_min
        global_max = clip_max
    else:
        # No clipping, use full range
        data1_filtered = data1
        data2_filtered = data2
        global_min = float(min(data1.min(), data2.min()))
        global_max = float(max(data1.max(), data2.max()))

    # Create bins
    if n_bins is None:
        n_bins = 50

    bins = np.linspace(global_min, global_max, n_bins + 1)

    # Compute histograms on filtered data
    counts1, _ = np.histogram(data1_filtered, bins=bins)
    counts2, _ = np.histogram(data2_filtered, bins=bins)

    # Normalize by TOTAL count (not filtered count) to show true probability
    prob1 = counts1.astype(np.float64) / total1
    prob2 = counts2.astype(np.float64) / total2


    return bins, prob1, prob2

def print_statistics_with_plot3(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    name1: str = "Dataset 1",
    name2: str = "Dataset 2",
    bin_size: Optional[float] = None,
    clip: Tuple[float, float] = (0.0, 100.0),
    color1: str = "blue",
    color2: str = "red",
    alpha: float = 0.6,
    normalize: bool = True,
    save_path = None
):
    """
    Print statistics side-by-side and plot overlaid histograms for two datasets.
    Automatically scales the histogram of the larger dataset for visual comparison.
    Fully numpy-based for stability.

    Args:
        tensor1: First tensor
        tensor2: Second tensor
        name1: Name for first dataset
        name2: Name for second dataset
        bin_size: Bin size for histogram (optional)
        clip: Tuple of (low_percentile, high_percentile) for clipping the plot range.
              e.g., (1.0, 99.0) clips to 1st-99th percentile. (0.0, 100.0) uses full range.
        color1: Color for first dataset
        color2: Color for second dataset
        alpha: Transparency for overlapping histograms
        normalize: If True, normalize histograms to probability (each bin shows probability mass)
    """

    def calculate_stats(tensor_data, tensor_name):
        """Helper function to calculate all statistics for one dataset."""
        # Convert to numpy immediately for stability
        data_np = tensor_data.float().cpu().numpy().ravel() if isinstance(tensor_data, torch.Tensor) else tensor_data.ravel()

        mean = float(np.mean(data_np))
        std = float(np.std(data_np))
        min_val = float(np.min(data_np))
        max_val = float(np.max(data_np))
        total = len(data_np)

        # Percentiles
        p25, p50, p75 = np.percentile(data_np, [25, 50, 75])

        # Calculate percentages within std ranges
        ranges_data = []
        for label, lower, upper in [
            ('mean - 3σ to mean', mean - 3*std, mean),
            ('mean - 2σ to mean', mean - 2*std, mean),
            ('mean - σ to mean', mean - std, mean),
            ('mean to mean + σ', mean, mean + std),
            ('mean to mean + 2σ', mean, mean + 2*std),
            ('mean to mean + 3σ', mean, mean + 3*std)
        ]:
            count = int(np.sum((data_np >= lower) & (data_np <= upper)))
            percentage = (count / total) * 100
            ranges_data.append((label, lower, upper, count, percentage))

        return {
            'name': tensor_name,
            'data': data_np,
            'mean': mean,
            'std': std,
            'min': min_val,
            'max': max_val,
            'total': total,
            'p25': float(p25),
            'p50': float(p50),
            'p75': float(p75),
            'ranges': ranges_data
        }

    # Validate clip parameter
    lo_p, hi_p = clip
    if not (0.0 <= lo_p < hi_p <= 100.0):
        raise ValueError(f"clip must satisfy 0 <= lo < hi <= 100, got {clip}")

    # Calculate statistics for both datasets
    print("Converting to numpy and calculating statistics...")
    stats_start = time.time()
    stats1 = calculate_stats(tensor1, name1)
    stats2 = calculate_stats(tensor2, name2)
    stats_time = time.time() - stats_start
    print(f"  Stats calculation time: {stats_time*1000:.2f} ms\n")

    # Print statistics side-by-side
    print(f"{'='*120}")
    print(f"{'Statistics Comparison':^120}")
    print(f"{'='*120}")
    print(f"{name1:^60}|{name2:^60}")
    print(f"{'-'*60}+{'-'*60}")

    # Sample size
    line1 = f"Sample size: {stats1['total']}"
    line2 = f"Sample size: {stats2['total']}"
    print(f"{line1:^60}|{line2:^60}")

    # Basic statistics
    print(f"\n{'Basic Statistics':^60}|{'Basic Statistics':^60}")
    print(f"{'-'*60}+{'-'*60}")

    line1 = f"Mean: {stats1['mean']:.4f}"
    line2 = f"Mean: {stats2['mean']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"Std Dev: {stats1['std']:.4f}"
    line2 = f"Std Dev: {stats2['std']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"Min Val: {stats1['min']:.4f}"
    line2 = f"Min Val: {stats2['min']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"Max Val: {stats1['max']:.4f}"
    line2 = f"Max Val: {stats2['max']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    # Percentiles
    print(f"\n{'Percentiles':^60}|{'Percentiles':^60}")
    print(f"{'-'*60}+{'-'*60}")

    line1 = f"25th: {stats1['p25']:.4f}"
    line2 = f"25th: {stats2['p25']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"50th: {stats1['p50']:.4f}"
    line2 = f"50th: {stats2['p50']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    line1 = f"75th: {stats1['p75']:.4f}"
    line2 = f"75th: {stats2['p75']:.4f}"
    print(f"{line1:^60}|{line2:^60}")

    # Percentage within ranges
    print(f"\n{'Percentage within ranges':^60}|{'Percentage within ranges':^60}")
    print(f"{'-'*60}+{'-'*60}")
    for (label1, lower1, upper1, count1, pct1), (label2, lower2, upper2, count2, pct2) in zip(stats1['ranges'], stats2['ranges']):
        line1 = f"{label1}: [{lower1:.2f}, {upper1:.2f}] {pct1:5.2f}%"
        line2 = f"{label2}: [{lower2:.2f}, {upper2:.2f}] {pct2:5.2f}%"
        print(f"{line1:^60}|{line2:^60}")

    print(f"{'='*120}\n")

    # Calculate clip boundaries from both datasets
    if lo_p > 0.0 or hi_p < 100.0:
        print(f"Calculating clip range (percentiles {lo_p:.1f}% - {hi_p:.1f}%)...")
        clip_start = time.time()

        # Use numpy percentile (fast and stable)
        clip1_lo, clip1_hi = np.percentile(stats1['data'], [lo_p, hi_p])
        clip2_lo, clip2_hi = np.percentile(stats2['data'], [lo_p, hi_p])

        # Use the common range that covers both
        clip_min = float(min(clip1_lo, clip2_lo))
        clip_max = float(max(clip1_hi, clip2_hi))

        clip_time = time.time() - clip_start
        print(f"  Percentile calculation time: {clip_time*1000:.2f} ms")

        # OPTIMIZATION 1: Filter data to clip range BEFORE histogram
        print(f"Filtering data to clip range [{clip_min:.4f}, {clip_max:.4f}]...")
        filter_start = time.time()

        # Boolean indexing is very fast in numpy
        mask1 = (stats1['data'] >= clip_min) & (stats1['data'] <= clip_max)
        mask2 = (stats2['data'] >= clip_min) & (stats2['data'] <= clip_max)

        data1_filtered = stats1['data'][mask1]
        data2_filtered = stats2['data'][mask2]

        # Count clipped points
        clipped1_low = int(np.sum(stats1['data'] < clip_min))
        clipped1_high = int(np.sum(stats1['data'] > clip_max))
        clipped2_low = int(np.sum(stats2['data'] < clip_min))
        clipped2_high = int(np.sum(stats2['data'] > clip_max))

        filter_time = time.time() - filter_start
        print(f"  Data filtering time: {filter_time*1000:.2f} ms")

        print(f"\nClipping Results:")
        print(f"  {name1}: {clipped1_low:,} clipped below, {clipped1_high:,} clipped above, {len(data1_filtered):,} kept ({100*len(data1_filtered)/stats1['total']:.1f}%)")
        print(f"  {name2}: {clipped2_low:,} clipped below, {clipped2_high:,} clipped above, {len(data2_filtered):,} kept ({100*len(data2_filtered)/stats2['total']:.1f}%)")

        global_min = clip_min
        global_max = clip_max
    else:
        # No clipping, use full range
        data1_filtered = stats1['data']
        data2_filtered = stats2['data']
        global_min = min(stats1['min'], stats2['min'])
        global_max = max(stats1['max'], stats2['max'])
        print(f"Plot Range: Full range (no clipping)")

    # Create overlaid histogram
    fig, ax = plt.subplots(figsize=(14, 7))

    # OPTIMIZATION 2: Create bins efficiently
    if bin_size is None:
        # Use 50 bins spanning the entire range
        n_bins = 50
        bins = np.linspace(global_min, global_max, n_bins + 1)
    else:
        # Use specified bin size spanning the entire range
        bins = np.arange(global_min, global_max + bin_size, bin_size)
        n_bins = len(bins) - 1

    # Print bin info
    print(f"\nHistogram Configuration:")
    print(f"  Bins: {n_bins} bins from {global_min:.4f} to {global_max:.4f}")
    if bin_size is None:
        actual_bin_size = (global_max - global_min) / n_bins
        print(f"  Bin size: {actual_bin_size:.6f} (auto-calculated)")
    else:
        print(f"  Bin size: {bin_size:.6f} (user-specified)")

    # Calculate histogram scaling factor
    size_ratio = stats1['total'] / stats2['total']

    # OPTIMIZATION 3: Compute histograms on filtered data
    print(f"Computing histograms...")
    hist_start = time.time()

    # numpy histogram is optimized C code - very fast on filtered data
    counts1, _ = np.histogram(data1_filtered, bins=bins)
    counts2, _ = np.histogram(data2_filtered, bins=bins)

    hist_time = time.time() - hist_start
    print(f"  Histogram computation time: {hist_time*1000:.2f} ms")

    if lo_p > 0.0 or hi_p < 100.0:
        reduction_factor = stats1['total'] / max(len(data1_filtered), 1)
        print(f"  Speedup from filtering: processing {100/reduction_factor:.1f}% of original data (~{reduction_factor:.1f}x faster)")

    # Calculate bin widths
    bin_widths = np.diff(bins)

    # Plot histograms
    if normalize:
        # Convert counts to probabilities
        print(f"\nNormalization: Converting to probability (sum = 1.0)")

        # IMPORTANT: Normalize by TOTAL count (not filtered count) to show true probability
        prob1 = counts1.astype(np.float64) / stats1['total']
        prob2 = counts2.astype(np.float64) / stats2['total']

        # Plot as bar chart with probabilities
        ax.bar(bins[:-1], prob1, width=bin_widths, alpha=alpha, color=color1,
               edgecolor='black', label=f"{name1} (n={stats1['total']:,})", align='edge')
        ax.bar(bins[:-1], prob2, width=bin_widths, alpha=alpha, color=color2,
               edgecolor='black', label=f"{name2} (n={stats2['total']:,})", align='edge')

        ylabel = 'Probability'
        scale_note = None

        # Print total probability in the visible range
        print(f"  Probability in visible range:")
        print(f"    {name1}: {prob1.sum():.6f} ({prob1.sum()*100:.2f}% of total)")
        print(f"    {name2}: {prob2.sum():.6f} ({prob2.sum()*100:.2f}% of total)")

    else:
        # Raw counts with optional scaling
        counts1 = counts1.astype(np.float64)
        counts2 = counts2.astype(np.float64)

        if abs(size_ratio - 1.0) > 0.1:  # If sizes differ by more than 10%
            # Scale the larger dataset
            if size_ratio > 1:
                # Dataset 1 is larger, scale it down
                counts1 = counts1 / size_ratio
                scale_factor = 1.0 / size_ratio
                print(f"\nScaling: {name1} scaled by {scale_factor:.4f} (= 1/{size_ratio:.4f})")
                print(f"         {name2} not scaled (reference)")
                scale_note = f"Note: {name1} scaled by {scale_factor:.4f}"
            else:
                # Dataset 2 is larger, scale it down
                counts2 = counts2 * size_ratio
                scale_factor = size_ratio
                print(f"\nScaling: {name2} scaled by {scale_factor:.4f} (= {size_ratio:.4f})")
                print(f"         {name1} not scaled (reference)")
                scale_note = f"Note: {name2} scaled by {scale_factor:.4f}"
        else:
            # Sizes are similar, no scaling needed
            print(f"\nScaling: No scaling needed (size ratio: {size_ratio:.4f})")
            scale_note = None

        ax.bar(bins[:-1], counts1, width=bin_widths, alpha=alpha, color=color1,
               edgecolor='black', label=f"{name1} (n={stats1['total']:,})", align='edge')
        ax.bar(bins[:-1], counts2, width=bin_widths, alpha=alpha, color=color2,
               edgecolor='black', label=f"{name2} (n={stats2['total']:,})", align='edge')

        ylabel = 'Frequency'

    print()  # blank line before plot

    # Mark means with dashed lines (only if within plot range)
    if global_min <= stats1['mean'] <= global_max:
        ax.axvline(stats1['mean'], color=color1, linestyle='--', linewidth=2.5,
                   alpha=0.9, label=f"{name1} mean = {stats1['mean']:.3f}")
    if global_min <= stats2['mean'] <= global_max:
        ax.axvline(stats2['mean'], color=color2, linestyle='--', linewidth=2.5,
                   alpha=0.9, label=f"{name2} mean = {stats2['mean']:.3f}")

    # Mark medians with dash-dot lines (only if within plot range)
    if global_min <= stats1['p50'] <= global_max:
        ax.axvline(stats1['p50'], color=color1, linestyle='-.', linewidth=2,
                   alpha=0.7, label=f"{name1} median = {stats1['p50']:.3f}")
    if global_min <= stats2['p50'] <= global_max:
        ax.axvline(stats2['p50'], color=color2, linestyle='-.', linewidth=2,
                   alpha=0.7, label=f"{name2} median = {stats2['p50']:.3f}")

    # Mark ±1σ ranges with shaded regions (only if overlapping with plot range)
    span1_lo = max(stats1['mean'] - stats1['std'], global_min)
    span1_hi = min(stats1['mean'] + stats1['std'], global_max)
    if span1_lo < span1_hi:
        ax.axvspan(span1_lo, span1_hi, alpha=0.1, color=color1, label=f"{name1} ±1σ")

    span2_lo = max(stats2['mean'] - stats2['std'], global_min)
    span2_hi = min(stats2['mean'] + stats2['std'], global_max)
    if span2_lo < span2_hi:
        ax.axvspan(span2_lo, span2_hi, alpha=0.1, color=color2, label=f"{name2} ±1σ")

    ax.set_xlabel('Value', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    title = f'Distribution Comparison: {name1} vs {name2}'
    if lo_p > 0.0 or hi_p < 100.0:
        title += f'\n(Clipped to {lo_p:.1f}%-{hi_p:.1f}% percentile range)'
    if scale_note and not normalize:
        title += f'\n{scale_note}'
    ax.set_title(title, fontsize=14, fontweight='bold')

    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path)
        plt.close()

def plot_macd_task(start, end, preds, task_name, x_grid_step=None):
    x = np.arange(start, end + 1)
    def get_norm(x):
        return ((x - KLINE_PT[start, K_CLOSE]) / data_config.price_scalar).detach().cpu().numpy()

    lows = get_norm(KLINE_PT[start: end + 1, K_LOW])
    highs = get_norm(KLINE_PT[start : end + 1, K_HIGH])
    closes = get_norm(KLINE_PT[start: end + 1, K_CLOSE])

    fig, ax = plt.subplots(figsize=(14, 6))

    for i in range(len(x)):
        plt.plot([x[i], x[i]], [lows[i], highs[i]], color='salmon', alpha=0.4)

    x_preds = []
    for i in range(len(preds)):
        if preds[i] >= start and x_preds[i] <= end:
            x_preds.append(preds[i].item())
    y_preds = get_norm(KLINE_PT[x_preds, K_CLOSE])
    plt.scatter(x_preds, y_preds, color='blue', alpha=0.4)

    macd_s = MACD_S[start:end+1].detach().cpu().numpy()
    macd_l = MACD_L[start:end+1].detach().cpu().numpy()
    plt.plot(x, macd_s, label='macd_s', color='green', alpha=0.4)
    plt.plot(x, macd_l, label='macd_l', color='purple', alpha=0.4)

    if task_name == "if_succ":
        fx_labels = MASK_SUCC[start:end+1].detach().cpu().numpy()
        mask_A = fx_labels == True
        if mask_A.any():
            print("succ ids:", np.nonzero(mask_A)[0] + start)
            plt.scatter(x[mask_A], macd_l[mask_A], c='tomato', s=50, alpha=0.7, label='true', edgecolors='black', linewidth=0.5)
    elif task_name == "sig_succ":
        fx_labels = ML_FX_SCORES_SIGNED[start:end+1].detach().cpu().numpy()
        mask_A = fx_labels > 1
        if mask_A.any():
            print("sig_succ ids:", np.nonzero(mask_A)[0] + start)
            plt.scatter(x[mask_A], macd_l[mask_A], c='tomato', s=50, alpha=0.7, label='true', edgecolors='black', linewidth=0.5)
    elif task_name == "big_fail":
        fx_labels = ML_FX_SCORES_SIGNED[start:end+1].detach().cpu().numpy()
        mask_A = fx_labels > 0.3
        if mask_A.any():
            print("sig_succ ids:", np.nonzero(mask_A)[0] + start)
            plt.scatter(x[mask_A], macd_l[mask_A], c='tomato', s=50, alpha=0.7, label='true', edgecolors='black', linewidth=0.5)

    if x_grid_step is not None:
        ax.xaxis.set_major_locator(MultipleLocator(x_grid_step))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.xlabel('T')
    plt.ylabel('Price')
    plt.title('Prices with 2 macds')
    plt.legend()
    plt.grid()
    plt.show()

def plot_macd(start, end, entries=None, exits=None, x_grid_step=None):
    x = np.arange(start, end + 1)
    def get_norm(x):
        return ((x - KLINE_PT[start, K_CLOSE]) / data_config.price_scalar).detach().cpu().numpy()

    lows = get_norm(KLINE_PT[start: end + 1, K_LOW])
    highs = get_norm(KLINE_PT[start : end + 1, K_HIGH])
    closes = get_norm(KLINE_PT[start: end + 1, K_CLOSE])

    fig, ax = plt.subplots(figsize=(14, 6))

    for i in range(len(x)):
        plt.plot([x[i], x[i]], [lows[i], highs[i]], color='salmon', alpha=0.4)

    x_in_up = []
    x_out_up = []
    x_in_dw = []
    x_out_dw = []
    if entries is not None and exits is not None:
        for i in range(len(entries)):
            if entries[i] >= start and entries[i] <= end and exits[i] >= start and exits[i] <= end:
                if MACD_L[entries[i]] - MACD_L[entries[i] - 1] > 0:
                    x_in_up.append(entries[i].item())
                    x_out_up.append(exits[i].item())
                else:
                    x_in_dw.append(entries[i].item())
                    x_out_dw.append(exits[i].item())
        print("up in", x_in_up)
        print("up out:", x_out_up)
        print("dw in", x_in_dw)
        print("dw out:", x_out_dw)
        in_prices_up = get_norm(KLINE_PT[x_in_up, K_CLOSE])
        out_prices_up = get_norm(KLINE_PT[x_out_up, K_CLOSE])
        in_prices_dw = get_norm(KLINE_PT[x_in_dw, K_CLOSE])
        out_prices_dw = get_norm(KLINE_PT[x_out_dw, K_CLOSE])
        for i in range(len(x_in_up)):
            plt.plot([x_in_up[i], x_out_up[i]], [in_prices_up[i], out_prices_up[i]], color='pink', alpha=0.4)
        for i in range(len(x_in_up)):
            plt.plot([x_in_dw[i], x_out_dw[i]], [in_prices_dw[i], out_prices_dw[i]], color='limegreen', alpha=0.4)
    elif entries is not None:
        for i in range(len(entries)):
            if entries[i] >= start and entries[i] <= end:
                if MACD_L[entries[i]] - MACD_L[entries[i] - 1] > 0:
                    x_in_up.append(entries[i].item())
                else:
                    x_in_dw.append(entries[i].item())
        print("up in", x_in_up)
        print("dw in", x_in_dw)
        in_prices_up = get_norm(KLINE_PT[x_in_up, K_CLOSE])
        in_prices_dw = get_norm(KLINE_PT[x_in_dw, K_CLOSE])
        plt.scatter(x_in_up, in_prices_up, color='blue', alpha=0.4, marker = '^')
        plt.scatter(x_in_dw, in_prices_dw, color='blue', alpha=0.4, marker = 'v')
    # elif exits is not None:
    #     for i in range(len(entries)):
    #         if exits[i] >= start and exits[i] <= end:
    #             x_out.append(entries[i].item())
    #     print("up out:", x_out)
    #     out_prices = get_norm(KLINE_PT[x_out, K_CLOSE])
    #     plt.scatter(x_out, out_prices, color='blue', alpha=0.4, marker = 'x', label='predO')

    macd_s = MACD_S[start:end+1].detach().cpu().numpy()
    macd_l = MACD_L[start:end+1].detach().cpu().numpy()

    plt.plot(x, macd_s, label='macd_s', color='green', alpha=0.4)
    plt.plot(x, macd_l, label='macd_l', color='purple', alpha=0.4)

    # fx_labels = MACD_L_FX_LABELS[start:end+1].abs().detach().cpu().numpy()
    # mask_A = fx_labels == 1
    # if mask_A.any():
    #     print("true in:", np.nonzero(mask_A)[0] + start)
    #     plt.scatter(x[mask_A], macd_l[mask_A], c='tomato', s=50, alpha=0.7, label='trueI', edgecolors='black', linewidth=0.5)


    # ax = plt.gca()
    if x_grid_step is not None:
        ax.xaxis.set_major_locator(MultipleLocator(x_grid_step))
    else:
        # Auto integer grid for x-axis
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.xlabel('T')
    plt.ylabel('Price')
    plt.title('Prices with 2 macds')
    plt.legend()
    plt.grid()
    plt.show()

def plot_interp(start, end, interp_pr):
    x = np.arange(start, end + 1)
    def get_norm(x):
        return ((x - KLINE_PT[start, K_CLOSE]) / data_config.price_scalar).detach().cpu().numpy()

    lows = get_norm(KLINE_PT[start: end + 1, K_LOW])
    highs = get_norm(KLINE_PT[start : end + 1, K_HIGH])

    for i in range(len(x)):
        plt.plot([x[i], x[i]], [lows[i], highs[i]], color='salmon', alpha=0.4)

    plt.plot(x, MACD_S[start:end+1].detach().cpu().numpy(), label='macd_s', color='green', alpha=0.4)
    plt.plot(x, MACD_L[start:end+1].detach().cpu().numpy(), label='macd_l', color='purple', alpha=0.4)
    plt.plot(x, get_norm(interp_pr[start:end+1]), label='interp', color='blue', alpha=0.4)

    plt.xlabel('T')
    plt.ylabel('Price')
    plt.title('Prices with 2 macds')
    plt.legend()
    plt.grid()
    plt.show()

def create_range_mask(n, start_ids, end_ids, end_included=True):
    mask = torch.zeros(n, dtype=torch.bool, device=start_ids.device)
    offset = 1 if end_included else 0

    # Vectorized: set all start positions to 1, all end+1 positions to -1
    indices = torch.cat([start_ids, end_ids + offset])
    values = torch.cat([torch.ones_like(start_ids), -torch.ones_like(end_ids)])

    # Sort and accumulate
    sorted_indices, sort_order = indices.sort()
    sorted_values = values[sort_order]

    # Use cumsum to propagate ranges
    changes = torch.zeros(n + 1, dtype=torch.long, device=mask.device)
    changes[sorted_indices] += sorted_values
    mask = changes.cumsum(0)[:n] > 0

    return mask

def create_range_mask2(n, start_ids, end_ids, end_included=True):
    assert start_ids.shape[0] == end_ids.shape[0]

    mask = torch.zeros(n, dtype=torch.bool, device=start_ids.device)
    dist = 0
    if end_included:
        while True:
            valid_next_start = start_ids[start_ids + dist <= end_ids]
            if valid_next_start.numel() == 0:
                break
            mask[valid_next_start + dist] = True
            dist += 1
    else:
        while True:
            valid_next_start = start_ids[start_ids + dist < end_ids]
            if valid_next_start.numel() == 0:
                break
            mask[valid_next_start + dist] = True
            dist += 1

    return mask

def get_fx_mask(t, top=None):
    curr = t[1:-1]
    fx_1eft = curr - t[:-2]
    fx_right = curr - t[2:]
    if top is None:
        mask = (fx_1eft * fx_right >= 0) & (fx_right != 0)
    elif top:
        mask = (fx_1eft * fx_right >= 0) & (fx_right > 0)
    else:
        mask = (fx_1eft * fx_right >= 0) & (fx_right < 0)

    return F.pad(mask, (1, 1), value=False)

def get_dist_to_last(n, init_indices):
    dist_to_last = torch.full((n,), -1, dtype=torch.int32, device=device)
    dist_to_last[init_indices] = 0
    dist = 1
    while True:
        idx = torch.logical_and(dist_to_last[:-1] != -1, dist_to_last[1:] == -1).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            break
        dist_to_last[idx + 1] = dist
        dist += 1
    print("max dist to last labels:", dist - 1)

    return dist_to_last

def get_dist_to_last_s_same_fx():
    print("---> get_dist_to_last_s_same_fx")
    N = MACD_L.shape[0]
    dist_to_last_s_top = get_dist_to_last(N, get_fx_mask(MACD_S, top=True).nonzero(as_tuple=True)[0])
    dist_to_last_s_bot = get_dist_to_last(N, get_fx_mask(MACD_S, top=False).nonzero(as_tuple=True)[0])

    top_fx_mask = get_fx_mask(MACD_L, top=True)
    bot_fx_mask = get_fx_mask(MACD_L, top=False)

    last_s_same_fx = torch.zeros(N, dtype=torch.int32, device=device)
    last_s_same_fx[top_fx_mask] = dist_to_last_s_top[top_fx_mask]
    last_s_same_fx[bot_fx_mask] = dist_to_last_s_bot[bot_fx_mask]


    return last_s_same_fx

def get_dist_to_last_cross(sequence):
    print("---> get_dist_to_last_cross")
    N = sequence.shape[0]
    sign_change_mask = torch.zeros(N, dtype=torch.int32, device=device)
    sign_change_mask[1:] = torch.sign(sequence[1:]) - torch.sign(sequence[:-1])
    crosses = (sign_change_mask.abs() == 2).nonzero(as_tuple=True)[0]
    print("First cross:", crosses[0])
    return get_dist_to_last(N, crosses)

def get_slice_extrema_dist(m, m1, m2, min_extrema=True):
    n = len(m1)
    lengths = m2 - m1
    max_len = lengths.max().item()
    row_offsets = torch.arange(0, max_len, device=device).expand(n, -1)
    start_indices = m1.unsqueeze(1)
    all_indices = start_indices + row_offsets

    valid = row_offsets < lengths.unsqueeze(1)
    safe_indices = all_indices.clamp(0, m.size(0) - 1)
    gathered = m[safe_indices]

    if min_extrema:
        masked_values = torch.where(valid, gathered, torch.full_like(gathered, float('inf')))
        local_arg = masked_values.argmin(dim=1)
    else:
        masked_values = torch.where(valid, gathered, torch.full_like(gathered, float('-inf')))
        local_arg = masked_values.argmax(dim=1)

    return local_arg

def get_slice_mean(m, m1, m2):
    n = len(m1)
    lengths = m2 - m1
    max_len = lengths.max().item()
    row_offsets = torch.arange(0, max_len, device=device).expand(n, -1)
    start_indices = m1.unsqueeze(1)
    all_indices = start_indices + row_offsets

    valid = row_offsets < lengths.unsqueeze(1)
    safe_indices = all_indices.clamp(0, m.size(0) - 1)
    gathered = m[safe_indices]

    masked_values = torch.where(valid, gathered, torch.zeros_like(gathered))
    sums = masked_values.sum(dim=1)
    means = sums / lengths.float()

    return means

def find_passive_stop_ids1(n, dw_s, trend_bot_start, dw_e, up_s, trend_top_start, up_e):
    passive_stop_ids1 = torch.zeros((n), dtype=torch.int64, device=device)
    passive_stop_ids1[dw_e - 1] = dw_e
    passive_stop_ids1[up_e - 1] = up_e
    if dw_s[0] < up_s[0]:
        passive_stop_ids1[:dw_s[0]] = dw_s[0]
    else:
        passive_stop_ids1[:up_s[0]] = up_s[0]
    if dw_s[-1] > up_s[-1]:
        passive_stop_ids1[dw_s[-1]:] = n - 1
    else:
        passive_stop_ids1[up_s[-1]:] = n - 1

    extrm_s2cur_val = torch.zeros((n), dtype=torch.float32, device=device)
    extrm_s2cur_val[dw_s] = KLINE_PT[dw_s, K_LOW]
    extrm_s2cur_val[up_s] = KLINE_PT[up_s, K_HIGH]

    dist = 1
    while True:
        next_check = dw_s + dist
        next_check = next_check[next_check <= trend_bot_start]
        if next_check.numel() == 0:
            break
        update_extrema = KLINE_PT[next_check, K_LOW] < extrm_s2cur_val[next_check - 1]
        extrm_s2cur_val[next_check] = torch.where(update_extrema, KLINE_PT[next_check, K_LOW], extrm_s2cur_val[next_check - 1])
        passive_stop_ids1[next_check[update_extrema] - 1] = next_check[update_extrema]
        dist += 1
    dist = 1
    while True:
        next_check = up_s + dist
        next_check = next_check[next_check <= trend_top_start]
        if next_check.numel() == 0:
            break
        update_extrema = KLINE_PT[next_check, K_HIGH] > extrm_s2cur_val[next_check - 1]
        extrm_s2cur_val[next_check] = torch.where(update_extrema, KLINE_PT[next_check, K_HIGH], extrm_s2cur_val[next_check - 1])
        passive_stop_ids1[next_check[update_extrema] - 1] = next_check[update_extrema]
        dist += 1

    while True:
        next_check = torch.logical_and(passive_stop_ids1[:-1] == 0, passive_stop_ids1[1:] != 0).nonzero(as_tuple=True)[0]
        if next_check.numel() == 0:
            break
        passive_stop_ids1[next_check] = passive_stop_ids1[next_check + 1]
    return passive_stop_ids1.int()

def find_passive_stop_ids2(n, dw_s, trend_bot_start, dw_e, up_s, trend_top_start, up_e):
    passive_stop_ids = torch.zeros(n, dtype=torch.int32, device=device)
    if trend_bot_start.shape[0] > trend_top_start.shape[0]:
        passive_stop_ids[trend_bot_start[:-1]] = up_e.int()
        passive_stop_ids[trend_top_start] = dw_e[1:].int()
        passive_stop_ids[:trend_bot_start[0]] = trend_bot_start[0]
        passive_stop_ids[trend_bot_start[-1]:] = n - 1
    elif trend_bot_start.shape[0] == trend_top_start.shape[0]:
        if trend_bot_start[0] < trend_top_start[0]:
            passive_stop_ids[trend_bot_start] = up_e.int()
            passive_stop_ids[trend_top_start[:-1]] = dw_e[1:].int()
            passive_stop_ids[:trend_bot_start[0]] = trend_bot_start[0]
            passive_stop_ids[trend_top_start[-1]:] = n - 1
        else:
            passive_stop_ids[trend_top_start] = dw_e.int()
            passive_stop_ids[[trend_bot_start[:-1]]] = up_e[1:].int()
            passive_stop_ids[:trend_top_start[0]] = trend_top_start[0]
            passive_stop_ids[trend_bot_start[-1]:] = n - 1
    else:
        passive_stop_ids[trend_top_start[:-1]] = dw_e.int()
        passive_stop_ids[trend_bot_start] = up_e[1:].int()
        passive_stop_ids[:trend_top_start[0]] = trend_top_start[0]
        passive_stop_ids[trend_top_start[-1]:] = n - 1

    while True:
        next_check = torch.logical_and(passive_stop_ids[:-1] != 0, passive_stop_ids[1:] == 0).nonzero(as_tuple=True)[0]
        if next_check.numel() == 0:
            break
        passive_stop_ids[next_check + 1] = passive_stop_ids[next_check]
    return passive_stop_ids

def create_up_dir_mask_org(n, dw_s, trend_bot_start, dw_e, up_s, trend_top_start, up_e):
    if trend_bot_start.shape[0] > trend_top_start.shape[0]:
        up_dir_mask_org = create_range_mask2(n, trend_bot_start[:-2], trend_top_start[:-1], end_included=False)
    elif trend_bot_start.shape[0] == trend_top_start.shape[0]:
        if trend_bot_start[0] < trend_top_start[0]:
            up_dir_mask_org = create_range_mask2(n, trend_bot_start, trend_top_start, end_included=False)
        else:
            up_dir_mask_org = create_range_mask2(n, trend_bot_start[:-1], trend_top_start[1:], end_included=False)
    else:
        up_dir_mask_org = create_range_mask2(n, trend_bot_start, trend_top_start[1:], end_included=False)

    return up_dir_mask_org

def get_up_dw_X_s_e(macd):
    sign_change_mask = torch.zeros(macd.shape[0], dtype=torch.int32, device=device)
    sign_change_mask[1:] = torch.sign(macd[1:]) - torch.sign(macd[:-1]) # 2:cross up, -2: down

    upX = (sign_change_mask == 2).nonzero(as_tuple=True)[0]
    dwX = (sign_change_mask == -2).nonzero(as_tuple=True)[0]

    all_Xs = torch.zeros(upX.numel() + dwX.numel(), dtype=torch.int64, device=device)
    if dwX[0] < upX[0]:
        if dwX.shape[0] > upX.shape[0]:
            dw_s = dwX[:-1]
            dw_e = upX
            up_s = upX
            up_e = dwX[1:]
        else:
            dw_s = dwX
            dw_e = upX
            up_s = upX[:-1]
            up_e = dwX[1:]
        all_Xs[0::2] = dwX
        all_Xs[1::2] = upX
    else:
        if upX.shape[0] > dwX.shape[0]:
            dw_s = dwX
            dw_e = upX[1:]
            up_s = upX[:-1]
            up_e = dwX
        else:
            dw_s = dwX[:-1]
            dw_e = upX[1:]
            up_s = upX
            up_e = dwX
        all_Xs[0::2] = upX
        all_Xs[1::2] = dwX

    return dw_s, dw_e, up_s, up_e, all_Xs

def generate_ml_fx_scores(drawback_tolarance=1.0):
    N = MACD_L.shape[0]
    dw_s, dw_e, up_s, up_e, all_Xs = get_up_dw_X_s_e(MACD_L)
    print("score valid range:", all_Xs[0].item(), "-", all_Xs[-1].item())

    trend_bot_start = get_slice_extrema_dist(KLINE_PT[:, K_LOW], dw_s, dw_e, min_extrema=True) + dw_s
    trend_top_start = get_slice_extrema_dist(KLINE_PT[:, K_HIGH], up_s, up_e, min_extrema=False) + up_s

    top_fx_mask = get_fx_mask(MACD_L, top=True)
    bot_fx_mask = get_fx_mask(MACD_L, top=False)
    all_fx_indices = (top_fx_mask | bot_fx_mask).nonzero(as_tuple=True)[0]

    top_fx_indices = top_fx_mask.nonzero(as_tuple=True)[0]
    bot_fx_indices = bot_fx_mask.nonzero(as_tuple=True)[0]
    ml_prices = torch.zeros(MACD_L.shape[0], dtype=torch.float32, device=device)
    ml_prices[top_fx_indices] = KLINE_PT[top_fx_indices, K_HIGH]
    ml_prices[bot_fx_indices] = KLINE_PT[bot_fx_indices, K_LOW] # most ideal case
    # ml_prices[top_fx_indices] = KLINE_PT[top_fx_indices, K_LOW]
    # ml_prices[bot_fx_indices] = KLINE_PT[bot_fx_indices, K_HIGH] # worse case
    # ml_prices = KLINE_PT[bot_fx_indices, K_CLOSE]
    # ml_prices = (KLINE_PT[bot_fx_indices, K_LOW] + KLINE_PT[bot_fx_indices, K_HIGH]) / 2

    def adjust_trend_start_to_ml_fx(up):
        if up:
            trend_start = trend_bot_start
            fx_same = bot_fx_mask
            fx_oppo = top_fx_mask
        else:
            trend_start = trend_top_start
            fx_same = top_fx_mask
            fx_oppo = bot_fx_mask

        first_found = torch.full((trend_start.shape[0], 2), N-1, dtype=torch.int64, device=device)
        dist = 0
        while True:
            valid_indices = (trend_start + dist < fx_same.shape[0]).nonzero(as_tuple=True)[0]
            next_same = torch.logical_and(first_found[valid_indices, 0] == N-1, fx_same[trend_start[valid_indices] + dist]).nonzero(as_tuple=True)[0]
            if next_same.numel() == 0:
                break
            first_found[next_same, 0] = trend_start[next_same] + dist
            dist += 1
        dist = 0
        while True:
            valid_indices = (trend_start + dist < fx_oppo.shape[0]).nonzero(as_tuple=True)[0]
            next_oppo = torch.logical_and(first_found[valid_indices, 1] == N-1, fx_oppo[trend_start[valid_indices] + dist]).nonzero(as_tuple=True)[0]
            if next_oppo.numel() == 0:
                break
            first_found[next_oppo, 1] = trend_start[next_oppo] + dist
            dist += 1

        # print("trend_start:", trend_start[2280])
        # print("first_found:", first_found[2280])
        first_found_same = (first_found.argmin(dim=1) == 0)
        first_found[:, 1] = 0
        dist = 1
        while True:
            prev_same = torch.logical_and(first_found[:, 1] == 0, fx_same[trend_start - dist]).nonzero(as_tuple=True)[0]
            if prev_same.numel() == 0:
                break
            first_found[prev_same, 1] = trend_start[prev_same] - dist
            dist += 1

        trend_start[first_found_same] = first_found[first_found_same, 0]
        trend_start[~first_found_same] = first_found[~first_found_same, 1]
        # print("trend_start adjusted:", trend_start[2280])

        return trend_start

    trend_bot_start = adjust_trend_start_to_ml_fx(True)
    trend_top_start = adjust_trend_start_to_ml_fx(False)
    # print(trend_bot_start[2280], trend_top_start[2280])
    passive_stop_ids1 = find_passive_stop_ids1(N, dw_s, trend_bot_start, dw_e, up_s, trend_top_start, up_e)
    passive_stop_ids2 = find_passive_stop_ids2(N, dw_s, trend_bot_start, dw_e, up_s, trend_top_start, up_e)
    up_dir_mask_org = create_up_dir_mask_org(N, dw_s, trend_bot_start, dw_e, up_s, trend_top_start, up_e)

    fx_oppo_trend = (top_fx_mask & up_dir_mask_org) | (bot_fx_mask & ~up_dir_mask_org)
    oppo_fx_in_all = fx_oppo_trend[all_fx_indices]
    oppo_fx_indices = all_fx_indices[oppo_fx_in_all]
    same_fx_indices = all_fx_indices[~oppo_fx_in_all]
    if oppo_fx_indices[-1] == all_fx_indices[-1]:
        label_next_oppo_fx = F.pad(all_fx_indices[(oppo_fx_in_all).nonzero(as_tuple=True)[0][:-1] + 1], (0, 1), value=oppo_fx_indices[-1])
    else:
        label_next_oppo_fx = all_fx_indices[(oppo_fx_in_all).nonzero(as_tuple=True)[0] + 1]

    sig_oppo_fx_in_oppo_up = ((ml_prices[label_next_oppo_fx] / ml_prices[oppo_fx_indices] - 1.0) > drawback_tolarance * 0.01).nonzero(as_tuple=True)[0]
    sig_oppo_fx_in_oppo_dw = ((ml_prices[label_next_oppo_fx] / ml_prices[oppo_fx_indices] - 1.0) < -drawback_tolarance * 0.01).nonzero(as_tuple=True)[0]
    # print(sig_oppo_fx_in_oppo_up.shape)
    # print(sig_oppo_fx_in_oppo_dw.shape)
    if sig_oppo_fx_in_oppo_up.numel() > 0:
        sig_oppo_fx_in_oppo_up = sig_oppo_fx_in_oppo_up[:-1] if sig_oppo_fx_in_oppo_up[-1] == all_fx_indices[-1] else sig_oppo_fx_in_oppo_up
    if sig_oppo_fx_in_oppo_up.numel() > 0:
        sig_oppo_up_mask = create_range_mask2(N, oppo_fx_indices[sig_oppo_fx_in_oppo_up], label_next_oppo_fx[sig_oppo_fx_in_oppo_up], end_included=False)
    else:
        sig_oppo_up_mask = torch.zeros(N, dtype=torch.bool, device=device)
    if sig_oppo_fx_in_oppo_dw.numel() > 0:
        sig_oppo_fx_in_oppo_dw = sig_oppo_fx_in_oppo_dw[:-1] if sig_oppo_fx_in_oppo_dw[-1] == all_fx_indices[-1] else sig_oppo_fx_in_oppo_dw
    if sig_oppo_fx_in_oppo_dw.numel() > 0:
        sig_oppo_dw_mask = create_range_mask2(N, oppo_fx_indices[sig_oppo_fx_in_oppo_dw], label_next_oppo_fx[sig_oppo_fx_in_oppo_dw], end_included=False)
    else:
        sig_oppo_dw_mask = torch.zeros(N, dtype=torch.bool, device=device)

    up_dir_mask = up_dir_mask_org.clone()
    up_dir_mask[sig_oppo_up_mask] = True
    up_dir_mask[sig_oppo_dw_mask] = False
    trend_splits_prev = (up_dir_mask[1:] != up_dir_mask[:-1]).nonzero(as_tuple=True)[0] + 1

    def label_next_split(sp):
        label_next_sp = torch.zeros(N, dtype=torch.int32, device=device)
        label_next_sp[sp[:-1]] = sp[1:].int()
        while True:
            next_labels = torch.logical_and(label_next_sp[:-1] != 0, label_next_sp[1:] == 0).nonzero(as_tuple=True)[0]
            if next_labels.numel() == 0:
                break
            label_next_sp[next_labels + 1] = label_next_sp[next_labels]
        # print(label_next_sp[3845:3866])

        return label_next_sp

    label_next_trend_split = label_next_split(trend_splits_prev)
    label_next_same_fx = label_next_trend_split[same_fx_indices]

    score_stop_ids = torch.zeros(N, dtype=torch.int32, device=device)
    score_stop_ids[oppo_fx_indices] = label_next_oppo_fx.int()
    score_stop_ids[same_fx_indices] = label_next_same_fx.int()

    scores = torch.zeros(N, dtype=torch.float32, device=device)
    scores[oppo_fx_indices] = (ml_prices[label_next_oppo_fx] / ml_prices[oppo_fx_indices] - 1.0) * 100
    scores[same_fx_indices] = (ml_prices[label_next_same_fx] / ml_prices[same_fx_indices] - 1.0) * 100
    scores[:all_Xs[0]] = 0
    scores[all_Xs[-1]:] = 0

    scores_signed = scores * torch.sign(torch.roll(MACD_L, -1) - MACD_L)

    return scores_signed, top_fx_mask, bot_fx_mask, up_dir_mask_org, score_stop_ids, passive_stop_ids1, passive_stop_ids2.cpu().numpy()

def generate_ml_fx_short_scores():
    N = MACD_L.shape[0]
    dw_s, dw_e, up_s, up_e, all_Xs = get_up_dw_X_s_e(MACD_L)
    print("score valid range:", all_Xs[0].item(), "-", all_Xs[-1].item())

    trend_bot_start = get_slice_extrema_dist(KLINE_PT[:, K_LOW], dw_s, dw_e, min_extrema=True) + dw_s
    trend_top_start = get_slice_extrema_dist(KLINE_PT[:, K_HIGH], up_s, up_e, min_extrema=False) + up_s

    top_fx_mask = get_fx_mask(MACD_L, top=True)
    bot_fx_mask = get_fx_mask(MACD_L, top=False)
    all_fx_indices = (top_fx_mask | bot_fx_mask).nonzero(as_tuple=True)[0]

    top_fx_indices = top_fx_mask.nonzero(as_tuple=True)[0]
    bot_fx_indices = bot_fx_mask.nonzero(as_tuple=True)[0]
    ml_prices = torch.zeros(MACD_L.shape[0], dtype=torch.float32, device=device)
    ml_prices[top_fx_indices] = KLINE_PT[top_fx_indices, K_HIGH]
    ml_prices[bot_fx_indices] = KLINE_PT[bot_fx_indices, K_LOW]

    scores = torch.zeros(N, dtype=torch.float32, device=device)
    scores[all_fx_indices[:-1]] = (ml_prices[all_fx_indices[1:]] / ml_prices[all_fx_indices[:-1]] - 1.0) * 100
    scores[:all_Xs[0]] = 0
    scores[all_Xs[-1]:] = 0
    
    scores = scores * torch.sign(torch.roll(MACD_L, -1) - MACD_L)

    return scores

def get_dist2X_prA_interpolates(macd):
    N = macd.shape[0]
    dw_s, dw_e, up_s, up_e, all_Xs = get_up_dw_X_s_e(macd)

    negF_prA_ids = get_slice_extrema_dist(KLINE_PT[:, K_LOW], dw_s, dw_e, min_extrema=True) + dw_s
    posF_prA_ids = get_slice_extrema_dist(KLINE_PT[:, K_HIGH], up_s, up_e, min_extrema=False) + up_s

    interp_pr = torch.zeros(N, dtype=torch.float32, device=device)
    interp_pr[negF_prA_ids] = KLINE_PT[negF_prA_ids, K_LOW]
    interp_pr[posF_prA_ids] = KLINE_PT[posF_prA_ids, K_HIGH]

    prevF_prA_ids = torch.zeros(N, dtype=torch.int32, device=device)
    prevF_prA_ids[dw_e] = negF_prA_ids.int()
    prevF_prA_ids[up_e] = posF_prA_ids.int()

    dist2X = torch.full((N,), -1, dtype=torch.int32, device=device)
    dist2X[all_Xs] = 0

    dist = 1
    while True:
        idx = torch.logical_and(dist2X[:-1] != -1, dist2X[1:] == -1).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            break
        dist2X[idx + 1] = dist
        prevF_prA_ids[idx + 1] = prevF_prA_ids[idx]
        dist += 1

    valid_prA_end = posF_prA_ids[0] if negF_prA_ids[0] < posF_prA_ids[0] else negF_prA_ids[0]
    dist = 1
    while True:
        next_fill = torch.logical_and(interp_pr[valid_prA_end-1:-1] == 0, interp_pr[valid_prA_end:] != 0).nonzero(as_tuple=True)[0] + valid_prA_end
        if next_fill.numel() == 0:
            break
        next_A_id = next_fill + dist - 1
        prev_A_id = prevF_prA_ids[next_A_id]
        ratio = float(dist) / (next_A_id - prev_A_id).float()
        interp_pr[next_fill - 1] = interp_pr[next_A_id] - ratio * (interp_pr[next_A_id] - interp_pr[prev_A_id])
        dist += 1

    return dist2X, prevF_prA_ids, interp_pr

class Ft(Enum):
    vol_norm = 0
    ms = 1
    dms = 2
    ml = 3
    dml = 4
    dml2 = 5
    mq = 6
    dmq = 7
    dmq2 = 8

    s3_slope_right = 9
    ms3 = 10
    d_ml_ms3 = 11
    dml_fx_prev = 12
    ml_slope_fx_prev = 13

    dist2X_ml = 14
    cur_range = 15
    avg_range_s3_cur = 40
    dp_0_cur = 16

    dp_s_01 = 17
    dp_s_02 = 18
    dp_s_03 = 19
    dp_s_21 = 20
    dp_s_01_21 = 21
    dp_s_0_F = 22
    dt_s_0_F = 23

    dp_l_01 = 24
    dp_l_02 = 25
    dp_l_03 = 26
    dp_l_21 = 27
    dp_l_01_21 = 28
    dp_l_0_F = 29
    dt_l_0_F = 30

    dp_q_01 = 31
    dp_q_02 = 32
    dp_q_03 = 33
    dp_q_21 = 34
    dp_q_01_21 = 35
    dp_q_0_F = 36
    dt_q_0_F = 37

    M2_dt0 = 38
    M2_dp0 = 39

    dt_fx_prev = 41

def build_x_data():
    N = MACD_L.shape[0]
    cur_ids = torch.arange(N, dtype=torch.int32, device=device)

    X = torch.zeros((N, FEAT_NUM), dtype=torch.float32, device=device)
    X[:, Ft.vol_norm.value] = torch.roll(KLINE_PT[:, K_VOLUME], 1)

    prev_ml = torch.roll(MACD_L, 1)
    dml = MACD_L - prev_ml
    dml_signs = torch.sign(dml)
    dml_signs[0] = 0

    X[:, Ft.ms.value] = torch.roll(MACD_S, 1) * dml_signs
    X[:, Ft.dms.value] = (MACD_S - torch.roll(MACD_S, 1)) * dml_signs

    X[:, Ft.ml.value] = prev_ml.abs()
    X[:, Ft.dml.value] = dml * dml_signs
    X[:, Ft.dml2.value] = F.pad((MACD_L[2:] - 2 * MACD_L[1:-1] + MACD_L[:-2]), (2, 0), value=0.0) * dml_signs

    X[:, Ft.mq.value] = torch.roll(MACD_Q, 1) * dml_signs
    X[:, Ft.dmq.value] = (MACD_Q - torch.roll(MACD_Q, 1)) * dml_signs
    X[:, Ft.dmq2.value] = F.pad((MACD_Q[2:] - 2 * MACD_Q[1:-1] + MACD_Q[:-2]), (2, 0), value=0.0) * dml_signs

    padded_dist2_s3 = F.pad(get_dist_to_last_s_same_fx()[:-1] + 1, (1, 0), value=0)
    last_s3_id = cur_ids - padded_dist2_s3
    X[:, Ft.s3_slope_right.value] = (MACD_S - MACD_S[last_s3_id]) * dml_signs / padded_dist2_s3.float()

    X[:, Ft.ms3.value] = MACD_S[last_s3_id] * dml_signs
    X[:, Ft.d_ml_ms3.value] = (MACD_L - MACD_S[last_s3_id]) * dml_signs

    top_fx_ids = TOP_FX_MASK[START_KID:TEST_END].nonzero(as_tuple=True)[0] + 1 + START_KID
    bot_fx_ids = BOT_FX_MASK[START_KID:TEST_END].nonzero(as_tuple=True)[0] + 1 + START_KID
    all_fx_ids = torch.logical_or(TOP_FX_MASK[START_KID:TEST_END], BOT_FX_MASK[START_KID:TEST_END]).nonzero(as_tuple=True)[0] + 1 + START_KID

    if top_fx_ids.shape[0] > bot_fx_ids.shape[0]:
        top_fx_ids = top_fx_ids[:-1]
        all_fx_ids = all_fx_ids[:-1]
    elif bot_fx_ids.shape[0] > top_fx_ids.shape[0]:
        bot_fx_ids = bot_fx_ids[:-1]
        all_fx_ids = all_fx_ids[:-1]

    if top_fx_ids[0] < bot_fx_ids[0]:
        all_fx_ids = F.pad(all_fx_ids, (1, 0), value=BOT_FX_MASK[:START_KID].nonzero(as_tuple=True)[0][-1] + 1)
    else:
        all_fx_ids = F.pad(all_fx_ids, (1, 0), value=TOP_FX_MASK[:START_KID].nonzero(as_tuple=True)[0][-1] + 1)
    X[all_fx_ids[1:], Ft.dml_fx_prev.value] = (prev_ml[all_fx_ids[1:]] - prev_ml[all_fx_ids[:-1]]) * dml_signs[all_fx_ids[:-1]]
    X[all_fx_ids[1:], Ft.ml_slope_fx_prev.value] = X[all_fx_ids[1:], Ft.dml_fx_prev.value] / (all_fx_ids[1:] - all_fx_ids[:-1]).float()
    X[all_fx_ids[1:], Ft.dt_fx_prev.value] = (all_fx_ids[1:] - all_fx_ids[:-1]).float()

    interp_pr_s = torch.zeros((N,), dtype=torch.float32, device=device)
    prevF_prA_s = torch.zeros((N,), dtype=torch.int32, device=device)
    def calculate_beichi_features(top0, bot0, level):
        nonlocal interp_pr_s
        nonlocal prevF_prA_s
        if level == "s":
            macd = MACD_S
            c_dp_01 = Ft.dp_s_01.value
            c_dp_02 = Ft.dp_s_02.value
            c_dp_03 = Ft.dp_s_03.value
            c_dp_21 = Ft.dp_s_21.value
            c_dp_01_21 = Ft.dp_s_01_21.value
            c_dp_0_F = Ft.dp_s_0_F.value
            c_dt_0_F = Ft.dt_s_0_F.value
        elif level == "l":
            macd = MACD_L
            c_dp_01 = Ft.dp_l_01.value
            c_dp_02 = Ft.dp_l_02.value
            c_dp_03 = Ft.dp_l_03.value
            c_dp_21 = Ft.dp_l_21.value
            c_dp_01_21 = Ft.dp_l_01_21.value
            c_dp_0_F = Ft.dp_l_0_F.value
            c_dt_0_F = Ft.dt_l_0_F.value
        elif level == "q":
            macd = MACD_Q
            c_dp_01 = Ft.dp_q_01.value
            c_dp_02 = Ft.dp_q_02.value
            c_dp_03 = Ft.dp_q_03.value
            c_dp_21 = Ft.dp_q_21.value
            c_dp_01_21 = Ft.dp_q_01_21.value
            c_dp_0_F = Ft.dp_q_0_F.value
            c_dt_0_F = Ft.dt_q_0_F.value

        dist2X, prevF_prA, interp_pr = get_dist2X_prA_interpolates(macd)
        start_X_top = top0 - dist2X[top0]
        start_X_bot = bot0 - dist2X[bot0]
        maxA_X2cur_top = start_X_top + get_slice_extrema_dist(KLINE_PT[:, K_HIGH], start_X_top, top0 + 1, min_extrema=False)
        minA_X2cur_top = start_X_top + get_slice_extrema_dist(KLINE_PT[:, K_LOW], start_X_top, top0 + 1, min_extrema=True)
        maxA_X2cur_bot = start_X_bot + get_slice_extrema_dist(KLINE_PT[:, K_HIGH], start_X_bot, bot0 + 1, min_extrema=False)
        minA_X2cur_bot = start_X_bot + get_slice_extrema_dist(KLINE_PT[:, K_LOW], start_X_bot, bot0 + 1, min_extrema=True)

        X[top_fx_ids, c_dp_0_F] = torch.where(macd[top0] > 0,
                                              -(top0_pr - KLINE_PT[maxA_X2cur_top, K_HIGH]) / (KLINE_PT[maxA_X2cur_top, K_HIGH] - KLINE_PT[minA_X2cur_top, K_LOW] + 1),
                                              (top0_pr - KLINE_PT[minA_X2cur_top, K_LOW]) / (KLINE_PT[maxA_X2cur_top, K_HIGH] - KLINE_PT[minA_X2cur_top, K_LOW] + 1))
        X[bot_fx_ids, c_dp_0_F] = torch.where(macd[top0] < 0,
                                              (bot0_pr - KLINE_PT[minA_X2cur_bot, K_LOW]) / (KLINE_PT[maxA_X2cur_bot, K_HIGH] - KLINE_PT[minA_X2cur_bot, K_LOW] + 1),
                                              -(bot0_pr - KLINE_PT[maxA_X2cur_bot, K_HIGH]) / (KLINE_PT[maxA_X2cur_bot, K_HIGH] - KLINE_PT[minA_X2cur_bot, K_LOW] + 1))
        # X[top_fx_ids, c_slope_0_F] = torch.where(macd[top0] > 0, X[top_fx_ids, c_dp_0_F] / (top0 - maxA_X2cur_top + 1).float(), X[top_fx_ids, c_dp_0_F] / (top0 - minA_X2cur_top + 1).float())
        # X[bot_fx_ids, c_slope_0_F] = torch.where(macd[top0] < 0, X[bot_fx_ids, c_dp_0_F] / (bot0 - minA_X2cur_bot + 1).float(), X[bot_fx_ids, c_dp_0_F] / (bot0 - maxA_X2cur_bot + 1).float())
        X[top_fx_ids, c_dt_0_F] = torch.where(macd[top0] > 0, (top0 - maxA_X2cur_top + 1).float(), (top0 - minA_X2cur_top + 1).float())
        X[bot_fx_ids, c_dt_0_F] = torch.where(macd[top0] < 0, (bot0 - minA_X2cur_bot + 1).float(), (bot0 - maxA_X2cur_bot + 1).float())

        top1 = torch.where(macd[top0] > 0, prevF_prA[top0], minA_X2cur_top)
        bot1 = torch.where(macd[bot0] < 0, prevF_prA[bot0], maxA_X2cur_bot)
        top2 = prevF_prA[top1]
        bot2 = prevF_prA[bot1]
        top3 = prevF_prA[top2]
        bot3 = prevF_prA[bot2]

        top1_pr = KLINE_PT[top1, K_LOW]
        bot1_pr = KLINE_PT[bot1, K_HIGH]
        dp_top01 = top0_pr - top1_pr # [s<=0]114 | [l<=0]100 | [q<=0]151
        dp_bot01 = - bot0_pr + bot1_pr # [s<=0]152 | [l<=0]175 | [q<=0]410
        dp_top21 = interp_pr[top2] - top1_pr # [s<=0]8 | [l<=0]0 | [q<=0]0
        dp_bot21 = - interp_pr[bot2] + bot1_pr # [s<=0]19 | [l<=0]4 | [q<=0]0
        X[top_fx_ids, c_dp_01] = dp_top01 * 100 / top0_pr
        X[bot_fx_ids, c_dp_01] = dp_bot01 * 100 / bot0_pr
        X[top_fx_ids, c_dp_21] = dp_top21 * 100 / top0_pr
        X[bot_fx_ids, c_dp_21] = dp_bot21 * 100 / bot0_pr
        X[top_fx_ids, c_dp_03] = (top0_pr - interp_pr[top3]) * 100 / top0_pr
        X[bot_fx_ids, c_dp_03] = (- bot0_pr + interp_pr[bot3]) * 100 / bot0_pr
        X[top_fx_ids, c_dp_02] = (top0_pr - interp_pr[top2]) * 100 / top0_pr
        X[bot_fx_ids, c_dp_02] = (- bot0_pr + interp_pr[bot2]) * 100 / bot0_pr
        X[top_fx_ids, c_dp_01_21] = dp_top01 / (dp_top21.clamp_min(0) + 1)
        X[bot_fx_ids, c_dp_01_21] = dp_bot01 / (dp_bot21.clamp_min(0) + 1)

        if level == "s":
            interp_pr_s = interp_pr
            prevF_prA_s = prevF_prA
        elif level == "l":
            X[top_fx_ids, Ft.dist2X_ml.value] = dist2X[top_fx_ids - 1].float()
            X[bot_fx_ids, Ft.dist2X_ml.value] = dist2X[bot_fx_ids - 1].float()


    top0 = last_s3_id[top_fx_ids] + get_slice_extrema_dist(KLINE_PT[:, K_HIGH], last_s3_id[top_fx_ids], top_fx_ids + 1, min_extrema=False)
    bot0 = last_s3_id[bot_fx_ids] + get_slice_extrema_dist(KLINE_PT[:, K_LOW], last_s3_id[bot_fx_ids], bot_fx_ids + 1, min_extrema=True)
    top0_pr = KLINE_PT[top0, K_HIGH]
    bot0_pr = KLINE_PT[bot0, K_LOW]
    X[top_fx_ids, Ft.cur_range.value] = (KLINE_PT[top_fx_ids, K_HIGH] - KLINE_PT[top_fx_ids, K_LOW]) * 100 / top0_pr
    X[bot_fx_ids, Ft.cur_range.value] = (KLINE_PT[bot_fx_ids, K_HIGH] - KLINE_PT[bot_fx_ids, K_LOW]) * 100 / bot0_pr
    X[top_fx_ids, Ft.avg_range_s3_cur.value] = get_slice_mean(KLINE_PT[:, K_HIGH] - KLINE_PT[:, K_LOW], last_s3_id[top_fx_ids], top_fx_ids + 1) * 100 / top0_pr
    X[bot_fx_ids, Ft.avg_range_s3_cur.value] = get_slice_mean(KLINE_PT[:, K_HIGH] - KLINE_PT[:, K_LOW], last_s3_id[bot_fx_ids], bot_fx_ids + 1) * 100 / bot0_pr
    X[top_fx_ids, Ft.dp_0_cur.value] = (-KLINE_PT[top_fx_ids, K_LOW] + top0_pr) * 100 / top0_pr
    X[bot_fx_ids, Ft.dp_0_cur.value] = (KLINE_PT[bot_fx_ids, K_HIGH] - bot0_pr) * 100 / bot0_pr
    calculate_beichi_features(top0, bot0, "s")
    calculate_beichi_features(top0, bot0, "l")
    calculate_beichi_features(top0, bot0, "q")

    def find_pr_last_meet(id_0, pr_0):
        # print("---> find_pr_last_meet")
        n_rows = id_0.shape[0]
        id_1 = prevF_prA_s[id_0]
        pos_1 = (-id_0 + id_1).unsqueeze(1)
        dp_10 = (interp_pr_s[id_1] - pr_0).unsqueeze(1)

        s30_expanded = id_0.unsqueeze(1)
        pr_0_expanded = pr_0.unsqueeze(1)
        col_indices = torch.arange(-MAX_LOOKUP_LEN, 0, device=device).unsqueeze(0).expand(n_rows, -1)
        all_indices = s30_expanded + col_indices
        pr_2 = interp_pr_s[all_indices].clone()
        pr_2 = torch.where(col_indices > pos_1, pr_0_expanded + col_indices / pos_1 * dp_10, pr_2)

        diff = pr_2 - pr_0_expanded
        diff_j = diff[:, :-1]
        diff_j_plus_1 = diff[:, 1:]

        sign_changes = (diff_j * diff_j_plus_1) < 0

        change_types = torch.zeros_like(sign_changes, dtype=torch.int32)
        change_types[sign_changes] = torch.where(
            diff_j[sign_changes] < 0,
            torch.tensor(1, dtype=torch.int32, device=device),   # - to +
            torch.tensor(-1, dtype=torch.int32, device=device)   # + to -
        )

        NEG_INF = -9999
        row_indices = torch.arange(n_rows, device=device)

        positions_masked = torch.where(sign_changes, col_indices[:, 1:], torch.tensor(NEG_INF, device=device))
        last_change_pos, _ = positions_masked.max(dim=1)
        has_any_change = (last_change_pos != NEG_INF)
        last_change_pos[~has_any_change] = 0

        dt0 = torch.where(has_any_change, -last_change_pos, torch.tensor(MAX_LOOKUP_LEN + 1, device=device))
        type_last = torch.where(has_any_change, change_types[row_indices, last_change_pos], torch.tensor(0, device=device))

        return dt0.float(), type_last

    X[top_fx_ids, Ft.M2_dt0.value], M2_top_types = find_pr_last_meet(top0, top0_pr)
    X[bot_fx_ids, Ft.M2_dt0.value], M2_bot_types = find_pr_last_meet(bot0, bot0_pr)
    M2_top = top0 - X[top_fx_ids, Ft.M2_dt0.value].int()
    M2_bot = bot0 - X[bot_fx_ids, Ft.M2_dt0.value].int()
    X[top_fx_ids, Ft.M2_dp0.value] = torch.where(M2_top_types == 1,
                                          -(KLINE_PT[M2_top + get_slice_extrema_dist(KLINE_PT[:, K_HIGH], M2_top, top0, min_extrema=False), K_HIGH] - top0_pr) / top0_pr,
                                          -(KLINE_PT[M2_top + get_slice_extrema_dist(KLINE_PT[:, K_LOW], M2_top, top0, min_extrema=True), K_LOW] - top0_pr) / top0_pr)
    X[bot_fx_ids, Ft.M2_dp0.value] = torch.where(M2_bot_types == -1,
                                          (KLINE_PT[M2_bot + get_slice_extrema_dist(KLINE_PT[:, K_LOW], M2_bot, top0, min_extrema=True), K_LOW] - bot0_pr) / bot0_pr,
                                          (KLINE_PT[M2_bot + get_slice_extrema_dist(KLINE_PT[:, K_HIGH], M2_bot, top0, min_extrema=False), K_HIGH] - bot0_pr) / bot0_pr)

    # last_fx_ids = cur_ids - get_dist_to_last(N, all_fx_ids) - 1
    # last_fx_ids[:all_fx_ids[0]] = cur_ids[:all_fx_ids[0]] - 1
    # last_fx_ids[all_fx_ids[-1]:] = cur_ids[all_fx_ids[-1]:] - 1
    # last_fx_ids[0] = 0

    all_fx_ids

    return X, all_fx_ids - 1

def get_feature_list_for_type(type_name, task_name):
    feat_list = {}
    if type_name == "t1":
        if task_name == "if_succ":
            return [
                Ft.dp_l_01_21,
                Ft.dp_l_0_F,
                Ft.dp_s_01_21,
                Ft.dp_l_01,
                Ft.ml,
                Ft.dmq,
                Ft.dt_l_0_F,
                Ft.dml,
                Ft.dp_q_01_21,
                Ft.dp_s_01,
                Ft.dp_s_03,
                Ft.dp_s_0_F,
                Ft.dp_q_01,
                Ft.ms3,
                Ft.M2_dp0,
            ]
        if task_name == "sig_succ":
            return [
                Ft.dp_l_01,
                Ft.dp_s_01,
                Ft.dp_0_cur,
                Ft.M2_dp0,
                Ft.avg_range_s3_cur,
                Ft.dp_l_21,
                Ft.dp_s_21,
                Ft.cur_range,
                Ft.dp_s_03,
                Ft.dmq2,
                Ft.dml2,
                Ft.vol_norm,
                Ft.dp_q_21,
                Ft.d_ml_ms3,
                Ft.s3_slope_right,
                Ft.dp_q_02,
                Ft.dp_l_03,
                Ft.dms,
                Ft.dmq,
                Ft.ml_slope_fx_prev,
                Ft.dp_q_01,
                Ft.ms,
                Ft.dp_q_03,
                Ft.dp_s_02,
                Ft.mq,
                Ft.dp_l_02,
                Ft.ms3,
                Ft.dml,
                Ft.dml_fx_prev,
                ]
        if task_name == "big_fail":
            return [
                Ft.dp_l_01,
                Ft.dp_0_cur,
                Ft.dp_s_01,
                Ft.M2_dp0,
                Ft.cur_range,
                Ft.avg_range_s3_cur,
                Ft.dp_l_21,
                Ft.dmq2,
                Ft.dml2,
                Ft.s3_slope_right,
                Ft.dms,
                Ft.dp_s_21,
                Ft.ml_slope_fx_prev,
                Ft.d_ml_ms3,
                Ft.vol_norm,
                Ft.dp_s_03,
                Ft.dmq,
                Ft.ms,
                Ft.dml,
                Ft.dp_l_02,
                Ft.dp_s_02,
                Ft.dp_l_03,
                Ft.ms3,
                Ft.dp_q_21,
                Ft.dp_q_02,
                Ft.dp_q_01,
                Ft.dml_fx_prev,
                Ft.dp_q_03,
                Ft.mq,
            ]
    elif type_name == "t3":
        if task_name == "if_succ":
            return [
                Ft.dp_l_0_F,
                Ft.dmq,
                Ft.dt_l_0_F,
                Ft.ml,
                Ft.dp_s_0_F,
                Ft.dml,
                Ft.M2_dt0,
                Ft.dist2X_ml,
                Ft.dt_s_0_F,
            ]
        if task_name == "sig_succ":
            return [
                Ft.dp_0_cur,
                Ft.dp_l_01,
                Ft.avg_range_s3_cur,
                Ft.dp_s_01,
                Ft.dp_s_03,
                Ft.cur_range,
                Ft.M2_dp0,
                Ft.dp_s_21,
                Ft.ml,
                Ft.dp_q_01,
                Ft.s3_slope_right,
                Ft.dml2,
                Ft.dmq2,
                Ft.dms,
                Ft.dp_l_03,
                Ft.vol_norm,
                Ft.dp_l_21,
                Ft.ml_slope_fx_prev,
                Ft.ms,
                Ft.dp_q_21,
                Ft.dp_l_02,
                Ft.dmq,
                Ft.dp_s_02,
                Ft.dp_q_03,
                Ft.dp_q_02,
                Ft.ms3,
                Ft.d_ml_ms3,
                Ft.mq,
            ]
        if task_name == "big_fail":
            return [
                Ft.dp_0_cur,
                Ft.avg_range_s3_cur,
                Ft.cur_range,
                Ft.dp_s_01,
                Ft.s3_slope_right,
                Ft.dml2,
                Ft.dms,
                Ft.dmq2,
                Ft.dp_l_01,
                Ft.ml_slope_fx_prev,
                Ft.dp_s_03,
                Ft.dp_s_21,
                Ft.ms,
                Ft.vol_norm,
                Ft.M2_dp0,
                Ft.dp_q_01,
                Ft.ml,
                Ft.dp_l_03,
                Ft.ms3,
                Ft.dp_s_02,
                Ft.dp_l_21,
                Ft.dml,
                Ft.dp_l_02,
                Ft.dp_q_21,
                Ft.dp_q_02,
                Ft.dp_q_03,
                Ft.dmq,
                Ft.mq,
            ]
    else:
        raise Exception("Wrong type!")

def create_metadata(show_plot=False):
    def get_labeled_indices(type_name, train_val):
        type_mask = MASK_T1 if type_name == "t1" else MASK_T3

        if train_val:
            print(f"-----------------Train-val {type_name}-----------------")
            indices = (type_mask[START_KID:END_KID]).nonzero(as_tuple=True)[0] + 1 + START_KID
        else:
            print(f"-----------------   Test   {type_name}-----------------")
            indices = (type_mask[TEST_START:TEST_END]).nonzero(as_tuple=True)[0] + 1 + TEST_START


        mask_succ = MASK_SUCC[indices - 1]
        succ_indices = indices[mask_succ]
        fail_indices = indices[~mask_succ]
        mask_sig_succ = ML_FX_SCORES_SIGNED[succ_indices - 1] > 1 # 85th
        mask_big_fail = ML_FX_SCORES_SIGNED[fail_indices - 1] > 0.3 # 90 th

        if_succ = torch.zeros((indices.shape[0], 2), dtype=torch.int32, device=device)
        if_succ[:, 0] = indices
        if_succ[mask_succ, 1] = 1
        sig_succ = torch.zeros((succ_indices.shape[0], 2), dtype=torch.int32, device=device)
        sig_succ[:, 0] = succ_indices
        sig_succ[mask_sig_succ, 1] = 1
        big_fail = torch.zeros((fail_indices.shape[0], 2), dtype=torch.int32, device=device)
        big_fail[:, 0] = fail_indices
        big_fail[mask_big_fail, 1] = 1

        print("    succ len:", succ_indices.numel())
        print("    fail len:", fail_indices.numel())
        print("sig_succ len:", (mask_sig_succ).nonzero().numel())
        print("lit_succ len:", (~mask_sig_succ).nonzero().numel())
        print("big_fail len:", (mask_big_fail).nonzero().numel())
        print("lit_fail len:", (~mask_big_fail).nonzero().numel())

        return if_succ, sig_succ, big_fail

    metadata = {}
    for type_name in ["t1", "t3"]:
        metadata[type_name] = {}
        m = metadata[type_name]
        for task_name in ["if_succ", "sig_succ", "big_fail"]:
            m[task_name] = {}
            m[task_name]["feat_list"] = get_feature_list_for_type(type_name, task_name)

        m["if_succ"]["id_labels"], m["sig_succ"]["id_labels"], m["big_fail"]["id_labels"] = get_labeled_indices(type_name, True)
        m["if_succ"]["test_id_labels"], m["sig_succ"]["test_id_labels"], m["big_fail"]["test_id_labels"] = get_labeled_indices(type_name, False)

    def get_labeled_indices_paired(train_val):
        if train_val:
            cur_t1_xy = metadata["t1"]["if_succ"]["id_labels"]
            cur_t3_xy = metadata["t3"]["if_succ"]["id_labels"]
        else:
            cur_t1_xy = metadata["t1"]["if_succ"]["test_id_labels"]
            cur_t3_xy = metadata["t3"]["if_succ"]["test_id_labels"]

        last_fx_ids = torch.zeros(MACD_L.shape[0], dtype=torch.int64, device=device)
        last_fx_ids[ALL_FX_IDS[1:]] = ALL_FX_IDS[:-1]
        cur_t1 = cur_t1_xy[:, 0]
        cur_t3 = cur_t3_xy[:, 0]
        t3_t3_idx = (MASK_T3[last_fx_ids[cur_t3 - 1]]).nonzero(as_tuple=True)[0]
        t3_t3 = torch.cat((
            last_fx_ids[cur_t3[t3_t3_idx] - 1].unsqueeze(1) + 1,
            torch.ones_like(t3_t3_idx, device=device).unsqueeze(1),
            cur_t3_xy[t3_t3_idx],
            torch.ones_like(t3_t3_idx, device=device).unsqueeze(1)), dim=1)

        t1_t3_idx = (MASK_T1[last_fx_ids[cur_t3 - 1]]).nonzero(as_tuple=True)[0]
        t1_t3 = torch.cat((
            last_fx_ids[cur_t3[t1_t3_idx] - 1].unsqueeze(1) + 1,
            torch.zeros_like(t1_t3_idx, device=device).unsqueeze(1),
            cur_t3_xy[t1_t3_idx],
            torch.zeros_like(t1_t3_idx, device=device).unsqueeze(1)), dim=1)
        t1_t3[:, 1] = (MASK_SUCC[t1_t3[:, 0] - 1]).int()
        t1_t3[:, 4] = (PASSIVE_STOP_IDS1[t1_t3[:, 0]] <= t1_t3[:, 1] - 1).int()

        t3_t1_idx = (MASK_T3[last_fx_ids[cur_t1 - 1]]).nonzero(as_tuple=True)[0]
        t3_t1 = torch.cat((
            last_fx_ids[cur_t1[t3_t1_idx] - 1].unsqueeze(1) + 1,
            torch.zeros_like(t3_t1_idx, device=device).unsqueeze(1),
            cur_t1_xy[t3_t1_idx],
            torch.zeros_like(t3_t1_idx, device=device).unsqueeze(1)), dim=1)
        t3_t1[:, 1] = (MASK_SUCC[t3_t1[:, 0] - 1]).int()
        return t3_t3, t1_t3, t3_t1

    metadata["t3_t3"] = {}
    metadata["t3_t1"] = {}
    metadata["t1_t3"] = {}
    metadata["t3_t3"]["id_labels"], metadata["t1_t3"]["id_labels"], metadata["t3_t1"]["id_labels"] = get_labeled_indices_paired(True)
    metadata["t3_t3"]["test_id_labels"], metadata["t1_t3"]["test_id_labels"], metadata["t3_t1"]["test_id_labels"] = get_labeled_indices_paired(False)

    return metadata

class FtEncoder:
    def __init__(self, bins, pos_probs, neg_probs):
        self.bins = torch.from_numpy(bins).float().to(device)
        self.pos_probs = pos_probs
        self.neg_probs = neg_probs
        self.cses = torch.from_numpy(2 * ((self.pos_probs + 1e-6) / (self.pos_probs + self.neg_probs + 2e-6)) - 1).float().to(device)
        self.woes = torch.from_numpy(np.log((self.pos_probs + 1e-6) / (self.neg_probs + 1e-6))).float().to(device).clamp(-4, 4)

    def transform_cse(self, x):
        return self.cses[torch.searchsorted(self.bins, x)]

    def transform_woe(self, x):
        return self.woes[torch.searchsorted(self.bins, x)]

    def dump_cpu(self):
        obj = copy.copy(self)
        obj.bins = self.bins.cpu()
        obj.cses = self.cses.cpu()
        obj.woes = self.woes.cpu()
        return obj

def get_feat_bin_probs2(sig_feat, non_feat, feat_type, type_name):
    prob1 = np.array([])
    prob2 = np.array([])
    if feat_type == Ft.M2_dt0:
        if type_name == "t1":
            for i in range(1, 65):
                prob1 = np.append(prob1, (sig_feat <= i).nonzero().numel() / sig_feat.numel())
                prob2 = np.append(prob2, (non_feat <= i).nonzero().numel() / non_feat.numel())
            prob1 = np.append(prob1, 1.0)
            prob2 = np.append(prob2, 1.0)
            prob1[1:] = prob1[1:] - prob1[:-1]
            prob2[1:] = prob2[1:] - prob2[:-1]
            bins = np.arange(1, 65)
        else:
            for i in range(2, 130, 2):
                prob1 = np.append(prob1, (sig_feat <= i).nonzero().numel() / sig_feat.numel())
                prob2 = np.append(prob2, (non_feat <= i).nonzero().numel() / non_feat.numel())
            prob1 = np.append(prob1, 1.0)
            prob2 = np.append(prob2, 1.0)
            prob1[1:] = prob1[1:] - prob1[:-1]
            prob2[1:] = prob2[1:] - prob2[:-1]
            bins = np.arange(2, 130, 2)
    elif feat_type == Ft.dist2X_ml:
        for i in range(0, 64):
            prob1 = np.append(prob1, (sig_feat <= i).nonzero().numel() / sig_feat.numel())
            prob2 = np.append(prob2, (non_feat <= i).nonzero().numel() / non_feat.numel())
        prob1 = np.append(prob1, 1.0)
        prob2 = np.append(prob2, 1.0)
        prob1[1:] = prob1[1:] - prob1[:-1]
        prob2[1:] = prob2[1:] - prob2[:-1]
        bins = np.arange(0, 64)
    elif feat_type == Ft.dt_s_0_F or feat_type == Ft.dt_l_0_F:
        for i in range(1, 32):
            prob1 = np.append(prob1, (sig_feat <= i).nonzero().numel() / sig_feat.numel())
            prob2 = np.append(prob2, (non_feat <= i).nonzero().numel() / non_feat.numel())
        prob1 = np.append(prob1, 1.0)
        prob2 = np.append(prob2, 1.0)
        prob1[1:] = prob1[1:] - prob1[:-1]
        prob2[1:] = prob2[1:] - prob2[:-1]
        bins = np.arange(1, 32)
    elif feat_type == Ft.dt_q_0_F:
        for i in range(1, 65):
            prob1 = np.append(prob1, (sig_feat <= i).nonzero().numel() / sig_feat.numel())
            prob2 = np.append(prob2, (non_feat <= i).nonzero().numel() / non_feat.numel())
        prob1 = np.append(prob1, 1.0)
        prob2 = np.append(prob2, 1.0)
        prob1[1:] = prob1[1:] - prob1[:-1]
        prob2[1:] = prob2[1:] - prob2[:-1]
        bins = np.arange(1, 65)

    # print(prob1)
    # print(prob2)
    # print(bins.shape, bins)

    return FtEncoder(bins, prob1, prob2)

def get_feat_bin_probs(sig_feat, non_feat, num_bins, clip):
    left, _ = clip
    if left > 0:
        bins, prob1, prob2 = calculate_histogram_data(sig_feat, non_feat,  num_bins - 2, clip)
        prob1 = np.append((sig_feat < bins[0]).nonzero().numel() / sig_feat.numel(), prob1)
        prob2 = np.append((non_feat < bins[0]).nonzero().numel() / non_feat.numel(), prob2)
    else:
        bins, prob1, prob2 = calculate_histogram_data(sig_feat, non_feat,  num_bins - 1, clip)
        bins = bins[1:]

    if np.isnan(bins[-1]):
        bins = bins[:-1]
    else:
        prob1 = np.append(prob1, (sig_feat > bins[-1]).nonzero().numel() / sig_feat.numel())
        prob2 = np.append(prob2, (non_feat > bins[-1]).nonzero().numel() / non_feat.numel())

    return FtEncoder(bins, prob1, prob2)

def get_feat_encoders(indices, labels, type_name):
    class_1_mask = labels == 1
    x_data1 = X_DATA[indices[class_1_mask]]
    x_data2 = X_DATA[indices[~class_1_mask]]

    feat_encoders = {}
    feat_encoders[Ft.vol_norm] = get_feat_bin_probs(x_data1[:, Ft.vol_norm.value], x_data2[:, Ft.vol_norm.value], 64, (0, 90))

    feat_encoders[Ft.ms] = get_feat_bin_probs(x_data1[:, Ft.ms.value], x_data2[:, Ft.ms.value], 64, (2, 98))
    feat_encoders[Ft.dms] = get_feat_bin_probs(x_data1[:, Ft.dms.value], x_data2[:, Ft.dms.value], 64, (2, 98))

    feat_encoders[Ft.ml] = get_feat_bin_probs(x_data1[:, Ft.ml.value], x_data2[:, Ft.ml.value], 64, (0, 98))
    feat_encoders[Ft.dml] = get_feat_bin_probs(x_data1[:, Ft.dml.value], x_data2[:, Ft.dml.value], 64, (0, 98))
    feat_encoders[Ft.dml2] = get_feat_bin_probs(x_data1[:, Ft.dml2.value], x_data2[:, Ft.dml2.value], 64, (0, 98))

    feat_encoders[Ft.mq] = get_feat_bin_probs(x_data1[:, Ft.mq.value], x_data2[:, Ft.mq.value], 64, (2, 98))
    feat_encoders[Ft.dmq] = get_feat_bin_probs(x_data1[:, Ft.dmq.value], x_data2[:, Ft.dmq.value], 64, (2, 98))
    feat_encoders[Ft.dmq2] = get_feat_bin_probs(x_data1[:, Ft.dmq2.value], x_data2[:, Ft.dmq2.value], 64, (2, 98))

    feat_encoders[Ft.s3_slope_right] = get_feat_bin_probs(x_data1[:, Ft.s3_slope_right.value], x_data2[:, Ft.s3_slope_right.value], 64, (2, 98))
    feat_encoders[Ft.ms3] = get_feat_bin_probs(x_data1[:, Ft.ms3.value], x_data2[:, Ft.ms3.value], 64, (2, 98))
    feat_encoders[Ft.d_ml_ms3] = get_feat_bin_probs(x_data1[:, Ft.d_ml_ms3.value], x_data2[:, Ft.d_ml_ms3.value], 64, (2, 98))
    feat_encoders[Ft.dml_fx_prev] = get_feat_bin_probs(x_data1[:, Ft.dml_fx_prev.value], x_data2[:, Ft.dml_fx_prev.value], 64, (0, 98))
    feat_encoders[Ft.ml_slope_fx_prev] = get_feat_bin_probs(x_data1[:, Ft.ml_slope_fx_prev.value], x_data2[:, Ft.ml_slope_fx_prev.value], 64, (0, 98))

    feat_encoders[Ft.dist2X_ml] = get_feat_bin_probs2(x_data1[:, Ft.dist2X_ml.value], x_data2[:, Ft.dist2X_ml.value], Ft.dist2X_ml, type_name)
    feat_encoders[Ft.cur_range] = get_feat_bin_probs(x_data1[:, Ft.cur_range.value], x_data2[:, Ft.cur_range.value], 64, (0, 98))
    feat_encoders[Ft.avg_range_s3_cur] = get_feat_bin_probs(x_data1[:, Ft.avg_range_s3_cur.value], x_data2[:, Ft.avg_range_s3_cur.value], 64, (0, 98))
    feat_encoders[Ft.dp_0_cur] = get_feat_bin_probs(x_data1[:, Ft.dp_0_cur.value], x_data2[:, Ft.dp_0_cur.value], 64, (0, 98))

    feat_encoders[Ft.dp_s_01] = get_feat_bin_probs(x_data1[:, Ft.dp_s_01.value], x_data2[:, Ft.dp_s_01.value], 64, (1, 98))
    feat_encoders[Ft.dp_s_02] = get_feat_bin_probs(x_data1[:, Ft.dp_s_02.value], x_data2[:, Ft.dp_s_02.value], 64, (1, 99))
    feat_encoders[Ft.dp_s_03] = get_feat_bin_probs(x_data1[:, Ft.dp_s_03.value], x_data2[:, Ft.dp_s_03.value], 64, (1, 99))
    feat_encoders[Ft.dp_s_21] = get_feat_bin_probs(x_data1[:, Ft.dp_s_21.value], x_data2[:, Ft.dp_s_21.value], 64, (1, 99))
    feat_encoders[Ft.dp_s_01_21] = get_feat_bin_probs(x_data1[:, Ft.dp_s_01_21.value], x_data2[:, Ft.dp_s_01_21.value], 64, (1, 99))
    feat_encoders[Ft.dp_s_0_F] = get_feat_bin_probs(x_data1[:, Ft.dp_s_0_F.value], x_data2[:, Ft.dp_s_0_F.value], 64, (1, 98))
    feat_encoders[Ft.dt_s_0_F] = get_feat_bin_probs2(x_data1[:, Ft.dt_s_0_F.value], x_data2[:, Ft.dt_s_0_F.value], Ft.dt_s_0_F, type_name)

    feat_encoders[Ft.dp_l_01] = get_feat_bin_probs(x_data1[:, Ft.dp_l_01.value], x_data2[:, Ft.dp_l_01.value], 64, (2, 98))
    feat_encoders[Ft.dp_l_02] = get_feat_bin_probs(x_data1[:, Ft.dp_l_02.value], x_data2[:, Ft.dp_l_02.value], 64, (2, 98))
    feat_encoders[Ft.dp_l_03] = get_feat_bin_probs(x_data1[:, Ft.dp_l_03.value], x_data2[:, Ft.dp_l_03.value], 64, (1, 99))
    feat_encoders[Ft.dp_l_21] = get_feat_bin_probs(x_data1[:, Ft.dp_l_21.value], x_data2[:, Ft.dp_l_21.value], 64, (1, 99))
    feat_encoders[Ft.dp_l_01_21] = get_feat_bin_probs(x_data1[:, Ft.dp_l_01_21.value], x_data2[:, Ft.dp_l_01_21.value], 64, (1, 99))
    feat_encoders[Ft.dp_l_0_F] = get_feat_bin_probs(x_data1[:, Ft.dp_l_0_F.value], x_data2[:, Ft.dp_l_0_F.value], 64, (0, 99))
    feat_encoders[Ft.dt_l_0_F] = get_feat_bin_probs2(x_data1[:, Ft.dt_l_0_F.value], x_data2[:, Ft.dt_l_0_F.value], Ft.dt_l_0_F, type_name)

    feat_encoders[Ft.dp_q_01] = get_feat_bin_probs(x_data1[:, Ft.dp_q_01.value], x_data2[:, Ft.dp_q_01.value], 64, (1, 98))
    feat_encoders[Ft.dp_q_02] = get_feat_bin_probs(x_data1[:, Ft.dp_q_02.value], x_data2[:, Ft.dp_q_02.value], 64, (2, 98))
    feat_encoders[Ft.dp_q_03] = get_feat_bin_probs(x_data1[:, Ft.dp_q_03.value], x_data2[:, Ft.dp_q_03.value], 64, (1, 99))
    feat_encoders[Ft.dp_q_21] = get_feat_bin_probs(x_data1[:, Ft.dp_q_21.value], x_data2[:, Ft.dp_q_21.value], 64, (1, 99))
    feat_encoders[Ft.dp_q_01_21] = get_feat_bin_probs(x_data1[:, Ft.dp_q_01_21.value], x_data2[:, Ft.dp_q_01_21.value], 64, (1, 99))
    feat_encoders[Ft.dp_q_0_F] = get_feat_bin_probs(x_data1[:, Ft.dp_q_0_F.value], x_data2[:, Ft.dp_q_0_F.value], 64, (0, 99))
    feat_encoders[Ft.dt_q_0_F] = get_feat_bin_probs2(x_data1[:, Ft.dt_q_0_F.value], x_data2[:, Ft.dt_q_0_F.value], Ft.dt_q_0_F, type_name)

    x1_has_dt0 = x_data1[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
    x2_has_dt0 = x_data2[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
    feat_encoders[Ft.M2_dt0] = get_feat_bin_probs2(x_data1[x1_has_dt0, Ft.M2_dt0.value], x_data2[x2_has_dt0, Ft.M2_dt0.value], Ft.M2_dt0, type_name)
    feat_encoders[Ft.M2_dp0] = get_feat_bin_probs(x_data1[x1_has_dt0, Ft.M2_dp0.value], x_data2[x2_has_dt0, Ft.M2_dp0.value], 64, (2, 98))

    return feat_encoders

class EvidenceEncoder:
    def __init__(self, train_indices, labels, type_name, task_name):
        num_pos = (labels == 1).nonzero().numel()
        self.all_pos = num_pos == labels.numel()
        self.all_neg = num_pos == 0

        if not self.all_pos and not self.all_neg:
            self.feat_encoders = get_feat_encoders(train_indices, labels, type_name)

        self.type_name = type_name
        self.task_name = task_name

    def transform(self, indices, mode_name):
        x_data = X_DATA[indices]
        feat_list = METADATA[self.type_name][self.task_name]["feat_list"]
        feat_num = len(feat_list)

        if mode_name == "woe":
            if self.all_pos:
                x = torch.full((x_data.shape[0], feat_num), 4, dtype=torch.float32, device=device)
            elif self.all_neg:
                x = torch.full((x_data.shape[0], feat_num), -4, dtype=torch.float32, device=device)
            else:
                x = torch.zeros((x_data.shape[0], feat_num), dtype=torch.float32, device=device)
                for i in range(feat_num):
                    p = feat_list[i]
                    if p == Ft.M2_dt0 or p == Ft.M2_dp0:
                        has_dt0 = x_data[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
                        x[has_dt0, i] = self.feat_encoders[p].transform_woe(x_data[has_dt0, p.value])
                        x[~has_dt0, i] = 0.0
                    else:
                        x[:, i] = self.feat_encoders[p].transform_woe(x_data[:, p.value])
        elif mode_name == "cse":
            if self.all_pos:
                x = torch.full((x_data.shape[0], feat_num), 1, dtype=torch.float32, device=device)
            elif self.all_neg:
                x = torch.full((x_data.shape[0], feat_num), -1, dtype=torch.float32, device=device)
            else:
                x = torch.zeros((x_data.shape[0], feat_num), dtype=torch.float32, device=device)
                for i in range(feat_num):
                    p = feat_list[i]
                    if p == Ft.M2_dt0 or p == Ft.M2_dp0:
                        has_dt0 = x_data[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
                        x[has_dt0, i] = self.feat_encoders[p].transform_cse(x_data[has_dt0, p.value])
                        x[~has_dt0, i] = 0.0
                    else:
                        x[:, i] = self.feat_encoders[p].transform_cse(x_data[:, p.value])

        return x

    def dump_cpu(self):
        obj = copy.copy(self)

        if hasattr(self, "feat_encoders"):
            if isinstance(self.feat_encoders, dict):
                obj.feat_encoders = {
                    k: v.dump_cpu() if hasattr(v, "dump_cpu") else v
                    for k, v in self.feat_encoders.items()
                }
            elif isinstance(self.feat_encoders, list):
                obj.feat_encoders = [
                    v.dump_cpu() if hasattr(v, "dump_cpu") else v
                    for v in self.feat_encoders
                ]
            else:
                obj.feat_encoders = (
                    self.feat_encoders.dump_cpu()
                    if hasattr(self.feat_encoders, "dump_cpu")
                    else self.feat_encoders
                )

        return obj

class EvidenceEncoderOrg:
    def __init__(self, evd_new):
        self.feat_encoders = evd_new.feat_encoders

        self.type_name = evd_new.type_name
        self.task_name = evd_new.task_name

    def transform(self, indices, mode_name):
        x_data = X_DATA[indices]
        feat_list = METADATA[self.type_name][self.task_name]["feat_list"]
        feat_num = len(feat_list)

        if mode_name == "woe":
            x = torch.zeros((x_data.shape[0], feat_num), dtype=torch.float32, device=device)
            for i in range(feat_num):
                p = feat_list[i]
                if p == Ft.M2_dt0 or p == Ft.M2_dp0:
                    has_dt0 = x_data[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
                    x[has_dt0, i] = self.feat_encoders[p].transform_woe(x_data[has_dt0, p.value])
                    x[~has_dt0, i] = 0.0
                else:
                    x[:, i] = self.feat_encoders[p].transform_woe(x_data[:, p.value])
        elif mode_name == "cse":
            x = torch.zeros((x_data.shape[0], feat_num), dtype=torch.float32, device=device)
            for i in range(feat_num):
                p = feat_list[i]
                if p == Ft.M2_dt0 or p == Ft.M2_dp0:
                    has_dt0 = x_data[:, Ft.M2_dt0.value] != MAX_LOOKUP_LEN + 1
                    x[has_dt0, i] = self.feat_encoders[p].transform_cse(x_data[has_dt0, p.value])
                    x[~has_dt0, i] = 0.0
                else:
                    x[:, i] = self.feat_encoders[p].transform_cse(x_data[:, p.value])

        return x

class SingleDataset(Dataset):
    def __init__(self, id_labels, evidence_encoder, mode_name):
        self.ids = id_labels[:, 0]  # ids of fx+1
        self.labels = id_labels[:, 1].float()
        self.x = evidence_encoder.transform(self.ids, mode_name)

    def __len__(self):
        return self.ids.numel()

    def __getitem__(self, i):
        return self.x[i], self.labels[i]

def collate_fn_single(batch):
    x, labels = zip(*batch)
    x = torch.stack(x, dim=0)
    labels = torch.stack(labels, dim=0)
    return x, labels

def create_dataloader_single(id_labels, evidence_encoder, mode_name, batch_size, shuffle=False):
    dataset = SingleDataset(id_labels, evidence_encoder, mode_name)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn_single, num_workers=0, pin_memory=False)

class PairDataset(Dataset):
    def __init__(self, id_labels, encoder_prev, encoder_prev_self, encoder_curr, mode_name):
        prev_ids = id_labels[:, 0]
        self.prev_labels = id_labels[:, 1].float()
        curr_ids = id_labels[:, 2]
        self.curr_labels = id_labels[:, 3].float()
        self.prev_known = id_labels[:, 4].float()
        self.x_prev = encoder_prev.transform(prev_ids, mode_name)
        self.x_prev_self = encoder_prev_self.transform(prev_ids, mode_name)
        self.x_curr = encoder_curr.transform(curr_ids, mode_name)

    def __len__(self):
        return self.curr_labels.numel()

    def __getitem__(self, i):
        return self.x_prev[i], self.x_prev_self[i], self.x_curr[i], self.prev_known[i], self.prev_labels[i], self.curr_labels[i]

def collate_fn_pair(batch):
    x_prev, x_prev_self, x_curr, prev_known, prev_labels, curr_labels = zip(*batch)
    x_prev = torch.stack(x_prev, dim=0)
    x_prev_self = torch.stack(x_prev_self, dim=0)
    x_curr = torch.stack(x_curr, dim=0)
    prev_known = torch.stack(prev_known, dim=0)
    prev_labels = torch.stack(prev_labels, dim=0)
    curr_labels = torch.stack(curr_labels, dim=0)
    return x_prev, x_prev_self, x_curr, prev_known, prev_labels, curr_labels

def create_dataloader_pair(id_labels, encoder_prev, encoder_prev_self, encoder_curr, mode_name, batch_size, shuffle=False):
    dataset = PairDataset(id_labels, encoder_prev, encoder_prev_self, encoder_curr, mode_name)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn_pair, num_workers=0, pin_memory=False)

def compute_brier_score(y_true, prob):
    y_true = np.asarray(y_true).astype(float)
    prob = np.asarray(prob).astype(float)
    return float(np.mean((prob - y_true) ** 2))

def compute_ece_10(y_true, prob, n_bins=10):
    y_true = np.asarray(y_true).astype(float)
    prob = np.asarray(prob).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(prob, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    ece = 0.0
    n = len(y_true)

    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        acc = y_true[mask].mean()
        conf = prob[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)

    return float(ece)

def get_pr_rc_from_cm(cm):
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall

def find_best_f1(y_true, probs):

    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best_idx = np.nanargmax(f1)
    best_f1 = float(f1[best_idx])
    if best_idx < len(thresholds):
        best_thr = float(thresholds[best_idx])
    else:
        best_thr = 0.5

    best_cm = confusion_matrix(y_true, (probs > best_thr).astype(np.int64), labels=[0, 1])
    best_precision, best_recall = get_pr_rc_from_cm(best_cm)

    return best_f1, best_thr, best_precision, best_recall, best_cm

def compute_binary_metrics(y_val, val_prob):
    roc_auc = float(roc_auc_score(y_val, val_prob))
    pr_auc = float(average_precision_score(y_val, val_prob))
    brier = float(compute_brier_score(y_val, val_prob))
    ece_10 = float(compute_ece_10(y_val, val_prob, n_bins=10))
    ll = float(log_loss(y_val, val_prob, labels=[0, 1]))
    best_f1, best_thr, best_precision, best_recall, best_cm = find_best_f1(y_val, val_prob)

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "ece_10": ece_10,
        "log_loss": ll,
        "best_f1": best_f1,
        "best_f1_threshold": best_thr,
        "best_f1_cm": best_cm,
        "best_f1_precision": best_precision,
        "best_f1_recall": best_recall,
    }

def summarize_metric_dicts(metric_dicts):
    keys = metric_dicts[0].keys()
    out = {}
    for k in keys:
        vals = [d[k] for d in metric_dicts]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=0))
    return out

def evaluate_feature_subset_foldsafe(
    type_name,
    task_name,
    selected_features,
    mode="cse",
    seed=42,
):
    id_labels = METADATA[type_name][task_name]["id_labels"]
    # ids = METADATA[type_name][task_name]["id_labels"][:, 0]
    # y = METADATA[type_name][task_name]["id_labels"][:, 1]
    feat_list = METADATA[type_name][task_name]["feat_list"]

    if selected_features is None:
        selected_idx = range(len(feat_list))
    else:
        selected_set = set(selected_features)
        selected_idx = [i for i, f in enumerate(feat_list) if f in selected_set]
    selected_feature_names_in_order = [feat_list[i].name for i in selected_idx]
    if len(selected_idx) == 0:
        raise ValueError("No selected features matched feat_list.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    fold_metrics = []
    fold_artifacts = []

    for fold_i, (tr_idx, va_idx) in enumerate(cv.split(id_labels[:, 0].detach().cpu().numpy(), id_labels[:, 1].detach().cpu().numpy())):
        train_ids_y = id_labels[tr_idx]
        val_ids_t = id_labels[va_idx]

        evd_encoder = EvidenceEncoder(train_ids_y[:, 0], train_ids_y[:, 1], type_name, task_name)
        train_loader = create_dataloader_single(train_ids_y, evd_encoder, mode, 4096, shuffle=True)
        val_loader = create_dataloader_single(val_ids_t, evd_encoder, mode, 4096, shuffle=False)

        x_train = np.asarray(train_loader.dataset.x.detach().cpu().numpy(), dtype=float)
        y_train = np.asarray(train_loader.dataset.labels.detach().cpu().numpy()).astype(int)

        x_val = np.asarray(val_loader.dataset.x.detach().cpu().numpy(), dtype=float)
        y_val = np.asarray(val_loader.dataset.labels.detach().cpu().numpy()).astype(int)

        x_train_sel = x_train[:, selected_idx]
        x_val_sel = x_val[:, selected_idx]

        model = LogisticRegression(
            max_iter=100,
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
        )

        model.fit(x_train_sel, y_train)
        val_prob = model.predict_proba(x_val_sel)[:, 1]
        metrics = compute_binary_metrics(y_val, val_prob)
        fold_metrics.append(metrics)

        fold_artifacts.append({
            "fold": fold_i,
            "model": model,
            "evd_encoder": evd_encoder,
            "selected_features": selected_feature_names_in_order,
            "selected_idx": selected_idx,
            "coef": model.coef_.copy(),
            "intercept": model.intercept_.copy(),
            "metrics": metrics,
        })

    summary = summarize_metric_dicts(fold_metrics)
    summary["n_features"] = len(selected_idx)
    summary["selected_features"] = selected_feature_names_in_order

    return {
        "summary": summary,
        "fold_metrics": fold_metrics,
        "fold_artifacts": fold_artifacts,
    }

def evaluate_feature_subset_on_test(
    type_name,
    task_name,
    train_days,
    selected_features,
    mode="cse",
    seed=42,
):
    if train_days is None:
        train_start = START_KID
    else:
        train_start = END_KID - (train_days) * 1440
    all_labeled_ids = METADATA[type_name][task_name]["id_labels"]
    train_labeled_ids = all_labeled_ids[all_labeled_ids[:, 0] >= train_start]
    test_labeled_ids = METADATA[type_name][task_name]["test_id_labels"]

    feat_list = METADATA[type_name][task_name]["feat_list"]

    if selected_features is None:
        selected_idx = range(len(feat_list))
    else:
        selected_set = set(selected_features)
        selected_idx = [i for i, f in enumerate(feat_list) if f in selected_set]
    selected_feature_names_in_order = [feat_list[i].name for i in selected_idx]
    if len(selected_idx) == 0:
        raise ValueError("No selected features matched feat_list.")

    evd_encoder = EvidenceEncoder(train_labeled_ids[:, 0], train_labeled_ids[:, 1], type_name, task_name)
    train_loader = create_dataloader_single(train_labeled_ids, evd_encoder, mode, 4096, shuffle=True)
    val_loader = create_dataloader_single(test_labeled_ids, evd_encoder, mode, 4096, shuffle=False)

    x_train = np.asarray(train_loader.dataset.x.detach().cpu().numpy(), dtype=float)
    y_train = np.asarray(train_loader.dataset.labels.detach().cpu().numpy()).astype(int)

    x_val = np.asarray(val_loader.dataset.x.detach().cpu().numpy(), dtype=float)
    y_val = np.asarray(val_loader.dataset.labels.detach().cpu().numpy()).astype(int)

    x_train_sel = x_train[:, selected_idx]
    x_val_sel = x_val[:, selected_idx]

    model = LogisticRegression(
        max_iter=100,
        C=1.0,
        solver="lbfgs",
        class_weight="balanced",
    )

    model.fit(x_train_sel, y_train)
    val_prob = model.predict_proba(x_val_sel)[:, 1]
    metrics = compute_binary_metrics(y_val, val_prob)

    artifacts = {
        "model": model,
        "evd_encoder": evd_encoder,
        "selected_features": selected_feature_names_in_order,
        "n_features": len(selected_idx),
        "selected_idx": selected_idx,
        "coef": model.coef_.copy(),
        "intercept": model.intercept_.copy(),
    }

    return {
        "metrics": metrics,
        "artifacts": artifacts,
    }

def compute_basic_dependence(X, feat_list):
    X = np.asarray(X.detach().cpu().numpy())
    n_features = X.shape[1]
    feature_names = [ft.name for ft in feat_list]

    pearson = pd.DataFrame(X, columns=feature_names).corr(method="pearson")
    spearman = pd.DataFrame(
        spearmanr(X).correlation[:n_features, :n_features],
        index=feature_names,
        columns=feature_names,
    )

    upper = np.triu_indices(n_features, k=1)
    avg_abs_pearson = float(np.mean(np.abs(pearson.values[upper])))
    avg_abs_spearman = float(np.mean(np.abs(spearman.values[upper])))

    return {
        "pearson": pearson,
        "spearman": spearman,
        "avg_abs_pearson": avg_abs_pearson,
        "avg_abs_spearman": avg_abs_spearman,
    }

def compute_vif_table(X, feat_list, ridge_alpha=1.0):
    X = np.asarray(X.detach().cpu().numpy(), dtype=float)
    n, p = X.shape
    feature_names = [ft.name for ft in feat_list]

    rows = []
    for j in range(p):
        y_j = X[:, j]
        X_other = np.delete(X, j, axis=1)

        model = Ridge(alpha=ridge_alpha)
        model.fit(X_other, y_j)
        r2 = model.score(X_other, y_j)
        vif = np.inf if r2 >= 0.999999 else 1.0 / max(1.0 - r2, 1e-12)

        rows.append({
            "feature": feature_names[j],
            "predictable_r2": float(r2),
            "vif_like": float(vif),
        })

    return pd.DataFrame(rows).sort_values(
        ["predictable_r2", "vif_like"], ascending=False
    ).reset_index(drop=True)

def compute_feature_reconstructability(X, feat_list, cv_splits=5, ridge_alpha=1.0, seed=42):
    X = np.asarray(X.detach().cpu().numpy(), dtype=float)
    n, p = X.shape
    feature_names = [ft.name for ft in feat_list]

    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    rows = []

    for j in range(p):
        y_j = X[:, j]
        X_other = np.delete(X, j, axis=1)

        preds = np.zeros_like(y_j, dtype=float)
        for tr, va in kf.split(X_other):
            model = Ridge(alpha=ridge_alpha)
            model.fit(X_other[tr], y_j[tr])
            preds[va] = model.predict(X_other[va])

        ss_res = np.sum((y_j - preds) ** 2)
        ss_tot = np.sum((y_j - np.mean(y_j)) ** 2)
        r2_oof = 1.0 - ss_res / max(ss_tot, 1e-12)

        rows.append({
            "feature": feature_names[j],
            "reconstruct_oof_r2": float(r2_oof),
        })

    return pd.DataFrame(rows).sort_values(
        "reconstruct_oof_r2", ascending=False
    ).reset_index(drop=True)

def compute_univariate_target_table(X, y, feat_list, seed=42):
    X = np.asarray(X.detach().cpu().numpy(), dtype=float)
    y = np.asarray(y.detach().cpu().numpy()).astype(int)
    n, p = X.shape
    feature_names = [ft.name for ft in feat_list]

    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    mi = mutual_info_classif(X, y, random_state=seed)

    rows = []
    for j in range(p):
        xj = X[:, [j]]

        model = LogisticRegression(max_iter=1000)
        prob = cross_val_predict(model, xj, y, cv=cv, method="predict_proba")[:, 1]

        rows.append({
            "feature": feature_names[j],
            "roc_auc": float(roc_auc_score(y, prob)),
            "pr_auc": float(average_precision_score(y, prob)),
            "log_loss": float(log_loss(y, prob, labels=[0, 1])),
            "mutual_info": float(mi[j]),
        })

    return pd.DataFrame(rows).sort_values(
        ["pr_auc", "roc_auc"], ascending=False
    ).reset_index(drop=True)

def compute_pairwise_redundancy_table(X, feat_list):
    X = np.asarray(X.detach().cpu().numpy(), dtype=float)
    feature_names = [ft.name for ft in feat_list]
    p = X.shape[1]

    df = pd.DataFrame(X, columns=feature_names)
    pearson = df.corr(method="pearson")
    spearman = pd.DataFrame(
        spearmanr(X).correlation[:p, :p],
        index=feature_names,
        columns=feature_names,
    )

    rows = []
    for i in range(p):
        for j in range(i + 1, p):
            rows.append({
                "feat_a": feature_names[i],
                "feat_b": feature_names[j],
                "abs_pearson": float(abs(pearson.iloc[i, j])),
                "abs_spearman": float(abs(spearman.iloc[i, j])),
                "max_abs_corr": float(max(abs(pearson.iloc[i, j]), abs(spearman.iloc[i, j]))),
            })

    return pd.DataFrame(rows).sort_values(
        ["max_abs_corr", "abs_spearman", "abs_pearson"], ascending=False
    ).reset_index(drop=True)

def build_redundancy_groups(X, feat_list, corr_threshold=0.8):
    X = np.asarray(X.detach().cpu().numpy(), dtype=float)
    feature_names = [ft.name for ft in feat_list]
    p = X.shape[1]

    df = pd.DataFrame(X, columns=feature_names)
    pearson = df.corr(method="pearson")
    spearman = pd.DataFrame(
        spearmanr(X).correlation[:p, :p],
        index=feature_names,
        columns=feature_names,
    )

    adj = {name: set() for name in feature_names}
    for i in range(p):
        for j in range(i + 1, p):
            dep = max(abs(pearson.iloc[i, j]), abs(spearman.iloc[i, j]))
            if dep >= corr_threshold:
                a, b = feature_names[i], feature_names[j]
                adj[a].add(b)
                adj[b].add(a)

    visited = set()
    groups = []

    for f in feature_names:
        if f in visited:
            continue
        stack = [f]
        comp = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - visited)
        groups.append(sorted(comp))

    groups = sorted(groups, key=lambda g: (-len(g), g))
    return groups

def compute_feature_selection_score(
    X,
    y,
    feat_list,
    seed=42,
    ridge_alpha=1.0,
    cv_splits=5,
    w_target=1.0,
    w_redundancy=0.7,
):
    uni = compute_univariate_target_table(X, y, feat_list, seed=seed)
    recon = compute_feature_reconstructability(
        X, feat_list, cv_splits=cv_splits, ridge_alpha=ridge_alpha, seed=seed
    )
    vif = compute_vif_table(X, feat_list, ridge_alpha=ridge_alpha)

    out = (
        uni.merge(recon, on="feature", how="left")
           .merge(vif, on="feature", how="left")
    )

    # Normalize into [0,1]
    scaler = MinMaxScaler()

    out["target_score"] = scaler.fit_transform(
        out[["pr_auc"]]
    ).ravel()

    out["redundancy_score"] = scaler.fit_transform(
        out[["reconstruct_oof_r2"]]
    ).ravel()

    out["selection_score"] = (
        w_target * out["target_score"] - w_redundancy * out["redundancy_score"]
    )

    return out.sort_values("selection_score", ascending=False).reset_index(drop=True)

def select_group_representatives(
    X,
    y,
    feat_list,
    corr_threshold=0.8,
    seed=42,
    ridge_alpha=1.0,
    cv_splits=5,
    group_keep_rule="top1",
):
    groups = build_redundancy_groups(X, feat_list, corr_threshold=corr_threshold)
    scores = compute_feature_selection_score(
        X, y, feat_list,
        seed=seed,
        ridge_alpha=ridge_alpha,
        cv_splits=cv_splits,
    )

    score_map = scores.set_index("feature")["selection_score"].to_dict()
    detail_map = scores.set_index("feature").to_dict(orient="index")

    selected = []
    rows = []

    for g in groups:
        ranked = sorted(g, key=lambda f: score_map[f], reverse=True)

        if group_keep_rule == "top1":
            keep = ranked[:1]
        elif group_keep_rule == "top2_if_large":
            keep = ranked[:2] if len(g) >= 4 else ranked[:1]
        else:
            raise ValueError(f"Unknown group_keep_rule={group_keep_rule}")

        selected.extend(keep)

        for rank, f in enumerate(ranked, start=1):
            rows.append({
                "group": str(g),
                "group_size": len(g),
                "feature": f,
                "within_group_rank": rank,
                "keep": f in keep,
                **detail_map[f],
            })

    summary = pd.DataFrame(rows).sort_values(
        ["group_size", "group", "within_group_rank"],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    return selected, summary

def greedy_mrmr_subset(
    X,
    y,
    feat_list,
    k=16,
    seed=42,
    relevance_col="mutual_info",
    redundancy_method="spearman",
):
    X_np = np.asarray(X.detach().cpu().numpy(), dtype=float)
    feature_names = [ft.name for ft in feat_list]
    p = X_np.shape[1]

    uni = compute_univariate_target_table(X, y, feat_list, seed=seed)
    relevance = uni.set_index("feature")[relevance_col].to_dict()

    df = pd.DataFrame(X_np, columns=feature_names)
    corr = df.corr(method="pearson") if redundancy_method == "pearson" else pd.DataFrame(
        spearmanr(X_np).correlation[:p, :p],
        index=feature_names,
        columns=feature_names,
    )

    selected = []
    remaining = set(feature_names)

    # first pick: best relevance
    first = max(remaining, key=lambda f: relevance[f])
    selected.append(first)
    remaining.remove(first)

    while len(selected) < min(k, len(feature_names)) and remaining:
        best_f = None
        best_score = -np.inf

        for f in remaining:
            redundancy = np.mean([abs(corr.loc[f, s]) for s in selected]) if selected else 0.0
            score = relevance[f] - redundancy
            if score > best_score:
                best_score = score
                best_f = f

        selected.append(best_f)
        remaining.remove(best_f)

    rows = []
    for f in feature_names:
        redundancy_to_selected = (
            np.mean([abs(corr.loc[f, s]) for s in selected if s != f])
            if any(s != f for s in selected)
            else 0.0
        )
        rows.append({
            "feature": f,
            "selected": f in selected,
            "relevance": float(relevance[f]),
            "avg_abs_redundancy_to_selected": float(redundancy_to_selected),
            "mrmr_like_score": float(relevance[f] - redundancy_to_selected),
        })

    report = pd.DataFrame(rows).sort_values(
        ["selected", "mrmr_like_score"], ascending=[False, False]
    ).reset_index(drop=True)

    return selected, report

def iterative_vif_pruning(
    X,
    y,
    feat_list,
    vif_threshold=5.0,
    ridge_alpha=1.0,
    seed=42,
    protect_top_target_features=True,
):
    current_feat_list = list(feat_list)

    history = []

    while True:
        vif_df = compute_vif_table(X[:, :], current_feat_list, ridge_alpha=ridge_alpha)
        uni_df = compute_univariate_target_table(X[:, :], y, current_feat_list, seed=seed)

        merged = vif_df.merge(
            uni_df[["feature", "pr_auc", "roc_auc", "mutual_info"]],
            on="feature",
            how="left",
        )

        worst = merged.iloc[0]  # because sorted descending in vif table
        max_vif = worst["vif_like"]

        if max_vif <= vif_threshold or len(current_feat_list) <= 1:
            break

        if protect_top_target_features:
            # among high-VIF features, remove the weakest target-related one
            high_vif = merged[merged["vif_like"] > vif_threshold].copy()
            to_drop = high_vif.sort_values(
                ["pr_auc", "roc_auc", "mutual_info"],
                ascending=[True, True, True]
            ).iloc[0]["feature"]
        else:
            to_drop = worst["feature"]

        history.append({
            "dropped_feature": to_drop,
            "vif_like": float(merged.loc[merged["feature"] == to_drop, "vif_like"].iloc[0]),
        })

        current_feat_list = [ft for ft in current_feat_list if ft.name != to_drop]

        # rebuild X in same feature order
        keep_idx = [i for i, ft in enumerate(feat_list) if ft.name in {f.name for f in current_feat_list}]
        X = X[:, keep_idx]
        feat_list = [feat_list[i] for i in keep_idx]

    final_vif = compute_vif_table(X, current_feat_list, ridge_alpha=ridge_alpha)
    history_df = pd.DataFrame(history)

    return current_feat_list, final_vif, history_df

def get_dependences(X, y, feat_list, seed=42):
    dep = compute_basic_dependence(X, feat_list)
    vif_df = compute_vif_table(X, feat_list)
    recon_df = compute_feature_reconstructability(X, feat_list, seed=seed)
    uni_df = compute_univariate_target_table(X, y, feat_list, seed=seed)

    return dep, vif_df, recon_df, uni_df

def summarize_dependence(X, y, feat_list, seed=42):
    dep, vif_df, recon_df, uni_df = get_dependences(X, y, feat_list, seed)

    summary = {
        "avg_abs_pearson": dep["avg_abs_pearson"],
        "avg_abs_spearman": dep["avg_abs_spearman"],
        "median_vif_like": float(vif_df["vif_like"].median()),
        "median_reconstruct_oof_r2": float(recon_df["reconstruct_oof_r2"].median()),
        "median_univariate_pr_auc": float(uni_df["pr_auc"].median()),
        "median_univariate_roc_auc": float(uni_df["roc_auc"].median()),
    }

    return {
        "summary": summary,
        "pearson": dep["pearson"],
        "spearman": dep["spearman"],
        "vif_table": vif_df,
        "reconstructability_table": recon_df,
        "univariate_target_table": uni_df,
    }

def get_feat_x_y_for(type_name, task_name):
    ids = METADATA[type_name][task_name]["id_labels"][:, 0]
    y = METADATA[type_name][task_name]["id_labels"][:, 1]
    feat_list = METADATA[type_name][task_name]["feat_list"]

    encoder = EvidenceEncoder(ids, y, type_name, task_name)
    x_cse = encoder.transform(ids, "cse")

    return x_cse, y, feat_list

class UnifiedEvidenceInteractionModel(nn.Module):
    """
    Unified tabular evidence model with:

    1. confidence gate for CSE
    2. correlation-based redundancy prior gate
    3. reconstructability-based redundancy prior gate
    4. optional per-feature learned correction
    5. optional learnable stage-2 gate bounds

    Contribution:
        m_i = corr_prior_gate_i * recon_prior_gate_i * learned_rd_gate_i
              * feature_scale_i * x_i_eff + feature_bias_i

    Final:
        logit = output_bias + sum_i m_i + 0.5 * sum_ij W_ij m_i m_j
    """
    def __init__(
        self,
        num_features: int,
        mode: str = "cse",
        use_confidence_gate: bool = True,
        confidence_num_bins: int = 50,
        cf_gate_min: float = 0.5,
        cf_gate_max: float = 2.0,
        clip_woe: Optional[float] = 4.0,
        corr_scores: Optional[torch.Tensor] = None,
        reconstructability_scores: Optional[torch.Tensor] = None,
        learn_corr_prior: bool = True,
        corr_init_alpha: float = 1.0,
        corr_init_prior_min: float = 0.7,
        corr_init_prior_max: float = 1.0,
        learn_recon_prior: bool = True,
        recon_init_alpha: float = 1.0,
        recon_init_prior_min: float = 0.7,
        recon_init_prior_max: float = 1.0,
        learn_redundancy_gate: bool = False,
        rd_gate_min: float = 0.9,
        rd_gate_max: float = 1.1,
        learn_rd_gate_bounds: bool = False,
        rd_gate_bound_max_delta: float = 0.25,
    ):
        super().__init__()
        assert mode in ["cse", "woe"]
        assert corr_init_prior_min <= corr_init_prior_max <= 1.0
        assert recon_init_prior_min <= recon_init_prior_max <= 1.0
        assert rd_gate_min <= 1.0 <= rd_gate_max

        self.num_features = num_features
        self.mode = mode
        self.use_confidence_gate = use_confidence_gate and (mode == "cse")
        self.confidence_num_bins = confidence_num_bins
        self.cf_gate_min = cf_gate_min
        self.cf_gate_max = cf_gate_max
        self.clip_woe = clip_woe

        self.learn_corr_prior = learn_corr_prior
        self.learn_recon_prior = learn_recon_prior
        self.learn_redundancy_gate = learn_redundancy_gate
        self.learn_rd_gate_bounds = learn_rd_gate_bounds
        self.rd_gate_bound_max_delta = float(rd_gate_bound_max_delta)

        self.feature_scale = nn.Parameter(torch.ones(num_features))
        self.feature_bias = nn.Parameter(torch.zeros(num_features))
        self.output_bias = nn.Parameter(torch.tensor(0.0))
        self.interaction = nn.Parameter(torch.zeros(num_features, num_features))

        if corr_scores is None:
            corr_scores = torch.zeros(num_features, dtype=torch.float32)
        if reconstructability_scores is None:
            reconstructability_scores = torch.zeros(num_features, dtype=torch.float32)

        self.register_buffer("corr_scores", corr_scores.float())
        self.register_buffer("reconstructability_scores", reconstructability_scores.float())

        # ---------- corr prior params ----------
        self.corr_alpha_raw = nn.Parameter(self._inv_softplus_init(corr_init_alpha))
        self.corr_prior_min_logit = nn.Parameter(self._logit_init(corr_init_prior_min))
        self.corr_prior_delta_logit = nn.Parameter(
            self._delta_logit_init(corr_init_prior_min, corr_init_prior_max)
        )

        if not self.learn_corr_prior:
            self.corr_alpha_raw.requires_grad_(False)
            self.corr_prior_min_logit.requires_grad_(False)
            self.corr_prior_delta_logit.requires_grad_(False)

        # ---------- reconstructability prior params ----------
        self.recon_alpha_raw = nn.Parameter(self._inv_softplus_init(recon_init_alpha))
        self.recon_prior_min_logit = nn.Parameter(self._logit_init(recon_init_prior_min))
        self.recon_prior_delta_logit = nn.Parameter(
            self._delta_logit_init(recon_init_prior_min, recon_init_prior_max)
        )

        if not self.learn_recon_prior:
            self.recon_alpha_raw.requires_grad_(False)
            self.recon_prior_min_logit.requires_grad_(False)
            self.recon_prior_delta_logit.requires_grad_(False)

        # ---------- stage-2 per-feature correction ----------
        if self.learn_redundancy_gate:
            self.redundancy_gate_logits = nn.Parameter(torch.zeros(num_features))

        # ---------- optional learnable stage-2 gate bounds ----------
        init_a_frac = (1.0 - float(rd_gate_min)) / max(self.rd_gate_bound_max_delta, 1e-8)
        init_b_frac = (float(rd_gate_max) - 1.0) / max(self.rd_gate_bound_max_delta, 1e-8)
        init_a_frac = min(max(init_a_frac, 1e-4), 1 - 1e-4)
        init_b_frac = min(max(init_b_frac, 1e-4), 1 - 1e-4)

        self.rd_gate_min_delta_logit = nn.Parameter(
            torch.logit(torch.tensor(init_a_frac)).clone().detach()
        )
        self.rd_gate_max_delta_logit = nn.Parameter(
            torch.logit(torch.tensor(init_b_frac)).clone().detach()
        )

        if not self.learn_rd_gate_bounds:
            self.rd_gate_min_delta_logit.requires_grad_(False)
            self.rd_gate_max_delta_logit.requires_grad_(False)

        if self.use_confidence_gate:
            self.confidence_embed = nn.Embedding(confidence_num_bins, 1)
            centers = torch.linspace(0.0, 1.0, confidence_num_bins)
            init_gate = 1.0 + 0.5 * centers
            init_norm = (init_gate - cf_gate_min) / (cf_gate_max - cf_gate_min)
            init_norm = torch.clamp(init_norm, 1e-4, 1 - 1e-4)
            init_logit = torch.logit(init_norm)
            self.confidence_embed.weight = nn.Parameter(init_logit.unsqueeze(1))

    # ---------- init helpers ----------
    def _inv_softplus_init(self, x: float) -> torch.Tensor:
        x = max(float(x), 1e-6)
        return torch.log(torch.exp(torch.tensor(x)) - 1.0).clone().detach()

    def _logit_init(self, x: float) -> torch.Tensor:
        x = float(x)
        x = min(max(x, 1e-4), 1 - 1e-4)
        return torch.logit(torch.tensor(x)).clone().detach()

    def _delta_logit_init(self, prior_min: float, prior_max: float) -> torch.Tensor:
        if prior_max <= prior_min + 1e-6:
            frac = 1e-4
        else:
            frac = (prior_max - prior_min) / (1.0 - prior_min)
            frac = min(max(frac, 1e-4), 1 - 1e-4)
        return torch.logit(torch.tensor(frac)).clone().detach()

    # ---------- confidence gate ----------
    def discretize_confidence(self, x: torch.Tensor) -> torch.Tensor:
        strength = torch.abs(x)
        strength = torch.clamp(strength, 0.0, 1.0)
        idx = (strength * (self.confidence_num_bins - 1)).long()
        idx = torch.clamp(idx, 0, self.confidence_num_bins - 1)
        return idx

    def get_confidence_gate(self, x: torch.Tensor) -> torch.Tensor:
        idx = self.discretize_confidence(x)
        raw = self.confidence_embed(idx).squeeze(-1)
        gate = self.cf_gate_min + (self.cf_gate_max - self.cf_gate_min) * torch.sigmoid(raw)
        return gate

    def preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "woe" and self.clip_woe is not None:
            x = torch.clamp(x, -self.clip_woe, self.clip_woe)
        return x

    # ---------- generic prior mapping ----------
    def _get_prior_alpha(self, raw_param: torch.Tensor) -> torch.Tensor:
        return F.softplus(raw_param)

    def _get_prior_min(self, min_logit: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(min_logit)

    def _get_prior_max(self, min_logit: torch.Tensor, delta_logit: torch.Tensor) -> torch.Tensor:
        prior_min = self._get_prior_min(min_logit)
        delta_frac = torch.sigmoid(delta_logit)
        return prior_min + (1.0 - prior_min) * delta_frac

    def _score_to_gate(
        self,
        scores: torch.Tensor,
        alpha_raw: torch.Tensor,
        prior_min_logit: torch.Tensor,
        prior_delta_logit: torch.Tensor,
    ) -> torch.Tensor:
        alpha = self._get_prior_alpha(alpha_raw)
        prior_min = self._get_prior_min(prior_min_logit)
        prior_max = self._get_prior_max(prior_min_logit, prior_delta_logit)
        return prior_min + (prior_max - prior_min) * torch.exp(-alpha * scores)

    # ---------- corr prior ----------
    def get_corr_alpha(self) -> torch.Tensor:
        return self._get_prior_alpha(self.corr_alpha_raw)

    def get_corr_prior_min(self) -> torch.Tensor:
        return self._get_prior_min(self.corr_prior_min_logit)

    def get_corr_prior_max(self) -> torch.Tensor:
        return self._get_prior_max(self.corr_prior_min_logit, self.corr_prior_delta_logit)

    def get_corr_prior_gate(self) -> torch.Tensor:
        return self._score_to_gate(
            self.corr_scores,
            self.corr_alpha_raw,
            self.corr_prior_min_logit,
            self.corr_prior_delta_logit,
        )

    # ---------- recon prior ----------
    def get_recon_alpha(self) -> torch.Tensor:
        return self._get_prior_alpha(self.recon_alpha_raw)

    def get_recon_prior_min(self) -> torch.Tensor:
        return self._get_prior_min(self.recon_prior_min_logit)

    def get_recon_prior_max(self) -> torch.Tensor:
        return self._get_prior_max(self.recon_prior_min_logit, self.recon_prior_delta_logit)

    def get_recon_prior_gate(self) -> torch.Tensor:
        return self._score_to_gate(
            self.reconstructability_scores,
            self.recon_alpha_raw,
            self.recon_prior_min_logit,
            self.recon_prior_delta_logit,
        )

    # ---------- combined prior ----------
    def get_prior_redundancy_gate(self) -> torch.Tensor:
        return self.get_corr_prior_gate() * self.get_recon_prior_gate()

    # ---------- optional learnable stage-2 gate bounds ----------
    def get_rd_gate_min(self) -> torch.Tensor:
        a = self.rd_gate_bound_max_delta * torch.sigmoid(self.rd_gate_min_delta_logit)
        return 1.0 - a

    def get_rd_gate_max(self) -> torch.Tensor:
        b = self.rd_gate_bound_max_delta * torch.sigmoid(self.rd_gate_max_delta_logit)
        return 1.0 + b

    # ---------- stage-2 per-feature correction ----------
    def get_learned_redundancy_gate(self) -> torch.Tensor:
        if not self.learn_redundancy_gate:
            return torch.ones(
                self.num_features,
                device=self.feature_scale.device,
                dtype=self.feature_scale.dtype,
            )

        rd_gate_min = self.get_rd_gate_min()
        rd_gate_max = self.get_rd_gate_max()
        return rd_gate_min + (rd_gate_max - rd_gate_min) * torch.sigmoid(self.redundancy_gate_logits)

    def get_effective_redundancy_gate(self) -> torch.Tensor:
        return self.get_prior_redundancy_gate() * self.get_learned_redundancy_gate()

    # ---------- main forward ----------
    def get_feature_contributions(self, x: torch.Tensor) -> torch.Tensor:
        x = self.preprocess_input(x)

        if self.use_confidence_gate:
            x_eff = x * self.get_confidence_gate(x)
        else:
            x_eff = x

        x_eff = x_eff * self.get_effective_redundancy_gate().unsqueeze(0)
        contrib = x_eff * self.feature_scale.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        return contrib

    def get_interaction_matrix(self) -> torch.Tensor:
        W = 0.5 * (self.interaction + self.interaction.t())
        W = W - torch.diag(torch.diag(W))
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        contrib = self.get_feature_contributions(x)
        main_logit = contrib.sum(dim=-1)

        W = self.get_interaction_matrix()
        interaction_logit = 0.5 * torch.sum((contrib @ W) * contrib, dim=-1)

        logits = self.output_bias + main_logit + interaction_logit
        return logits

    # ---------- losses ----------
    def smoothness_loss(self) -> torch.Tensor:
        if not self.use_confidence_gate:
            return torch.tensor(0.0, device=self.feature_scale.device)
        w = self.confidence_embed.weight.squeeze(-1)
        return ((w[1:] - w[:-1]) ** 2).mean()

    def interaction_l1_loss(self) -> torch.Tensor:
        W = self.get_interaction_matrix()
        return W.abs().mean()

    def feature_l2_loss(self) -> torch.Tensor:
        return (self.feature_scale ** 2).mean()

    def corr_prior_loss(self) -> torch.Tensor:
        alpha = self.get_corr_alpha()
        prior_min = self.get_corr_prior_min()
        prior_max = self.get_corr_prior_max()
        return (alpha - 1.0) ** 2 + (prior_min - 0.7) ** 2 + (prior_max - 1.0) ** 2

    def recon_prior_loss(self) -> torch.Tensor:
        alpha = self.get_recon_alpha()
        prior_min = self.get_recon_prior_min()
        prior_max = self.get_recon_prior_max()
        return (alpha - 1.0) ** 2 + (prior_min - 0.7) ** 2 + (prior_max - 1.0) ** 2

    def rd_gate_bounds_loss(self) -> torch.Tensor:
        if not self.learn_rd_gate_bounds:
            return torch.tensor(0.0, device=self.feature_scale.device)
        rd_gate_min = self.get_rd_gate_min()
        rd_gate_max = self.get_rd_gate_max()
        return (1.0 - rd_gate_min) ** 2 + (rd_gate_max - 1.0) ** 2

    def gate_adjustment_loss(self) -> torch.Tensor:
        if not self.learn_redundancy_gate:
            return torch.tensor(0.0, device=self.feature_scale.device)
        learned_gate = self.get_learned_redundancy_gate()
        return ((learned_gate - 1.0) ** 2).mean()

    def correlation_penalty(self, corr_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        if corr_matrix is None:
            return torch.tensor(0.0, device=self.feature_scale.device)
        W = self.get_interaction_matrix()
        C = corr_matrix.to(W.device)
        C = C - torch.diag(torch.diag(C))
        return (C * W.abs()).mean()

def inspect_model_plot(model, type_name, mode_name, task_name):
    model.eval()
    class0_scores = []
    class1_scores = []
    tp_logits = []
    fp_logits = []
    with torch.no_grad():
        for batch in tqdm(LOADERS[type_name][mode_name][task_name]["test"], desc="Evaluating", ncols=100):
            x, targets, scores = batch
            logits = model(x)
            preds_mask = logits > 0.5
            class0_scores.append(scores[~preds_mask])
            class1_scores.append(scores[preds_mask])
            tp_logits.append(logits[(targets == 1) & preds_mask])
            fp_logits.append(logits[(targets == 0) & preds_mask])

        class0_scores = torch.cat(class0_scores, dim=0)
        class1_scores = torch.cat(class1_scores, dim=0)
        tp_logits = torch.cat(tp_logits, dim=0)
        fp_logits = torch.cat(fp_logits, dim=0)
    print((class1_scores > 0).nonzero().numel() / class1_scores.numel())
    print_statistics_with_plot3(class0_scores, class1_scores, "0", "1", 0.1, (1, 99))
    print_statistics_with_plot3(tp_logits, fp_logits, "tp", "fp")

def inspect_model(model, type_name, mode_name, task_name, target_batch=0):
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(LOADERS[type_name][mode_name][task_name]["train"]):
            if i == target_batch:
                x, targets, scores = batch
                logits = model(x)
                # print(logits.max(), logits.min())
                # print(logits[339])

                # print(torch.quantile(logits, torch.tensor([0.95], device=device)))
                target_mask = (targets == 1)
                target_in_batch = target_mask.nonzero(as_tuple=True)[0]

                preds_mask = (logits > 0.5)
                correct_num_x = (target_mask & preds_mask).nonzero().numel()

                print("--------------------------------------")
                print("total true num:", target_in_batch.numel())
                print("x1: pred num:", preds_mask.nonzero().numel(), "| correct num: ", correct_num_x)
                break

        pred_in = full_indices[i * config.batch_size + preds_mask.nonzero(as_tuple=True)[0]]

        # pred_hold_in_batch = (~preds_mask).nonzero(as_tuple=True)[0]
        # pred_hold_glob = full_indices[i * config.batch_size + pred_hold_in_batch]
        # pred_hold_mask = target_mask[pred_hold_in_batch]
        # pred_in2, correct_num_x2, pred_hold_glob2, pred_hold_mask2 = check_x2(pred_hold_glob, pred_hold_mask)
        # pred_in3, correct_num_x3 = check_x3( pred_hold_glob2, pred_hold_mask2)

        # if pred_in2 is not None:
        #     pred_in = torch.cat((pred_in, pred_in2))
        #     correct_num_x += correct_num_x2
        # if pred_in3 is not None:
        #     pred_in = torch.cat((pred_in, pred_in3))
        #     correct_num_x += correct_num_x3
        # print("-------------------all-------------------")
        # print("all: pred num:", pred_in.nonzero().numel(), "| correct num: ", correct_num_x)

    return pred_in, full_indices[i * config.batch_size + target_in_batch - 1]

def check_nan(tensor, name):
    if torch.isnan(tensor).any():
        print(f"NaN detected in {name}")
        import pdb; pdb.set_trace()

def compute_abs_corr_matrix_torch(X: torch.Tensor):
    C = torch.corrcoef(X.T)
    C = torch.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    C = torch.abs(C)
    C.fill_diagonal_(0.0)
    return C

def compute_mean_abs_corr_scores_torch(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x = x.float()
    x_centered = x - x.mean(dim=0, keepdim=True)
    std = x_centered.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    z = x_centered / std

    n = x.shape[0]
    corr = (z.transpose(0, 1) @ z) / max(n, 1)
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr.fill_diagonal_(0.0)

    scores = corr.abs().mean(dim=1)
    return torch.clamp(scores, 0.0, 1.0)

def compute_linear_reconstructability_scores_torch(
    x: torch.Tensor,
    ridge: float = 1e-3,
    eps: float = 1e-8,
) -> torch.Tensor:
    x = x.float()
    n, f = x.shape

    x_mean = x.mean(dim=0, keepdim=True)
    x_std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    z = (x - x_mean) / x_std

    scores = torch.zeros(f, dtype=z.dtype, device=z.device)
    eye_cache = {}

    for j in range(f):
        mask = torch.ones(f, dtype=torch.bool, device=z.device)
        mask[j] = False

        y = z[:, j:j+1]
        X = z[:, mask]

        p = X.shape[1]
        if p not in eye_cache:
            eye_cache[p] = torch.eye(p, device=z.device, dtype=z.dtype)
        I = eye_cache[p]

        XtX = X.transpose(0, 1) @ X
        Xty = X.transpose(0, 1) @ y

        beta = torch.linalg.solve(XtX + ridge * I, Xty)
        y_hat = X @ beta

        ss_res = torch.sum((y - y_hat) ** 2)
        ss_tot = torch.sum((y - y.mean()) ** 2).clamp_min(eps)
        r2 = 1.0 - ss_res / ss_tot
        r2 = torch.clamp(r2, 0.0, 1.0)

        scores[j] = r2.squeeze()

    return scores

def compute_redundancy_score_parts_torch(
    x: torch.Tensor,
    ridge: float = 1e-3,
    recon_mode: str = "raw",
    eps: float = 1e-8,
):
    """
    recon_mode:
      - "raw":    use raw reconstructability_score
      - "extra":  use max(0, reconstructability_score - corr_score)

    Returns:
      {
        "corr_score": ...,
        "reconstructability_score": ...,
        "recon_used_score": ...,
      }
    """
    assert recon_mode in ["raw", "extra"]

    corr_score = compute_mean_abs_corr_scores_torch(x, eps=eps)
    reconstructability_score = compute_linear_reconstructability_scores_torch(
        x, ridge=ridge, eps=eps
    )

    if recon_mode == "raw":
        recon_used_score = reconstructability_score
    else:
        recon_used_score = torch.clamp(
            reconstructability_score - corr_score,
            min=0.0,
            max=1.0,
        )

    return {
        "corr_score": corr_score,
        "reconstructability_score": reconstructability_score,
        "recon_used_score": recon_used_score,
    }

def inspect_redundancy_score_parts(results, cfg):
    best_fold_results = results["folds"][results["best_fold"]]
    if "final" in best_fold_results:
        parts = best_fold_results["final"]["init_redundancy_score"]
    else:
        parts = best_fold_results["init_redundancy_score"]

    feat_list = METADATA[cfg.type_name][cfg.task_name]["feat_list"]
    feature_names = [ft.name for ft in feat_list]

    df = pd.DataFrame({
        "feature": feature_names,
        "corr_score": parts["corr_score"].detach().cpu().numpy(),
        "reconstructability_score": parts["reconstructability_score"].detach().cpu().numpy(),
        "redundancy_score": parts["redundancy_score"].detach().cpu().numpy(),
    })

    df["score_gap"] = df["reconstructability_score"] - df["corr_score"]
    return df

def inspect_two_prior_gates(results, cfg):
    best_fold_results = results["folds"][results["best_fold"]]
    if "final" in best_fold_results:
        model = best_fold_results["final"]["model"]
    else:
        model = best_fold_results["model"]

    feat_list = METADATA[cfg.type_name][cfg.task_name]["feat_list"]
    feature_names = [ft.name for ft in feat_list]

    corr_scores = model.corr_scores.detach().cpu().float()
    recon_used_scores = model.reconstructability_scores.detach().cpu().float()

    corr_gate = model.get_corr_prior_gate().detach().cpu().float()
    recon_gate = model.get_recon_prior_gate().detach().cpu().float()
    prior_gate = model.get_prior_redundancy_gate().detach().cpu().float()

    learned_gate = model.get_learned_redundancy_gate().detach().cpu().float()
    effective_gate = model.get_effective_redundancy_gate().detach().cpu().float()

    feature_scale = model.feature_scale.detach().cpu().float()
    feature_bias = model.feature_bias.detach().cpu().float()

    recon_score_col = (
        "reconstructability_score" if recon_score_mode == "raw" else "recon_extra_score"
    )

    df = pd.DataFrame({
        "feature": feature_names,
        "corr_score": corr_scores.numpy(),
        recon_score_col: recon_used_scores.numpy(),
        "corr_prior_gate": corr_gate.numpy(),
        "recon_prior_gate": recon_gate.numpy(),
        "combined_prior_gate": prior_gate.numpy(),
        "learned_gate_correction": learned_gate.numpy(),
        "effective_gate": effective_gate.numpy(),
        "feature_scale": feature_scale.numpy(),
        "feature_bias": feature_bias.numpy(),
    })

    df["effective_scale"] = df["effective_gate"] * df["feature_scale"]
    df["abs_effective_scale"] = df["effective_scale"].abs()

    global_params = {
        "corr_alpha": float(model.get_corr_alpha().detach().cpu()),
        "corr_prior_min": float(model.get_corr_prior_min().detach().cpu()),
        "corr_prior_max": float(model.get_corr_prior_max().detach().cpu()),
        "recon_alpha": float(model.get_recon_alpha().detach().cpu()),
        "recon_prior_min": float(model.get_recon_prior_min().detach().cpu()),
        "recon_prior_max": float(model.get_recon_prior_max().detach().cpu()),
        "rd_gate_min": float(model.get_rd_gate_min().detach().cpu()),
        "rd_gate_max": float(model.get_rd_gate_max().detach().cpu()),
        "recon_score_mode": recon_score_mode,
    }

    return df, global_params

def inspect_redundancy_gates(results, cfg):
    best_fold_results = results["folds"][results["best_fold"]]
    if "final" in best_fold_results:
        model = best_fold_results["final"]["model"]
    else:
        model = best_fold_results["model"]

    feat_list = METADATA[cfg.type_name][cfg.task_name]["feat_list"]
    feature_names = [ft.name for ft in feat_list]

    redundancy_scores = model.redundancy_scores.detach().cpu().float()
    prior_gate = model.get_prior_redundancy_gate().detach().cpu().float()
    learned_gate = model.get_learned_redundancy_gate().detach().cpu().float()
    effective_gate = model.get_effective_redundancy_gate().detach().cpu().float()
    feature_scale = model.feature_scale.detach().cpu().float()
    feature_bias = model.feature_bias.detach().cpu().float()

    df = pd.DataFrame({
        "feature": feature_names,
        "redundancy_score": redundancy_scores.numpy(),
        "prior_gate": prior_gate.numpy(),
        "learned_gate_correction": learned_gate.numpy(),
        "effective_gate": effective_gate.numpy(),
        "feature_scale": feature_scale.numpy(),
        "feature_bias": feature_bias.numpy(),
    })

    df["effective_scale"] = df["effective_gate"] * df["feature_scale"]
    df["abs_effective_scale"] = df["effective_scale"].abs()
    df["gate_shift_from_1"] = df["learned_gate_correction"] - 1.0
    df["abs_gate_shift"] = df["gate_shift_from_1"].abs()

    global_params = {
        "rd_alpha": float(model.get_rd_alpha().detach().cpu()),
        "rd_prior_min": float(model.get_rd_prior_min().detach().cpu()),
        "rd_prior_max": float(model.get_rd_prior_max().detach().cpu()),
        "rd_gate_min": float(model.get_rd_gate_min().detach().cpu()),
        "rd_gate_max": float(model.get_rd_gate_max().detach().cpu()),
    }

    return df, global_params

def compare_stage_gates(results_2_stage, cfg):
    best_fold = results_2_stage["best_fold"]
    stage1_model = results_2_stage["folds"][best_fold]["stage1"]["model"]
    stage2_model = results_2_stage["folds"][best_fold]["stage2"]["model"]

    feat_list = METADATA[cfg.type_name][cfg.task_name]["feat_list"]
    feature_names = [ft.name for ft in feat_list]

    s1_scores = stage1_model.redundancy_scores.detach().cpu().float()
    s2_scores = stage2_model.redundancy_scores.detach().cpu().float()

    s1_prior = stage1_model.get_prior_redundancy_gate().detach().cpu().float()
    s2_prior = stage2_model.get_prior_redundancy_gate().detach().cpu().float()

    s1_learned = stage1_model.get_learned_redundancy_gate().detach().cpu().float()
    s2_learned = stage2_model.get_learned_redundancy_gate().detach().cpu().float()

    s1_effective = stage1_model.get_effective_redundancy_gate().detach().cpu().float()
    s2_effective = stage2_model.get_effective_redundancy_gate().detach().cpu().float()

    s1_scale = stage1_model.feature_scale.detach().cpu().float()
    s2_scale = stage2_model.feature_scale.detach().cpu().float()

    s1_bias = stage1_model.feature_bias.detach().cpu().float()
    s2_bias = stage2_model.feature_bias.detach().cpu().float()

    feature_df = pd.DataFrame({
        "feature": feature_names,
        "redundancy_score_s1": s1_scores.numpy(),
        "redundancy_score_s2": s2_scores.numpy(),
        "prior_gate_s1": s1_prior.numpy(),
        "prior_gate_s2": s2_prior.numpy(),
        "learned_gate_s1": s1_learned.numpy(),
        "learned_gate_s2": s2_learned.numpy(),
        "effective_gate_s1": s1_effective.numpy(),
        "effective_gate_s2": s2_effective.numpy(),
        "feature_scale_s1": s1_scale.numpy(),
        "feature_scale_s2": s2_scale.numpy(),
        "feature_bias_s1": s1_bias.numpy(),
        "feature_bias_s2": s2_bias.numpy(),
    })

    feature_df["prior_gate_delta"] = feature_df["prior_gate_s2"] - feature_df["prior_gate_s1"]
    feature_df["learned_gate_delta"] = feature_df["learned_gate_s2"] - feature_df["learned_gate_s1"]
    feature_df["effective_gate_delta"] = feature_df["effective_gate_s2"] - feature_df["effective_gate_s1"]
    feature_df["feature_scale_delta"] = feature_df["feature_scale_s2"] - feature_df["feature_scale_s1"]
    feature_df["feature_bias_delta"] = feature_df["feature_bias_s2"] - feature_df["feature_bias_s1"]

    feature_df["effective_scale_s1"] = (
        feature_df["effective_gate_s1"] * feature_df["feature_scale_s1"]
    )
    feature_df["effective_scale_s2"] = (
        feature_df["effective_gate_s2"] * feature_df["feature_scale_s2"]
    )
    feature_df["effective_scale_delta"] = (
        feature_df["effective_scale_s2"] - feature_df["effective_scale_s1"]
    )

    feature_df["abs_effective_scale_s1"] = feature_df["effective_scale_s1"].abs()
    feature_df["abs_effective_scale_s2"] = feature_df["effective_scale_s2"].abs()
    feature_df["abs_effective_scale_delta"] = feature_df["effective_scale_delta"].abs()

    global_df = pd.DataFrame([{
        "rd_alpha_s1": float(stage1_model.get_rd_alpha().detach().cpu()),
        "rd_alpha_s2": float(stage2_model.get_rd_alpha().detach().cpu()),
        "rd_alpha_delta": float(stage2_model.get_rd_alpha().detach().cpu() - stage1_model.get_rd_alpha().detach().cpu()),
        "rd_prior_min_s1": float(stage1_model.get_rd_prior_min().detach().cpu()),
        "rd_prior_min_s2": float(stage2_model.get_rd_prior_min().detach().cpu()),
        "rd_prior_min_delta": float(stage2_model.get_rd_prior_min().detach().cpu() - stage1_model.get_rd_prior_min().detach().cpu()),
        "rd_prior_max_s1": float(stage1_model.get_rd_prior_max().detach().cpu()),
        "rd_prior_max_s2": float(stage2_model.get_rd_prior_max().detach().cpu()),
        "rd_prior_max_delta": float(stage2_model.get_rd_prior_max().detach().cpu() - stage1_model.get_rd_prior_max().detach().cpu()),
    }])

    return feature_df, global_df

def summarize_cv_results(fold_artifacts):
    summary = {}
    scalar_keys = [
        "pr_auc",
        "roc_auc",
        "brier",
        "ece_10",
        "log_loss",
        "best_f1",
        "best_f1_precision",
        "best_f1_recall",
    ]

    fold_metrics = [fold["results"]["metrics"] for fold in fold_artifacts]
    for key in scalar_keys:
        vals = [m[key] for m in fold_metrics if key in m and np.isfinite(m[key])]
        summary[key + "_mean"] = float(np.mean(vals)) if len(vals) else np.nan
        summary[key + "_std"] = float(np.std(vals)) if len(vals) else np.nan

    return summary

def make_cv_comparison_table(res_list, names):
    assert len(res_list) == len(names)

    keep = ["pr_auc", "roc_auc", "brier", "ece_10", "log_loss", "best_f1", "best_f1_precision", "best_f1_recall"]

    dfs = []
    for i in range(len(res_list)):
        fold_metrics = []
        for fold in res_list[i]["folds"]:
            if "final" in fold:
                fold_metrics.append(fold["final"]["results"]["metrics"])
            else:
                fold_metrics.append(fold["results"]["metrics"])

            df = pd.DataFrame(fold_metrics)[keep].copy()
            df["model"] = names[i]
            dfs.append(df)

    per_fold = pd.concat(dfs, ignore_index=True)
    summary = (
        per_fold
        .groupby("model")
        .agg({
            "pr_auc": ["mean", "std"],
            "roc_auc": ["mean", "std"],
            "brier": ["mean", "std"],
            "ece_10": ["mean", "std"],
            "log_loss": ["mean", "std"],
            "best_f1": ["mean", "std"],
            "best_f1_precision": ["mean", "std"],
            "best_f1_recall": ["mean", "std"],
        })
        .round(6)
    )

    return per_fold, summary

def compute_binary_cm_metrics_from_cm(cm):
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (sensitivity + specificity)

    precision_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    precision_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    macro_precision = 0.5 * (precision_pos + precision_neg)

    recall_pos = sensitivity
    recall_neg = specificity
    macro_recall = 0.5 * (recall_pos + recall_neg)

    f1_pos = (2 * precision_pos * recall_pos / (precision_pos + recall_pos)
              if (precision_pos + recall_pos) > 0 else 0.0)
    f1_neg = (2 * precision_neg * recall_neg / (precision_neg + recall_neg)
              if (precision_neg + recall_neg) > 0 else 0.0)
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
    }

def compute_threshold_metrics(y_true, prob, threshold):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)

    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    cm_metrics = compute_binary_cm_metrics_from_cm(cm)
    mcc = matthews_corrcoef(y_true, pred)

    return {
        "pred": pred,
        "cm": cm,
        "mcc": float(mcc),
        **cm_metrics,
    }

def find_best_balanced_threshold_fast(y_true, prob):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)

    if y_true.ndim != 1 or prob.ndim != 1:
        raise ValueError("y_true and prob must be 1D arrays.")
    if len(y_true) != len(prob):
        raise ValueError("y_true and prob must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Empty input.")

    # sort by descending probability
    order = np.argsort(-prob, kind="mergesort")
    p = prob[order]
    y = y_true[order]

    pos_total = np.sum(y == 1)
    neg_total = np.sum(y == 0)

    # Edge-safe denominators
    pos_total_f = float(pos_total) if pos_total > 0 else 1.0
    neg_total_f = float(neg_total) if neg_total > 0 else 1.0

    # As threshold moves downward, samples up to i become predicted positive
    tp_cum = np.cumsum(y == 1)
    fp_cum = np.cumsum(y == 0)

    # Evaluate only at the last occurrence of each unique probability
    last_idx = np.r_[np.flatnonzero(p[:-1] != p[1:]), len(p) - 1]

    tp = tp_cum[last_idx].astype(float)
    fp = fp_cum[last_idx].astype(float)
    fn = pos_total - tp
    tn = neg_total - fp

    sensitivity = tp / pos_total_f
    specificity = tn / neg_total_f
    balanced_accuracy = 0.5 * (sensitivity + specificity)

    best_j = int(np.argmax(balanced_accuracy))
    best_idx = int(last_idx[best_j])
    best_thr = float(p[best_idx])

    tp_b = float(tp[best_j])
    fp_b = float(fp[best_j])
    fn_b = float(fn[best_j])
    tn_b = float(tn[best_j])

    precision_pos = tp_b / (tp_b + fp_b) if (tp_b + fp_b) > 0 else 0.0
    precision_neg = tn_b / (tn_b + fn_b) if (tn_b + fn_b) > 0 else 0.0

    recall_pos = sensitivity[best_j]
    recall_neg = specificity[best_j]

    macro_precision = 0.5 * (precision_pos + precision_neg)
    macro_recall = 0.5 * (recall_pos + recall_neg)

    f1_pos = (
        2.0 * precision_pos * recall_pos / (precision_pos + recall_pos)
        if (precision_pos + recall_pos) > 0 else 0.0
    )
    f1_neg = (
        2.0 * precision_neg * recall_neg / (precision_neg + recall_neg)
        if (precision_neg + recall_neg) > 0 else 0.0
    )
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    # MCC
    denom = (tp_b + fp_b) * (tp_b + fn_b) * (tn_b + fp_b) * (tn_b + fn_b)
    mcc = ((tp_b * tn_b - fp_b * fn_b) / np.sqrt(denom)) if denom > 0 else 0.0

    cm = np.array([[tn_b, fp_b], [fn_b, tp_b]], dtype=float)

    best_pack = {
        "pred": (prob >= best_thr).astype(int),
        "cm": cm,
        "mcc": float(mcc),
        "sensitivity": float(recall_pos),
        "specificity": float(recall_neg),
        "balanced_accuracy": float(balanced_accuracy[best_j]),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
    }

    return float(balanced_accuracy[best_j]), best_thr, best_pack

def compute_fold_metrics_balanced(y_val, val_prob):
    val_pred_05 = (val_prob >= 0.5).astype(int)
    metrics = compute_binary_metrics(y_val, val_prob)
    thr05_metrics = compute_threshold_metrics(y_val, val_prob, threshold=0.5)
    best_bal_acc, best_bal_thr, best_bal_pack = find_best_balanced_threshold_fast(y_val, val_prob)

    threshold_metrics = {
        # threshold = 0.5 metrics
        "thr05_specificity": float(thr05_metrics["specificity"]),
        "thr05_sensitivity": float(thr05_metrics["sensitivity"]),
        "thr05_balanced_accuracy": float(thr05_metrics["balanced_accuracy"]),
        "thr05_macro_precision": float(thr05_metrics["macro_precision"]),
        "thr05_macro_recall": float(thr05_metrics["macro_recall"]),
        "thr05_macro_f1": float(thr05_metrics["macro_f1"]),
        "thr05_mcc": float(thr05_metrics["mcc"]),
        "thr05_cm": thr05_metrics["cm"],

        # best balanced threshold
        "best_balanced_accuracy": float(best_bal_acc),
        "best_balanced_threshold": float(best_bal_thr),
        "best_balanced_specificity": float(best_bal_pack["specificity"]),
        "best_balanced_sensitivity": float(best_bal_pack["sensitivity"]),
        "best_balanced_macro_precision": float(best_bal_pack["macro_precision"]),
        "best_balanced_macro_recall": float(best_bal_pack["macro_recall"]),
        "best_balanced_macro_f1": float(best_bal_pack["macro_f1"]),
        "best_balanced_mcc": float(best_bal_pack["mcc"]),
        "best_balanced_cm": best_bal_pack["cm"],
    }
    metrics.update(threshold_metrics)

    val_results = {
        "probs": val_prob,
        "pred_05": val_pred_05,
        "metrics": metrics,
    }

    return val_results

def summarize_cv_results_balanced(fold_artifacts):
    summary = {}
    scalar_keys = [
        "pr_auc",
        "roc_auc",
        "brier",
        "ece_10",
        "log_loss",

        "thr05_specificity",
        "thr05_sensitivity",
        "thr05_balanced_accuracy",
        "thr05_macro_precision",
        "thr05_macro_recall",
        "thr05_macro_f1",
        "thr05_mcc",

        "best_balanced_accuracy",
        "best_balanced_threshold",
        "best_balanced_specificity",
        "best_balanced_sensitivity",
        "best_balanced_macro_precision",
        "best_balanced_macro_recall",
        "best_balanced_macro_f1",
        "best_balanced_mcc",

        "blend_lambda",
        "blend_pr_auc",
        "blend_roc_auc",
        "blend_brier",
        "blend_ece_10",
        "blend_log_loss",
        "blend_best_balanced_accuracy",
        "blend_best_balanced_threshold",
        "blend_best_balanced_specificity",
        "blend_best_balanced_sensitivity",
        "blend_best_balanced_macro_f1",
        "blend_best_balanced_mcc",
    ]

    fold_metrics = [fold["results"]["metrics"] for fold in fold_artifacts]

    for key in scalar_keys:
        vals = []
        for m in fold_metrics:
            if key not in m:
                continue
            val = m[key]
            if np.isscalar(val) and np.isfinite(val):
                vals.append(float(val))

        summary[key + "_mean"] = float(np.mean(vals)) if len(vals) else np.nan
        summary[key + "_std"] = float(np.std(vals)) if len(vals) else np.nan

    return summary

def make_cv_comparison_table_balanced(res_list, names):
    assert len(res_list) == len(names)

    keep = ["brier", "ece_10", "log_loss", "best_balanced_accuracy", "best_balanced_macro_f1", "best_balanced_mcc"]

    dfs = []
    for i in range(len(res_list)):
        fold_metrics = []
        for fold in res_list[i]["folds"]:
            if "final" in fold:
                fold_metrics.append(fold["final"]["results"]["metrics"])
            else:
                fold_metrics.append(fold["results"]["metrics"])

            df = pd.DataFrame(fold_metrics)[keep].copy()
            df["model"] = names[i]
            dfs.append(df)

    per_fold = pd.concat(dfs, ignore_index=True)
    summary = (
        per_fold
        .groupby("model")
        .agg({
            "brier": ["mean", "std"],
            "ece_10": ["mean", "std"],
            "log_loss": ["mean", "std"],
            "best_balanced_accuracy": ["mean", "std"],
            "best_balanced_macro_f1": ["mean", "std"],
            "best_balanced_mcc": ["mean", "std"],
        })
        .round(6)
    )

    return per_fold, summary

def make_cv_comparison_table_blended(res_list, names):
    assert len(res_list) == len(names)

    keep = [
        "blend_lambda",
        "blend_brier",
        "blend_log_loss",
        "blend_best_balanced_accuracy",
        "blend_best_balanced_macro_f1",
        "blend_best_balanced_mcc",
    ]

    dfs = []
    for i in range(len(res_list)):
        fold_metrics = []

        for fold in res_list[i]["folds"]:
            if "final" in fold:
                fold_metrics.append(fold["final"]["results"]["metrics"])
            else:
                fold_metrics.append(fold["results"]["metrics"])

        df = pd.DataFrame(fold_metrics)[keep].copy()
        df["model"] = names[i]
        dfs.append(df)

    per_fold = pd.concat(dfs, ignore_index=True)

    summary = (
        per_fold
        .groupby("model")
        .agg({
            "blend_lambda": ["mean", "std"],
            "blend_brier": ["mean", "std"],
            "blend_log_loss": ["mean", "std"],
            "blend_best_balanced_accuracy": ["mean", "std"],
            "blend_best_balanced_macro_f1": ["mean", "std"],
            "blend_best_balanced_mcc": ["mean", "std"],
        })
        .round(6)
    )

    return per_fold, summary

def make_cv_comparison_table_pair(res_list, names, include_pair_metrics=False):
    assert len(res_list) == len(names)

    comparable_metrics = [
        "pr_auc",
        "roc_auc",
        "brier",
        "ece_10",
        "log_loss",
        "best_f1",
        "best_f1_precision",
        "best_f1_recall",
    ]

    pair_extra_metrics = [
        "pair_acc",
        "macro_f1",
    ]

    dfs = []

    for i in range(len(res_list)):
        fold_metrics = []

        for fold in res_list[i]["folds"]:
            if "final" in fold:
                metrics = fold["final"]["results"]["metrics"]
            else:
                metrics = fold["results"]["metrics"]

            row = {}

            # always compare via current-label binary metrics
            for m in comparable_metrics:
                if m in metrics:
                    row[m] = metrics[m]
                elif f"curr_{m}" in metrics:
                    row[m] = metrics[f"curr_{m}"]
                else:
                    row[m] = np.nan

            if include_pair_metrics:
                for m in pair_extra_metrics:
                    row[m] = metrics.get(m, np.nan)

            row["model"] = names[i]
            fold_metrics.append(row)

        df = pd.DataFrame(fold_metrics)
        dfs.append(df)

    per_fold = pd.concat(dfs, ignore_index=True)

    agg_cols = [c for c in per_fold.columns if c != "model"]
    summary = (
        per_fold
        .groupby("model")
        .agg({c: ["mean", "std"] for c in agg_cols})
        .round(6)
    )

    return per_fold, summary

    return per_fold, summary

def get_best_fold(fold_artifacts, cfg):
    monitor_values = [fold["results"]["metrics"][cfg.monitor_metric] for fold in fold_artifacts]
    return np.argmax(monitor_values)

def _best_epoch_value(artifact):
    if artifact is None:
        return np.nan
    value = artifact.get("best_epoch", np.nan)
    return np.nan if value is None else value

def make_best_epoch_df(results, result_names):
    rows = []

    for run_i, res in enumerate(results):
        cfg = res.get("cfg", {})
        run_name = result_names[run_i]

        # two_stage = cfg.get("two_stage_redundancy", False)
        # if not two_stage:
        #     two_stage = cfg.get("two_stage_tuning", False)
        two_stage = True

        for fold_i, fold_res in enumerate(res.get("folds", [])):
            if two_stage:
                stage1_best_epoch = _best_epoch_value(fold_res.get("stage1"))
                stage2_best_epoch = _best_epoch_value(fold_res.get("stage2"))
            else:
                stage1_best_epoch = _best_epoch_value(fold_res)
                stage2_best_epoch = np.nan

            rows.append({
                "run_name":run_name,
                "fold": fold_i,
                "stage1_best_epoch": stage1_best_epoch,
                "stage2_best_epoch": stage2_best_epoch,
            })

    return pd.DataFrame(rows)

def print_best_epochs(results, result_names):
    df = make_best_epoch_df(results, result_names)
    if df.empty:
        print("No best epoch records found.")
        return df

    print(df.to_string(index=False))

class TrainConfig:
    type_name:str = "t1"
    task_name: str = "if_succ"

    mode: str = "cse"  # or 'woe'
    clip_woe: Optional[float] = None

    fixed_split: bool = True
    seed: int = 42
    n_splits: int = 5
    shuffle: bool = True

    simple_linear: bool = False
    linear_model_type: str = "logreg"
    linear_max_iter: int = 1000
    linear_C: float = 1.0
    linear_solver: str = "lbfgs"

    batch_size: int = 4096
    epochs: int = 150
    epochs_stage1: int = 100
    epochs_stage2: int = 50
    lr: float = 8e-3
    lr_stage1: float = 8e-3
    lr_stage2: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: Optional[str] = None # or 'cosine'

    pos_weight: Optional[float] = None
    lambda_gate_adjust: float = 1e-4
    lambda_interaction_l1: float = 1e-4
    lambda_feature_l2: float = 1e-5
    lambda_smoothness: float = 1e-4
    lambda_corr_penalty: float = 0.0
    lambda_rd_prior: float = 1e-4
    lambda_rd_gate_bounds: float = 1e-4

    early_stopping_patience: int = 1e6
    do_eval: bool = True
    monitor_metric: str = "pr_auc"  # maximize

    two_stage_redundancy: bool = True

    learn_redundancy_prior: bool = True
    rd_init_alpha: float = 1.0
    rd_init_prior_min: float = 0.5
    rd_init_prior_max: float = 1.0

    learn_redundancy_gate: bool = True
    redundancy_alpha: float = 1.0
    learn_rd_gate_bounds: bool = True
    rd_gate_bound_max_delta: float = 0.25
    rd_gate_min: float = 0.9
    rd_gate_max: float = 1.1

    recon_score_mode: str = "raw"   # choices: "raw", "extra"
    recon_score_ridge: float = 1e-3

    learn_corr_prior: bool = True
    corr_init_alpha: float = 1.0
    corr_init_prior_min: float = 0.85
    corr_init_prior_max: float = 1.0

    learn_recon_prior: bool = True
    recon_init_alpha: float = 1.0
    recon_init_prior_min: float = 0.85
    recon_init_prior_max: float = 1.0

    lambda_corr_prior: float = 1e-4
    lambda_recon_prior: float = 1e-4

    confidence_num_bins: int = 50
    cf_gate_min: float = 0.5
    cf_gate_max: float = 2.0

    model_save_path: Optional[str] = None

def generate_to_cfg_setting(s_id, type_name, task_name, mode, save_model, suffix=""):
    cfg = TrainConfig(
        type_name=type_name,
        task_name=task_name,
        mode=mode,
        do_eval=False,
    )
    if save_model:
        if task_name == "if_succ" or task_name == "if_succ_flip":
            cfg.model_save_path = f"checkpoints2/{suffix}_[{task_name}]_{s_id}_{mode}_baseline"
            # cfg.model_save_path = f"checkpoints2/{type_name}_[{task_name}]_{s_id}_{mode}_baseline"
        else:
            cfg.model_save_path = f"checkpoints2/{suffix}_[{task_name}]_{s_id}_{mode}"
    if s_id < 4:
        cfg.pos_weight = None
    elif s_id < 8:
        cfg.pos_weight = 2.0
    elif s_id < 10:
        cfg.pos_weight = 1.0
    elif s_id  == 10:
        cfg.pos_weight = 1.5
    elif s_id  == 11:
        cfg.pos_weight = 2.5
    else:
        cfg.pos_weight = 3.0

    if s_id in [2, 3, 6, 7, 9]:
        cfg.monitor_metric = "log_loss"
    else:
        cfg.monitor_metric = "pr_auc"

    if s_id in [0, 2, 4, 6]:
        cfg.two_stage_redundancy = False
        cfg.learn_corr_prior = True
        cfg.learn_recon_prior == True
        cfg.learn_redundancy_gate = False
        cfg.learn_rd_gate_bounds = False
        cfg.epochs = 150
        cfg.lr = 8e-3
    else:
        cfg.two_stage_redundancy = True
        cfg.lr_stage1 = 8e-3
        cfg.lr_stage2 = 1e-3
        if suffix == "t3_t3":
            if task_name == "if_succ":
                cfg.epochs_stage1 = 90
                cfg.epochs_stage2 = 30
            elif task_name == "if_succ_flip":
                cfg.epochs_stage1 = 80
                cfg.epochs_stage2 = 20
            else:
                cfg.epochs_stage1 = 100
                cfg.epochs_stage2 = 50
        elif suffix == "t1_t3":
            if task_name == "if_succ_flip":
                cfg.epochs_stage1 = 90
                cfg.epochs_stage2 = 20
            else:
                cfg.epochs_stage1 = 100
                cfg.epochs_stage2 = 50
        elif suffix == "t3_t1":
            cfg.epochs_stage1 = 100
            cfg.epochs_stage2 = 50
        elif suffix == "":
            cfg.epochs_stage1 = 75
            cfg.epochs_stage2 = 20


    return cfg

def train_one_fold_simple_linear(
    train_dataset,
    val_dataset,
    cfg,
    fold_i=None,
):
    x_train = np.asarray(train_dataset.x.detach().cpu().numpy(), dtype=float)
    y_train = np.asarray(train_dataset.labels.detach().cpu().numpy()).astype(int)

    x_val = np.asarray(val_dataset.x.detach().cpu().numpy(), dtype=float)
    y_val = np.asarray(val_dataset.labels.detach().cpu().numpy()).astype(int)

    if cfg.linear_model_type != "logreg":
        raise ValueError(f"Unsupported linear_model_type: {cfg.linear_model_type}")

    if isinstance(cfg.pos_weight, float):
        linear_weight = {0: 1.0, 1: cfg.pos_weight}
    else:
        linear_weight = cfg.pos_weight
    model = LogisticRegression(
        max_iter=cfg.linear_max_iter,
        C=cfg.linear_C,
        solver=cfg.linear_solver,
        class_weight=linear_weight,
    )

    model.fit(x_train, y_train)

    val_prob = model.predict_proba(x_val)[:, 1]
    val_results = compute_fold_metrics_balanced(y_val, val_prob)

    artifacts = {
        "model_type": "simple_linear",
        "linear_model_type": cfg.linear_model_type,
        "model": model,
        "model_state_dict": None,
        "train_losses": None,
        "results": val_results,
        "best_epoch": None,
        "fold": fold_i,
        "stage": 1,
        "coef": copy.deepcopy(model.coef_),
        "intercept": copy.deepcopy(model.intercept_),
    }

    return artifacts

def evaluate_model(model, dataloader):
    model.eval()
    res = {}
    res['logits'] = []
    res['probs'] = []
    res['targets'] = []
    with torch.no_grad():
        for batch in dataloader:
            x, targets = batch
            logits = model(x)
            probs = torch.sigmoid(logits)
            res['logits'].append(logits.cpu().numpy())
            res['probs'].append(probs.cpu().numpy())
            res['targets'].append(targets.cpu().numpy())

    res['logits'] = np.concatenate(res['logits'])
    res['probs'] = np.concatenate(res['probs'])
    res['targets'] = np.concatenate(res['targets'])
    res['metrics'] = compute_binary_metrics(res['targets'], res['probs'])

    return res

def get_train_val_id_labels(labeled_idx, cfg):
    labeled_idx1 = labeled_idx[:, 0]

    if cfg.fixed_split:
        if labeled_idx.dim() == 2:
            if labeled_idx.shape[1] == 2:
                selected_idx = labeled_idx[:, 0]
            else:
                selected_idx = labeled_idx[:, 2]
        else:
            selected_idx = labeled_idx
        n_splits = cfg.n_splits
        chunk_size = 30 * 1440
        start_kid = START_KID
        end_kid = END_KID
        device = selected_idx.device

        if torch.any((selected_idx < start_kid) | (selected_idx >= end_kid)):
            raise ValueError(
                f"selected_idx contains values outside [{start_kid}, {end_kid})."
            )
        n_chunks = (end_kid - start_kid + chunk_size - 1) // chunk_size
        chunk_labels = torch.div(
            selected_idx - start_kid,
            chunk_size,
            rounding_mode="floor"
        ).long()
        fold_labels = torch.remainder(chunk_labels, n_splits)
        all_pos = torch.arange(selected_idx.shape[0], device=device)

        splits = []
        for fold in range(n_splits):
            val_pos = all_pos[fold_labels == fold]
            train_pos = all_pos[fold_labels != fold]
            splits.append((train_pos, val_pos))

        return splits

    else:
        selected_idx = labeled_idx[:, 0].detach().cpu().numpy()
        y = labeled_idx[:, 1].detach().cpu().numpy()

        skf = StratifiedKFold(
            n_splits=cfg.n_splits,
            shuffle=cfg.shuffle,
            random_state=cfg.seed,
        )
        return list(skf.split(selected_idx, y))

def get_pos_weight(train_y):
    pos_count = (train_y == 1).sum()
    neg_count = (train_y == 0).sum()
    return neg_count.float() / pos_count.clamp(min=1).float()

def set_redundancy_stage(model, stage: int):
    if stage == 1:
        # train corr prior
        if hasattr(model, "corr_alpha_raw"):
            model.corr_alpha_raw.requires_grad_(True)
        if hasattr(model, "corr_prior_min_logit"):
            model.corr_prior_min_logit.requires_grad_(True)
        if hasattr(model, "corr_prior_delta_logit"):
            model.corr_prior_delta_logit.requires_grad_(True)

        # train recon prior
        if hasattr(model, "recon_alpha_raw"):
            model.recon_alpha_raw.requires_grad_(True)
        if hasattr(model, "recon_prior_min_logit"):
            model.recon_prior_min_logit.requires_grad_(True)
        if hasattr(model, "recon_prior_delta_logit"):
            model.recon_prior_delta_logit.requires_grad_(True)

        # freeze stage-2 feature correction
        if hasattr(model, "redundancy_gate_logits"):
            model.redundancy_gate_logits.requires_grad_(False)

        # freeze stage-2 gate bounds
        if hasattr(model, "rd_gate_min_delta_logit"):
            model.rd_gate_min_delta_logit.requires_grad_(False)
        if hasattr(model, "rd_gate_max_delta_logit"):
            model.rd_gate_max_delta_logit.requires_grad_(False)

    elif stage == 2:
        # freeze corr prior
        if hasattr(model, "corr_alpha_raw"):
            model.corr_alpha_raw.requires_grad_(False)
        if hasattr(model, "corr_prior_min_logit"):
            model.corr_prior_min_logit.requires_grad_(False)
        if hasattr(model, "corr_prior_delta_logit"):
            model.corr_prior_delta_logit.requires_grad_(False)

        # freeze recon prior
        if hasattr(model, "recon_alpha_raw"):
            model.recon_alpha_raw.requires_grad_(False)
        if hasattr(model, "recon_prior_min_logit"):
            model.recon_prior_min_logit.requires_grad_(False)
        if hasattr(model, "recon_prior_delta_logit"):
            model.recon_prior_delta_logit.requires_grad_(False)

        # unfreeze stage-2 feature correction
        if hasattr(model, "redundancy_gate_logits"):
            model.redundancy_gate_logits.requires_grad_(True)

        # unfreeze stage-2 gate bounds
        if hasattr(model, "rd_gate_min_delta_logit"):
            model.rd_gate_min_delta_logit.requires_grad_(True)
        if hasattr(model, "rd_gate_max_delta_logit"):
            model.rd_gate_max_delta_logit.requires_grad_(True)

    else:
        raise ValueError(f"Unsupported stage: {stage}")

def build_optimizer_and_scheduler(model, cfg):
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay,)
    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    else:
        scheduler = None
    return optimizer, scheduler

def train_epoch(cfg, model, dataloader, criterion, optimizer, scheduler, epoch_num, corr_tensor=None):
    model.train()
    train_losses = []

    for batch in dataloader:
        x, targets = batch

        optimizer.zero_grad()
        logits = model(x)

        loss = criterion(logits, targets)

        if cfg.lambda_interaction_l1 > 0 and hasattr(model, "interaction_l1_loss"):
            loss = loss + cfg.lambda_interaction_l1 * model.interaction_l1_loss()

        if cfg.lambda_feature_l2 > 0 and hasattr(model, "feature_l2_loss"):
            loss = loss + cfg.lambda_feature_l2 * model.feature_l2_loss()

        if cfg.lambda_smoothness > 0 and hasattr(model, "smoothness_loss"):
            loss = loss + cfg.lambda_smoothness * model.smoothness_loss()

        if cfg.lambda_corr_prior > 0 and hasattr(model, "corr_prior_loss"):
            loss = loss + cfg.lambda_corr_prior * model.corr_prior_loss()

        if cfg.lambda_recon_prior > 0 and hasattr(model, "recon_prior_loss"):
            loss = loss + cfg.lambda_recon_prior * model.recon_prior_loss()

        if cfg.lambda_rd_gate_bounds > 0 and hasattr(model, "rd_gate_bounds_loss"):
            loss = loss + cfg.lambda_rd_gate_bounds * model.rd_gate_bounds_loss()

        if cfg.lambda_gate_adjust > 0 and hasattr(model, "gate_adjustment_loss"):
            loss = loss + cfg.lambda_gate_adjust * model.gate_adjustment_loss()

        if (
            corr_tensor is not None
            and cfg.lambda_corr_penalty > 0
            and hasattr(model, "correlation_penalty")
        ):
            loss = loss + cfg.lambda_corr_penalty * model.correlation_penalty(corr_tensor)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        train_losses.append(loss.item())

    return float(np.mean(train_losses))

def train_one_fold(train_ids_y, val_ids_y, cfg, fold_i=None, stage: int = 1, init_state_dict=None):
    evd_encoder = EvidenceEncoder(train_ids_y[:, 0], train_ids_y[:, 1], cfg.type_name, cfg.task_name)
    train_loader = create_dataloader_single(train_ids_y, evd_encoder, cfg.mode, cfg.batch_size, shuffle=True)
    if cfg.do_eval:
        val_loader = create_dataloader_single(val_ids_y, evd_encoder, cfg.mode, cfg.batch_size, shuffle=False)

    if cfg.simple_linear:
        print(f"[simple_linear] Fold {fold_i}" if fold_i is not None else "[simple_linear]")
        return train_one_fold_simple_linear(
            train_dataset=train_loader.dataset,
            val_dataset=val_loader.dataset,
            cfg=cfg,
            fold_i=fold_i,
        )


    corr_tensor = None
    if cfg.lambda_corr_penalty > 0:
        corr_tensor = compute_abs_corr_matrix_torch(train_loader.dataset.x)

    score_parts = compute_redundancy_score_parts_torch(
        train_loader.dataset.x,
        ridge=cfg.recon_score_ridge,
        recon_mode=cfg.recon_score_mode,
    )

    corr_scores_tensor = score_parts["corr_score"]
    recon_used_scores_tensor = score_parts["recon_used_score"]

    model = UnifiedEvidenceInteractionModel(
        num_features=train_loader.dataset.x.shape[1],
        mode=cfg.mode,
        use_confidence_gate=(cfg.mode == "cse"),
        confidence_num_bins=cfg.confidence_num_bins,
        cf_gate_min=cfg.cf_gate_min,
        cf_gate_max=cfg.cf_gate_max,
        clip_woe=cfg.clip_woe,
        corr_scores=corr_scores_tensor,
        reconstructability_scores=recon_used_scores_tensor,
        learn_corr_prior=cfg.learn_corr_prior,
        corr_init_alpha=cfg.corr_init_alpha,
        corr_init_prior_min=cfg.corr_init_prior_min,
        corr_init_prior_max=cfg.corr_init_prior_max,
        learn_recon_prior=cfg.learn_recon_prior,
        recon_init_alpha=cfg.recon_init_alpha,
        recon_init_prior_min=cfg.recon_init_prior_min,
        recon_init_prior_max=cfg.recon_init_prior_max,
        learn_redundancy_gate=cfg.learn_redundancy_gate,
        rd_gate_min=cfg.rd_gate_min,
        rd_gate_max=cfg.rd_gate_max,
        learn_rd_gate_bounds=cfg.learn_rd_gate_bounds,
        rd_gate_bound_max_delta=cfg.rd_gate_bound_max_delta,
    ).to(device)

    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=False)

    set_redundancy_stage(model, stage=stage)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)

    if cfg.pos_weight is None:
        criterion = nn.BCEWithLogitsLoss(pos_weight=get_pos_weight(train_y))
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([cfg.pos_weight], dtype=torch.float32, device=device))

    train_losses = []
    if cfg.do_eval:
        best_metric = -np.inf
        best_epoch = -1
        best_state = None
        patience_counter = 0
    pbar = tqdm(range(cfg.epochs), desc=f"[{cfg.mode}] Fold {fold_i}" if fold_i is not None else cfg.mode, ncols=100, leave=True)
    for epoch in pbar:
        train_loss = train_epoch(cfg, model, train_loader, criterion, optimizer, scheduler, epoch, corr_tensor)
        train_losses.append(train_loss)

        if cfg.do_eval:
            val_metrics = evaluate_model(model, val_loader)["metrics"]
            monitor_value = val_metrics[cfg.monitor_metric]
            if monitor_value > best_metric:
                best_metric = monitor_value
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= cfg.early_stopping_patience:
                break
            pbar.set_postfix({'loss': f'{train_loss:.6f}', cfg.monitor_metric: f'{monitor_value:.6f}'})
        else:
            pbar.set_postfix({"loss": f"{train_loss:.6f}"})

    if cfg.do_eval:
        model.load_state_dict(best_state)
        val_restults = evaluate_model(model, val_loader)
        artifacts = {
            "evd_encoder": evd_encoder,
            "model": model,
            "model_state_dict": copy.deepcopy(model.state_dict()),
            "train_losses": train_losses,
            "results": val_restults,
            "best_epoch":best_epoch,
            "fold": fold_i,
            "stage": stage,
            "init_corr_score": score_parts["corr_score"],
            "init_reconstructability_score": score_parts["reconstructability_score"],
            "init_recon_used_score": score_parts["recon_used_score"],
            "recon_score_mode": cfg.recon_score_mode,
        }
    else:
        model_state_dict = model.state_dict() if stage == 1 else {k: v.cpu() for k, v in copy.deepcopy(model.state_dict()).items()}
        artifacts = {
            "evd_encoder": evd_encoder.dump_cpu(),
            "model": copy.deepcopy(model).cpu(),
            "model_state_dict": model_state_dict,
            "stage": stage,
        }
    return artifacts

def train_one_fold_two_stage(train_ids_y, val_ids_y, cfg, fold_i=None):
    """
    Stage 1:
      - learn correlation prior
      - learn reconstructability prior
      - do NOT train per-feature redundancy gate correction
      - do NOT train stage-2 gate bounds

    Stage 2:
      - freeze both priors
      - enable per-feature redundancy gate correction
      - enable learnable stage-2 gate bounds
    """
    # ---------- stage 1 ----------
    cfg_stage1 = deepcopy(cfg)
    cfg_stage1.epochs = cfg.epochs_stage1
    cfg_stage1.lr = cfg.lr_stage1

    cfg_stage1.learn_corr_prior = True
    cfg_stage1.learn_recon_prior = True

    cfg_stage1.learn_redundancy_gate = False
    cfg_stage1.learn_rd_gate_bounds = False

    stage1 = train_one_fold(
        train_ids_y,
        val_ids_y,
        cfg_stage1,
        fold_i=fold_i,
        stage=1,
    )

    # ---------- stage 2 ----------
    cfg_stage2 = deepcopy(cfg)
    cfg_stage2.epochs = cfg.epochs_stage2
    cfg_stage2.lr = cfg.lr_stage2

    cfg_stage2.learn_corr_prior = False
    cfg_stage2.learn_recon_prior = False

    cfg_stage2.learn_redundancy_gate = True
    cfg_stage2.learn_rd_gate_bounds = True

    stage2 = train_one_fold(
        train_ids_y,
        val_ids_y,
        cfg_stage2,
        fold_i=fold_i,
        stage=2,
        init_state_dict=stage1["model_state_dict"],
    )

    return {
        "stage1": stage1,
        "stage2": stage2,
        "final": stage2,
    }

def train_multiple(cfgs):
    for i in range(len(cfgs) - 1):
        assert cfgs[i].type_name == cfgs[i + 1].type_name
        assert cfgs[i].task_name == cfgs[i + 1].task_name
        assert cfgs[i].fixed_split == cfgs[i + 1].fixed_split

    if cfgs[0].task_name == "sig_succ":
        idx = METADATA["t3_t1"]["id_labels"][METADATA["t3_t1"]["id_labels"][:, 3] == 1, 2]
        labels = (ML_FX_SCORES_SIGNED[idx - 1] > 1).int()
        labeled_idx = torch.stack((idx, labels), dim=1)
    if cfgs[0].task_name == "big_fail":
        idx = METADATA["t3_t1"]["id_labels"][METADATA["t3_t1"]["id_labels"][:, 3] == 0, 2]
        labels = (ML_FX_SCORES_SIGNED[idx - 1] > 0.3).int()
        labeled_idx = torch.stack((idx, labels), dim=1)
    # labeled_idx = METADATA["t1_t3"]["id_labels"][:, 2:4].clone()
    # labeled_idx[:, 1] = -labeled_idx[:, 1] + 1


    splits = get_train_val_id_labels(labeled_idx, cfgs[0])
    results = []
    for cfg in cfgs:
        results.append({ "folds": [] })
    for fold, (train_pos, val_pos) in enumerate(splits):
        for i in range(len(cfgs)):
            if getattr(cfgs[i], "two_stage_redundancy", False):
                artifacts = train_one_fold_two_stage(labeled_idx[train_pos], labeled_idx[val_pos], cfgs[i], fold_i=fold)
            else:
                artifacts = train_one_fold(labeled_idx[train_pos], labeled_idx[val_pos], cfgs[i], fold_i=fold)
            results[i]["folds"].append(artifacts)

    for i in range(len(cfgs)):
        if getattr(cfgs[i], "two_stage_redundancy", False):
            folds_for_summary = [f["final"] for f in results[i]["folds"]]
        else:
            folds_for_summary = results[i]["folds"]
        results[i]["summary"] = summarize_cv_results(folds_for_summary)
        results[i]["cfg"] = asdict(cfgs[i])
        best_fold = get_best_fold(folds_for_summary, cfgs[i])
        results[i]["best_fold"] = best_fold
        best_fold_res = results[i]["folds"][best_fold]
        if cfgs[i].model_save_path is not None:
            with open(cfgs[i].model_save_path + ".pkl", "wb") as file:
                pickle.dump(results[i], file)
            if "final" in best_fold_res:
                torch.save(best_fold_res["final"]["model"].state_dict(), cfgs[i].model_save_path + ".pth")
            else:
                torch.save(best_fold_res["model"].state_dict(), cfgs[i].model_save_path + ".pth")
            print("  -> Best model saved for", cfgs[i].model_save_path)

    return results

def train_full(cfg):
    assert cfg.model_save_path != None and cfg.model_save_path != ""

    trans_name = cfg.model_save_path[cfg.model_save_path.find("/") + 1: cfg.model_save_path.find("/") + 6]
    if cfg.task_name == "if_succ":
        if trans_name == "t3_[i":
            labeled_idx = METADATA["t3"]["if_succ"]["id_labels"]
        else:
            labeled_idx = METADATA[trans_name]["id_labels"][:, 2:4]
    elif cfg.task_name == "if_succ_flip":
        labeled_idx = METADATA[trans_name]["id_labels"][:, 2:4].clone()
        labeled_idx[:, 1] = -labeled_idx[:, 1] + 1
    elif cfg.task_name == "sig_succ":
        idx = METADATA[trans_name]["id_labels"][METADATA[trans_name]["id_labels"][:, 3] == 1, 2]
        labels = (ML_FX_SCORES_SIGNED[idx - 1] > 1).int()
        labeled_idx = torch.stack((idx, labels), dim=1)
    elif cfg.task_name == "big_fail":
        idx = METADATA[trans_name]["id_labels"][METADATA[trans_name]["id_labels"][:, 3] == 0, 2]
        labels = (ML_FX_SCORES_SIGNED[idx - 1] > 0.3).int()
        labeled_idx = torch.stack((idx, labels), dim=1)

    if getattr(cfg, "two_stage_redundancy", False):
        artifacts = train_one_fold_two_stage(labeled_idx, None, cfg)
    else:
        artifacts = train_one_fold(labeled_idx, None, cfg)
    results = {"cfg": asdict(cfg), "results": artifacts["final"] }

    with open(cfg.model_save_path + ".pkl", "wb") as file:
        pickle.dump(results, file)
    torch.save(results["results"]["model_state_dict"], cfg.model_save_path + ".pth")

    print("  -> Best model saved for", cfg.model_save_path)

    return results

def build_pair_targets(prev_labels, curr_labels, transition_type):
    """
    Returns integer class targets for pair-state classification.

    t3_t1:
      0 -> +3,-1
      1 -> -3,+1

    t3_t3:
      0 -> +3,+3
      1 -> +3,-3

    t1_t3:
      0 -> +1,-3
      1 -> +1,+3
      2 -> -1,+3
    """
    prev_pos = to_pos01(prev_labels)
    curr_pos = to_pos01(curr_labels)

    if transition_type == "t3_t1":
        # classes:
        # 0: prev_pos=1, curr_pos=0   => +3,-1
        # 1: prev_pos=0, curr_pos=1   => -3,+1
        targets = torch.full_like(prev_pos, -1, device=device)
        targets[(prev_pos == 1) & (curr_pos == 0)] = 0
        targets[(prev_pos == 0) & (curr_pos == 1)] = 1

    elif transition_type == "t3_t3":
        # previous should usually be +3
        # 0: +3,+3
        # 1: +3,-3
        targets = torch.full_like(prev_pos, -1, device=device)
        targets[(prev_pos == 1) & (curr_pos == 1)] = 0
        targets[(prev_pos == 1) & (curr_pos == 0)] = 1

    elif transition_type == "t1_t3":
        # 0: +1,-3
        # 1: +1,+3
        # 2: -1,+3
        targets = torch.full_like(prev_pos, -1, device=device)
        targets[(prev_pos == 1) & (curr_pos == 0)] = 0
        targets[(prev_pos == 1) & (curr_pos == 1)] = 1
        targets[(prev_pos == 0) & (curr_pos == 1)] = 2

    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")

    if (targets < 0).any():
        bad_n = int((targets < 0).sum().item())
        raise ValueError(f"Found {bad_n} invalid pair targets for transition_type={transition_type}")

    return targets.long()

def map_pair_probs_to_curr_positive_prob(pair_probs, transition_type):
    """
    pair_probs: numpy array [N, C]
    returns current-positive probability for original binary comparison
    """
    if transition_type == "t3_t1":
        # class 0 -> curr negative, class 1 -> curr positive
        return pair_probs[:, 1]

    elif transition_type == "t3_t3":
        # class 0 -> curr positive, class 1 -> curr negative
        return pair_probs[:, 0]

    elif transition_type == "t1_t3":
        # class 0 -> curr negative
        # class 1,2 -> curr positive
        return pair_probs[:, 1] + pair_probs[:, 2]

    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")

def get_default_pair_class_names(transition_type):
    if transition_type == "t3_t1":
        return ["+3,-1", "-3,+1"]
    elif transition_type == "t3_t3":
        return ["+3,+3", "+3,-3"]
    elif transition_type == "t1_t3":
        return ["+1,-3", "+1,+3", "-1,+3"]
    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")

def print_t1_t3_pair_metrics(result_obj):
    """
    result_obj can be one entry from results[i], or one fold artifact/final artifact.
    """
    if "summary" in result_obj:
        print("Use fold/final result instead of the top-level summary object for detailed pair metrics.")
        return

    res = result_obj["results"] if "results" in result_obj else result_obj
    if "pair_metrics" not in res:
        print("No pair_metrics found.")
        return

    print("Pair classes:", res["pair_class_names"])
    print("Confusion matrix:")
    print(res["pair_confusion_matrix"])

    print("\nDetailed classification report:")
    for cls_name in res["pair_class_names"]:
        row = res["pair_metrics"][cls_name]
        print(
            f"{cls_name:>8} | "
            f"precision={row['precision']:.6f} "
            f"recall={row['recall']:.6f} "
            f"f1={row['f1-score']:.6f} "
            f"support={int(row['support'])}"
        )

    if "macro avg" in res["pair_metrics"]:
        row = res["pair_metrics"]["macro avg"]
        print(
            f"{'macro':>8} | "
            f"precision={row['precision']:.6f} "
            f"recall={row['recall']:.6f} "
            f"f1={row['f1-score']:.6f}"
        )

class TransitionFusionTwoUEIMConfig:
    transition_type: str = "t3_t1"
    prev_type: str = ""
    curr_type: str = ""

    fixed_split: bool = True
    seed: int = 42
    n_splits: int = 5
    shuffle: bool = True
    batch_size: int = 4096
    mode: str = "cse"

    pretrained_prev_models: Optional[List] = None
    pretrained_prev_self_models: Optional[List] = None
    pretrained_curr_models: Optional[List] = None

    use_prev_logit: bool = True
    use_curr_logit: bool = True
    use_summary_stats: bool = True

    # kept for compatibility with notebook cells
    use_transition_specific_stats: bool = False
    use_empirical_priors: bool = False
    empirical_pair_priors: Optional[Sequence[float]] = None

    use_prev_contrib: bool = False          # prev -> current target contrib
    use_curr_contrib: bool = False
    use_prev_self_logit: bool = True        # prev -> previous target logit for aux head
    use_prev_self_contrib: bool = False

    known_hidden: int = 8
    fusion_hidden: int = 64
    dropout: float = 0.0
    use_layernorm: bool = False

    # binary main head + pair aux head
    aux_pair_loss_weight: float = 0.3
    class_weights: Optional[Sequence[float]] = None

    two_stage_tuning: bool = True
    freeze_prev_stage1: bool = True
    freeze_curr_stage1: bool = True
    freeze_prev_self_stage1: bool = True

    epochs: int = 50
    epochs_stage1: int = 100
    epochs_stage2: int = 50
    lr: float = 3e-3
    lr_stage1: float = 3e-3
    lr_stage2: float = 1e-4
    weight_decay: float = 0.0
    pos_weight: Optional[float] = 1.0
    scheduler: Optional[str] = None

    early_stopping_patience: int = int(1e6)
    do_eval: bool = True
    monitor_metric: str = "pr_auc"
    model_save_path: Optional[str] = None
    model_name: str = ""

    # optional, not required
    prev_reliability_mix_known: float = 0.5
    prev_reliability_mix_learned: float = 0.5

    # add these fields into TransitionFusionTwoUEIMConfig
    do_temperature_scaling: bool = True
    inspect_reliability_after_train: bool = False

    def get_num_classes(self):
        if self.transition_type in ["t3_t1", "t3_t3"]:
            return 2
        elif self.transition_type == "t1_t3":
            return 3
        else:
            raise ValueError(f"Unsupported transition_type: {self.transition_type}")

class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0, use_layernorm=False):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def to_pos01(y):
    y = y.float()
    if y.min() < 0:
        return (y > 0).long()
    return (y > 0.5).long()

def build_pair_targets(prev_labels, curr_labels, transition_type):
    prev_pos = to_pos01(prev_labels)
    curr_pos = to_pos01(curr_labels)
    if transition_type == "t3_t1":
        targets = torch.full_like(prev_pos, -1)
        targets[(prev_pos == 1) & (curr_pos == 0)] = 0   # +3,-1
        targets[(prev_pos == 0) & (curr_pos == 1)] = 1   # -3,+1

    elif transition_type == "t3_t3":
        targets = torch.full_like(prev_pos, -1)
        targets[(prev_pos == 1) & (curr_pos == 1)] = 0   # +3,+3
        targets[(prev_pos == 1) & (curr_pos == 0)] = 1   # +3,-3

    elif transition_type == "t1_t3":
        targets = torch.full_like(prev_pos, -1)
        targets[(prev_pos == 1) & (curr_pos == 0)] = 0   # +1,-3
        targets[(prev_pos == 1) & (curr_pos == 1)] = 1   # +1,+3
        targets[(prev_pos == 0) & (curr_pos == 1)] = 2   # -1,+3

    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")

    if (targets < 0).any():
        bad_n = int((targets < 0).sum().item())
        raise ValueError(f"Found {bad_n} invalid pair targets for transition_type={transition_type}")
    return targets.long()

def map_pair_probs_to_curr_positive_prob(pair_probs, transition_type):
    if transition_type == "t3_t1":
        return pair_probs[:, 1]
    elif transition_type == "t3_t3":
        return pair_probs[:, 0]
    elif transition_type == "t1_t3":
        return pair_probs[:, 1] + pair_probs[:, 2]
    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")

def get_default_pair_class_names(transition_type):
    if transition_type == "t3_t1":
        return ["+3,-1", "-3,+1"]
    elif transition_type == "t3_t3":
        return ["+3,+3", "+3,-3"]
    elif transition_type == "t1_t3":
        return ["+1,-3", "+1,+3", "-1,+3"]
    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")

class TransitionFusionTwoUEIM(nn.Module):
    """
    Multitask model with explicit previous-branch reliability gate.

    Branches:
      prev_model       : previous features -> current target evidence
      prev_self_model  : previous features -> previous target evidence
      curr_model       : current features -> current target evidence

    prev_label_known semantics:
      - binary indicator
      - if == 1, previous true label is known positive
      - used to estimate reliability of previous-derived signals
    """

    def __init__(
        self,
        prev_model,
        prev_self_model,
        curr_model,
        transition_type,
        use_prev_logit=True,
        use_curr_logit=True,
        use_summary_stats=True,
        use_transition_specific_stats=False,
        use_empirical_priors=False,
        empirical_pair_priors=None,
        use_prev_contrib=False,
        use_curr_contrib=False,
        use_prev_self_logit=True,
        use_prev_self_contrib=False,
        known_hidden=8,
        fusion_hidden=64,
        dropout=0.0,
        use_layernorm=False,
    ):
        super().__init__()

        self.prev_model = prev_model
        self.prev_self_model = prev_self_model
        self.curr_model = curr_model
        self.transition_type = transition_type

        self.use_prev_logit = use_prev_logit
        self.use_curr_logit = use_curr_logit
        self.use_summary_stats = use_summary_stats

        self.use_transition_specific_stats = use_transition_specific_stats
        self.use_empirical_priors = use_empirical_priors

        self.use_prev_contrib = use_prev_contrib
        self.use_curr_contrib = use_curr_contrib
        self.use_prev_self_logit = use_prev_self_logit
        self.use_prev_self_contrib = use_prev_self_contrib

        self.prev_num_features = prev_model.num_features
        self.prev_self_num_features = prev_self_model.num_features
        self.curr_num_features = curr_model.num_features

        self.num_pair_classes = 2 if transition_type in ["t3_t1", "t3_t3"] else 3

        # main coherence stats: prev->curr target and curr->curr target
        self.summary_dim = 10

        self.known_state_encoder = MLPBlock(
            in_dim=1,
            hidden_dim=known_hidden,
            out_dim=known_hidden,
            dropout=dropout,
            use_layernorm=use_layernorm,
        )

        # reliability gate from previous-self prediction + known flag
        # inputs:
        #   prev_self_logit
        #   sigmoid(prev_self_logit)
        #   abs(prev_self_logit)
        #   prev_label_known
        self.prev_reliability_mlp = MLPBlock(
            in_dim=4,
            hidden_dim=max(8, fusion_hidden // 2),
            out_dim=max(8, fusion_hidden // 2),
            dropout=dropout,
            use_layernorm=use_layernorm,
        )
        self.prev_reliability_head = nn.Linear(max(8, fusion_hidden // 2), 1)

        # ----- main binary head input -----
        main_in_dim = 0
        if self.use_prev_logit:
            main_in_dim += 1
        if self.use_curr_logit:
            main_in_dim += 1
        if self.use_summary_stats:
            main_in_dim += self.summary_dim
        if self.use_prev_contrib:
            main_in_dim += self.prev_num_features
        if self.use_curr_contrib:
            main_in_dim += self.curr_num_features
        main_in_dim += 1  # reliability scalar

        self.main_fusion = MLPBlock(
            in_dim=main_in_dim,
            hidden_dim=fusion_hidden,
            out_dim=fusion_hidden,
            dropout=dropout,
            use_layernorm=use_layernorm,
        )
        self.main_weight_head = nn.Linear(fusion_hidden, 2)
        self.main_delta_head = nn.Linear(fusion_hidden, 1)
        self.main_gate_head = nn.Linear(fusion_hidden, 1)

        # ----- auxiliary pair head input -----
        aux_in_dim = known_hidden
        aux_in_dim += 1  # prev_self_logit_eff
        aux_in_dim += 1  # curr_logit
        aux_in_dim += 1  # reliability scalar
        aux_in_dim += 4  # prev_self_prob_eff, curr_prob, abs_prev_self_logit_eff, abs_curr_logit
        if self.use_prev_self_contrib:
            aux_in_dim += self.prev_self_num_features
        if self.use_curr_contrib:
            aux_in_dim += self.curr_num_features

        self.aux_fusion = MLPBlock(
            in_dim=aux_in_dim,
            hidden_dim=fusion_hidden,
            out_dim=fusion_hidden,
            dropout=dropout,
            use_layernorm=use_layernorm,
        )
        self.aux_classifier = nn.Linear(fusion_hidden, self.num_pair_classes)

    def build_main_summary_stats(self, prev_logit, curr_logit):
        prev_prob = torch.sigmoid(prev_logit)
        curr_prob = torch.sigmoid(curr_logit)

        mean_logit = 0.5 * (prev_logit + curr_logit)
        diff_logit = curr_logit - prev_logit
        abs_diff_logit = torch.abs(diff_logit)

        abs_prev_logit = torch.abs(prev_logit)
        abs_curr_logit = torch.abs(curr_logit)
        conf_gap = abs_curr_logit - abs_prev_logit

        both_pos_prob = prev_prob * curr_prob
        both_neg_prob = (1.0 - prev_prob) * (1.0 - curr_prob)

        stats = torch.stack(
            [
                prev_prob,
                curr_prob,
                mean_logit,
                diff_logit,
                abs_diff_logit,
                abs_prev_logit,
                abs_curr_logit,
                conf_gap,
                both_pos_prob,
                both_neg_prob,
            ],
            dim=-1,
        )
        return stats

    def build_prev_reliability(self, prev_self_logit, prev_label_known):
        """
        Reliability of previous-derived information.

        If prev_label_known == 1, the previous true label is known positive.
        So a positive prev_self_logit should increase reliability,
        while a negative prev_self_logit should decrease reliability.

        If prev_label_known == 0, reliability is learned more softly from
        prediction confidence itself.
        """
        prev_self_prob = torch.sigmoid(prev_self_logit)
        abs_prev_self_logit = torch.abs(prev_self_logit)
        known = prev_label_known.float().view(-1)

        reliability_in = torch.stack(
            [
                prev_self_logit,
                prev_self_prob,
                abs_prev_self_logit,
                known,
            ],
            dim=-1,
        )
        h_rel = self.prev_reliability_mlp(reliability_in)
        learned_rel = torch.sigmoid(self.prev_reliability_head(h_rel)).view(-1)

        # explicit positive-known correction:
        # if known==1, push reliability upward when prev_self_logit is positive,
        # downward when prev_self_logit is negative
        positive_consistency = torch.sigmoid(prev_self_logit)  # high if predicts positive
        reliability = torch.where(
            known > 0.5,
            0.5 * learned_rel + 0.5 * positive_consistency,
            learned_rel,
        )
        return reliability.clamp(0.0, 1.0)

    def forward(self, x_prev, x_prev_self, x_curr, prev_label_known=None, return_aux=False):
        # ----- main-task branches -----
        prev_logit_raw = self.prev_model(x_prev).view(-1)       # prev -> current target
        curr_logit = self.curr_model(x_curr).view(-1)           # curr -> current target

        # ----- previous-self branch for reliability + aux pair head -----
        prev_self_logit_raw = self.prev_self_model(x_prev_self).view(-1)   # prev -> previous target

        if prev_label_known is None:
            prev_label_known = torch.zeros_like(prev_self_logit_raw)

        reliability = self.build_prev_reliability(prev_self_logit_raw, prev_label_known)

        # reliability-gated previous signals
        prev_logit = reliability * prev_logit_raw
        prev_self_logit = reliability * prev_self_logit_raw

        # ----- main head -----
        main_inputs = []
        if self.use_prev_logit:
            main_inputs.append(prev_logit.unsqueeze(-1))
        if self.use_curr_logit:
            main_inputs.append(curr_logit.unsqueeze(-1))

        main_summary_stats = None
        if self.use_summary_stats:
            main_summary_stats = self.build_main_summary_stats(prev_logit, curr_logit)
            main_inputs.append(main_summary_stats)

        prev_contrib = None
        if self.use_prev_contrib:
            prev_contrib_raw = self.prev_model.get_feature_contributions(x_prev)
            prev_contrib = reliability.unsqueeze(-1) * prev_contrib_raw
            main_inputs.append(prev_contrib)

        curr_contrib = None
        if self.use_curr_contrib:
            curr_contrib = self.curr_model.get_feature_contributions(x_curr)
            main_inputs.append(curr_contrib)

        main_inputs.append(reliability.unsqueeze(-1))

        z_main = torch.cat(main_inputs, dim=-1)
        h_main = self.main_fusion(z_main)

        raw_w = self.main_weight_head(h_main)
        weights = F.softmax(raw_w, dim=-1)
        w_prev = weights[:, 0]
        w_curr = weights[:, 1]
        base_curr_logit = w_prev * prev_logit + w_curr * curr_logit

        delta = self.main_delta_head(h_main).view(-1)
        gate = torch.sigmoid(self.main_gate_head(h_main)).view(-1)
        curr_binary_logit = base_curr_logit + gate * delta

        # ----- auxiliary pair head -----
        prev_self_prob = torch.sigmoid(prev_self_logit)
        curr_prob = torch.sigmoid(curr_logit)
        abs_prev_self_logit = torch.abs(prev_self_logit)
        abs_curr_logit = torch.abs(curr_logit)

        known = prev_label_known.float().view(-1, 1)
        known_repr = self.known_state_encoder(known)

        aux_inputs = [
            prev_self_logit.unsqueeze(-1),
            curr_logit.unsqueeze(-1),
            reliability.unsqueeze(-1),
            torch.stack(
                [prev_self_prob, curr_prob, abs_prev_self_logit, abs_curr_logit],
                dim=-1
            ),
            known_repr,
        ]

        prev_self_contrib = None
        if self.use_prev_self_contrib:
            prev_self_contrib_raw = self.prev_self_model.get_feature_contributions(x_prev_self)
            prev_self_contrib = reliability.unsqueeze(-1) * prev_self_contrib_raw
            aux_inputs.append(prev_self_contrib)

        if self.use_curr_contrib and curr_contrib is not None:
            aux_inputs.append(curr_contrib)
        elif self.use_curr_contrib:
            curr_contrib = self.curr_model.get_feature_contributions(x_curr)
            aux_inputs.append(curr_contrib)

        z_aux = torch.cat(aux_inputs, dim=-1)
        h_aux = self.aux_fusion(z_aux)
        pair_logits = self.aux_classifier(h_aux)

        if return_aux:
            return {
                "curr_binary_logit": curr_binary_logit,
                "pair_logits": pair_logits,
                "prev_logit_raw": prev_logit_raw,
                "prev_logit": prev_logit,
                "curr_logit": curr_logit,
                "prev_self_logit_raw": prev_self_logit_raw,
                "prev_self_logit": prev_self_logit,
                "prev_reliability": reliability,
                "w_prev": w_prev,
                "w_curr": w_curr,
                "base_curr_logit": base_curr_logit,
                "delta": delta,
                "gate": gate,
                "known_repr": known_repr,
                "main_summary_stats": main_summary_stats,
                "prev_contrib": prev_contrib,
                "curr_contrib": curr_contrib,
                "prev_self_contrib": prev_self_contrib,
            }

        return {
            "curr_binary_logit": curr_binary_logit,
            "pair_logits": pair_logits,
        }

def build_transition_aware_ueim(cfg, fold_i=None):
    if fold_i is None:
        model = TransitionFusionTwoUEIM(
            prev_model=cfg.pretrained_prev_models,
            prev_self_model=cfg.pretrained_prev_self_models,
            curr_model=cfg.pretrained_curr_models,
            transition_type=cfg.transition_type,
            use_prev_logit=cfg.use_prev_logit,
            use_curr_logit=cfg.use_curr_logit,
            use_summary_stats=cfg.use_summary_stats,
            use_transition_specific_stats=cfg.use_transition_specific_stats,
            use_empirical_priors=cfg.use_empirical_priors,
            empirical_pair_priors=cfg.empirical_pair_priors,
            use_prev_contrib=cfg.use_prev_contrib,
            use_curr_contrib=cfg.use_curr_contrib,
            use_prev_self_logit=cfg.use_prev_self_logit,
            use_prev_self_contrib=cfg.use_prev_self_contrib,
            known_hidden=cfg.known_hidden,
            fusion_hidden=cfg.fusion_hidden,
            dropout=cfg.dropout,
            use_layernorm=cfg.use_layernorm,
        )
    else:
        model = TransitionFusionTwoUEIM(
            prev_model=cfg.pretrained_prev_models[fold_i],
            prev_self_model=cfg.pretrained_prev_self_models[fold_i],
            curr_model=cfg.pretrained_curr_models[fold_i],
            transition_type=cfg.transition_type,
            use_prev_logit=cfg.use_prev_logit,
            use_curr_logit=cfg.use_curr_logit,
            use_summary_stats=cfg.use_summary_stats,
            use_transition_specific_stats=cfg.use_transition_specific_stats,
            use_empirical_priors=cfg.use_empirical_priors,
            empirical_pair_priors=cfg.empirical_pair_priors,
            use_prev_contrib=cfg.use_prev_contrib,
            use_curr_contrib=cfg.use_curr_contrib,
            use_prev_self_logit=cfg.use_prev_self_logit,
            use_prev_self_contrib=cfg.use_prev_self_contrib,
            known_hidden=cfg.known_hidden,
            fusion_hidden=cfg.fusion_hidden,
            dropout=cfg.dropout,
            use_layernorm=cfg.use_layernorm,
        )
    return model.to(device)

def inspect_prev_reliability(model, loader, max_batches=None):
    model.eval()

    all_prev_known = []
    all_prev_self_logit_raw = []
    all_prev_reliability = []
    all_prev_labels = []
    all_curr_labels = []

    with torch.no_grad():
        for batch_i, batch in enumerate(loader):
            if max_batches is not None and batch_i >= max_batches:
                break

            x_prev, x_prev_self, x_curr, prev_label_known, prev_labels, curr_labels = batch

            out = model(
                x_prev=x_prev,
                x_prev_self=x_prev_self,
                x_curr=x_curr,
                prev_label_known=prev_label_known,
                return_aux=True,
            )

            all_prev_known.append(prev_label_known.detach().cpu())
            all_prev_self_logit_raw.append(out["prev_self_logit_raw"].detach().cpu())
            all_prev_reliability.append(out["prev_reliability"].detach().cpu())
            all_prev_labels.append(prev_labels.detach().cpu())
            all_curr_labels.append(curr_labels.detach().cpu())

    prev_known = torch.cat(all_prev_known).float()
    prev_self_logit_raw = torch.cat(all_prev_self_logit_raw).float()
    prev_reliability = torch.cat(all_prev_reliability).float()
    prev_labels = torch.cat(all_prev_labels).float()
    curr_labels = torch.cat(all_curr_labels).float()

    def safe_mean(x, mask):
        if mask.sum() == 0:
            return float("nan")
        return float(x[mask].mean().item())

    known_mask = prev_known > 0.5
    unknown_mask = ~known_mask
    prev_self_pos_mask = prev_self_logit_raw > 0
    prev_self_neg_mask = ~prev_self_pos_mask

    stats = {
        "n_samples": int(prev_known.numel()),
        "known_ratio": float(prev_known.mean().item()),
        "reliability_mean_all": float(prev_reliability.mean().item()),
        "reliability_mean_known": safe_mean(prev_reliability, known_mask),
        "reliability_mean_unknown": safe_mean(prev_reliability, unknown_mask),
        "reliability_mean_known_prevself_pos": safe_mean(prev_reliability, known_mask & prev_self_pos_mask),
        "reliability_mean_known_prevself_neg": safe_mean(prev_reliability, known_mask & prev_self_neg_mask),
        "prev_self_logit_raw_mean_known": safe_mean(prev_self_logit_raw, known_mask),
        "prev_self_logit_raw_mean_unknown": safe_mean(prev_self_logit_raw, unknown_mask),
    }

    print("Reliability inspection:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    return {
        "stats": stats,
        "prev_known": prev_known.numpy(),
        "prev_self_logit_raw": prev_self_logit_raw.numpy(),
        "prev_reliability": prev_reliability.numpy(),
        "prev_labels": prev_labels.numpy(),
        "curr_labels": curr_labels.numpy(),
    }

class BinaryTemperatureScaler(nn.Module):
    def __init__(self, init_temperature=1.0):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.log(torch.tensor([init_temperature], dtype=torch.float32)))

    @property
    def temperature(self):
        return torch.exp(self.log_temperature)

    def forward(self, logits):
        return logits / self.temperature.clamp_min(1e-6)

def fit_binary_temperature_scaler(model, loader, lr=1e-2, max_iter=200):
    model.eval()

    logits_list = []
    targets_list = []

    with torch.no_grad():
        for batch in loader:
            x_prev, x_prev_self, x_curr, prev_label_known, prev_labels, curr_labels = batch

            out = model(
                x_prev=x_prev,
                x_prev_self=x_prev_self,
                x_curr=x_curr,
                prev_label_known=prev_label_known,
            )
            logits = out["curr_binary_logit"]

            logits_list.append(logits.detach())
            targets_list.append(curr_labels.float().detach())

    logits = torch.cat(logits_list, dim=0)
    targets = torch.cat(targets_list, dim=0)

    scaler = BinaryTemperatureScaler().to(logits.device)
    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=lr, max_iter=max_iter)

    criterion = nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        scaled_logits = scaler(logits)
        loss = criterion(scaled_logits, targets)
        loss.backward()
        return loss

    optimizer.step(closure)

    return scaler

def get_num_classes(transition_type):
    if transition_type in ["t3_t1", "t3_t3"]:
        return 2
    elif transition_type == "t1_t3":
        return 3
    raise ValueError(f"Unsupported transition_type: {transition_type}")

def pair_logits_to_current_positive_prob(transition_type, probs):
    """
    probs: [N, C]
    returns current positive probability [N]
    """
    if transition_type == "t3_t1":
        # class 0: curr=0, class 1: curr=1
        return probs[:, 1]

    elif transition_type == "t3_t3":
        # class 0: curr=1, class 1: curr=0
        return probs[:, 0]

    elif transition_type == "t1_t3":
        # class 0: curr=0, class 1: curr=1, class 2: curr=1
        return probs[:, 1] + probs[:, 2]

    else:
        raise ValueError(f"Unsupported transition_type: {transition_type}")

def evaluate_transition_aware_ueim(model, loader, transition_type, scaler=None):
    model.eval()
    res = {
        "curr_binary_logits": [],
        "curr_binary_probs": [],
        "pair_logits": [],
        "pair_probs": [],
        "pair_preds": [],
        "pair_targets": [],
        "curr_targets": [],
    }

    with torch.no_grad():
        for batch in loader:
            x_prev, x_prev_self, x_curr, prev_label_known, prev_labels, curr_labels = batch

            out = model(
                x_prev=x_prev,
                x_prev_self=x_prev_self,
                x_curr=x_curr,
                prev_label_known=prev_label_known,
            )

            curr_binary_logit = out["curr_binary_logit"]
            if scaler is not None:
                curr_binary_logit = scaler(curr_binary_logit)

            pair_logits = out["pair_logits"]

            curr_binary_prob = torch.sigmoid(curr_binary_logit)
            pair_probs = torch.softmax(pair_logits, dim=-1)
            pair_preds = torch.argmax(pair_probs, dim=-1)
            pair_targets = build_pair_targets(prev_labels, curr_labels, transition_type)

            res["curr_binary_logits"].append(curr_binary_logit.detach().cpu().numpy())
            res["curr_binary_probs"].append(curr_binary_prob.detach().cpu().numpy())
            res["pair_logits"].append(pair_logits.detach().cpu().numpy())
            res["pair_probs"].append(pair_probs.detach().cpu().numpy())
            res["pair_preds"].append(pair_preds.detach().cpu().numpy())
            res["pair_targets"].append(pair_targets.detach().cpu().numpy())
            res["curr_targets"].append(curr_labels.detach().cpu().numpy())

    res["curr_binary_logits"] = np.concatenate(res["curr_binary_logits"])
    res["curr_binary_probs"] = np.concatenate(res["curr_binary_probs"])
    res["pair_logits"] = np.concatenate(res["pair_logits"])
    res["pair_probs"] = np.concatenate(res["pair_probs"])
    res["pair_preds"] = np.concatenate(res["pair_preds"])
    res["pair_targets"] = np.concatenate(res["pair_targets"])
    res["curr_targets"] = np.concatenate(res["curr_targets"])

    res["logits"] = res["curr_binary_logits"]
    res["probs"] = res["curr_binary_probs"]
    res["targets"] = res["curr_targets"]
    res["metrics"] = compute_binary_metrics(res["targets"], res["probs"])

    class_names = get_default_pair_class_names(transition_type)
    report = classification_report(
        res["pair_targets"],
        res["pair_preds"],
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(
        res["pair_targets"],
        res["pair_preds"],
        labels=list(range(len(class_names))),
    )

    res["pair_metrics"] = report
    res["pair_confusion_matrix"] = cm
    res["pair_class_names"] = class_names

    if scaler is not None:
        res["temperature"] = float(scaler.temperature.item())

    return res

def set_backbone_trainable(model, train_prev: bool, train_curr: bool, train_prev_self: bool = True):
    for p in model.prev_model.parameters():
        p.requires_grad = train_prev
    for p in model.curr_model.parameters():
        p.requires_grad = train_curr
    for p in model.prev_self_model.parameters():
        p.requires_grad = train_prev_self

def set_backbone_partial_trainable(model, train_feature_params=True, train_interaction=False):
    for submodel in [model.prev_model, model.curr_model]:
        for p in submodel.parameters():
            p.requires_grad = False

        if train_feature_params:
            submodel.feature_scale.requires_grad_(True)
            submodel.feature_bias.requires_grad_(True)
            submodel.output_bias.requires_grad_(True)

        if train_interaction:
            submodel.interaction.requires_grad_(True)

def train_transition_aware_ueim_one_epoch(
    cfg,
    model,
    dataloader,
    criterion_main,
    criterion_aux,
    optimizer,
    scheduler,
    epoch_num,
):
    model.train()
    train_losses = []
    train_main_losses = []
    train_aux_losses = []

    for batch in dataloader:
        x_prev, x_prev_self, x_curr, prev_label_known, prev_labels, curr_labels = batch

        optimizer.zero_grad()

        out = model(
            x_prev=x_prev,
            x_prev_self=x_prev_self,
            x_curr=x_curr,
            prev_label_known=prev_label_known,
        )

        curr_binary_logit = out["curr_binary_logit"]
        pair_logits = out["pair_logits"]

        curr_targets_bin = curr_labels.float()
        pair_targets = build_pair_targets(prev_labels, curr_labels, cfg.transition_type)

        loss_main = criterion_main(curr_binary_logit, curr_targets_bin)
        loss_aux = criterion_aux(pair_logits, pair_targets)
        loss = loss_main + cfg.aux_pair_loss_weight * loss_aux

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        train_losses.append(loss.item())
        train_main_losses.append(loss_main.item())
        train_aux_losses.append(loss_aux.item())

    return {
        "loss": float(np.mean(train_losses)),
        "loss_main": float(np.mean(train_main_losses)),
        "loss_aux": float(np.mean(train_aux_losses)),
    }

def train_transition_aware_ueim_one_fold(train_ids_y, val_ids_y, cfg, fold_i=None, stage: int = 1, init_state_dict=None):
    encoder_prev = EvidenceEncoder(train_ids_y[:, 0], train_ids_y[:, 3], cfg.prev_type, "if_succ")
    encoder_prev_self = EvidenceEncoder(train_ids_y[:, 0], train_ids_y[:, 1], cfg.prev_type, "if_succ")
    encoder_curr = EvidenceEncoder(train_ids_y[:, 2], train_ids_y[:, 3], cfg.curr_type, "if_succ")

    train_loader = create_dataloader_pair(
        train_ids_y, encoder_prev, encoder_prev_self, encoder_curr, cfg.mode, cfg.batch_size, shuffle=True
    )
    if cfg.do_eval:
        val_loader = create_dataloader_pair(
            val_ids_y, encoder_prev, encoder_prev_self, encoder_curr, cfg.mode, cfg.batch_size, shuffle=False
        )

    model = build_transition_aware_ueim(cfg, fold_i)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=False)

    if stage == 1:
        set_backbone_trainable(
            model,
            train_prev=not cfg.freeze_prev_stage1,
            train_curr=not cfg.freeze_curr_stage1,
            train_prev_self=not cfg.freeze_prev_self_stage1,
        )
    else:
        set_backbone_trainable(model, train_prev=True, train_curr=True, train_prev_self=True)

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)

    if cfg.pos_weight is None:
        pos_weight_tensor = get_pos_weight(train_ids_y[:, 3])
    else:
        pos_weight_tensor = torch.tensor([cfg.pos_weight], dtype=torch.float32, device=device)

    criterion_main = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    if cfg.class_weights is None:
        pair_targets_train = build_pair_targets(train_ids_y[:, 1], train_ids_y[:, 3], cfg.transition_type)
        num_classes = cfg.get_num_classes()
        counts = torch.bincount(pair_targets_train, minlength=num_classes).float()
        weights = counts.sum() / counts.clamp_min(1.0)
        weights = weights / weights.mean()
        class_weights = weights.to(device)
    else:
        class_weights = torch.tensor(cfg.class_weights, dtype=torch.float32, device=device)

    criterion_aux = nn.CrossEntropyLoss(weight=class_weights)

    train_losses = []
    if cfg.do_eval:
        best_metric = -np.inf
        best_epoch = -1
        best_state = None
        patience_counter = 0

    pbar = tqdm(
        range(cfg.epochs),
        desc=f"[{cfg.mode}] Fold {fold_i}" if fold_i is not None else cfg.mode,
        ncols=100,
        leave=True,
    )

    for epoch in pbar:
        loss_dict = train_transition_aware_ueim_one_epoch(
            cfg, model, train_loader, criterion_main, criterion_aux, optimizer, scheduler, epoch
        )
        train_losses.append(loss_dict)

        if cfg.do_eval:
            val_metrics = evaluate_transition_aware_ueim(model, val_loader, cfg.transition_type)["metrics"]
            monitor_value = val_metrics[cfg.monitor_metric]

            if monitor_value > best_metric:
                best_metric = monitor_value
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= cfg.early_stopping_patience:
                break

            pbar.set_postfix({
                "loss": f"{loss_dict['loss']:.6f}",
                "main": f"{loss_dict['loss_main']:.6f}",
                "aux": f"{loss_dict['loss_aux']:.6f}",
                cfg.monitor_metric: f"{monitor_value:.6f}",
            })
        else:
            pbar.set_postfix({
                "loss": f"{loss_dict['loss']:.6f}",
                "main": f"{loss_dict['loss_main']:.6f}",
                "aux": f"{loss_dict['loss_aux']:.6f}",
            })

    if cfg.do_eval and best_state is not None:
        model.load_state_dict(best_state)

        temperature_scaler = None
        val_results = evaluate_transition_aware_ueim(model, val_loader, cfg.transition_type)

        if getattr(cfg, "do_temperature_scaling", False):
            temperature_scaler = fit_binary_temperature_scaler(model, val_loader)
            val_results_calibrated = evaluate_transition_aware_ueim(
                model, val_loader, cfg.transition_type, scaler=temperature_scaler
            )
        else:
            val_results_calibrated = None

        artifacts = {
            "encoder_prev": encoder_prev,
            "encoder_prev_self": encoder_prev_self,
            "encoder_curr": encoder_curr,
            "model": model,
            "model_state_dict": copy.deepcopy(model.state_dict()),
            "train_losses": train_losses,
            "results": val_results,
            "results_calibrated": val_results_calibrated,
            "temperature": float(temperature_scaler.temperature.item()) if temperature_scaler is not None else None,
            "best_epoch": best_epoch if cfg.do_eval else None,
            "fold": fold_i,
            "stage": stage,
        }
    else:
        model_state_dict = model.state_dict() if stage == 1 else {k: v.cpu() for k, v in copy.deepcopy(model.state_dict()).items()}
        artifacts = {
            "encoder_prev": encoder_prev.dump_cpu(),
            "encoder_prev_self": encoder_prev_self.dump_cpu(),
            "encoder_curr": encoder_curr.dump_cpu(),
            "model": copy.deepcopy(model).cpu(),
            "model_state_dict": model_state_dict,
            "stage": stage,
        }
    return artifacts

def train_transition_aware_ueim_one_fold_two_stage(train_ids_y, val_ids_y, cfg, fold_i=None):
    cfg_stage1 = deepcopy(cfg)
    cfg_stage1.epochs = cfg.epochs_stage1
    cfg_stage1.lr = cfg.lr_stage1

    stage1 = train_transition_aware_ueim_one_fold(
        train_ids_y,
        val_ids_y,
        cfg_stage1,
        fold_i=fold_i,
        stage=1,
    )

    cfg_stage2 = deepcopy(cfg)
    cfg_stage2.epochs = cfg.epochs_stage2
    cfg_stage2.lr = cfg.lr_stage2

    stage2 = train_transition_aware_ueim_one_fold(
        train_ids_y,
        val_ids_y,
        cfg_stage2,
        fold_i=fold_i,
        stage=2,
        init_state_dict=stage1["model_state_dict"],
    )

    return {
        "stage1": stage1,
        "stage2": stage2,
        "final": stage2,
    }

def train_transition_aware_ueim_multiple(cfgs):
    assert cfgs[0].fixed_split == True
    for i in range(len(cfgs) - 1):
        assert cfgs[i].transition_type == cfgs[i + 1].transition_type
        assert cfgs[i].fixed_split == cfgs[i + 1].fixed_split

    labeled_idx = METADATA[cfgs[0].transition_type]["id_labels"].clone()
    # labeled_idx[:, 1] = -labeled_idx[:, 1] + 1
    # labeled_idx[:, 3] = -labeled_idx[:, 3] + 1
    # labeled_idx[:, 4] = -labeled_idx[:, 4]

    splits = get_train_val_id_labels(labeled_idx, cfgs[0])
    results = []
    for cfg in cfgs:
        results.append({ "folds": [] })
    for fold, (train_pos, val_pos) in enumerate(splits):
        for i in range(len(cfgs)):
            if getattr(cfgs[i], "two_stage_tuning", False):
                artifacts = train_transition_aware_ueim_one_fold_two_stage(labeled_idx[train_pos], labeled_idx[val_pos], cfgs[i], fold_i=fold)
            else:
                artifacts = train_transition_aware_ueim_one_fold(labeled_idx[train_pos], labeled_idx[val_pos], cfgs[i], fold_i=fold)

            results[i]["folds"].append(artifacts)

    for i in range(len(cfgs)):
        if getattr(cfgs[i], "two_stage_tuning", False):
            folds_for_summary = [f["final"] for f in results[i]["folds"]]
        else:
            folds_for_summary = results[i]["folds"]
        results[i]["summary"] = summarize_cv_results(folds_for_summary)
        results[i]["cfg"] = asdict(cfgs[i])
        best_fold = get_best_fold(folds_for_summary, cfgs[i])
        results[i]["best_fold"] = best_fold
        best_fold_res = results[i]["folds"][best_fold]
        if cfgs[i].model_save_path is not None:
            with open(cfgs[i].model_save_path + ".pkl", "wb") as file:
                pickle.dump(results[i], file)
            if "final" in best_fold_res:
                torch.save(best_fold_res["final"]["model"].state_dict(), cfgs[i].model_save_path + ".pth")
            else:
                torch.save(best_fold_res["model"].state_dict(), cfgs[i].model_save_path + ".pth")
            print("  -> Best model saved for", cfgs[i].model_save_path)

    return results

def train_transition_aware_ueim_full(cfg):
    assert cfg.model_save_path != None and cfg.model_save_path != ""

    labeled_idx = METADATA[cfg.transition_type]["id_labels"].clone()

    if getattr(cfg, "two_stage_tuning", False):
        artifacts = train_transition_aware_ueim_one_fold_two_stage(labeled_idx, None, cfg)
    else:
        artifacts = train_transition_aware_ueim_one_fold(labeled_idx, None, cfg)
    results = {"cfg": asdict(cfg), "results": artifacts["final"] }

    with open(cfg.model_save_path + ".pkl", "wb") as file:
        pickle.dump(results, file)
    torch.save(results["results"]["model_state_dict"], cfg.model_save_path + ".pth")

    print("  -> Best model saved for", cfg.model_save_path)

    return results

class TransitionFusionTwoUEIMConfigFull:
    transition_type: str = "t3_t1"
    prev_type: str = ""
    curr_type: str = ""

    fixed_split: bool = True
    seed: int = 42
    n_splits: int = 5
    shuffle: bool = True
    batch_size: int = 4096
    mode: str = "cse"

    pretrained_prev_models: Optional[UnifiedEvidenceInteractionModel] = None
    pretrained_prev_self_models: Optional[UnifiedEvidenceInteractionModel] = None
    pretrained_curr_models: Optional[UnifiedEvidenceInteractionModel] = None

    use_prev_logit: bool = True
    use_curr_logit: bool = True
    use_summary_stats: bool = True

    # kept for compatibility with notebook cells
    use_transition_specific_stats: bool = False
    use_empirical_priors: bool = False
    empirical_pair_priors: Optional[Sequence[float]] = None

    use_prev_contrib: bool = False          # prev -> current target contrib
    use_curr_contrib: bool = False
    use_prev_self_logit: bool = True        # prev -> previous target logit for aux head
    use_prev_self_contrib: bool = False

    known_hidden: int = 8
    fusion_hidden: int = 64
    dropout: float = 0.0
    use_layernorm: bool = False

    # binary main head + pair aux head
    aux_pair_loss_weight: float = 0.3
    class_weights: Optional[Sequence[float]] = None

    two_stage_tuning: bool = True
    freeze_prev_stage1: bool = True
    freeze_curr_stage1: bool = True
    freeze_prev_self_stage1: bool = True

    epochs: int = 50
    epochs_stage1: int = 100
    epochs_stage2: int = 50
    lr: float = 3e-3
    lr_stage1: float = 3e-3
    lr_stage2: float = 1e-4
    weight_decay: float = 0.0
    pos_weight: Optional[float] = 1.0
    scheduler: Optional[str] = None

    early_stopping_patience: int = int(1e6)
    do_eval: bool = True
    monitor_metric: str = "pr_auc"
    model_save_path: Optional[str] = None
    model_name: str = ""

    # optional, not required
    prev_reliability_mix_known: float = 0.5
    prev_reliability_mix_learned: float = 0.5

    # add these fields into TransitionFusionTwoUEIMConfig
    do_temperature_scaling: bool = True
    inspect_reliability_after_train: bool = False

    def get_num_classes(self):
        if self.transition_type in ["t3_t1", "t3_t3"]:
            return 2
        elif self.transition_type == "t1_t3":
            return 3
        else:
            raise ValueError(f"Unsupported transition_type: {self.transition_type}")

def generate_to_cfg_setting_pair(s_id, prev_type, curr_type, mode, save_model, backbone, suffix=""):
    transition_type = prev_type + "_" + curr_type
    if curr_type == "t1":
        prev_pkl = pickle.load(open(f"checkpoints2/t3_[if_succ]_{backbone}_{mode}_baseline.pkl", "rb"))
        curr_pkl = pickle.load(open(f"checkpoints2/t3_t1_[if_succ]_{backbone}_{mode}_baseline.pkl", "rb"))
    else:
        if prev_type == "t1":
            prev_pkl = pickle.load(open(f"checkpoints2/t3_t1_[if_succ]_{backbone}_{mode}_baseline.pkl", "rb"))
            curr_pkl = pickle.load(open(f"checkpoints2/t1_t3_[if_succ]_{backbone}_{mode}_baseline.pkl", "rb"))
        else:
            prev_pkl = pickle.load(open(f"checkpoints2/t3_[if_succ]_{backbone}_{mode}_baseline.pkl", "rb"))
            curr_pkl = pickle.load(open(f"checkpoints2/t3_t3_[if_succ]_{backbone}_{mode}_baseline.pkl", "rb"))

    prev_model = prev_pkl["results"]["model"]
    curr_model = curr_pkl["results"]["model"]

    cfg = TransitionFusionTwoUEIMConfigFull(
        transition_type=transition_type,
        prev_type=prev_type,
        curr_type=curr_type,
        pretrained_prev_models=prev_model,
        pretrained_prev_self_models=copy.deepcopy(prev_model),
        pretrained_curr_models=curr_model,
        mode=mode,
        monitor_metric="pr_auc",
        pos_weight=1.0,
        do_eval=False,
    )

    # cfg.epochs_stage1 = 100
    # cfg.epochs_stage2 = 50
    cfg.lr_stage1 = 3e-3
    cfg.lr_stage2 = 3e-3

    cfg.use_prev_logit = True
    cfg.use_curr_logit = True
    cfg.use_summary_stats = True
    cfg.use_prev_self_logit = True

    cfg.use_prev_contrib = False
    cfg.use_curr_contrib = False
    cfg.use_prev_self_contrib = False


    cfg.class_weights = None

    cfg.do_temperature_scaling = True
    cfg.inspect_reliability_after_train = False

    if transition_type == "t3_t3":
        cfg.epochs_stage1 = 60
        cfg.epochs_stage2 = 30
    elif transition_type == "t1_t3":
        cfg.epochs_stage1 = 60
        cfg.epochs_stage2 = 10
    elif transition_type == "t3_t1":
        cfg.epochs_stage1 = 90
        cfg.epochs_stage2 = 30


    if s_id == 0:
        cfg.model_name = f"mtl_logits{backbone}"
    elif s_id == 8:
        cfg.use_prev_contrib = True
        cfg.use_curr_contrib = True
        cfg.use_prev_self_contrib = True
        cfg.aux_pair_loss_weight = 0.3 if transition_type == "t3_t3" else 0.5
        cfg.model_name = f"mtl_fullfusion"
    else:
        raise ValueError(f"Unsupported s_id: {s_id}")

    if save_model:
        cfg.model_save_path = f"checkpoints2/{transition_type}_[if_succ]_{s_id}_{mode}_{cfg.model_name}{suffix}"

    return cfg

def load_and_check_results(type_name, task_name, mode, i, suffix=""):
    file_name = f"checkpoints1/{type_name}_[{task_name}]_{i}_{mode}{suffix}.pkl"
    loaded = pickle.load(open(file_name, "rb"))
    assert loaded["cfg"]["type_name"] == type_name
    assert loaded["cfg"]["task_name"] == task_name
    assert loaded["cfg"]["mode"] == mode

    if i < 4:
        assert loaded["cfg"]["pos_weight"] == None
    elif i < 8:
        assert loaded["cfg"]["pos_weight"] == 2.0
    elif i < 10:
        assert loaded["cfg"]["pos_weight"] == 1.0
    elif i  == 10:
        assert loaded["cfg"]["pos_weight"] == 1.5
    elif i  == 11:
        assert loaded["cfg"]["pos_weight"] == 2.5
    else:
        assert loaded["cfg"]["pos_weight"] == 3.0

    if i in [2, 3, 6, 7, 9]:
        assert loaded["cfg"]["monitor_metric"] == "log_loss"
    else:
        assert loaded["cfg"]["monitor_metric"] == "pr_auc"

    if i in [0, 2, 4, 6]:
      assert loaded["cfg"]["two_stage_redundancy"] == False
      assert loaded["cfg"]["learn_corr_prior"] == True
      assert loaded["cfg"]["learn_recon_prior"] == True
      assert loaded["cfg"]["learn_redundancy_gate"] == False
      assert loaded["cfg"]["learn_rd_gate_bounds"] == False
    else:
      assert loaded["cfg"]["two_stage_redundancy"] == True

    # print("Lodaded ", file_name)
    return loaded

def load_all_cse_results():
    results = {}
    for type_name in ["t1", "t3"]:
        results[type_name] = {}
        for task_name in ["if_succ", "sig_succ", "big_fail"]:
            results[type_name][task_name] = []
            for i in range(cfg_num_settings):
                results[type_name][task_name].append(load_and_check_results(type_name, task_name, "cse", i))

    return results

def load_selected_settings_results():
    results = {}

    for trans_name in ["t3_t3", "t1_t3", "t3_t1"]:
        results[trans_name] = {}
        results[trans_name]["if_succ"] = pickle.load(open(f"checkpoints1/{trans_name}_[if_succ]_8_cse_mtl_fullfusion.pkl", "rb"))
        results[trans_name]["if_succ_flip"] = pickle.load(open(f"checkpoints1/{trans_name}_[if_succ_flip]_8_cse_baseline.pkl", "rb"))
        results[trans_name]["sig_succ"] = pickle.load(open(f"checkpoints1/{trans_name}_[sig_succ]_8_cse.pkl", "rb"))
        results[trans_name]["big_fail"] = pickle.load(open(f"checkpoints1/{trans_name}_[big_fail]_8_cse.pkl", "rb"))

    # results["t3_t1"]["sig_succ"] = pickle.load(open(f"checkpoints1/t1_[sig_succ]_4_cse_t3_t1.pkl", "rb"))
    # results["t3_t1"]["big_fail"] = pickle.load(open(f"checkpoints1/t1_[big_fail]_4_cse_t3_t1.pkl", "rb"))

    return results

def get_val_fold_ids_y():
    ideal_stop_ids = np.zeros(ml_np.shape[0], dtype=np.int32)
    ideal_cls_profit = np.zeros(ml_np.shape[0], dtype=np.float32)

    val_fold_ids_y = {}
    for trans_name in ["t3_t3", "t1_t3", "t3_t1"]:
        val_fold_ids_y[trans_name] = []
        labeled_idx = METADATA[trans_name]["id_labels"]
        splits = get_train_val_id_labels(labeled_idx, TrainConfig(fixed_split=True))
        for _, val_pos in splits:
            val_fold_ids_y[trans_name].append(labeled_idx[val_pos])

            ids = labeled_idx[val_pos, 2].cpu().numpy()
            ideal_stop_ids[ids] = score_stop_ids[ids - 1] + 1
            ideal_cls_profit[ids] = (kline_np[ideal_stop_ids[ids], K_CLOSE] - kline_np[ids, K_CLOSE]) * 100 / kline_np[ids, K_CLOSE] * np.sign(ml_np[ids] - ml_np[ids - 1])

    return val_fold_ids_y, ideal_stop_ids, ideal_cls_profit

def get_res_fold_i(res, i):
    if "final" in res["folds"][i]:
        return res["folds"][i]["final"]
    else:
        return res["folds"][i]

def precision_recall_with_filter_torch(
    targets,
    probs,
    thresholds,
    filter_mask,
):
    targets = torch.as_tensor(targets, dtype=torch.bool, device=device)         # [N]
    probs = torch.as_tensor(probs, dtype=torch.float32, device=device)          # [N]
    thresholds = torch.as_tensor(np.ascontiguousarray(thresholds), dtype=torch.float32, device=device)      # [T]

    filter_mask = torch.as_tensor(filter_mask, dtype=torch.bool, device=device)
    pred_mask = (probs.unsqueeze(0) >= thresholds.unsqueeze(1)) & filter_mask.unsqueeze(0)
    targets_exp = targets.unsqueeze(0)

    tp = (pred_mask & targets_exp).sum(dim=1).float()
    fp = (pred_mask & ~targets_exp).sum(dim=1).float()
    fn = (~pred_mask & targets_exp).sum(dim=1).float()

    filtered_precision = tp / (tp + fp)
    filtered_recall = tp / (tp + fn)

    filtered_precision = torch.nan_to_num(filtered_precision, nan=0.0)
    filtered_recall = torch.nan_to_num(filtered_recall, nan=0.0)

    return filtered_precision.cpu().numpy(), filtered_recall.cpu().numpy()

def print_confusion_matrix(cm, title=""):
    precision, recall = get_pr_rc_from_cm(cm)
    print(f"📉 Confusion Matrix {title}")
    print(f"              Predicted")
    print(f"              0     1")
    print(f"Actual 0  {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"       1  {cm[1,0]:5d}  {cm[1,1]:5d}")
    print(f"precision: {precision}, recall:{recall}")
    print("-" * 40)

def plot_precision_recall_curve_best_fold(result, result_thrsh=None, filter_cs_res=None, filter_cs_thrsh=None):
    plt.figure(figsize=(8, 5))

    best_fold_res =  get_res_fold_i(result, result["best_fold"])["results"]
    precisions, recalls, thresholds = precision_recall_curve(best_fold_res["targets"], best_fold_res["probs"])
    if result_thrsh is None:
        result_thrsh = best_fold_res["metrics"]["best_f1_threshold"]
    unfiltered_mask = best_fold_res["probs"] >= result_thrsh
    unfiltered_cm = confusion_matrix(best_fold_res["targets"], unfiltered_mask.astype(np.int64))
    print_confusion_matrix(unfiltered_cm, f"Unfiltered: threshold={result_thrsh}")
    plt.plot(thresholds, precisions[:-1], label="Precision", alpha=0.4)
    plt.plot(thresholds, recalls[:-1], label="Recall", alpha=0.4)

    if filter_cs_res is not None:
        filter_fold_res = get_res_fold_i(filter_cs_res, result["best_fold"])["results"]
        if filter_cs_thrsh is None:
            filter_cs_thrsh = filter_fold_res["metrics"]["best_f1_threshold"]

        filter_mask = filter_fold_res["probs"] > filter_cs_thrsh
        filtered_precisions, filtered_recalls = precision_recall_with_filter_torch(best_fold_res["targets"], best_fold_res["probs"], thresholds, filter_mask)

        filtered_mask = np.logical_and(unfiltered_mask, filter_mask)
        filtered_cm = confusion_matrix(best_fold_res["targets"], filtered_mask.astype(np.int64))
        print_confusion_matrix(filtered_cm, f"Filtered: threshold={result_thrsh}, cs_threshold={filter_cs_thrsh}")
        plt.plot(thresholds, filtered_precisions, label="F-Precision")
        plt.plot(thresholds, filtered_recalls, label="F-Recall")

    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision and Recall vs Threshold")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_score_distribution_best_fold(type_name, task_name, result_thrsh=None):
    result = selected_results[type_name][task_name]
    best_fold = result["best_fold"]
    best_fold_res =  get_res_fold_i(result, best_fold)["results"]
    if result_thrsh is None:
        result_thrsh = best_fold_res["metrics"]["best_f1_threshold"]

    pred_mask = best_fold_res["probs"] >= result_thrsh
    target_mask = best_fold_res["targets"] == 1

    fold_ids_y = val_fold_ids_y[type_name][best_fold]
    ids =  fold_ids_y[:, 0] if fold_ids_y.shape[1] == 2 else fold_ids_y[:, 2]
    scores = ml_fx_scores_np[ids.cpu().numpy()]
    tp_scores = scores[np.logical_and(target_mask, pred_mask)] # succ_scores
    fp_scores = scores[np.logical_and(~target_mask, pred_mask)] # fail_scores
    fn_scores = scores[np.logical_and(target_mask, ~pred_mask)]

def np_sigmoid(x):
    return 1/(1 + np.exp(-x))

def predict_logits_single(model, dataloader):
    model.eval()
    x = dataloader.dataset.x
    with torch.no_grad():
        logits = model(x).detach().cpu().numpy().reshape(-1)
    return logits

def get_val_simu_probs_fold_i(trans_name, fold_i):
    res = {}

    for task_name in ["if_succ", "if_succ_flip"]:
        fold_res = get_res_fold_i(selected_results[trans_name][task_name], fold_i)["results"]
        res[task_name] = {}
        res[task_name]["probs"] = fold_res["probs"]
        res[task_name]["best_f1_thresholds"] = fold_res["metrics"]["best_f1_threshold"]

    for task_name in ["sig_succ", "big_fail"]:
        run_result = selected_results[trans_name][task_name]
        mode = run_result["cfg"]["mode"]
        fold_atf = get_res_fold_i(run_result, fold_i)
        labeled_idx = val_fold_ids_y[trans_name][fold_i]
        test_loader = create_dataloader_single(labeled_idx[:, 2:4], fold_atf["evd_encoder"], mode, batch_size=4096, shuffle=False)
        logits = predict_logits_single(fold_atf["model"], test_loader)

        res[task_name] = {}
        res[task_name]["probs"] = np_sigmoid(logits)
        res[task_name]["best_f1_thresholds"] = fold_atf["results"]["metrics"]["best_f1_threshold"]

    return res

def get_simulation_probs_full():
    res = {}
    res["if_succ"] = { "probs": np.zeros(kline_np.shape[0], dtype=np.float32), "thresholds_mean":{} }
    res["if_succ_flip"] = { "probs": np.zeros(kline_np.shape[0], dtype=np.float32), "thresholds_mean": {} }
    res["sig_succ"] = { "probs": np.zeros(kline_np.shape[0], dtype=np.float32), "thresholds_mean": {} }
    res["big_fail"] = { "probs": np.zeros(kline_np.shape[0], dtype=np.float32), "thresholds_mean": {} }

    for trans_name in ["t3_t3", "t1_t3", "t3_t1"]:
        best_thrsh = []
        for fold_i in range(5):
            res_dict = get_val_simu_probs_fold_i(trans_name, fold_i)
            ids = val_fold_ids_y[trans_name][fold_i][:, 2].cpu().numpy()

            for task_name in ["if_succ", "if_succ_flip", "sig_succ", "big_fail"]:
                res[task_name]["probs"][ids] = res_dict[task_name]["probs"]
                best_thrsh.append(res_dict[task_name]["best_f1_thresholds"])
                res[task_name]["thresholds_mean"][trans_name] = float(np.mean(best_thrsh))

    simu_res = {}
    for trans_name in ["t3_t3", "t1_t3", "t3_t1"]:
        simu_res[trans_name] = { "probs": {}, "thresholds_mean": {} }

        ids_y = METADATA[trans_name]["id_labels"].cpu().numpy()
        ids = ids_y[:, 2]
        simu_res[trans_name]["ids_y"] = ids_y
        simu_res[trans_name]["scores"] =  ml_fx_scores_np[ids]
        simu_res[trans_name]["ideal_cls_profit"] =  ideal_cls_profit[ids]

        for task_name in ["if_succ", "if_succ_flip", "sig_succ", "big_fail"]:
            simu_res[trans_name]["probs"][task_name] = res[task_name]["probs"][ids]
            simu_res[trans_name]["thresholds_mean"][task_name] = res[task_name]["thresholds_mean"][trans_name]


    return simu_res

def plot_score_distribution_with_thrsh(trans_name, thresholds):

    if_succ_mask = simu_res_full[trans_name]["ids_y"][:,  3] == 1
    scores = simu_res_full[trans_name]["ideal_cls_profit"]
    # scores = ml_fx_scores_np[simu_res_full[trans_name]["ids_y"][:,  2]]

    simu_res = simu_res_full[trans_name]["probs"]
    pred_if = simu_res["if_succ"] >= thresholds["if_succ"]
    # pred_if = ((simu_res["if_succ"] >= thresholds["if_succ"]) & (simu_res["if_succ_flip"] < thresholds["if_succ_flip"]))
    # pred_sig = simu_res["sig_succ"] >= thresholds["sig_succ"]
    pred_sig = ((simu_res["sig_succ"] >= thresholds["sig_succ"]) & (simu_res["big_fail"] >= thresholds["big_fail"]))
    # pred_big = simu_res["big_fail"] >= thresholds["big_fail"]

    true_1_1 = np.logical_and(if_succ_mask, scores > 1.0)
    true_1_0 = np.logical_and(if_succ_mask, scores <= 1.0)

    mask_0_1_x = np.logical_and(~pred_if, pred_sig)
    mask_1_1_x = np.logical_and(pred_if, pred_sig)

    mask_1_1_x_tp = np.logical_and(true_1_1, mask_1_1_x)
    mask_1_1_x_fn = np.logical_and(true_1_1, ~mask_1_1_x)
    mask_1_1_x_but_1_0 = np.logical_and(true_1_0, mask_1_1_x)
    mask_1_1_x_but_0 = np.logical_and(~if_succ_mask, mask_1_1_x)

    overall_cm = confusion_matrix(true_1_1.astype(np.int64), mask_1_1_x.astype(np.int64))
    overall_precision, overall_recall = get_pr_rc_from_cm(overall_cm)
    # print_confusion_matrix(overall_cm, f"Overall: thr0={thresholds[0]}, thr1={thresholds[1]}")
    # print(f"Num fp as 'true10': {np.count_nonzero(mask_1_1_x_but_1_0)}")
    # print(f"Num fp as 'true0x': {np.count_nonzero(mask_1_1_x_but_0)}")

    if_succ_tp = np.logical_and(if_succ_mask, pred_if)
    # print(f"Num tp if_succ': {np.count_nonzero(if_succ_tp)}")
    if_succ_precision = np.count_nonzero(if_succ_tp) / float(np.count_nonzero(pred_if))
    sig_succ_precision = np.count_nonzero(mask_1_1_x_tp) / float(np.count_nonzero(np.logical_and(if_succ_tp, pred_sig)))
    # print(f"Precision if_succ: {if_succ_precision}")
    # print(f"Precision sig_succ: {sig_succ_precision}")

    # print_statistics_with_plot2(scores[mask_0_1_x], scores[mask_1_1_x], "01", "11", 100) # if_succ 0/1 有意义
    # print_statistics_with_plot2(scores[mask_1_1_x_fn], scores[mask_1_1_x_tp], "fn", "tp", 100) # tp larger, good
    # print_statistics_with_plot2(scores[mask_1_1_x_but_1_0], scores[mask_1_1_x_tp], "true10", "pred11", 100) # fp1 smaller
    # print_statistics_with_plot2(scores[mask_1_1_x_but_0], scores[mask_1_1_x_tp], "true0x", "pred11", 100)
    # print_statistics_with_plot2(scores[mask_1_1_x_but_0], scores[np.logical_and(~if_succ_mask, ~mask_1_1_x)], "11true0x", "~11true0x", 100)  # relatively big fail scores

    # mask_1_1_1 = np.logical_and(mask_1_1_x, pred_big)
    # mask_1_1_1 = np.logical_or(mask_1_1_x, pred_big)
    # overall_cm_1 = confusion_matrix(true_1_1.astype(np.int64), mask_1_1_1.astype(np.int64))
    # print_confusion_matrix(overall_cm_1, f"Overall: thr0={thresholds[0]}, thr1={thresholds[1]}, thr2={thresholds[2]}")
    enter_scores = simu_res_full[trans_name]["ideal_cls_profit"][mask_1_1_x]
    best_scores = ml_fx_scores_np[simu_res_full[trans_name]["ids_y"][mask_1_1_x, 2] - 1]

    print(f"Best mean: {best_scores.mean()}, std: {best_scores.std()}, quantiles 25/50/75th: {np.quantile(best_scores, [0.25, 0.5, 0.75])}")
    print(f"Ideal mean: {enter_scores.mean()}, std: {enter_scores.std()}, quantiles 25/50/75th: {np.quantile(enter_scores, [0.25, 0.5, 0.75])}")
    print(f"Ideal <= 0: {np.count_nonzero(enter_scores<=0) / float(len(enter_scores))}")
    print("=" * 60)

    print(f"Precision if_succ: {if_succ_precision}")
    print(f"Precision sig_succ: {sig_succ_precision}")
    print(f"Overall precision: {overall_precision}")
    print(f"Overall recall: {overall_recall}")
    print(f"Enter counts: {np.count_nonzero(mask_1_1_x)}")

def get_enter_scores(trans_name, thresholds):
    simu_res = simu_res_full[trans_name]["probs"]
    pred_enter = np.where(
        (simu_res["if_succ"] >= thresholds["if_succ"]) &
        (simu_res["sig_succ"] >= thresholds["sig_succ"]) &
        (simu_res["big_fail"] >= thresholds["big_fail"]))[0]
    scores = simu_res_full[trans_name]["ideal_cls_profit"][pred_enter]
    return scores

def find_threshold_enter_grid(trans_name, mean_min, ideal_neg_max):
    simu_thrsh = simu_res_full[trans_name]["thresholds_mean"].copy()
    best_score_sum = 0
    best_th0 = 0
    best_th1 = 0
    for thr0 in np.linspace(0.4, 0.99, num=60):
        simu_thrsh["if_succ"] = thr0
        for thr1 in np.linspace(0.4, 0.9, num=51):
            simu_thrsh["sig_succ"] = thr1
            scores = get_enter_scores(trans_name, simu_thrsh)
            if scores.mean() >= mean_min and np.count_nonzero(scores<=0) / float(len(scores)) <= ideal_neg_max and scores.sum() > best_score_sum:
                # print(scores.mean(), mean_min)
                best_th0 = thr0
                best_th1 = thr1
                best_score_sum = scores.sum()
    simu_thrsh["if_succ"] = best_th0
    simu_thrsh["sig_succ"] = best_th1
    print(best_th0, best_th1)
    return simu_thrsh

def get_signal_labels(enter_thresholds, stop_thresholds):
    sig_labels = np.zeros((END_KID), dtype=np.int8)
    up_enter_sigs = np.array([], dtype=np.int32)
    dw_enter_sigs = np.array([], dtype=np.int32)

    for trans_name in ["t3_t3", "t1_t3", "t3_t1"]:
        simu_res = simu_res_full[trans_name]["probs"]

        thresholds = stop_thresholds[trans_name]
        if stop_thresholds is not None:
            # pred_stop = np.where(
            #     ((simu_res["if_succ"] < thresholds["if_succ"]) |
            #     (simu_res["if_succ_flip"] >= thresholds["if_succ_flip"])) &
            #     (simu_res["big_fail"] >= thresholds["big_fail"]))[0]
            pred_stop = np.where(
                ((simu_res["if_succ_flip"] >= thresholds["if_succ_flip"])) &
                (simu_res["big_fail"] >= thresholds["big_fail"]))[0]
            # pred_stop = np.where(
            #     ((simu_res["if_succ"] < thresholds["if_succ"]) |
            #     (simu_res["if_succ_flip"] >= thresholds["if_succ_flip"])))[0]
            pred_stop_ids = simu_res_full[trans_name]["ids_y"][pred_stop, 2]
            up_stop_sigs = pred_stop_ids[np.where(ml_np[pred_stop_ids] - ml_np[pred_stop_ids - 1] <= 0)[0]]
            dw_stop_sigs = pred_stop_ids[np.where(ml_np[pred_stop_ids] - ml_np[pred_stop_ids - 1] > 0)[0]]
            sig_labels[up_stop_sigs] = 2
            sig_labels[dw_stop_sigs] = -2

        thresholds = enter_thresholds[trans_name]
        if enter_thresholds[trans_name] is not None:
            pred_enter = np.where(
                (simu_res["if_succ"] >= thresholds["if_succ"]) &
                (simu_res["sig_succ"] >= thresholds["sig_succ"]) &
                (simu_res["big_fail"] >= thresholds["big_fail"]))[0]
            pred_enter_ids = simu_res_full[trans_name]["ids_y"][pred_enter, 2]
            up_enter_sigs = np.append(up_enter_sigs, pred_enter_ids[np.where(ml_np[pred_enter_ids] - ml_np[pred_enter_ids - 1] >= 0)[0]])
            dw_enter_sigs = np.append(dw_enter_sigs, pred_enter_ids[np.where(ml_np[pred_enter_ids] - ml_np[pred_enter_ids - 1] < 0)[0]])
        sig_labels[up_enter_sigs] = 1
        sig_labels[dw_enter_sigs] = -1

    return up_enter_sigs, dw_enter_sigs, sig_labels

class PositionState(Enum):
    EMPTY = 0
    LONG = 1
    SHORT = 2

class MarketState(Enum):
    NORMAL = 0
    RISK_OFF = 1
    RECOVERY = 2

class TradeState(Enum):
    SL = 0
    TP = 1
    PENDING_TP2 = 2
    TP2 = 3
    SIG_FX = 4
    SIG_POST = 5
    PENDING_PASSIVE1 = 6
    PASSIVE1 = 7
    PASSIVE2 = 8
    TIMEOUT = 9
    NOT_FOUND = 10
    NONE = 11

class Trades:
    def __init__(self, entry_ids, entry_prs, sig_labels, is_up):
        self.num = len(entry_ids)
        self.sig_labels = sig_labels
        self.entry = entry_ids
        self.entry_pr = entry_prs

        self.is_up = is_up

        self.next_passive1_check = passive_stop_ids1[entry_ids - 1].copy()
        self.remained_pos = np.ones((self.num))
        self.profits = np.zeros((self.num))
        self.exit = np.zeros((self.num), dtype=np.int32)
        self.trade_state = np.array([TradeState.NONE.value] * self.num)

    def check_take_profit(self, indices, take_profit_rate, immediate_take=1.0):
        if self.is_up == 1:
            prices_tp = (1 + take_profit_rate) * kline_np[self.entry[indices] - 1, K_LOW]
            reach_tp = np.where(kline_np[self.exit[indices], K_HIGH] >= prices_tp)[0]
        else:
            prices_tp = (1 - take_profit_rate) * kline_np[self.entry[indices] - 1, K_HIGH]
            reach_tp = np.where(kline_np[self.exit[indices], K_LOW] <= prices_tp)[0]

        if len(reach_tp) > 0:
            ids = indices[reach_tp]
            self.profits[ids] = self.is_up * (prices_tp[reach_tp] - self.entry_pr[ids]) / self.entry_pr[ids]
            if immediate_take < 1.0:
                self.profits[ids] = self.profits[ids] * immediate_take
                self.remained_pos[ids] = 1 - immediate_take
            else:
                self.trade_state[ids] = TradeState.TP.value
                self.remained_pos[ids] = 0

    def check_stop_loss(self, indices, stop_loss_rate):
        if self.is_up == 1:
            reach_sl = np.where(kline_np[self.exit[indices], K_LOW] <= (1 - stop_loss_rate) * self.entry_pr[indices])[0]
        else:
            reach_sl = np.where(kline_np[self.exit[indices], K_HIGH] >= (1 + stop_loss_rate) * self.entry_pr[indices])[0]

        if len(reach_sl) > 0:
            ids = indices[reach_sl]
            self.profits[ids] += -stop_loss_rate * self.remained_pos[ids]
            self.remained_pos[ids] = 0
            self.trade_state[ids] = TradeState.SL.value

    def check_active_stop(self, indices):
        curr_sigs = self.sig_labels[self.exit[indices]]
        sig_fx = np.where(np.logical_or(curr_sigs == -1 * self.is_up, curr_sigs == 2 * self.is_up))[0]
        if len(sig_fx) > 0:
            ids = indices[sig_fx]
            self.profits[ids] += self.is_up * (kline_np[self.exit[ids], K_CLOSE] - self.entry_pr[ids]) / self.entry_pr[ids] * self.remained_pos[ids]
            self.remained_pos[ids] = 0
            self.trade_state[ids] = TradeState.SIG_FX.value

        # sig_post = np.nonzero(curr_sigs == -3)

    def pend_passive_stop1(self, indices):
        check_exit = self.exit[indices]
        if self.is_up:
            passive_stop = np.where((check_exit == self.next_passive1_check[indices]) & (kline_np[check_exit, K_LOW] < kline_np[self.entry[indices] -1, K_LOW]))[0]
        else:
            passive_stop = np.where((check_exit == self.next_passive1_check[indices]) & (kline_np[check_exit, K_HIGH] > kline_np[self.entry[indices] - 1, K_HIGH]))[0]
        if len(passive_stop) > 0:
            ids = indices[passive_stop]
            self.trade_state[ids] = TradeState.PENDING_PASSIVE1.value
            self.next_passive1_check[ids] = passive_stop_ids1[self.next_passive1_check[ids]].copy()

    def execute_passive_stop1(self):
        pending_passive1 = np.where(self.trade_state == TradeState.PENDING_PASSIVE1.value)[0]
        if len(pending_passive1) > 0:
            # if self.is_up:
            #     exits = self.exit[pending_passive1]
            #     passive_stop = pending_passive1[np.where((ms_np[exits] - ms_np[exits-1]) <= 0)[0]]
            #     passive_continue = pending_passive1[np.where((ms_np[exits] - ms_np[exits-1]) > 0)[0]]
            # else:
            #     exits = self.exit[pending_passive1]
            #     passive_stop = pending_passive1[np.where((ms_np[exits] - ms_np[exits-1]) >= 0)[0]]
            #     passive_continue = pending_passive1[np.where((ms_np[exits] - ms_np[exits-1]) < 0)[0]]
            # if len(passive_stop) > 0:
            #     self.profits[passive_stop] += self.is_up * (kline_np[self.exit[passive_stop], K_CLOSE] - self.entry_pr[passive_stop]) / self.entry_pr[passive_stop] * self.remained_pos[passive_stop]
            #     self.remained_pos[passive_stop] = 0
            #     self.trade_state[passive_stop] = TradeState.PASSIVE1.value
            # if len(passive_continue) > 0:
            #     self.next_passive1_check[passive_continue] = passive_stop_ids1[self.next_passive1_check[passive_continue]].copy()

            # print(pending_passive1.shape[0])
            passive_stop = pending_passive1
            self.profits[passive_stop] += self.is_up * (kline_np[self.exit[passive_stop], K_CLOSE] - self.entry_pr[passive_stop]) / self.entry_pr[passive_stop] * self.remained_pos[passive_stop]
            self.remained_pos[passive_stop] = 0
            self.trade_state[passive_stop] = TradeState.PASSIVE1.value

    def check_passive_stop2(self, indices):
        passive_stop = np.where(self.exit[indices] == passive_stop_ids2[self.entry[indices] - 1])[0]
        if len(passive_stop) > 0:
            ids = indices[passive_stop]
            self.profits[ids] += self.is_up * (kline_np[self.exit[ids], K_CLOSE] - self.entry_pr[ids]) / self.entry_pr[ids] * self.remained_pos[ids]
            self.remained_pos[ids] = 0
            self.trade_state[ids] = TradeState.PASSIVE2.value

    def set_timeout(self, indices):
        self.profits[indices] += self.is_up * (kline_np[self.exit[indices], K_CLOSE] - self.entry_pr[indices]) / self.entry_pr[indices] * self.remained_pos[indices]
        self.remained_pos[indices] = 0
        self.trade_state[indices] = TradeState.TIMEOUT.value

    def keep_only_found(self):
        found = np.where(self.trade_state != TradeState.NOT_FOUND.value)[0]
        self.num = len(found)
        self.entry = self.entry[found]
        self.entry_pr = self.entry_pr[found]

        self.remained_pos = self.remained_pos[found]
        self.profits = self.profits[found]
        self.profits = self.profits * 100
        self.exit = self.exit[found]
        self.trade_state = self.trade_state[found]

def simulate_trade_batch(up_enter_sigs, dw_enter_sigs, sig_labels, stop_loss=0.01, take_profit=0.01, immediate_tp=1.0):
    trades_up = Trades(up_enter_sigs, kline_np[up_enter_sigs, K_CLOSE], sig_labels,  1.0)
    trades_dw = Trades(dw_enter_sigs, kline_np[dw_enter_sigs, K_CLOSE], sig_labels, -1.0)

    dist = 1
    while True:
        invalid_up = np.nonzero((trades_up.trade_state == TradeState.NONE.value) & (trades_up.entry + dist >= sig_labels.shape[0]))
        if len(invalid_up) > 0:
            trades_up.trade_state[invalid_up] = TradeState.NOT_FOUND.value

        invalid_dw = np.nonzero((trades_dw.trade_state == TradeState.NONE.value) & (trades_dw.entry + dist >= sig_labels.shape[0]))
        if len(invalid_dw) > 0:
            trades_dw.trade_state[invalid_dw] = TradeState.NOT_FOUND.value

        unclosecd_up = np.where(trades_up.trade_state == TradeState.NONE.value)[0]
        unclosecd_dw = np.where(trades_dw.trade_state == TradeState.NONE.value)[0]
        if len(unclosecd_up) + len(unclosecd_dw) == 0:
            break

        if dist == 60:
            if len(unclosecd_up) > 0:
                trades_up.exit[unclosecd_up] = trades_up.entry[unclosecd_up] + dist
                trades_up.set_timeout(unclosecd_up)
            if len(unclosecd_dw) > 0:
                trades_dw.exit[unclosecd_dw] = trades_dw.entry[unclosecd_dw] + dist
                trades_dw.set_timeout(unclosecd_dw)
            break

        if len(unclosecd_up) > 0:
            trades_up.exit[unclosecd_up] = trades_up.entry[unclosecd_up] + dist
            trades_up.check_stop_loss(unclosecd_up, stop_loss)

            unclosecd_up = unclosecd_up[trades_up.trade_state[unclosecd_up] == TradeState.NONE.value]
            if len(unclosecd_up) > 0:
                # trades_up.check_take_profit(unclosecd_up, take_profit, immediate_tp)
                trades_up.check_active_stop(unclosecd_up)
                unclosecd_up = unclosecd_up[trades_up.trade_state[unclosecd_up] == TradeState.NONE.value]

            if len(unclosecd_up) > 0:
                trades_up.pend_passive_stop1(unclosecd_up)
                # trades_up.check_passive_stop2(unclosecd_up)
            trades_up.execute_passive_stop1()

        if len(unclosecd_dw) > 0:
            trades_dw.exit[unclosecd_dw] = trades_dw.entry[unclosecd_dw] + dist
            trades_dw.check_stop_loss(unclosecd_dw, stop_loss)

            unclosecd_dw = unclosecd_dw[trades_dw.trade_state[unclosecd_dw] == TradeState.NONE.value]
            if len(unclosecd_dw) > 0:
                # trades_dw.check_take_profit(unclosecd_dw, take_profit, immediate_tp)
                trades_dw.check_active_stop(unclosecd_dw)
                unclosecd_dw = unclosecd_dw[trades_dw.trade_state[unclosecd_dw] == TradeState.NONE.value]

            if len(unclosecd_dw) > 0:
                trades_dw.pend_passive_stop1(unclosecd_dw)
                trades_dw.check_passive_stop2(unclosecd_dw)
            trades_dw.execute_passive_stop1()

        dist += 1

    trades_up.keep_only_found()
    trades_dw.keep_only_found()
    # print(trades_up.num)
    # print(trades_dw.num)

    return trades_up, trades_dw

def get_off_pred_with_state(tradestate):
    return neg_but_ideal_pos[np.where(trades_up.trade_state[neg_but_ideal_pos] == tradestate.value)[0]]

def get_profit_mean_with_stop_thrsh(stop_thresholds):
    best_profit = 0
    up_enter_sigs, dw_enter_sigs, sig_labels = get_signal_labels(enter_thresholds, stop_thresholds)
    trades_up, trades_dw = simulate_trade_batch(up_enter_sigs, dw_enter_sigs, sig_labels)
    profit_mean = np.append(trades_up.profits, trades_dw.profits).mean()
    return profit_mean

def find_threshold_stop_grid():
    stop_thresholds = {"t1_t3": simu_res_full["t1_t3"]["thresholds_mean"].copy(), "t3_t3": simu_res_full["t3_t3"]["thresholds_mean"].copy(), "t3_t1": simu_res_full["t3_t1"]["thresholds_mean"].copy()}
    for trans_name in ["t3_t3", "t1_t3", "t3_t1"]:
        # stop_thresholds[trans_name]["if_succ"] += 0.6
        stop_thresholds[trans_name]["if_succ_flip"] += 0.2
    profit_mean = get_profit_mean_with_stop_thrsh(stop_thresholds)
    print(profit_mean)

def find_threshold_stop_grid(
    step_sizes=(0.02, 0.01, 0.005),
    n_samples=300,
    use_sig_succ=False,
    verbose=True,
    print_every=200,
    seed=42,
):
    rng = np.random.default_rng(seed)

    stop_thresholds = {
        "t1_t3": simu_res_full["t1_t3"]["thresholds_mean"].copy(),
        "t3_t3": simu_res_full["t3_t3"]["thresholds_mean"].copy(),
        "t3_t1": simu_res_full["t3_t1"]["thresholds_mean"].copy(),
    }

    task_names = ["if_succ_flip", "big_fail"]
    if use_sig_succ:
        task_names.append("if_succ")
        task_names.append("sig_succ")

    pair_names = ["t1_t3", "t3_t3", "t3_t1"]
    dims = [(pair_name, task_name) for pair_name in pair_names for task_name in task_names]

    def nested_to_vector(threshold_dict):
        return np.array([threshold_dict[p][t] for p, t in dims], dtype=float)

    def vector_to_nested(vec, base_dict):
        out = copy.deepcopy(base_dict)
        for i, (p, t) in enumerate(dims):
            out[p][t] = float(vec[i])
        return out

    def format_thresholds(threshold_dict):
        parts = []
        for p in pair_names:
            sub = []
            for t in task_names:
                sub.append(f"{t}={threshold_dict[p][t]:.4f}")
            parts.append(f"{p}: {{{', '.join(sub)}}}")
        return " | ".join(parts)

    eval_count = 0

    def evaluate(vec):
        nonlocal eval_count
        eval_count += 1

        candidate = vector_to_nested(vec, stop_thresholds)

        up_enter_sigs, dw_enter_sigs, sig_labels = get_signal_labels(
            enter_thresholds, candidate
        )
        trades_up, trades_dw = simulate_trade_batch(
            up_enter_sigs,
            dw_enter_sigs,
            sig_labels
        )

        profits = np.append(trades_up.profits, trades_dw.profits)
        if len(profits) == 0:
            profit_mean = -np.inf
        else:
            profit_mean = profits.mean()

        if verbose and print_every is not None and eval_count % print_every == 0:
            print(f"[eval {eval_count}] profit={profit_mean:.6f}")
            print(format_thresholds(candidate))

        return profit_mean, candidate

    current_vec = nested_to_vector(stop_thresholds)
    best_profit, best_thresholds = evaluate(current_vec)

    if verbose:
        print(f"[start] eval={eval_count} best_profit={best_profit:.6f}")
        print(format_thresholds(best_thresholds))

    for step in step_sizes:
        if verbose:
            print(f"\n=== step size: {step:.4f} ===")

        local_best_profit = best_profit
        local_best_vec = current_vec.copy()

        candidates = [current_vec.copy()]
        for _ in range(n_samples):
            delta = rng.uniform(-step, step, size=len(dims))
            cand_vec = np.clip(current_vec + delta, 0.0, 1.0)
            candidates.append(cand_vec)

        for i, cand_vec in enumerate(candidates, start=1):
            profit, candidate = evaluate(cand_vec)

            if profit > local_best_profit:
                local_best_profit = profit
                local_best_vec = cand_vec.copy()
                best_thresholds = candidate

                if verbose:
                    print(
                        f"[new best] eval={eval_count} "
                        f"step={step:.4f} sample={i}/{len(candidates)} "
                        f"profit={profit:.6f}"
                    )
                    print(format_thresholds(candidate))

        current_vec = local_best_vec
        best_profit = local_best_profit

        if verbose:
            print(f"[step done] step={step:.4f} best_profit={best_profit:.6f}")
            print(format_thresholds(best_thresholds))

    if verbose:
        print("\n=== final best ===")
        print(f"total_evals={eval_count} best_profit={best_profit:.6f}")
        print(format_thresholds(best_thresholds))

    return best_thresholds

def simulate_enter_stop_val(enter_thresholds, stop_thresholds, stop_use_4=True, stop_loss=0.01, take_profit=0.01):
    simu_res_used = {
        "t1": simu_res_4["t1"]["res"],
        "t3": simu_res_4["t3"]["res"] if stop_use_4 else simu_res_8["t3"]["res"],
        }
    enter_ids = torch.zeros((0), dtype=torch.int32, device=device)
    stop_ids = torch.zeros((0), dtype=torch.int32, device=device)
    all_fx_size = 0
    for type_name in ["t1", "t3"]:
        for fold_i in range(5):
            fold_res = simu_res_used[type_name][fold_i]

            enter_mask = np.logical_and(fold_res["res_np"][:, 0] >= enter_thresholds[type_name][0], fold_res["res_np"][:, 1] >= enter_thresholds[type_name][1])
            enter_ids = torch.cat((enter_ids, fold_res["ids"][enter_mask]), dim=0)

            stop_mask = np.logical_and(fold_res["res_np"][:, 0] >= stop_thresholds[type_name][0], fold_res["res_np"][:, 2] >= stop_thresholds[type_name][2])
            stop_ids = torch.cat((stop_ids, fold_res["ids"][stop_mask]), dim=0)
            all_fx_size += fold_res["ids"].shape[0]

    print(stop_ids.shape)
    print(all_fx_size)
    up_enters = enter_ids[BOT_FX_MASK[enter_ids - 1]].cpu().numpy()
    dw_enters = enter_ids[TOP_FX_MASK[enter_ids - 1]].cpu().numpy()
    up_stops = stop_ids[TOP_FX_MASK[stop_ids - 1]].cpu().numpy()
    dw_stops = stop_ids[BOT_FX_MASK[stop_ids - 1]].cpu().numpy()

    prices = kline_np[:END_KID, :]
    sig_labels = np.zeros((END_KID), dtype=np.int8)
    sig_labels[up_stops] = 2
    sig_labels[dw_stops] = -2
    sig_labels[up_enters] = 1
    sig_labels[dw_enters] = -1
    unclosecd_up = copy.deepcopy(up_enters)
    unclosecd_dw = copy.deepcopy(dw_enters)
    trade_enter_up = np.array([], dtype=np.int32)
    trade_stop_up = np.array([], dtype=np.int32)
    trade_enter_dw = np.array([], dtype=np.int32)
    trade_stop_dw = np.array([], dtype=np.int32)
    sl_mask_up = np.array([], dtype=np.bool)
    sl_mask_dw = np.array([], dtype=np.bool)
    tp_mask_up = np.array([], dtype=np.bool)
    tp_mask_dw = np.array([], dtype=np.bool)
    dist = 1

    while True:
        # print(dist)
        if unclosecd_up.shape[0] > 0:
            unclosecd_up = unclosecd_up[unclosecd_up + dist < sig_labels.shape[0]]
        if unclosecd_dw.shape[0] > 0:
            unclosecd_dw = unclosecd_dw[unclosecd_dw + dist < sig_labels.shape[0]]
        if unclosecd_up.shape[0] + unclosecd_dw.shape[0] == 0:
            break
        if dist == 30:
            sl_mask_up = np.append(sl_mask_up, [False] * len(unclosecd_up))
            sl_mask_dw = np.append(sl_mask_dw, [False] * len(unclosecd_dw))
            tp_mask_up = np.append(tp_mask_up, [False] * len(unclosecd_up))
            tp_mask_dw = np.append(tp_mask_dw, [False] * len(unclosecd_dw))
            trade_enter_up = np.append(trade_enter_up, unclosecd_up)
            trade_stop_up = np.append(trade_stop_up, unclosecd_up + dist)
            trade_enter_dw = np.append(trade_enter_dw, unclosecd_dw)
            trade_stop_dw = np.append(trade_stop_dw, unclosecd_dw + dist)
            break

        if unclosecd_up.shape[0] > 0:
            next_check = unclosecd_up + dist
            stop_loss_check = prices[next_check, K_LOW] <= (1 - stop_loss) * prices[unclosecd_up, K_CLOSE]
            take_profit_check = prices[next_check, K_HIGH] >= (1 + take_profit) * prices[unclosecd_up, K_LOW]

            active_stop_check = np.logical_or(sig_labels[next_check] == -1, sig_labels[next_check] == 2)
            passive_stop_check = (next_check == passive_stop_ids1[unclosecd_up - 1])

            # any_stop = (stop_loss_check | active_stop_check | passive_stop_check)
            any_stop = (stop_loss_check | take_profit_check | active_stop_check | passive_stop_check)

            sl_mask_up = np.append(sl_mask_up, stop_loss_check[any_stop])
            tp_mask_up = np.append(tp_mask_up, (take_profit_check[any_stop]) & ((~stop_loss_check)[any_stop]))
            trade_enter_up = np.append(trade_enter_up, unclosecd_up[any_stop])
            trade_stop_up = np.append(trade_stop_up, next_check[any_stop])
            unclosecd_up = unclosecd_up[~any_stop]
            # print("closecd_up:", any_stop.shape[0])

        if unclosecd_dw.shape[0] > 0:
            next_check = unclosecd_dw + dist
            stop_loss_check = prices[next_check, K_HIGH] >= (1 + stop_loss) * prices[unclosecd_dw, K_CLOSE]
            take_profit_check = prices[next_check, K_LOW] <= (1 - take_profit) * prices[unclosecd_dw, K_HIGH]
            active_stop_check = np.logical_or(sig_labels[next_check] == 1, sig_labels[next_check] == -2)
            passive_stop_check = (next_check == passive_stop_ids1[unclosecd_dw - 1])

            # any_stop = (stop_loss_check | active_stop_check | passive_stop_check)
            any_stop = (stop_loss_check | take_profit_check | active_stop_check | passive_stop_check)

            sl_mask_dw = np.append(sl_mask_dw, stop_loss_check[any_stop])
            tp_mask_dw = np.append(tp_mask_dw, (take_profit_check[any_stop]) & ((~stop_loss_check)[any_stop]))
            trade_enter_dw = np.append(trade_enter_dw, unclosecd_dw[any_stop])
            trade_stop_dw = np.append(trade_stop_dw, next_check[any_stop])
            unclosecd_dw = unclosecd_dw[~any_stop]
            # print("closecd_dw:", any_stop.shape[0])

        dist += 1
        # break

    print(trade_enter_up.shape[0], trade_stop_up.shape[0])
    print(trade_enter_dw.shape[0], trade_stop_dw.shape[0])

    return trade_enter_up, trade_stop_up, trade_enter_dw, trade_stop_dw, sl_mask_up, sl_mask_dw, tp_mask_up, tp_mask_dw
