"""CUDA-friendly batch feature helpers copied from the training notebook.

These functions intentionally use ``*_batch`` names so they do not collide with the
single-point live feature path in ``feature_engineer.py`` and ``macd_calculator.py``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


K_T = 0
K_LOW = 1
K_HIGH = 2
K_OPEN = 3
K_CLOSE = 4
K_VOLUME = 5


def create_range_mask_batch(n: int, start_ids: torch.Tensor, end_ids: torch.Tensor, end_included: bool = True) -> torch.Tensor:
    if start_ids.numel() == 0:
        return torch.zeros(n, dtype=torch.bool, device=start_ids.device)
    offset = 1 if end_included else 0
    indices = torch.cat([start_ids.long(), (end_ids + offset).long()]).clamp(0, n)
    values = torch.cat([
        torch.ones_like(start_ids, dtype=torch.long),
        -torch.ones_like(end_ids, dtype=torch.long),
    ])
    changes = torch.zeros(n + 1, dtype=torch.long, device=start_ids.device)
    changes.index_add_(0, indices, values)
    return changes.cumsum(0)[:n] > 0


def create_range_mask_iterative_batch(n: int, start_ids: torch.Tensor, end_ids: torch.Tensor, end_included: bool = True) -> torch.Tensor:
    if start_ids.shape[0] != end_ids.shape[0]:
        raise ValueError("start_ids and end_ids must have the same length.")
    mask = torch.zeros(n, dtype=torch.bool, device=start_ids.device)
    dist = 0
    comparator = torch.le if end_included else torch.lt
    while True:
        valid_next_start = start_ids[comparator(start_ids + dist, end_ids)]
        if valid_next_start.numel() == 0:
            break
        mask[valid_next_start + dist] = True
        dist += 1
    return mask


def get_fx_mask_batch(values: torch.Tensor, top: bool | None = None) -> torch.Tensor:
    curr = values[1:-1]
    fx_left = curr - values[:-2]
    fx_right = curr - values[2:]
    if top is None:
        mask = (fx_left * fx_right >= 0) & (fx_right != 0)
    elif top:
        mask = (fx_left * fx_right >= 0) & (fx_right > 0)
    else:
        mask = (fx_left * fx_right >= 0) & (fx_right < 0)
    return F.pad(mask, (1, 1), value=False)


def get_dist_to_last_batch(n: int, init_indices: torch.Tensor) -> torch.Tensor:
    dist_to_last = torch.full((n,), -1, dtype=torch.int32, device=init_indices.device)
    if init_indices.numel() == 0:
        return dist_to_last
    dist_to_last[init_indices.long()] = 0
    dist = 1
    while True:
        idx = ((dist_to_last[:-1] != -1) & (dist_to_last[1:] == -1)).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            break
        dist_to_last[idx + 1] = dist
        dist += 1
    return dist_to_last


def get_dist_to_last_cross_batch(sequence: torch.Tensor) -> torch.Tensor:
    sign_change = torch.zeros(sequence.shape[0], dtype=torch.int32, device=sequence.device)
    sign_change[1:] = torch.sign(sequence[1:]).int() - torch.sign(sequence[:-1]).int()
    crosses = (sign_change.abs() == 2).nonzero(as_tuple=True)[0]
    return get_dist_to_last_batch(sequence.shape[0], crosses)


def get_slice_extrema_dist_batch(values: torch.Tensor, start_ids: torch.Tensor, end_ids: torch.Tensor, min_extrema: bool = True) -> torch.Tensor:
    if start_ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    lengths = (end_ids - start_ids).long()
    max_len = int(lengths.max().item())
    row_offsets = torch.arange(max_len, device=values.device).expand(start_ids.shape[0], -1)
    all_indices = start_ids.long().unsqueeze(1) + row_offsets
    valid = row_offsets < lengths.unsqueeze(1)
    gathered = values[all_indices.clamp(0, values.shape[0] - 1)]
    fill_value = float("inf") if min_extrema else float("-inf")
    masked_values = torch.where(valid, gathered, torch.full_like(gathered, fill_value))
    return masked_values.argmin(dim=1) if min_extrema else masked_values.argmax(dim=1)


def get_slice_mean_batch(values: torch.Tensor, start_ids: torch.Tensor, end_ids: torch.Tensor) -> torch.Tensor:
    if start_ids.numel() == 0:
        return torch.empty(0, dtype=values.dtype, device=values.device)
    lengths = (end_ids - start_ids).long().clamp_min(1)
    max_len = int(lengths.max().item())
    row_offsets = torch.arange(max_len, device=values.device).expand(start_ids.shape[0], -1)
    all_indices = start_ids.long().unsqueeze(1) + row_offsets
    valid = row_offsets < lengths.unsqueeze(1)
    gathered = values[all_indices.clamp(0, values.shape[0] - 1)]
    return torch.where(valid, gathered, torch.zeros_like(gathered)).sum(dim=1) / lengths.to(values.dtype)


def get_up_down_cross_segments_batch(macd: torch.Tensor):
    sign_change = torch.zeros(macd.shape[0], dtype=torch.int32, device=macd.device)
    sign_change[1:] = torch.sign(macd[1:]).int() - torch.sign(macd[:-1]).int()
    up_cross = (sign_change == 2).nonzero(as_tuple=True)[0]
    down_cross = (sign_change == -2).nonzero(as_tuple=True)[0]
    if up_cross.numel() == 0 or down_cross.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=macd.device)
        return empty, empty, empty, empty, empty

    all_crosses = torch.sort(torch.cat([up_cross, down_cross])).values
    if down_cross[0] < up_cross[0]:
        down_start = down_cross[:-1] if down_cross.shape[0] > up_cross.shape[0] else down_cross
        down_end = up_cross
        up_start = up_cross if down_cross.shape[0] > up_cross.shape[0] else up_cross[:-1]
        up_end = down_cross[1:]
    else:
        down_start = down_cross
        down_end = up_cross[1:] if up_cross.shape[0] > down_cross.shape[0] else up_cross[1:]
        up_start = up_cross[:-1] if up_cross.shape[0] > down_cross.shape[0] else up_cross
        up_end = down_cross
    min_len = min(down_start.numel(), down_end.numel(), up_start.numel(), up_end.numel())
    return down_start[:min_len], down_end[:min_len], up_start[:min_len], up_end[:min_len], all_crosses


def get_dist2x_pra_interpolates_batch(macd: torch.Tensor, kline_pt: torch.Tensor):
    n = macd.shape[0]
    down_start, down_end, up_start, up_end, all_crosses = get_up_down_cross_segments_batch(macd)
    dist2x = torch.full((n,), -1, dtype=torch.int32, device=macd.device)
    prev_pra_ids = torch.zeros(n, dtype=torch.int32, device=macd.device)
    interp_price = torch.zeros(n, dtype=torch.float32, device=macd.device)
    if all_crosses.numel() == 0:
        return dist2x, prev_pra_ids, interp_price

    neg_pra_ids = get_slice_extrema_dist_batch(kline_pt[:, K_LOW], down_start, down_end, min_extrema=True) + down_start
    pos_pra_ids = get_slice_extrema_dist_batch(kline_pt[:, K_HIGH], up_start, up_end, min_extrema=False) + up_start
    interp_price[neg_pra_ids] = kline_pt[neg_pra_ids, K_LOW]
    interp_price[pos_pra_ids] = kline_pt[pos_pra_ids, K_HIGH]
    prev_pra_ids[down_end] = neg_pra_ids.int()
    prev_pra_ids[up_end] = pos_pra_ids.int()
    dist2x[all_crosses] = 0

    dist = 1
    while True:
        idx = ((dist2x[:-1] != -1) & (dist2x[1:] == -1)).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            break
        dist2x[idx + 1] = dist
        prev_pra_ids[idx + 1] = prev_pra_ids[idx]
        dist += 1
    return dist2x, prev_pra_ids, interp_price
