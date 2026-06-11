"""Redundancy score helpers used when training UEIM models."""

from __future__ import annotations

import torch


@torch.no_grad()
def compute_abs_corr_matrix_torch(x: torch.Tensor) -> torch.Tensor:
    corr = torch.corrcoef(x.float().T)
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0).abs()
    corr.fill_diagonal_(0.0)
    return corr


@torch.no_grad()
def compute_mean_abs_corr_scores_torch(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x = x.float()
    centered = x - x.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    z = centered / std
    corr = (z.transpose(0, 1) @ z) / max(x.shape[0], 1)
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr.fill_diagonal_(0.0)
    return corr.abs().mean(dim=1).clamp(0.0, 1.0)


@torch.no_grad()
def compute_linear_reconstructability_scores_torch(x: torch.Tensor, ridge: float = 1e-3, eps: float = 1e-8) -> torch.Tensor:
    x = x.float()
    n_features = x.shape[1]
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    z = (x - mean) / std
    scores = torch.zeros(n_features, dtype=z.dtype, device=z.device)
    eye_cache = {}

    for feature_idx in range(n_features):
        mask = torch.ones(n_features, dtype=torch.bool, device=z.device)
        mask[feature_idx] = False
        y = z[:, feature_idx:feature_idx + 1]
        design = z[:, mask]
        width = design.shape[1]
        if width not in eye_cache:
            eye_cache[width] = torch.eye(width, device=z.device, dtype=z.dtype)
        beta = torch.linalg.solve(design.transpose(0, 1) @ design + ridge * eye_cache[width], design.transpose(0, 1) @ y)
        y_hat = design @ beta
        ss_res = torch.sum((y - y_hat) ** 2)
        ss_tot = torch.sum((y - y.mean()) ** 2).clamp_min(eps)
        scores[feature_idx] = torch.clamp(1.0 - ss_res / ss_tot, 0.0, 1.0).squeeze()
    return scores


@torch.no_grad()
def compute_redundancy_score_parts_torch(x: torch.Tensor, ridge: float = 1e-3, recon_mode: str = "raw", eps: float = 1e-8):
    if recon_mode not in {"raw", "extra"}:
        raise ValueError("recon_mode must be 'raw' or 'extra'.")
    corr_score = compute_mean_abs_corr_scores_torch(x, eps=eps)
    reconstructability_score = compute_linear_reconstructability_scores_torch(x, ridge=ridge, eps=eps)
    recon_used_score = reconstructability_score if recon_mode == "raw" else (reconstructability_score - corr_score).clamp(0.0, 1.0)
    return {
        "corr_score": corr_score,
        "reconstructability_score": reconstructability_score,
        "recon_used_score": recon_used_score,
    }
