"""Metrics used by the notebook training pipeline."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)


def compute_brier_score(y_true, prob) -> float:
    y_true = np.asarray(y_true).astype(float)
    prob = np.asarray(prob).astype(float)
    return float(np.mean((prob - y_true) ** 2))


def compute_ece_10(y_true, prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(float)
    prob = np.asarray(prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not np.any(mask):
            continue
        ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - prob[mask].mean())
    return float(ece)


def get_pr_rc_from_cm(cm):
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall


def find_best_f1(y_true, probs):
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best_idx = int(np.nanargmax(f1))
    best_thr = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    best_cm = confusion_matrix(y_true, (probs > best_thr).astype(np.int64), labels=[0, 1])
    best_precision, best_recall = get_pr_rc_from_cm(best_cm)
    return float(f1[best_idx]), best_thr, best_precision, best_recall, best_cm


def compute_binary_cm_metrics_from_cm(cm):
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    precision_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_pos = sensitivity
    recall_neg = specificity
    f1_pos = 2 * precision_pos * recall_pos / (precision_pos + recall_pos) if precision_pos + recall_pos > 0 else 0.0
    f1_neg = 2 * precision_neg * recall_neg / (precision_neg + recall_neg) if precision_neg + recall_neg > 0 else 0.0
    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float(0.5 * (sensitivity + specificity)),
        "macro_precision": float(0.5 * (precision_pos + precision_neg)),
        "macro_recall": float(0.5 * (recall_pos + recall_neg)),
        "macro_f1": float(0.5 * (f1_pos + f1_neg)),
    }


def compute_threshold_metrics(y_true, prob, threshold: float):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {"pred": pred, "cm": cm, "mcc": float(matthews_corrcoef(y_true, pred)), **compute_binary_cm_metrics_from_cm(cm)}


def find_best_balanced_threshold_fast(y_true, prob):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)
    order = np.argsort(-prob, kind="mergesort")
    y = y_true[order]
    thresholds = prob[order]
    total_pos = int((y == 1).sum())
    total_neg = int((y == 0).sum())
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    fn = total_pos - tp
    tn = total_neg - fp
    sensitivity = tp / np.maximum(tp + fn, 1)
    specificity = tn / np.maximum(tn + fp, 1)
    bal_acc = 0.5 * (sensitivity + specificity)
    best_idx = int(np.nanargmax(bal_acc))
    best_thr = float(thresholds[best_idx])
    pack = compute_threshold_metrics(y_true, prob, best_thr)
    return float(bal_acc[best_idx]), best_thr, pack


def compute_binary_metrics(y_val, val_prob):
    y_val = np.asarray(y_val).astype(int)
    val_prob = np.asarray(val_prob).astype(float)
    best_f1, best_thr, best_precision, best_recall, best_cm = find_best_f1(y_val, val_prob)
    return {
        "pr_auc": float(average_precision_score(y_val, val_prob)),
        "roc_auc": float(roc_auc_score(y_val, val_prob)),
        "brier": compute_brier_score(y_val, val_prob),
        "ece_10": compute_ece_10(y_val, val_prob),
        "log_loss": float(log_loss(y_val, val_prob, labels=[0, 1])),
        "best_f1": best_f1,
        "best_f1_threshold": best_thr,
        "best_f1_cm": best_cm,
        "best_f1_precision": best_precision,
        "best_f1_recall": best_recall,
    }


def compute_fold_metrics_balanced(y_val, val_prob):
    val_pred_05 = (val_prob >= 0.5).astype(int)
    metrics = compute_binary_metrics(y_val, val_prob)
    thr05_metrics = compute_threshold_metrics(y_val, val_prob, threshold=0.5)
    best_bal_acc, best_bal_thr, best_bal_pack = find_best_balanced_threshold_fast(y_val, val_prob)
    metrics.update({
        "thr05_specificity": float(thr05_metrics["specificity"]),
        "thr05_sensitivity": float(thr05_metrics["sensitivity"]),
        "thr05_balanced_accuracy": float(thr05_metrics["balanced_accuracy"]),
        "thr05_macro_f1": float(thr05_metrics["macro_f1"]),
        "thr05_mcc": float(thr05_metrics["mcc"]),
        "thr05_cm": thr05_metrics["cm"],
        "best_balanced_accuracy": float(best_bal_acc),
        "best_balanced_threshold": float(best_bal_thr),
        "best_balanced_specificity": float(best_bal_pack["specificity"]),
        "best_balanced_sensitivity": float(best_bal_pack["sensitivity"]),
        "best_balanced_macro_f1": float(best_bal_pack["macro_f1"]),
        "best_balanced_mcc": float(best_bal_pack["mcc"]),
        "best_balanced_cm": best_bal_pack["cm"],
    })
    return {"probs": val_prob, "pred_05": val_pred_05, "metrics": metrics}


def summarize_cv_results(fold_artifacts):
    scalar_keys = [
        "pr_auc", "roc_auc", "brier", "ece_10", "log_loss", "best_f1",
        "best_f1_precision", "best_f1_recall", "best_balanced_accuracy",
        "best_balanced_macro_f1", "best_balanced_mcc",
    ]
    fold_metrics = [fold["results"]["metrics"] for fold in fold_artifacts]
    summary = {}
    for key in scalar_keys:
        vals = [m[key] for m in fold_metrics if key in m and np.isscalar(m[key]) and np.isfinite(m[key])]
        summary[key + "_mean"] = float(np.mean(vals)) if vals else np.nan
        summary[key + "_std"] = float(np.std(vals)) if vals else np.nan
    return summary


def get_best_fold(fold_artifacts, cfg) -> int:
    values = [fold["results"]["metrics"][cfg.monitor_metric] for fold in fold_artifacts]
    return int(np.argmax(values))
