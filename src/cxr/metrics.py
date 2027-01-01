"""Evaluation metrics with confidence intervals and calibration (NumPy + scikit-learn only)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

LABELS = {"auc": "AUC", "accuracy": "Accuracy", "f1": "F1", "sensitivity": "Sensitivity",
          "specificity": "Specificity", "ppv": "PPV", "npv": "NPV"}


def youden_threshold(y_true, y_prob) -> float:
    """Threshold maximising sensitivity + specificity - 1 (chosen on VALIDATION data only)."""
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return float(min(thr[int(np.argmax(tpr - fpr))], 1.0))


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "ppv": float(tp / (tp + fp)) if tp + fp else 0.0,
        "npv": float(tn / (tn + fn)) if tn + fn else 0.0,
    }


def bootstrap_ci(y_true, y_prob, threshold: float, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """95% confidence intervals by resampling the test set with replacement."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        for k, v in binary_metrics(y_true[idx], y_prob[idx], threshold).items():
            samples.setdefault(k, []).append(v)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in samples.items()}


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE: average gap between predicted probability and observed frequency (0 = perfect)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (y_prob > edges[i]) & (y_prob <= edges[i + 1]) if i else (y_prob >= 0) & (y_prob <= edges[1])
        if in_bin.any():
            ece += in_bin.mean() * abs(y_true[in_bin].mean() - y_prob[in_bin].mean())
    return float(ece)


def reliability_curve(y_true, y_prob, n_bins: int = 10):
    """(mean predicted probability, observed frequency) per bin, for a reliability diagram."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.clip((y_prob * n_bins).astype(int), 0, n_bins - 1)
    conf, freq = [], []
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            conf.append(float(y_prob[sel].mean()))
            freq.append(float(y_true[sel].mean()))
    return np.array(conf), np.array(freq)


def energy_inside(heat: np.ndarray, mask: np.ndarray) -> float:
    """Share of the Grad-CAM energy that falls inside the mask (1.0 = all of it)."""
    total = float(heat.sum())
    return float(heat[mask.astype(bool)].sum() / total) if total > 0 else float("nan")


def format_with_ci(point: dict, ci: dict) -> str:
    lines = ["| Metric | Value | 95% CI |", "|---|---|---|"]
    for k, v in point.items():
        lo, hi = ci.get(k, (float("nan"), float("nan")))
        lines.append(f"| {LABELS.get(k, k)} | {v:.3f} | [{lo:.3f}, {hi:.3f}] |")
    return "\n".join(lines)
