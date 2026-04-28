"""
Evaluation Metrics
===================
Implements all metrics reported in the paper:

    - Accuracy Rate (AR)              — Eq. (19)
    - Corrected Error Rate (CER)      — Eq. (20)
    - Spearman's Rank Correlation Coefficient (SRCC)
    - Precision, Recall, F1-score (macro/weighted)

The three-way decision regions are:
    POS(X)  — high anxiety (class predicted as positive)
    BND(X)  — boundary / uncertain
    NEG(X)  — low anxiety (class predicted as negative)
"""

import numpy as np
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from typing import Tuple, Dict, List


# ── Three-way decision helpers ────────────────────────────────────────────────

def assign_decision_regions(
    confidence: np.ndarray,
    pos_threshold: float = 0.70,
    neg_threshold: float = 0.70,
    num_classes: int = 3,
) -> np.ndarray:
    """
    Assign samples to POS(X), BND(X), or NEG(X) based on max confidence.

    Convention (3-class, severity 0/1/2):
        class 2 (high anxiety)   → POS(X) if conf ≥ pos_threshold
        class 0 (low anxiety)    → NEG(X) if conf ≥ neg_threshold
        otherwise                → BND(X)

    Args:
        confidence (np.ndarray): Shape (N, num_classes) softmax probabilities.
        pos_threshold (float): Minimum confidence to assign POS.
        neg_threshold (float): Minimum confidence to assign NEG.
        num_classes (int): Number of severity classes.

    Returns:
        np.ndarray: Shape (N,) with values in {0=NEG, 1=BND, 2=POS}.
    """
    max_conf = confidence.max(axis=1)
    pred_class = confidence.argmax(axis=1)

    regions = np.ones(len(confidence), dtype=int)  # Default: BND = 1

    high_class = num_classes - 1
    low_class = 0

    pos_mask = (pred_class == high_class) & (max_conf >= pos_threshold)
    neg_mask = (pred_class == low_class) & (max_conf >= neg_threshold)

    regions[pos_mask] = 2  # POS(X)
    regions[neg_mask] = 0  # NEG(X)

    return regions


# ── Core Metric Functions ─────────────────────────────────────────────────────

def compute_ar(
    true_labels: np.ndarray,
    regions: np.ndarray,
    pos_class: int = 2,
    neg_class: int = 0,
    bnd_class: int = 1,
) -> float:
    """
    Accuracy Rate (AR) — Eq. (19).

    AR = (n_{X→POS} + n_{¬X→NEG}) / (n_POS + n_NEG) × 100%

    Args:
        true_labels (np.ndarray): Ground-truth binary labels
            (1 = high anxiety / X, 0 = non-high / ¬X).
        regions (np.ndarray): Predicted regions (2=POS, 1=BND, 0=NEG).

    Returns:
        float: AR value in [0, 1].
    """
    n_X_to_POS = ((true_labels == 1) & (regions == pos_class)).sum()
    n_notX_to_NEG = ((true_labels == 0) & (regions == neg_class)).sum()

    n_POS = (regions == pos_class).sum()
    n_NEG = (regions == neg_class).sum()

    denom = n_POS + n_NEG
    if denom == 0:
        return 0.0
    return float(n_X_to_POS + n_notX_to_NEG) / denom


def compute_cer(
    true_labels: np.ndarray,
    regions: np.ndarray,
    alpha: float = 0.8,
    pos_class: int = 2,
    neg_class: int = 0,
    bnd_class: int = 1,
) -> float:
    """
    Corrected Error Rate (CER) — Eq. (20).

    CER = (α × misclassified/|U| + (1-α) × BND/(POS+BND)) × 100%

    Args:
        true_labels (np.ndarray): Binary ground-truth (1=X, 0=¬X).
        regions (np.ndarray): Decision regions (2=POS, 1=BND, 0=NEG).
        alpha (float): Error weighting parameter. Default: 0.8.

    Returns:
        float: CER value in [0, 1].
    """
    N = len(true_labels)

    # Hard misclassifications
    n_X_to_NEG = ((true_labels == 1) & (regions == neg_class)).sum()
    n_notX_to_POS = ((true_labels == 0) & (regions == pos_class)).sum()
    misclassified = n_X_to_NEG + n_notX_to_POS

    # Boundary region proportion
    n_BND = (regions == bnd_class).sum()
    n_POS = (regions == pos_class).sum()
    bnd_denom = n_POS + n_BND
    bnd_ratio = float(n_BND) / bnd_denom if bnd_denom > 0 else 0.0

    cer = alpha * (misclassified / N) + (1 - alpha) * bnd_ratio
    return float(cer)


def compute_srcc(ranking_a: List[float], ranking_b: List[float]) -> float:
    """
    Spearman's Rank Correlation Coefficient (SRCC).

    Args:
        ranking_a: Severity scores / ranks from method A.
        ranking_b: Severity scores / ranks from method B.

    Returns:
        float: SRCC value in [-1, 1].
    """
    rho, _ = stats.spearmanr(ranking_a, ranking_b)
    return float(rho)


def compute_standard_metrics(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    average: str = "macro",
) -> Dict[str, float]:
    """
    Precision, Recall, F1-score, and Accuracy.

    Args:
        true_labels: Ground-truth class indices.
        pred_labels: Predicted class indices.
        average: Averaging strategy ('macro', 'weighted', 'micro').

    Returns:
        dict with keys: 'precision', 'recall', 'f1', 'accuracy'.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average=average, zero_division=0
    )
    acc = accuracy_score(true_labels, pred_labels)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(acc),
    }


def evaluate_full(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    confidence: np.ndarray,
    severity_scores: np.ndarray = None,
    reference_scores: np.ndarray = None,
    alpha: float = 0.8,
    pos_threshold: float = 0.70,
    neg_threshold: float = 0.70,
    num_classes: int = 3,
) -> Dict[str, float]:
    """
    Compute all metrics reported in the paper in one call.

    Args:
        true_labels: (N,) ground-truth class indices (multi-class).
        pred_labels: (N,) predicted class indices.
        confidence: (N, num_classes) softmax probabilities.
        severity_scores: (N,) predicted severity scores for ranking.
        reference_scores: (N,) reference scores (e.g. ground-truth) for SRCC.
        alpha: CER weighting parameter.
        pos_threshold / neg_threshold: Thresholds for region assignment.
        num_classes: Number of classes.

    Returns:
        Dict of metric names to float values.
    """
    # Standard metrics
    metrics = compute_standard_metrics(true_labels, pred_labels)

    # Binary labels for AR/CER (class num_classes-1 = high anxiety)
    binary_true = (true_labels == num_classes - 1).astype(int)
    regions = assign_decision_regions(
        confidence, pos_threshold, neg_threshold, num_classes
    )

    metrics["ar"] = compute_ar(binary_true, regions)
    metrics["cer"] = compute_cer(binary_true, regions, alpha=alpha)

    # SRCC (optional)
    if severity_scores is not None and reference_scores is not None:
        metrics["srcc"] = compute_srcc(
            severity_scores.tolist(), reference_scores.tolist()
        )

    return metrics
