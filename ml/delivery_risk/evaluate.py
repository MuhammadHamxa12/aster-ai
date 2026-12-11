from collections.abc import Sequence

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def choose_threshold(labels: Sequence[int], scores: Sequence[float]) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    candidates = (
        (float(2 * p * r / (p + r)) if p + r else 0.0, float(threshold))
        for p, r, threshold in zip(precision[:-1], recall[:-1], thresholds, strict=True)
    )
    _, threshold = max(candidates)
    return threshold


def classification_metrics(
    labels: Sequence[int], predictions: Sequence[int], scores: Sequence[float]
) -> dict:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(labels, scores)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
