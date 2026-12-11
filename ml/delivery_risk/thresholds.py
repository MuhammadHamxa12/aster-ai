import numpy as np

VALIDATION_ALERT_BUDGETS = (0.05, 0.10, 0.20)


def threshold_for_budget(scores: np.ndarray, alert_budget: float) -> float:
    """Choose the lowest cutoff that respects the validation alert budget."""
    if not 0 <= alert_budget <= 1 or scores.size == 0:
        raise ValueError("Use a budget between zero and one and a nonempty validation set.")
    allowed = int(scores.size * alert_budget)
    if allowed == scores.size:
        return float(scores.min())
    first_excluded = np.sort(scores)[::-1][allowed]
    # Keep tied scores together. Excluding this score can leave room in the budget.
    return float(np.nextafter(first_excluded, np.inf))


def compare_thresholds(
    validation_scores: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    saved_threshold: float,
) -> list[dict]:
    policies = [("saved_f1", None, saved_threshold)]
    policies.extend(
        (f"validation_budget_{budget:.0%}", budget, threshold_for_budget(validation_scores, budget))
        for budget in VALIDATION_ALERT_BUDGETS
    )

    late = test_labels == 1
    late_count = int(late.sum())
    rows = []
    for name, budget, threshold in policies:
        alerts = test_scores >= threshold
        alert_count = int(alerts.sum())
        detected = int((alerts & late).sum())
        rows.append(
            {
                "policy": name,
                "validation_alert_budget": budget,
                "threshold": threshold,
                "validation_alert_rate": float((validation_scores >= threshold).mean()),
                "test_alert_rate": float(alerts.mean()),
                "test_alerts": alert_count,
                "test_false_alerts": alert_count - detected,
                "test_detected_late": detected,
                "test_missed_late": late_count - detected,
                "test_precision": detected / alert_count if alert_count else 0.0,
                "test_recall": detected / late_count if late_count else 0.0,
            }
        )
    return rows
