import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis_plots import save_evaluation_plots
from .dataset import FEATURE_COLUMNS, chronological_split, read_examples
from .evaluate import classification_metrics
from .thresholds import compare_thresholds


def summarize_errors(features, labels, scores, threshold: float) -> pd.DataFrame:
    orders = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    orders["lead_time"] = pd.cut(
        orders["promised_lead_days"],
        bins=[-1, 7, 14, 21, 30, np.inf],
        labels=["0–7 days", "8–14 days", "15–21 days", "22–30 days", "31+ days"],
    )
    orders["late"] = labels == 1
    orders["alert"] = scores >= threshold
    orders["false_alert"] = orders["alert"] & ~orders["late"]
    orders["missed_late"] = ~orders["alert"] & orders["late"]
    summary = orders.groupby("lead_time", observed=True).agg(
        orders=("late", "size"),
        late_orders=("late", "sum"),
        alerts=("alert", "sum"),
        false_alerts=("false_alert", "sum"),
        missed_late=("missed_late", "sum"),
    )
    summary["precision"] = (summary["alerts"] - summary["false_alerts"]) / summary["alerts"].where(
        summary["alerts"] > 0
    )
    summary["recall"] = (summary["late_orders"] - summary["missed_late"]) / summary[
        "late_orders"
    ].where(summary["late_orders"] > 0)
    return summary


def explain_prediction(pipeline, row: np.ndarray) -> tuple[pd.DataFrame, dict]:
    scaler = pipeline.named_steps["standardscaler"]
    classifier = pipeline.named_steps["logisticregression"]
    standardized = (row - scaler.mean_) / scaler.scale_
    weights = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])
    logit = float(standardized @ weights + intercept)
    score = float(np.exp(-np.logaddexp(0, -logit)))
    pipeline_score = float(pipeline.predict_proba(row.reshape(1, -1))[0, 1])
    if not np.isclose(score, pipeline_score, rtol=1e-12, atol=1e-12):
        raise ValueError("NumPy and saved pipeline produced different scores.")
    contributions = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "input": row,
            "standardized": standardized,
            "weight": weights,
            "logit_contribution": standardized * weights,
        }
    )
    return contributions, {"intercept": intercept, "logit": logit, "risk_score": score}


def analyze(model_dir: Path, input_path: Path, output: Path) -> dict:
    report = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    with input_path.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != report["dataset_sha256"]:
            raise ValueError("The CSV differs from the dataset recorded for this training run.")
        binary.seek(0)
        with io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
            split = chronological_split(read_examples(stream))

    # Load only the artifact created by our local training command.
    with (model_dir / "model.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    if tuple(bundle["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("The model feature order differs from the analysis schema.")

    features = np.array([row.features for row in split.test])
    labels = np.array([row.label for row in split.test])
    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]
    scores = pipeline.predict_proba(features)[:, 1]
    metrics = classification_metrics(labels, scores >= threshold, scores)
    expected = report["test_metrics"]["logistic_regression"]
    if metrics["confusion_matrix"] != expected["confusion_matrix"] or not np.isclose(
        metrics["average_precision"], expected["average_precision"]
    ):
        raise ValueError("Analysis did not reproduce the saved test evaluation.")

    summary = summarize_errors(features, labels, scores, threshold)
    contributions, calculation = explain_prediction(pipeline, features[0])
    validation_features = [row.features for row in split.validation]
    threshold_comparison = compare_thresholds(
        pipeline.predict_proba(validation_features)[:, 1], scores, labels, threshold
    )
    result = {
        "model_version": bundle["model_version"],
        "test_orders": len(labels),
        "test_late_rate": float(labels.mean()),
        "saved_threshold": threshold,
        "test_metrics": metrics,
        "numpy_prediction": calculation,
    }
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "errors_by_lead_time.csv")
    contributions.to_csv(output / "numpy_prediction.csv", index=False)
    pd.DataFrame(threshold_comparison).to_csv(output / "threshold_comparison.csv", index=False)
    save_evaluation_plots(labels, scores, metrics, output / "evaluation.png")
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze errors in a saved late-delivery model.")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--input", type=Path, default=Path("ml/data/processed/delivery_risk.csv"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.model_dir / "analysis"
    try:
        result = analyze(args.model_dir, args.input, output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    print(json.dumps({**result, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
