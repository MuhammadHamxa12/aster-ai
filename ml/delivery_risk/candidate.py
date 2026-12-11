import argparse
import hashlib
import io
import json
import pickle
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .candidate_features import CANDIDATE_FEATURES, aggregate_items, aligned_features
from .dataset import FEATURE_COLUMNS, chronological_split, read_examples
from .evaluate import choose_threshold, classification_metrics
from .route_features import ROUTE_FEATURES, build_route_features
from .thresholds import compare_thresholds


def train_candidate(
    baseline_dir: Path,
    input_path: Path,
    items_path: Path,
    output: Path,
    *,
    route_data_dir: Path | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError(f"Candidate run directory already exists: {output}")

    baseline_report = json.loads((baseline_dir / "metrics.json").read_text(encoding="utf-8"))
    prepared = input_path.read_bytes()
    dataset_hash = hashlib.sha256(prepared).hexdigest()
    if dataset_hash != baseline_report["dataset_sha256"]:
        raise ValueError("Use the same prepared order data as the baseline run.")

    examples = read_examples(io.TextIOWrapper(io.BytesIO(prepared), encoding="utf-8", newline=""))
    order_columns = ["order_id", "item_count", "items_total_brl", "freight_total_brl"]
    orders = pd.read_csv(io.BytesIO(prepared), usecols=order_columns)
    extra_features = aligned_features(orders, aggregate_items(items_path))
    feature_columns = CANDIDATE_FEATURES
    if route_data_dir is not None:
        route = build_route_features(route_data_dir, items_path, orders["order_id"])
        extra_features = np.column_stack((extra_features, route[list(ROUTE_FEATURES)].to_numpy()))
        feature_columns = (*CANDIDATE_FEATURES, *ROUTE_FEATURES)
    enriched = [
        replace(example, features=(*example.features, *extra))
        for example, extra in zip(examples, extra_features, strict=True)
    ]
    split = chronological_split(enriched)

    with (baseline_dir / "model.pkl").open("rb") as stream:
        baseline = pickle.load(stream)
    if tuple(baseline["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("The baseline feature order differs from the prepared orders.")

    train_x = [row.features for row in split.train]
    train_y = [row.label for row in split.train]
    validation_x = [row.features for row in split.validation]
    validation_y = [row.label for row in split.validation]
    test_x = [row.features for row in split.test]
    test_y = np.array([row.label for row in split.test])
    candidate = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, early_stopping=False, random_state=42
    )
    with threadpool_limits(limits=2):
        candidate.fit(train_x, train_y)
        validation_scores = candidate.predict_proba(validation_x)[:, 1]
        test_scores = candidate.predict_proba(test_x)[:, 1]
    threshold = choose_threshold(validation_y, validation_scores)

    baseline_model = baseline["pipeline"]
    baseline_validation_scores = baseline_model.predict_proba(
        [row[:len(FEATURE_COLUMNS)] for row in validation_x]
    )[:, 1]
    baseline_test_scores = baseline_model.predict_proba(
        [row[:len(FEATURE_COLUMNS)] for row in test_x]
    )[:, 1]
    comparison = []
    for name, valid, test, cutoff in (
        ("logistic_regression", baseline_validation_scores, baseline_test_scores, baseline["threshold"]),
        ("gradient_boosting", validation_scores, test_scores, threshold),
    ):
        comparison.extend(
            {"model": name, **policy}
            for policy in compare_thresholds(valid, test, test_y, cutoff)
        )

    report = {
        "model_version": output.name,
        "baseline_model_version": baseline["model_version"],
        "dataset_sha256": dataset_hash,
        "feature_columns": list(feature_columns),
        "validation_start": split.validation_start.isoformat(),
        "test_start": split.test_start.isoformat(),
        "test_rows": len(test_y),
        "late_test_rows": int(test_y.sum()),
        "threshold": threshold,
        "validation_metrics": classification_metrics(
            validation_y, validation_scores >= threshold, validation_scores
        ),
        "test_metrics": {
            "logistic_regression": classification_metrics(
                test_y, baseline_test_scores >= baseline["threshold"], baseline_test_scores
            ),
            "gradient_boosting": classification_metrics(test_y, test_scores >= threshold, test_scores),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        (staging / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame(comparison).to_csv(staging / "threshold_comparison.csv", index=False)
        with (staging / "model.pkl").open("wb") as stream:
            pickle.dump(
                {
                    "model_version": output.name,
                    "estimator": candidate,
                    "feature_columns": feature_columns,
                    "threshold": threshold,
                },
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an offline delivery-risk candidate.")
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("--input", type=Path, default=Path("ml/data/processed/delivery_risk.csv"))
    parser.add_argument(
        "--items", type=Path, default=Path("ml/data/raw/olist_order_items_dataset.csv")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route-data-dir", type=Path)
    args = parser.parse_args()
    try:
        report = train_candidate(
            args.baseline_dir, args.input, args.items, args.output, route_data_dir=args.route_data_dir
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Candidate training failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
