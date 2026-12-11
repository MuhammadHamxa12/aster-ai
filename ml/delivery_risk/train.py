import argparse
import csv
import hashlib
import io
import json
import pickle
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import FEATURE_COLUMNS, chronological_split, read_examples
from .evaluate import choose_threshold, classification_metrics


def train_delivery_risk(input_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Run directory already exists: {output_dir}")

    with input_path.open("rb") as binary:
        dataset_hash = hashlib.file_digest(binary, "sha256").hexdigest()
        binary.seek(0)
        with io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
            split = chronological_split(read_examples(stream))

    train_features = [example.features for example in split.train]
    train_labels = [example.label for example in split.train]
    validation_features = [example.features for example in split.validation]
    validation_labels = [example.label for example in split.validation]
    test_features = [example.features for example in split.test]
    test_labels = [example.label for example in split.test]

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(train_features, train_labels)

    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pipeline.fit(train_features, train_labels)
    threshold = choose_threshold(
        validation_labels, pipeline.predict_proba(validation_features)[:, 1]
    )
    test_scores = pipeline.predict_proba(test_features)[:, 1]

    report = {
        "model_version": output_dir.name,
        "dataset_sha256": dataset_hash,
        "feature_columns": list(FEATURE_COLUMNS),
        "threshold": threshold,
        "threshold_selection": "Maximum F1 on validation; higher threshold wins ties.",
        "validation_start": split.validation_start.isoformat(),
        "test_start": split.test_start.isoformat(),
        "train_labels_pending_at_cutoff": split.train_labels_pending_at_cutoff,
        "validation_labels_pending_at_cutoff": split.validation_labels_pending_at_cutoff,
        "split_rows": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "late_test_rows": sum(test_labels),
        "runtime": {
            "python": python_version(),
            **{name: version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")},
        },
        "test_metrics": {
            "majority_class_baseline": classification_metrics(
                test_labels,
                baseline.predict(test_features),
                baseline.predict_proba(test_features)[:, 1],
            ),
            "logistic_regression": classification_metrics(
                test_labels, (test_scores >= threshold).astype(int), test_scores
            ),
        },
    }
    bundle = {
        "model_version": output_dir.name,
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": threshold,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        with (staging / "model.pkl").open("wb") as stream:
            pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
        (staging / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staging.rename(output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a late-delivery model.")
    parser.add_argument("--input", type=Path, default=Path("ml/data/processed/delivery_risk.csv"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = Path("ml/data/models") / f"delivery-risk-{timestamp}"

    try:
        report = train_delivery_risk(args.input, output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(json.dumps({**report, "output_dir": str(output_dir)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
