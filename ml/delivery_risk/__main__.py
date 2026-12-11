import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from .prepare import prepare_delivery_risk_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Olist late-delivery training data.")
    parser.add_argument("--input-dir", type=Path, default=Path("ml/data/raw"))
    parser.add_argument("--output", type=Path, default=Path("ml/data/processed/delivery_risk.csv"))
    args = parser.parse_args()

    try:
        report = prepare_delivery_risk_data(args.input_dir, args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")

    result = asdict(report)
    result["late_training_rate"] = report.late_training_rows / report.training_rows
    result["output"] = str(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
