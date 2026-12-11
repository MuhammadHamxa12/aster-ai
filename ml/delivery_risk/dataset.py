import csv
from collections import Counter
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import TextIO

FEATURE_COLUMNS = (
    "purchase_weekday",
    "promised_lead_days",
    "item_count",
    "items_total_brl",
    "freight_total_brl",
)

REQUIRED_COLUMNS = {
    "order_id",
    "purchase_date",
    "label_available_date",
    "late_delivery",
    *FEATURE_COLUMNS,
}


@dataclass(frozen=True, slots=True)
class Example:
    purchase_date: date
    label_available_date: date
    features: tuple[float, ...]
    label: int


@dataclass(frozen=True, slots=True)
class ChronologicalSplit:
    train: list[Example]
    validation: list[Example]
    test: list[Example]
    validation_start: date
    test_start: date
    train_labels_pending_at_cutoff: int
    validation_labels_pending_at_cutoff: int


def read_examples(stream: TextIO) -> list[Example]:
    reader = csv.DictReader(stream, strict=True)
    missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}. Regenerate the prepared CSV.")

    examples = []
    order_ids = set()
    for row in reader:
        order_id = (row["order_id"] or "").strip()
        if not order_id or order_id in order_ids:
            raise ValueError(f"Line {reader.line_num}: empty or duplicate order_id")
        order_ids.add(order_id)
        try:
            purchase_date = date.fromisoformat(row["purchase_date"] or "")
            label_available_date = date.fromisoformat(row["label_available_date"] or "")
            features = tuple(float(row[column] or "") for column in FEATURE_COLUMNS)
            label = int(row["late_delivery"] or "")
        except ValueError as error:
            raise ValueError(f"Line {reader.line_num}: invalid date, feature, or label") from error
        if label not in (0, 1) or label_available_date < purchase_date:
            raise ValueError(f"Line {reader.line_num}: invalid label or label availability")
        if not all(isfinite(value) for value in features):
            raise ValueError(f"Line {reader.line_num}: features must be finite")
        examples.append(Example(purchase_date, label_available_date, features, label))
    return examples


def chronological_split(examples: list[Example]) -> ChronologicalSplit:
    ordered = sorted(examples, key=lambda example: example.purchase_date)
    if len({example.purchase_date for example in ordered}) < 3:
        raise ValueError("Training requires at least three distinct purchase dates.")

    validation_start = ordered[int(len(ordered) * 0.70)].purchase_date
    test_start = ordered[int(len(ordered) * 0.85)].purchase_date
    if validation_start >= test_start:
        raise ValueError("Purchase dates do not yield separate validation and test periods.")

    train, validation, test = [], [], []
    pending_train = pending_validation = 0
    for example in ordered:
        if example.purchase_date < validation_start:
            if example.label_available_date < validation_start:
                train.append(example)
            else:
                pending_train += 1
        elif example.purchase_date < test_start:
            if example.label_available_date < test_start:
                validation.append(example)
            else:
                pending_validation += 1
        else:
            test.append(example)

    for name, partition in (("train", train), ("validation", validation), ("test", test)):
        if len(Counter(example.label for example in partition)) != 2:
            raise ValueError(f"The {name} partition needs both late and on-time orders.")

    return ChronologicalSplit(
        train=train,
        validation=validation,
        test=test,
        validation_start=validation_start,
        test_start=test_start,
        train_labels_pending_at_cutoff=pending_train,
        validation_labels_pending_at_cutoff=pending_validation,
    )
