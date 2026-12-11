import csv
from dataclasses import asdict, dataclass, fields
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

from .labels import late_delivery_label
from .sources import ITEMS_FILENAME, ORDERS_FILENAME, read_order_items, read_orders


@dataclass(slots=True)
class ItemTotals:
    item_count: int = 0
    items_total_brl: Decimal = Decimal("0")
    freight_total_brl: Decimal = Decimal("0")


@dataclass(frozen=True, slots=True)
class TrainingOrder:
    order_id: str
    purchase_date: date
    label_available_date: date
    purchase_weekday: int
    promised_lead_days: int
    item_count: int
    items_total_brl: Decimal
    freight_total_brl: Decimal
    late_delivery: int


@dataclass(slots=True)
class PreparationReport:
    input_orders: int = 0
    input_item_rows: int = 0
    item_orders_without_matching_order: int = 0
    delivered_orders: int = 0
    delivered_orders_without_usable_label: int = 0
    labeled_orders: int = 0
    late_labeled_orders: int = 0
    labeled_orders_without_items: int = 0
    labeled_orders_with_invalid_promise: int = 0
    training_rows: int = 0
    late_training_rows: int = 0


def prepare_delivery_risk_data(input_dir: Path, output_path: Path) -> PreparationReport:
    orders_path = input_dir / ORDERS_FILENAME
    items_path = input_dir / ITEMS_FILENAME
    if output_path.resolve() in {orders_path.resolve(), items_path.resolve()}:
        raise ValueError("Choose an output path separate from the input CSVs.")

    report = PreparationReport()
    orders = {}
    for order in read_orders(orders_path):
        if order.order_id in orders:
            raise ValueError(f"{orders_path}: duplicate order_id {order.order_id!r}")
        orders[order.order_id] = order
    report.input_orders = len(orders)

    items_by_order: dict[str, ItemTotals] = {}
    seen_items: set[tuple[str, str]] = set()
    for item in read_order_items(items_path):
        key = (item.order_id, item.item_id)
        if key in seen_items:
            raise ValueError(f"{items_path}: duplicate order item {key!r}")
        seen_items.add(key)
        if item.order_id not in items_by_order:
            items_by_order[item.order_id] = ItemTotals()
        totals = items_by_order[item.order_id]
        totals.item_count += 1
        totals.items_total_brl += item.price_brl
        totals.freight_total_brl += item.freight_brl
    report.input_item_rows = len(seen_items)
    report.item_orders_without_matching_order = len(items_by_order.keys() - orders.keys())

    training_rows: list[TrainingOrder] = []
    for order in sorted(orders.values(), key=lambda item: (item.purchase_date, item.order_id)):
        if order.status != "delivered":
            continue
        report.delivered_orders += 1
        label = late_delivery_label(order)
        if label is None or order.delivered_date is None:
            report.delivered_orders_without_usable_label += 1
            continue

        report.labeled_orders += 1
        report.late_labeled_orders += label
        if order.promised_date is None or order.promised_date < order.purchase_date:
            report.labeled_orders_with_invalid_promise += 1
            continue

        totals = items_by_order.get(order.order_id)
        if totals is None:
            report.labeled_orders_without_items += 1
            continue

        training_rows.append(
            TrainingOrder(
                order_id=order.order_id,
                purchase_date=order.purchase_date,
                label_available_date=order.delivered_date,
                purchase_weekday=order.purchase_date.weekday(),
                promised_lead_days=(order.promised_date - order.purchase_date).days,
                item_count=totals.item_count,
                items_total_brl=totals.items_total_brl,
                freight_total_brl=totals.freight_total_brl,
                late_delivery=label,
            )
        )
        report.late_training_rows += label

    if not training_rows:
        raise ValueError("No delivered orders have usable labels and matching order items.")

    _write_training_rows(output_path, training_rows)
    report.training_rows = len(training_rows)
    return report


def _write_training_rows(output_path: Path, rows: list[TrainingOrder]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [field.name for field in fields(TrainingOrder)]

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output_path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer = csv.DictWriter(temporary, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
