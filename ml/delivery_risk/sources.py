import csv
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

ORDERS_FILENAME = "olist_orders_dataset.csv"
ITEMS_FILENAME = "olist_order_items_dataset.csv"

ORDER_COLUMNS = {
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
}
ITEM_COLUMNS = {"order_id", "order_item_id", "price", "freight_value"}


@dataclass(frozen=True, slots=True)
class Order:
    order_id: str
    status: str
    purchase_date: date
    delivered_date: date | None
    promised_date: date | None


@dataclass(frozen=True, slots=True)
class OrderItem:
    order_id: str
    item_id: str
    price_brl: Decimal
    freight_brl: Decimal


def _read_rows(
    path: Path, required_columns: set[str]
) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        headers = reader.fieldnames or []
        missing = required_columns.difference(headers)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        if len(headers) != len(set(headers)):
            raise ValueError(f"{path}: duplicate column names")

        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: unexpected number of columns")
            yield reader.line_num, row


def _required_text(row: dict[str, str], field: str) -> str:
    value = row[field].strip()
    if not value:
        raise ValueError(f"empty {field}")
    return value


def _parse_date(value: str, field: str) -> date:
    try:
        return datetime.fromisoformat(value).date()
    except ValueError as error:
        raise ValueError(f"invalid ISO date in {field}: {value!r}") from error


def _optional_date(row: dict[str, str], field: str) -> date | None:
    value = row[field].strip()
    return _parse_date(value, field) if value else None


def _read_money(row: dict[str, str], field: str) -> Decimal:
    value = _required_text(row, field)
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"invalid amount in {field}: {value!r}") from error
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"invalid amount in {field}: {value!r}")
    return amount


def read_orders(path: Path) -> Iterator[Order]:
    for line, row in _read_rows(path, ORDER_COLUMNS):
        try:
            purchase_field = "order_purchase_timestamp"
            yield Order(
                order_id=_required_text(row, "order_id"),
                status=_required_text(row, "order_status"),
                purchase_date=_parse_date(_required_text(row, purchase_field), purchase_field),
                delivered_date=_optional_date(row, "order_delivered_customer_date"),
                promised_date=_optional_date(row, "order_estimated_delivery_date"),
            )
        except ValueError as error:
            raise ValueError(f"{path}:{line}: {error}") from error


def read_order_items(path: Path) -> Iterator[OrderItem]:
    for line, row in _read_rows(path, ITEM_COLUMNS):
        try:
            yield OrderItem(
                order_id=_required_text(row, "order_id"),
                item_id=_required_text(row, "order_item_id"),
                price_brl=_read_money(row, "price"),
                freight_brl=_read_money(row, "freight_value"),
            )
        except ValueError as error:
            raise ValueError(f"{path}:{line}: {error}") from error
