import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ml.delivery_risk.prepare import prepare_delivery_risk_data
from ml.delivery_risk.sources import ITEMS_FILENAME, ORDERS_FILENAME

ORDERS_HEADER = (
    "order_id,order_status,order_purchase_timestamp,"
    "order_delivered_customer_date,order_estimated_delivery_date\n"
)
ITEMS_HEADER = "order_id,order_item_id,price,freight_value\n"


class DeliveryRiskPreparationTests(TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(TemporaryDirectory())
        self.raw = Path(folder) / "raw"
        self.raw.mkdir()
        self.output = Path(folder) / "processed" / "training.csv"

    def write_inputs(self, orders: str, items: str) -> None:
        (self.raw / ORDERS_FILENAME).write_text(ORDERS_HEADER + orders, encoding="utf-8")
        (self.raw / ITEMS_FILENAME).write_text(ITEMS_HEADER + items, encoding="utf-8")

    def test_aggregates_items_and_excludes_unusable_orders(self) -> None:
        self.write_inputs(
            "late,delivered,2018-01-02,2018-01-12 10:00:00,2018-01-10 00:00:00\n"
            "on-time,delivered,2018-01-01,2018-01-10 23:55:00,2018-01-10 00:00:00\n"
            "no-delivery-date,delivered,2018-01-03,,2018-01-11\n"
            "no-promise,delivered,2018-01-03,2018-01-09,\n"
            "no-items,delivered,2018-01-03,2018-01-12,2018-01-11\n"
            "invalid-promise,delivered,2018-01-03,2018-01-12,2018-01-02\n"
            "pre-purchase-delivery,delivered,2018-01-03,2018-01-02,2018-01-11\n"
            "canceled,canceled,2018-01-03,,2018-01-11\n",
            "late,1,10.10,1.00\n"
            "late,2,20.20,2.50\n"
            "on-time,1,5.00,1.00\n"
            "unknown-order,1,1.00,0.00\n",
        )

        report = prepare_delivery_risk_data(self.raw, self.output)
        with self.output.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual([row["order_id"] for row in rows], ["on-time", "late"])
        self.assertEqual([row["late_delivery"] for row in rows], ["0", "1"])
        self.assertEqual(rows[1]["item_count"], "2")
        self.assertEqual(rows[1]["items_total_brl"], "30.30")
        self.assertEqual(rows[1]["freight_total_brl"], "3.50")
        self.assertEqual(rows[1]["promised_lead_days"], "8")
        self.assertNotIn("order_delivered_customer_date", rows[1])
        self.assertEqual(report.input_orders, 8)
        self.assertEqual(report.input_item_rows, 4)
        self.assertEqual(report.item_orders_without_matching_order, 1)
        self.assertEqual(report.delivered_orders, 7)
        self.assertEqual(report.delivered_orders_without_usable_label, 3)
        self.assertEqual(report.labeled_orders_without_items, 1)
        self.assertEqual(report.labeled_orders_with_invalid_promise, 1)
        self.assertEqual(report.training_rows, 2)
        self.assertEqual(report.late_training_rows, 1)

    def test_duplicate_order_is_rejected(self) -> None:
        order = "order,delivered,2018-01-01,2018-01-10,2018-01-11\n"
        self.write_inputs(order * 2, "order,1,10.00,1.00\n")

        with self.assertRaisesRegex(ValueError, "duplicate order_id"):
            prepare_delivery_risk_data(self.raw, self.output)
        self.assertFalse(self.output.exists())

    def test_duplicate_item_preserves_previous_output(self) -> None:
        self.write_inputs(
            "order,delivered,2018-01-01,2018-01-10,2018-01-11\n",
            "order,1,10.00,1.00\norder,1,10.00,1.00\n",
        )
        self.output.parent.mkdir()
        self.output.write_text("previous result", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "duplicate order item"):
            prepare_delivery_risk_data(self.raw, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous result")

    def test_rejects_missing_column(self) -> None:
        (self.raw / ORDERS_FILENAME).write_text("order_id\n123\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "missing columns"):
            prepare_delivery_risk_data(self.raw, self.output)

    def test_cli_prepares_dataset_and_reports_rate(self) -> None:
        self.write_inputs(
            "order,delivered,2018-01-01,2018-01-12,2018-01-11\n",
            "order,1,10.00,1.00\n",
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.delivery_risk",
                "--input-dir",
                str(self.raw),
                "--output",
                str(self.output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        report = json.loads(result.stdout)
        self.assertEqual(report["late_training_rate"], 1.0)
        self.assertEqual(report["training_rows"], 1)
        self.assertTrue(self.output.exists())
