from datetime import date, timedelta
from io import StringIO
from unittest import TestCase

from ml.delivery_risk.dataset import FEATURE_COLUMNS, Example, chronological_split, read_examples


class DeliveryRiskDatasetTests(TestCase):
    def test_reads_features_without_identifiers_outcome_date_or_label(self) -> None:
        examples = read_examples(
            StringIO(
                "order_id,purchase_date,label_available_date,late_delivery,"
                + ",".join(FEATURE_COLUMNS)
                + "\nA,2018-01-01,2018-01-12,1,0,10,2,15.25,4.00\n"
            )
        )

        self.assertEqual(examples[0].features, (0, 10, 2, 15.25, 4))
        self.assertEqual(examples[0].label, 1)
        self.assertEqual(examples[0].label_available_date, date(2018, 1, 12))

    def test_split_excludes_labels_pending_on_validation_and_test_cutoffs(self) -> None:
        start = date(2018, 1, 1)
        examples = []
        for day in range(20):
            purchase_day = start + timedelta(days=day)
            for label in (0, 1):
                delay = 5 if day in (13, 16) else 0
                examples.append(
                    Example(purchase_day, purchase_day + timedelta(days=delay), (1,), label)
                )

        result = chronological_split(list(reversed(examples)))

        self.assertEqual(result.validation_start, start + timedelta(days=14))
        self.assertEqual(result.test_start, start + timedelta(days=17))
        self.assertTrue(all(row.label_available_date < result.validation_start for row in result.train))
        self.assertTrue(all(row.purchase_date >= result.validation_start for row in result.validation))
        self.assertTrue(all(row.label_available_date < result.test_start for row in result.validation))
        self.assertTrue(all(row.purchase_date >= result.test_start for row in result.test))
        self.assertEqual(result.train_labels_pending_at_cutoff, 2)
        self.assertEqual(result.validation_labels_pending_at_cutoff, 2)
