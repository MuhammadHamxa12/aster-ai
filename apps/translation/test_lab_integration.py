from datetime import date
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from apps.orders.models import Order
from ml.translation.freshness import CurrentAnswer
from ml.translation.runtime import TransformersRuntime


class LabIntegrationTests(TestCase):
    @patch.dict("os.environ", {"ASTER_VECTOR_SEARCH": "0"})
    def test_huggingface_model_keeps_the_live_retrieval_path(self):
        model = TransformersRuntime("local-test")
        with patch("apps.translation.views.default_runtime", return_value=model), patch(
            "apps.translation.workspace.live_answer",
            return_value=CurrentAnswer("From a source", (("Reference", "https://example.test", ""),)),
        ), patch.object(model, "translate", side_effect=AssertionError("Should use the verified source")):
            result = self.client.post(reverse("translation:translate"), {"message": "What is botany?"},
                                      content_type="application/json").json()
        self.assertEqual(result["answer"], "From a source")
        self.assertEqual(result["sources"][0]["title"], "Reference")

    def test_order_facts_require_ownership_and_never_infer_refunds(self):
        user = get_user_model().objects.create_user(username="order-owner")
        other = get_user_model().objects.create_user(username="other-owner")
        order = Order.objects.create(owner=user, purchase_date=date(2025, 1, 1),
                                     promised_delivery_date=date(2025, 1, 5), item_count=2,
                                     items_total_brl=10, freight_total_brl=1)
        path = reverse("translation:order_record", args=[order.pk])
        self.assertEqual(self.client.get(path).status_code, 401)
        self.client.force_login(other)
        self.assertEqual(self.client.get(path).status_code, 404)
        self.client.force_login(user)
        response = self.client.get(path)
        self.assertEqual(response.json(), {"order_id": str(order.pk), "item_count": 2,
                                          "promised_delivery_date": "2025-01-05", "refund_status": "unknown"})
        self.assertIn("no-store", response["Cache-Control"])
