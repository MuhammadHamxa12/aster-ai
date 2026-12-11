import json
from io import BytesIO
from unittest.mock import patch
from urllib.error import URLError
from uuid import uuid4

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from apps.orders.models import Order, Prediction

SAMPLE_ORDER = {
    "purchase_date": "2018-08-08",
    "promised_delivery_date": "2018-08-18",
    "item_count": 2,
    "items_total_brl": "100.00",
    "freight_total_brl": "15.00",
}
OPEN_URL = "apps.orders.integrations.delivery_risk.urlopen"
SUCCESS = b'{"risk_score":0.11,"model_version":"model-v2"}'


@override_settings(DELIVERY_RISK_API_URL="http://127.0.0.1:8001", DELIVERY_RISK_API_TIMEOUT=2)
class OrderApiTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.owner = get_user_model().objects.create_user(username="order-owner")
        cls.other = get_user_model().objects.create_user(username="other")

    def setUp(self):
        self.client.force_login(self.owner)
        self.collection_url = reverse("orders:collection")

    def submit(self, body=None, **kwargs):
        return self.client.post(
            self.collection_url,
            SAMPLE_ORDER if body is None else body,
            content_type="application/json",
            **kwargs,
        )

    def test_records_prediction_after_saving_order(self):
        def response_from_inference(request, *, timeout):
            self.assertTrue(Order.objects.filter(owner=self.owner).exists())
            self.assertEqual(request.full_url, "http://127.0.0.1:8001/v1/predict")
            self.assertEqual(
                json.loads(request.data),
                {
                    "purchase_weekday": 2,
                    "promised_lead_days": 10,
                    "item_count": 2,
                    "items_total_brl": 100,
                    "freight_total_brl": 15,
                },
            )
            self.assertEqual(timeout, 2)
            return BytesIO(b'{"risk_score":0.24,"model_version":"model-v1"}')

        with patch(OPEN_URL, side_effect=response_from_inference):
            result = self.submit()

        self.assertEqual(result.status_code, 201)
        data = result.json()
        self.assertEqual(data["predictions"][0]["risk_score"], 0.24)
        self.assertEqual(data["predictions"][0]["model_version"], "model-v1")
        self.assertEqual(self.client.get(result["Location"]).json(), data)

    def test_unavailable_inference_preserves_order_and_allows_another_attempt(self):
        with patch(OPEN_URL, side_effect=URLError("offline")), self.assertLogs("apps.orders.services"):
            response = self.submit()
        self.assertEqual(response.status_code, 201)
        failed = response.json()
        self.assertEqual(failed["predictions"][0]["status"], "unavailable")
        self.assertIsNone(failed["predictions"][0]["risk_score"])

        with patch(OPEN_URL, return_value=BytesIO(SUCCESS)):
            retried = self.client.post(reverse("orders:predict", args=[failed["id"]]))

        self.assertEqual(retried.status_code, 201)
        history = self.client.get(response["Location"]).json()["predictions"]
        self.assertEqual([entry["status"] for entry in history], ["succeeded", "unavailable"])
        self.assertEqual(Order.objects.count(), 1)

    def test_repeated_request_key_preserves_one_order_and_prediction(self):
        headers = {"Idempotency-Key": str(uuid4())}
        body = {**SAMPLE_ORDER, "items_total_brl": 100}
        with patch(OPEN_URL, return_value=BytesIO(SUCCESS)) as call:
            first = self.submit(body, headers=headers)
            replayed = self.submit(headers=headers)
            changed = self.submit({**SAMPLE_ORDER, "item_count": 3}, headers=headers)

        self.assertEqual(first.status_code, 201)
        self.assertEqual(replayed.status_code, 200)
        self.assertEqual(replayed.json(), first.json())
        self.assertEqual(changed.status_code, 409)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(Order.objects.count(), 1)
        self.assertEqual(Prediction.objects.count(), 1)

    def test_order_ownership_applies_to_list_detail_and_retry(self):
        with patch(OPEN_URL, return_value=BytesIO(SUCCESS)):
            created = self.submit()

        self.client.force_login(self.other)
        self.assertEqual(self.client.get(self.collection_url).json()["count"], 0)
        self.assertEqual(self.client.get(created["Location"]).status_code, 404)
        self.assertEqual(
            self.client.post(reverse("orders:predict", args=[created.json()["id"]])).status_code,
            404,
        )
        self.client.logout()
        self.assertEqual(self.client.get(self.collection_url).status_code, 401)

    def test_invalid_promised_date_does_not_save_or_call_inference(self):
        with patch(OPEN_URL) as call:
            result = self.submit({**SAMPLE_ORDER, "promised_delivery_date": "2018-08-07"})

        self.assertEqual(result.status_code, 400)
        self.assertIn("promised_delivery_date", result.json()["errors"])
        self.assertFalse(Order.objects.exists())
        call.assert_not_called()

    def test_invalid_inference_score_is_stored_as_unavailable(self):
        body = b'{"risk_score":1.5,"model_version":"model-v2"}'
        with patch(OPEN_URL, return_value=BytesIO(body)), self.assertLogs("apps.orders.services"):
            result = self.submit()

        self.assertEqual(result.status_code, 201)
        self.assertEqual(Prediction.objects.get().status, Prediction.Status.UNAVAILABLE)
