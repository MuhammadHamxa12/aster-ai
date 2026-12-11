import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from inference.main import create_app
from ml.delivery_risk.dataset import FEATURE_COLUMNS

PAYLOAD = {
    "purchase_weekday": 2,
    "promised_lead_days": 10,
    "item_count": 2,
    "items_total_brl": 100.0,
    "freight_total_brl": 15.0,
}


class InferenceApiTests(TestCase):
    def setUp(self) -> None:
        self.artifact = Path(self.enterContext(TemporaryDirectory())) / "model.pkl"
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression())
        self.pipeline.fit(
            [[0, 12, 1, 30.0, 7.5], [1, 15, 2, 40.0, 6.0], list(PAYLOAD.values())],
            [0, 0, 1],
        )
        self.write_artifact(FEATURE_COLUMNS)

    def write_artifact(self, feature_columns: tuple[str, ...]) -> None:
        with self.artifact.open("wb") as stream:
            pickle.dump(
                {
                    "pipeline": self.pipeline,
                    "feature_columns": feature_columns,
                    "model_version": "test-version",
                    "threshold": 0.25,
                },
                stream,
            )

    def test_predicts_using_the_loaded_artifact_and_feature_order(self) -> None:
        with TestClient(create_app(self.artifact)) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            self.assertEqual(
                client.get("/ready").json(),
                {"status": "ready", "model_version": "test-version"},
            )
            payload = dict(reversed(PAYLOAD.items()))
            response = client.post("/v1/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model_version"], "test-version")
        expected_score = self.pipeline.predict_proba([list(PAYLOAD.values())])[0, 1]
        self.assertAlmostEqual(response.json()["risk_score"], expected_score)

    def test_rejects_invalid_or_extra_prediction_inputs(self) -> None:
        with TestClient(create_app(self.artifact)) as client:
            for fields in (
                {"item_count": 0},
                {"purchase_weekday": 7},
                {"freight_total_brl": -1},
                {"promised_lead_days": "10"},
                {"late_delivery": 1},
            ):
                with self.subTest(fields=fields):
                    response = client.post("/v1/predict", json={**PAYLOAD, **fields})
                    self.assertEqual(response.status_code, 422)
            response = client.post(
                "/v1/predict",
                content='{"items_total_brl": 1e309}',
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(response.status_code, 422)

    def test_missing_configuration_keeps_health_available(self) -> None:
        with patch.dict(os.environ, {"DELIVERY_RISK_MODEL_PATH": ""}):
            with TestClient(create_app()) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/ready").status_code, 503)
                self.assertEqual(client.post("/v1/predict", json=PAYLOAD).status_code, 503)

    def test_incompatible_artifact_fails_startup(self) -> None:
        self.write_artifact(tuple(reversed(FEATURE_COLUMNS)))

        with self.assertRaisesRegex(ValueError, "incompatible feature schema"):
            with TestClient(create_app(self.artifact)):
                self.fail("Startup unexpectedly succeeded.")
