import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from ml.delivery_risk.dataset import FEATURE_COLUMNS

from .schemas import PredictionRequest, PredictionResponse


@dataclass(frozen=True, slots=True)
class DeliveryRiskModel:
    version: str
    pipeline: Pipeline

    def predict(self, payload: PredictionRequest) -> PredictionResponse:
        inputs = payload.model_dump()
        features = [inputs[name] for name in FEATURE_COLUMNS]
        score = float(self.pipeline.predict_proba([features])[0, 1])
        return PredictionResponse(model_version=self.version, risk_score=score)


def load_model(path: Path) -> DeliveryRiskModel:
    # The operator must point this path to a trusted training artifact.
    with path.open("rb") as stream, warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = pickle.load(stream)

    if not isinstance(bundle, dict) or bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("The delivery-risk model has an incompatible feature schema.")
    pipeline = bundle.get("pipeline")
    if (
        not isinstance(pipeline, Pipeline)
        or getattr(pipeline, "n_features_in_", None) != len(FEATURE_COLUMNS)
        or list(getattr(pipeline, "classes_", [])) != [0, 1]
    ):
        raise ValueError("The delivery-risk model is missing a fitted binary classifier.")

    model_version = bundle.get("model_version")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("The delivery-risk model has no version.")
    return DeliveryRiskModel(version=model_version, pipeline=pipeline)
