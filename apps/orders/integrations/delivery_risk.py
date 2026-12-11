import json
from dataclasses import dataclass
from http.client import HTTPException
from urllib.request import Request, urlopen

from django.conf import settings


class InferenceUnavailable(Exception):
    """The inference service failed to return a usable prediction."""


@dataclass(frozen=True, slots=True)
class RiskEstimate:
    score: float
    model_version: str


def get_risk_estimate(features: dict[str, int | float]) -> RiskEstimate:
    url = settings.DELIVERY_RISK_API_URL.rstrip("/") + "/v1/predict"
    try:
        request = Request(
            url,
            data=json.dumps(features).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urlopen(request, timeout=settings.DELIVERY_RISK_API_TIMEOUT) as response:
            body = response.read(4097)
    except (OSError, HTTPException, ValueError) as error:
        raise InferenceUnavailable("Failed to reach the delivery risk service.") from error

    if len(body) > 4096:
        raise InferenceUnavailable("The delivery risk response was too large.")
    try:
        payload = json.loads(body)
    except ValueError as error:
        raise InferenceUnavailable("The delivery risk response was not valid JSON.") from error
    if not isinstance(payload, dict):
        raise InferenceUnavailable("The delivery risk response was not a JSON object.")

    score = payload.get("risk_score")
    version = payload.get("model_version")
    if (
        type(score) not in (int, float)
        or not 0 <= score <= 1
        or not isinstance(version, str)
        or not version.strip()
        or len(version) > 100
        or "\0" in version
    ):
        raise InferenceUnavailable("The delivery risk response did not match the API contract.")
    return RiskEstimate(score=float(score), model_version=version)
