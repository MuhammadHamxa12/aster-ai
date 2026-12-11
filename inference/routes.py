from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from .model import DeliveryRiskModel
from .schemas import PredictionRequest, PredictionResponse

router = APIRouter()


def get_model(request: Request) -> DeliveryRiskModel:
    model = request.app.state.delivery_risk_model
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The delivery-risk model is not configured.",
        )
    return model


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", responses={503: {"description": "Model unavailable"}})
def readiness(model: Annotated[DeliveryRiskModel, Depends(get_model)]) -> dict[str, str]:
    return {"status": "ready", "model_version": model.version}


@router.post("/v1/predict", responses={503: {"description": "Model unavailable"}})
def predict(
    payload: PredictionRequest, model: Annotated[DeliveryRiskModel, Depends(get_model)]
) -> PredictionResponse:
    return model.predict(payload)
