from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    purchase_weekday: int = Field(ge=0, le=6, description="Monday is 0.")
    promised_lead_days: int = Field(ge=0)
    item_count: int = Field(ge=1)
    items_total_brl: float = Field(ge=0)
    freight_total_brl: float = Field(ge=0)


class PredictionResponse(BaseModel):
    model_version: str
    risk_score: float = Field(ge=0, le=1)
