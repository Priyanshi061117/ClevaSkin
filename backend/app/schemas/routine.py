
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RoutineProduct(BaseModel):
    product_id: str
    brand: str
    product_name: str
    product_type: str
    ingredients: str
    predicted_label: str
    suitability_probability: float
    ingredient_coverage: float
    reason: str
    ingredient_evidence: list[dict[str, Any]] = Field(default_factory=list)


class RoutineResponse(BaseModel):
    id: int
    profile_id: str
    routine_json: dict[str, Any]
    created_at: datetime


class RoutineListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    profile_id: str
    routine_json: dict[str, Any]
    created_at: datetime

