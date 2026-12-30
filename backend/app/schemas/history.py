
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class AssessmentHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    profile_id: str
    brand: str
    product_name: str
    product_type: str
    predicted_label: str
    class_probabilities: dict[str, float]
    created_at: datetime


class AssessmentHistoryDetail(AssessmentHistoryItem):
    ingredients: str
    result_json: dict[str, Any]
