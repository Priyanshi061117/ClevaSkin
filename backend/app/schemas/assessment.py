
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.schemas.product_features import ProductFeatureRequest


class ProductAssessmentRequest(ProductFeatureRequest):
    """Product details; the authenticated user's saved profile is authoritative."""

    profile_id: Literal["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"] | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class AssessmentResponse(BaseModel):
    brand: str
    product_name: str
    product_type: str
    profile_id: str

    predicted_label: Literal[
        "caution",
        "suitable_under_available_evidence",
    ]

    model_version: str

    class_probabilities: dict[str, float]

    shap_explanation: dict[str, Any]

    generated_explanation: str

    features: dict[str, Any]

    matched_ingredients: list[Any]
    unmatched_ingredients: list[Any]

    retrieved_count: int

    evidence: list[dict[str, Any]]

    sources: list[str]

    llm_model: str | None = None

    note: str

    product_match_found: bool
    ingredient_level_evidence_found: bool
    evidence_quality: str
    usable_evidence_count: int
    personal_allergen_check: dict[str, Any] = Field(default_factory=dict)
    customer_explanation: dict[str, Any] = Field(default_factory=dict)
