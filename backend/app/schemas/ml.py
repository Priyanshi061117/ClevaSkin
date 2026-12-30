

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MLPredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    # Categorical features
    product_type: str = Field(min_length=1)
    profile_id: str = Field(min_length=1)
    skin_type: str = Field(min_length=1)
    concern: str = Field(min_length=1)
    sensitivity: str = Field(min_length=1)

    # Numerical features
    ingredient_coverage: float = Field(ge=0, le=1)

    matched_ingredient_count: int = Field(ge=0)
    unmatched_ingredient_count: int = Field(ge=0)

    positive_skin_type_ingredient_count: int = Field(ge=0)
    positive_concern_ingredient_count: int = Field(ge=0)

    documented_avoid_signal_count: int = Field(ge=0)
    irritancy_signal_count: int = Field(ge=0)

    max_comedogenic_rating: float | None = Field(
        default=None,
        ge=0
    )

    fragrance_ingredient_count: int = Field(ge=0)
    fungal_acne_flagged_ingredient_count: int = Field(ge=0)


class SHAPFactor(BaseModel):

    feature: str
    shap_value: float

    influence: Literal[
        "increases_predicted_class",
        "decreases_predicted_class",
        "neutral"
    ]


class SHAPExplanationResponse(BaseModel):

    explained_class: str

    top_factors: list[SHAPFactor]

    method: str

    note: str


class MLPredictionResponse(BaseModel):

    predicted_label: Literal[
        "caution",
        "suitable_under_available_evidence"
    ]

    model_version: str

    class_probabilities: dict[str, float]

    explanation: SHAPExplanationResponse

    note: str


class MLModelInfoResponse(BaseModel):

    model_loaded: bool
    model_name: str
    model_version: str
    feature_count: int
    features: list[str]
    classes: list[str]
    limitation: str
