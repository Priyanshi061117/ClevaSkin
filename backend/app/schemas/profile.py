from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

ProfileId = Literal["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
SkinType = Literal["Oily", "Dry", "Combination", "Normal"]
Concern = Literal["Acne", "Blackheads", "Redness", "Dryness", "Texture", "Pores"]
Sensitivity = Literal["Low", "Medium", "High"]


class SkinProfileRequest(BaseModel):
    """Customer questionnaire input. Profile IDs/names are assigned server-side."""
    skin_type: SkinType
    primary_concern: Concern
    secondary_concerns: list[str] = Field(default_factory=list, max_length=12)
    sensitivity: Sensitivity
    allergens: list[str] = Field(default_factory=list, max_length=30)


class SkinProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    user_id: int
    profile_id: ProfileId
    profile_name: str | None
    allergens: list[str]
    skin_type: str | None = None
    primary_concern: str | None = None
    secondary_concerns: list[str] = Field(default_factory=list)
    sensitivity: str | None = None
    profile_version: str = "mapping_v1"
    profile_mapping_note: str | None = None
    updated_at: datetime
