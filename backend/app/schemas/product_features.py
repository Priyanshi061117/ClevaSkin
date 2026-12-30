from pydantic import BaseModel, ConfigDict, Field
from typing import Literal


class ProductFeatureRequest(BaseModel):
    """Raw product information and one of the eight prototype v1 profiles."""

    model_config = ConfigDict(extra="forbid")

    brand: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    product_type: str = Field(min_length=1)
    ingredients: str = Field(min_length=1)
    profile_id: Literal["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
