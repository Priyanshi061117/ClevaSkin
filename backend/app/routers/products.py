from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.security import get_current_user
from backend.app.database import get_db
from backend.app.models import User, SkinProfile
from backend.app.services.product_catalogue_service import (
    search_products, product_type_options, get_catalogue_product,
)
from backend.app.services.recommendation_service import discover_products

router = APIRouter(prefix="/api/products", tags=["Product Catalogue"])


def _normalise_category(product_type: str) -> str | None:
    value = " ".join(product_type.strip().lower().replace("_", " ").replace("-", " ").split())
    category_map = {
        "serum": "serum",
        "general moisturizer": "general_moisturizer",
        "face cleanser": "face_cleanser",
        "sunscreen": "sunscreen",
        "toner": "toner",
        "facial treatment": "facial_treatment",
        "eye moisturizer": "eye_moisturizer",
        "sheet mask": "sheet_mask",
        "exfoliator": "exfoliator",
        "wet mask": "wet_mask",
        "day moisturizer": "day_moisturizer",
        "night moisturizer": "night_moisturizer",
        "oil": "oil",
        "essence": "essence",
        "overnight mask": "overnight_mask",
        # Backwards-compatible aliases for older clients.
        "cleanser": "cleanser", "treatment": "treatment",
        "moisturizer": "moisturizer", "facial oil": "oil",
    }
    return category_map.get(value)


@router.get("/search")
def search_catalogue_products(
    q: str = Query(default="", max_length=120),
    brand: str | None = Query(default=None, max_length=120),
    product_type: str | None = Query(default=None, max_length=80),
    limit: int = Query(default=12, ge=1, le=30),
    current_user: User = Depends(get_current_user),
):
    try:
        return {"results": search_products(q, brand, product_type, limit)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Product search failed: {type(exc).__name__}")


@router.get("/types")
def get_product_types(current_user: User = Depends(get_current_user)):
    try:
        return {"product_types": product_type_options()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not load product types: {type(exc).__name__}")


# Keep this static route above /{product_id} to prevent integer-path parsing errors.
@router.get("/recommendations")
def get_personalised_recommendations(
    product_type: str = Query(..., min_length=2, max_length=80),
    limit: int = Query(default=3, ge=1, le=5),
    exclude_product_name: str | None = Query(default=None, max_length=255),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    profile = db.query(SkinProfile).filter(SkinProfile.user_id == current_user.id).first()
    if profile is None:
        raise HTTPException(status_code=400, detail="Complete your skin profile before requesting recommendations.")
    category = _normalise_category(product_type)
    if category is None:
        raise HTTPException(status_code=422, detail="Choose one of the supported catalogue product types.")
    try:
        return discover_products(profile.profile_id, profile.allergens or [], category, limit, exclude_product_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not generate recommendations: {type(exc).__name__}")


@router.get("/{product_id}")
def get_catalogue_product_detail(
    product_id: int,
    current_user: User = Depends(get_current_user),
):
    try:
        product = get_catalogue_product(product_id)
        if product is None:
            raise HTTPException(status_code=404, detail="Product not found in the supported catalogue.")
        return product
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not load product details: {type(exc).__name__}")
