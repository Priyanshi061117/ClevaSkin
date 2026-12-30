
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import User, Assessment
from backend.app.security import get_current_user

from backend.app.schemas.assessment import (
    ProductAssessmentRequest,
    AssessmentResponse,
)

from backend.app.services.assessment_service import (
    generate_product_assessment,
)

from backend.app.services.feature_builder import (
    FeatureGenerationError,
)

from backend.app.services.ml_service import (
    ModelArtifactError,
)

from backend.app.services.shap_service import (
    SHAPExplanationError,
)

from backend.app.services.rag_service import (
    RAGServiceError,
)
from backend.app.services.feature_builder import load_ingredient_references
from backend.app.services.routine_service import _allergen_screen
from backend.app.models import SkinProfile


router = APIRouter(
    prefix="/api/assessment",
    tags=["Integrated Product Assessment"],
)


@router.post(
    "/product",
    response_model=AssessmentResponse,
)
def assess_product(
    request: ProductAssessmentRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        saved_profile = db.query(SkinProfile).filter(
            SkinProfile.user_id == current_user.id
        ).first()
        if saved_profile is None:
            raise HTTPException(status_code=400, detail="Complete your skin profile before assessing a product.")

        request_data = request.model_dump()
        # Never trust a profile_id supplied by the browser. Use the saved profile.
        request_data["profile_id"] = saved_profile.profile_id

        # Run the existing ML + SHAP + RAG assessment.
        result = generate_product_assessment(request_data)

        # Personal allergen screening is a separate, explicit warning layer.
        # It never changes or overrides the prototype model prediction.
        declared_allergens = saved_profile.allergens or []
        try:
            refs = load_ingredient_references()
            allergen_check = _allergen_screen(
                {
                    "brand": request.brand,
                    "product_name": request.product_name,
                    "product_type": request.product_type,
                    "ingredients": request.ingredients,
                },
                declared_allergens,
                refs,
            )
            allergen_check["status"] = (
                "match_found" if allergen_check["conflicts"]
                else "review_required" if allergen_check["review_required"]
                else "no_match_identified"
            )
        except Exception:
            allergen_check = {
                "conflicts": [],
                "unresolved": list(declared_allergens),
                "review_required": True,
                "status": "check_unavailable",
            }
        allergen_check["declared_allergens"] = declared_allergens
        allergen_check["notice"] = (
            "A declared personal allergen appears in the submitted ingredient list. "
            "Do not use the product unless you have confirmed it is appropriate for you."
            if allergen_check["conflicts"] else
            "No match was identified in the available ingredient information. This does not guarantee the product is allergen-free."
        )
        result["personal_allergen_check"] = allergen_check

        # Save the complete assessment for this authenticated user.
        assessment_record = Assessment(
            user_id=current_user.id,
            profile_id=saved_profile.profile_id,
            brand=request.brand,
            product_name=request.product_name,
            product_type=request.product_type,
            ingredients=request.ingredients,
            predicted_label=result["predicted_label"],
            class_probabilities=result["class_probabilities"],
            result_json=result,
        )

        db.add(assessment_record)
        db.commit()

        return result

    except HTTPException:
        raise

    except FileNotFoundError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc))

    except FeatureGenerationError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc))

    except ModelArtifactError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc))

    except SHAPExplanationError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc))

    except RAGServiceError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc))

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Integrated assessment failed: {type(exc).__name__}",
        )
