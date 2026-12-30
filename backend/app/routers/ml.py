
from fastapi import APIRouter, HTTPException

from backend.app.schemas.ml import (
    MLPredictionRequest,
    MLPredictionResponse,
    MLModelInfoResponse,
)
from backend.app.schemas.product_features import ProductFeatureRequest

from backend.app.services.feature_builder import (
    FeatureGenerationError,
    build_product_feature_details,
)

from backend.app.services.ml_service import (
    ModelArtifactError,
    get_model_info,
    predict_suitability_details,
)

from backend.app.services.shap_service import (
    SHAPExplanationError,
    explain_prediction,
)


router = APIRouter(
    prefix="/api/ml",
    tags=["Machine Learning"],
)


@router.get(
    "/model-info",
    response_model=MLModelInfoResponse
)
def model_information():

    try:
        return get_model_info()

    except ModelArtifactError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )


def generate_prediction_result(features: dict):
    """
    Generate prediction, probabilities and individual SHAP explanation.
    """

    prediction_result = predict_suitability_details(features)

    prediction = prediction_result["predicted_label"]

    probabilities = prediction_result["class_probabilities"]

    explanation = explain_prediction(
        features,
        prediction
    )

    return {
        "predicted_label": prediction,
        "model_version": "prototype_v1",
        "class_probabilities": probabilities,
        "explanation": explanation,
        "note": (
            "This is a prototype ML prediction based on rule-generated "
            "training labels. It is not a clinical diagnosis or guarantee "
            "of product safety. Insufficient evidence is handled separately."
        )
    }


@router.post(
    "/predict",
    response_model=MLPredictionResponse
)
def predict_product_suitability(
    request: MLPredictionRequest
):

    try:

        return generate_prediction_result(
            request.model_dump()
        )

    except ModelArtifactError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except SHAPExplanationError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {type(exc).__name__}"
        )


@router.post("/build-features")
def build_features(request: ProductFeatureRequest):

    try:

        return build_product_feature_details(
            **request.model_dump()
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except FeatureGenerationError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )


@router.post(
    "/predict-product"
)
def predict_from_product(
    request: ProductFeatureRequest
):

    try:

        result = build_product_feature_details(
            **request.model_dump()
        )

        prediction_result = generate_prediction_result(
            result["features"]
        )

        return {
            **prediction_result,
            "features": result["features"],
            "matched_ingredients": result["matched_ingredients"],
            "unmatched_ingredients": result["unmatched_ingredients"]
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except FeatureGenerationError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except ModelArtifactError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except SHAPExplanationError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Product prediction failed: {type(exc).__name__}"
        )

