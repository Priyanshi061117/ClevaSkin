
from functools import lru_cache

import joblib
import pandas as pd

from backend.app.config import PROJECT_ROOT


# Existing trained model
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "prototype_v1"
    / "best_suitability_model.joblib"
)


# Exact feature order used during model training
EXPECTED_FEATURES = [
    "product_type",
    "profile_id",
    "skin_type",
    "concern",
    "sensitivity",
    "ingredient_coverage",
    "matched_ingredient_count",
    "unmatched_ingredient_count",
    "positive_skin_type_ingredient_count",
    "positive_concern_ingredient_count",
    "documented_avoid_signal_count",
    "irritancy_signal_count",
    "max_comedogenic_rating",
    "fragrance_ingredient_count",
    "fungal_acne_flagged_ingredient_count",
]


EXPECTED_CLASSES = {
    "caution",
    "suitable_under_available_evidence",
}


class ModelArtifactError(Exception):
    """Raised when the saved ML model cannot be loaded or verified."""


@lru_cache(maxsize=1)
def load_suitability_model():
    """
    Load the saved Scikit-learn pipeline once.
    """

    if not MODEL_PATH.exists():
        raise ModelArtifactError(
            f"Trained model not found: {MODEL_PATH}"
        )

    try:
        model = joblib.load(MODEL_PATH)

    except Exception as exc:
        raise ModelArtifactError(
            f"Could not load trained model: {type(exc).__name__}"
        ) from exc

    # Verify expected feature columns
    actual_features = list(
        getattr(model, "feature_names_in_", [])
    )

    if actual_features != EXPECTED_FEATURES:
        raise ModelArtifactError(
            "Model feature schema does not match "
            "the expected prototype v1 features."
        )

    # Verify classifier classes
    actual_classes = set(
        str(value) for value in model.classes_
    )

    if actual_classes != EXPECTED_CLASSES:
        raise ModelArtifactError(
            f"Unexpected model classes: {actual_classes}"
        )

    return model


def get_model_info():
    """
    Return information about the loaded model.
    """

    model = load_suitability_model()

    classifier = model.named_steps["classifier"]

    return {
        "model_loaded": True,
        "model_name": type(classifier).__name__,
        "model_version": "prototype_v1",
        "feature_count": len(EXPECTED_FEATURES),
        "features": EXPECTED_FEATURES,
        "classes": [
            str(value) for value in model.classes_
        ],
        "limitation": (
            "The model reproduces prototype rule-generated "
            "labels. Its predictions are not clinical diagnoses "
            "or guarantees of product safety. "
            "Insufficient evidence is handled separately."
        ),
    }


def predict_suitability(features: dict):
    """
    Generate a suitability prediction using
    the saved Random Forest pipeline.
    """

    model = load_suitability_model()

    # Maintain exactly the feature order used during training
    feature_row = {
        column: features[column]
        for column in EXPECTED_FEATURES
    }

    input_df = pd.DataFrame(
        [feature_row],
        columns=EXPECTED_FEATURES
    )

    prediction = model.predict(input_df)[0]

    return str(prediction)


def predict_suitability_details(features: dict):
    """
    Return the predicted class and probabilities for all classes.
    """

    model = load_suitability_model()

    feature_row = {
        column: features[column]
        for column in EXPECTED_FEATURES
    }

    input_df = pd.DataFrame(
        [feature_row],
        columns=EXPECTED_FEATURES
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    probability_by_class = {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    return {
        "predicted_label": str(prediction),
        "class_probabilities": probability_by_class
    }
