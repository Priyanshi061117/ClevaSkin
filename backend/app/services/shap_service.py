
from functools import lru_cache

import numpy as np
import pandas as pd
import shap

from backend.app.services.ml_service import (
    EXPECTED_FEATURES,
    load_suitability_model,
)


class SHAPExplanationError(Exception):
    """Raised when an individual SHAP explanation cannot be generated."""


@lru_cache(maxsize=1)
def load_shap_explainer():
    """
    Load the existing model and cache its SHAP TreeExplainer.
    """

    try:
        model = load_suitability_model()

        preprocessor = model.named_steps["preprocess"]
        classifier = model.named_steps["classifier"]

        explainer = shap.TreeExplainer(classifier)

        feature_names = list(
            preprocessor.get_feature_names_out()
        )

        return model, preprocessor, explainer, feature_names

    except Exception as exc:
        raise SHAPExplanationError(
            f"Could not initialize SHAP: {type(exc).__name__}"
        ) from exc


def get_class_shap_values(raw_values, class_index):
    """
    Normalize SHAP output across SHAP versions.
    """

    if hasattr(raw_values, "values"):
        raw_values = raw_values.values

    if isinstance(raw_values, list):
        values = np.asarray(raw_values[class_index])

    else:
        values = np.asarray(raw_values)

        if values.ndim == 3:
            values = values[:, :, class_index]

        elif values.ndim != 2:
            raise SHAPExplanationError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

    if values.ndim != 2 or values.shape[0] != 1:
        raise SHAPExplanationError(
            f"Expected one prediction row, got shape {values.shape}"
        )

    return values[0]


def get_original_feature_name(transformed_name):
    """
    Map a transformed feature back to one of the original 15 features.
    """

    clean_name = transformed_name.split("__", 1)[-1]

    matching_features = [
        feature
        for feature in EXPECTED_FEATURES
        if clean_name == feature
        or clean_name.startswith(feature + "_")
    ]

    if not matching_features:
        raise SHAPExplanationError(
            f"Cannot map transformed feature: {transformed_name}"
        )

    return max(matching_features, key=len)


def explain_prediction(features: dict, predicted_class: str):
    """
    Generate an individual explanation for the predicted class.
    """

    try:
        model, preprocessor, explainer, feature_names = (
            load_shap_explainer()
        )

        feature_row = {
            column: features[column]
            for column in EXPECTED_FEATURES
        }

        input_df = pd.DataFrame(
            [feature_row],
            columns=EXPECTED_FEATURES
        )

        transformed = preprocessor.transform(input_df)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed_df = pd.DataFrame(
            transformed,
            columns=feature_names
        )

        classes = [
            str(value)
            for value in model.classes_
        ]

        if predicted_class not in classes:
            raise SHAPExplanationError(
                "Predicted class is not present in the model."
            )

        class_index = classes.index(predicted_class)

        raw_values = explainer.shap_values(
            transformed_df
        )

        shap_values = get_class_shap_values(
            raw_values,
            class_index
        )

        if len(shap_values) != len(feature_names):
            raise SHAPExplanationError(
                "SHAP values do not match transformed feature count."
            )

        # Aggregate one-hot encoded contributions into original features.
        aggregated = {
            feature: 0.0
            for feature in EXPECTED_FEATURES
        }

        for name, value in zip(feature_names, shap_values):
            original_name = get_original_feature_name(name)

            aggregated[original_name] += float(value)

        # Sort original features by absolute SHAP contribution.
        ranked = sorted(
            aggregated.items(),
            key=lambda item: abs(item[1]),
            reverse=True
        )

        top_factors = []

        for feature, value in ranked[:5]:

            if value > 0:
                influence = "increases_predicted_class"
            elif value < 0:
                influence = "decreases_predicted_class"
            else:
                influence = "neutral"

            top_factors.append({
                "feature": feature,
                "shap_value": round(value, 6),
                "influence": influence
            })

        return {
            "explained_class": predicted_class,
            "top_factors": top_factors,
            "method": "SHAP TreeExplainer",
            "note": (
                "SHAP values explain how model features influenced "
                "the predicted class. They do not establish clinical "
                "safety or dermatological effectiveness."
            )
        }

    except SHAPExplanationError:
        raise

    except Exception as exc:
        raise SHAPExplanationError(
            f"Individual SHAP explanation failed: {type(exc).__name__}"
        ) from exc
