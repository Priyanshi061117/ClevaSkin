"""Generate SHAP explanations for ClevaSkin's trained Random Forest model.

Run from the CLEVASKIN project root:
    python ml/generate_shap_explanations.py

Reads the existing prototype test split and saved Random Forest pipeline.
Writes global feature importance, a SHAP summary plot, and one example
prediction explanation under models/prototype_v1/shap/.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "prototype"
MODEL_DIR = ROOT / "models" / "prototype_v1"
OUTPUT_DIR = MODEL_DIR / "shap"
TEST_FILE = DATA_DIR / "prototype_ml_test.csv"
MODEL_FILE = MODEL_DIR / "random_forest.joblib"

CATEGORICAL = ["product_type", "profile_id", "skin_type", "concern", "sensitivity"]
NUMERIC = [
    "ingredient_coverage", "matched_ingredient_count",
    "unmatched_ingredient_count", "positive_skin_type_ingredient_count",
    "positive_concern_ingredient_count", "documented_avoid_signal_count",
    "irritancy_signal_count", "max_comedogenic_rating",
    "fragrance_ingredient_count", "fungal_acne_flagged_ingredient_count",
]
FEATURES = CATEGORICAL + NUMERIC


def main():
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Missing test data: {TEST_FILE}")
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Missing trained Random Forest: {MODEL_FILE}\n"
            "Run python ml/train_suitability_models.py first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(TEST_FILE)
    X_test = test[FEATURES].copy()

    pipeline = joblib.load(MODEL_FILE)
    preprocessor = pipeline.named_steps["preprocess"]
    forest = pipeline.named_steps["classifier"]

    # SHAP explains the Random Forest after the same preprocessing used in training.
    transformed = preprocessor.transform(X_test)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = preprocessor.get_feature_names_out()
    X_transformed = pd.DataFrame(transformed, columns=feature_names)

    # A fixed sample keeps runtime and plot size manageable and repeatable.
    sample_size = min(500, len(X_transformed))
    X_sample = X_transformed.sample(n=sample_size, random_state=42)

    explainer = shap.TreeExplainer(forest)
    raw_values = explainer.shap_values(X_sample)
    classes = list(forest.classes_)

    # Select SHAP contributions for the suitable class, regardless of SHAP version.
    suitable_label = "suitable_under_available_evidence"
    if suitable_label in classes:
        class_index = classes.index(suitable_label)
    else:
        class_index = 1 if len(classes) > 1 else 0

    if isinstance(raw_values, list):
        values = np.asarray(raw_values[class_index])
    else:
        values = np.asarray(raw_values)
        if values.ndim == 3:
            # Recent SHAP versions return (rows, features, classes).
            values = values[:, :, class_index]
        elif values.ndim != 2:
            raise ValueError(f"Unexpected SHAP output shape: {values.shape}")

    # Global importance: mean absolute contribution for the suitable class.
    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap_value": np.abs(values).mean(axis=0),
    }).sort_values("mean_absolute_shap_value", ascending=False)
    importance.to_csv(OUTPUT_DIR / "global_feature_importance.csv", index=False)

    # SHAP summary plot (top 20 features).
    plt.figure()
    shap.summary_plot(
        values, X_sample, feature_names=list(feature_names),
        max_display=20, show=False
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    # Explain one held-out example with its original profile/product context.
    first_index = X_sample.index[0]
    local_values = values[0]
    local = pd.DataFrame({
        "feature": feature_names,
        "transformed_value": X_sample.iloc[0].to_numpy(),
        "shap_value_for_suitable_class": local_values,
        "absolute_shap_value": np.abs(local_values),
    }).sort_values("absolute_shap_value", ascending=False)
    local.to_csv(OUTPUT_DIR / "example_prediction_shap.csv", index=False)

    original_row = test.loc[first_index]
    prediction = pipeline.predict(X_test.loc[[first_index]])[0]
    probabilities = pipeline.predict_proba(X_test.loc[[first_index]])[0]
    probability_by_class = {
        str(label): float(prob) for label, prob in zip(classes, probabilities)
    }
    example = {
        "product_id": str(original_row.get("product_id", "")),
        "product_name": str(original_row.get("product_name", "")),
        "profile_id": str(original_row.get("profile_id", "")),
        "actual_label": str(original_row.get("label", "")),
        "predicted_label": str(prediction),
        "class_probabilities": probability_by_class,
        "shap_explained_class": str(classes[class_index]),
        "note": (
            "SHAP values describe how model features influenced this model output. "
            "They do not establish clinical safety or dermatological effectiveness."
        ),
    }
    with open(OUTPUT_DIR / "example_prediction.json", "w", encoding="utf-8") as f:
        json.dump(example, f, indent=2)

    print("SHAP explanations generated successfully.")
    print("Output folder:", OUTPUT_DIR)
    print("Files created:")
    print(" - global_feature_importance.csv")
    print(" - shap_summary.png")
    print(" - example_prediction_shap.csv")
    print(" - example_prediction.json")
    print("Explained class:", classes[class_index])
    print("Example predicted class:", prediction)


if __name__ == "__main__":
    main()
