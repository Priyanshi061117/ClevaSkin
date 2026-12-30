"""
ClevaSkin prototype ML training pipeline.
Run from the project root:
    python ml/train_suitability_models.py

Reads the prepared product-group train/test CSV files.
Compares Logistic Regression, Random Forest, MLP Neural Network,
and (if installed) XGBoost.

Saves models and evaluation reports under models/prototype_v1/.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "prototype"
OUT_DIR = ROOT / "models" / "prototype_v1"

TRAIN_FILE = DATA_DIR / "prototype_ml_train.csv"
TEST_FILE = DATA_DIR / "prototype_ml_test.csv"

TARGET = "label"

DROP_COLUMNS = [
    "label", "label_reason", "product_id", "brand", "product_name",
    "matched_ingredients", "unmatched_ingredients", "label_source",
    "label_version", "is_clinically_validated",
]

CATEGORICAL = [
    "product_type", "profile_id", "skin_type", "concern", "sensitivity"
]

NUMERIC = [
    "ingredient_coverage", "matched_ingredient_count",
    "unmatched_ingredient_count", "positive_skin_type_ingredient_count",
    "positive_concern_ingredient_count", "documented_avoid_signal_count",
    "irritancy_signal_count", "max_comedogenic_rating",
    "fragrance_ingredient_count", "fungal_acne_flagged_ingredient_count",
]


def load_data():
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Could not find training files. Expected:\n"
            f"{TRAIN_FILE}\n{TEST_FILE}\n"
            "Put the prototype CSV files in CLEVASKIN/data/prototype/."
        )

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    for col in CATEGORICAL + NUMERIC:
        if col not in train.columns or col not in test.columns:
            raise ValueError(f"Expected feature column missing: {col}")

    return train, test


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), CATEGORICAL),

            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
        ],
        remainder="drop",
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train, test = load_data()

    X_train = train[CATEGORICAL + NUMERIC].copy()
    X_test = test[CATEGORICAL + NUMERIC].copy()

    y_train = train[TARGET].astype(str)
    y_test = test[TARGET].astype(str)

    # Two-class prototype model.
    # "insufficient_evidence" is handled separately by application logic.
    if set(y_train.unique()) != set(y_test.unique()):
        raise ValueError(
            "Train/test label classes differ. Check the prepared split."
        )

    classes = sorted(y_train.unique())
    class_to_int = {name: i for i, name in enumerate(classes)}
    int_to_class = {i: name for name, i in class_to_int.items()}

    # Positive class for ROC-AUC
    positive_class = "caution"

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        # Deep Learning model
        "mlp_neural_network": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42
        ),
    }

    # Add XGBoost if installed
    try:
        from xgboost import XGBClassifier

        candidates["xgboost"] = XGBClassifier(
            n_estimators=350,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

    except ImportError:
        print("XGBoost is not installed. Skipping XGBoost.")

    results = []
    fitted = {}

    for name, estimator in candidates.items():

        preprocessor = build_preprocessor()

        model = Pipeline([
            ("preprocess", preprocessor),
            ("classifier", estimator),
        ])

        # XGBoost requires integer-encoded target labels.
        if name == "xgboost":
            y_fit = y_train.map(class_to_int)
        else:
            y_fit = y_train

        model.fit(X_train, y_fit)

        raw_pred = model.predict(X_test)

        if name == "xgboost":
            y_pred = pd.Series(raw_pred).map(int_to_class).astype(str)
        else:
            y_pred = pd.Series(raw_pred).astype(str)

        # Robust ROC-AUC: explicitly use probability of the caution class.
        auc = None

        try:
            probabilities = model.predict_proba(X_test)
            classifier = model.named_steps["classifier"]

            model_classes = classifier.classes_

            if name == "xgboost":
                caution_encoded = class_to_int[positive_class]
                positive_index = list(model_classes).index(caution_encoded)
                y_auc = y_test.map(class_to_int)
            else:
                positive_index = list(model_classes).index(positive_class)
                y_auc = y_test

            auc = float(
                roc_auc_score(
                    y_auc,
                    probabilities[:, positive_index]
                )
            )

        except Exception as e:
            print(f"ROC-AUC could not be calculated for {name}: {e}")

        metrics = {
            "model": name,

            "accuracy": float(
                accuracy_score(y_test, y_pred)
            ),

            "precision_macro": float(
                precision_score(
                    y_test, y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "recall_macro": float(
                recall_score(
                    y_test, y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "f1_macro": float(
                f1_score(
                    y_test, y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "roc_auc_caution": auc,

            "classification_report": classification_report(
                y_test,
                y_pred,
                output_dict=True,
                zero_division=0
            ),

            "confusion_matrix": confusion_matrix(
                y_test,
                y_pred,
                labels=classes
            ).tolist(),

            "class_order_for_confusion_matrix": classes,
        }

        results.append(metrics)
        fitted[name] = model

        # Save each trained candidate
        joblib.dump(model, OUT_DIR / f"{name}.joblib")

        print(
            f"{name}: "
            f"accuracy={metrics['accuracy']:.3f}, "
            f"macro_f1={metrics['f1_macro']:.3f}, "
            f"macro_precision={metrics['precision_macro']:.3f}, "
            f"macro_recall={metrics['recall_macro']:.3f}, "
            f"roc_auc={metrics['roc_auc_caution']}"
        )

    # Select model by macro F1
    best = max(results, key=lambda item: item["f1_macro"])

    report = {
        "dataset": "ClevaSkin prototype v1",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_products": int(train.product_id.nunique()),
        "test_products": int(test.product_id.nunique()),
        "target": TARGET,
        "classes": classes,
        "positive_class_for_roc_auc": positive_class,
        "selection_metric": "macro_f1",
        "best_model": best["model"],
        "models": results,

        "important_limitation": (
            "Labels are rule-generated from the supplied ingredient matrix. "
            "Evaluation measures how well models reproduce those prototype "
            "rules, not clinical safety or real-world product outcomes. "
            "Test products are held out by product ID, but labels and "
            "features share rule-derived evidence."
        ),
    }

    with open(
        OUT_DIR / "model_comparison_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)

    joblib.dump(
        fitted[best["model"]],
        OUT_DIR / "best_suitability_model.joblib"
    )

    print("\nBest model by macro F1:", best["model"])
    print("Saved models and report to:", OUT_DIR)
    print("Report:", OUT_DIR / "model_comparison_report.json")
    print("\nNOTE: 'insufficient_evidence' is handled outside the classifier.")


if __name__ == "__main__":
    main()
