"""Validate reconstructed prototype v1 feature generation against all 8,000 rows.

Run from the ClevaSkin project root:
    python -m ml.validate_prototype_v1_feature_generator

This script does not modify datasets, models, or the FAISS index. It writes a
small JSON validation report and writes a CSV only if mismatches are found.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from backend.app.services.feature_builder import (
    EXPECTED_FEATURES,
    build_product_features,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE_DIR = ROOT / "data" / "prototype"
PRODUCTS_FILE = PROTOTYPE_DIR / "prototype_products_1000.csv"
REFERENCE_FILE = PROTOTYPE_DIR / "prototype_product_profile_dataset.csv"
REPORT_FILE = PROTOTYPE_DIR / "prototype_v1_feature_validation_report.json"
MISMATCH_FILE = PROTOTYPE_DIR / "prototype_v1_feature_validation_mismatches.csv"

CATEGORICAL_FEATURES = [
    "product_type", "profile_id", "skin_type", "concern", "sensitivity"
]
NUMERIC_FEATURES = [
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
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def values_equal(expected, actual, feature):
    if feature in CATEGORICAL_FEATURES:
        return str(expected) == str(actual)
    return math.isclose(
        float(expected), float(actual), rel_tol=0.0, abs_tol=1e-12
    )


def main():
    for path in (PRODUCTS_FILE, REFERENCE_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required validation file not found: {path}")

    products = pd.read_csv(PRODUCTS_FILE).fillna("")
    reference = pd.read_csv(REFERENCE_FILE).fillna("")

    required_product_columns = {
        "product_id", "brand", "product_name", "product_type", "ingredients"
    }
    missing = required_product_columns.difference(products.columns)
    if missing:
        raise ValueError(f"Product catalogue is missing columns: {sorted(missing)}")

    missing = set(["product_id", *ALL_FEATURES]).difference(reference.columns)
    if missing:
        raise ValueError(f"Reference dataset is missing columns: {sorted(missing)}")

    if len(products) != 1000:
        raise ValueError(f"Expected 1,000 prototype products; found {len(products)}")
    if len(reference) != 8000:
        raise ValueError(f"Expected 8,000 product-profile rows; found {len(reference)}")

    product_lookup = products.set_index("product_id").to_dict(orient="index")
    mismatch_counts = {feature: 0 for feature in ALL_FEATURES}
    mismatches = []
    generated_rows = 0

    for row in reference.itertuples(index=False):
        product = product_lookup.get(row.product_id)
        if product is None:
            raise ValueError(f"Product ID missing from catalogue: {row.product_id}")

        generated = build_product_features(
            brand=product["brand"],
            product_name=product["product_name"],
            product_type=product["product_type"],
            ingredients=product["ingredients"],
            profile_id=row.profile_id,
        )
        generated_rows += 1

        for feature in ALL_FEATURES:
            expected = getattr(row, feature)
            actual = generated[feature]
            if not values_equal(expected, actual, feature):
                mismatch_counts[feature] += 1
                if len(mismatches) < 5000:
                    mismatches.append({
                        "product_id": row.product_id,
                        "profile_id": row.profile_id,
                        "feature": feature,
                        "expected": expected,
                        "actual": actual,
                    })

    total_mismatches = sum(mismatch_counts.values())
    report = {
        "validation": "PASS" if total_mismatches == 0 else "FAIL",
        "products_checked": int(len(products)),
        "profiles_per_product": int(reference.groupby("product_id").size().min()),
        "product_profile_rows_checked": generated_rows,
        "features_checked_per_row": len(ALL_FEATURES),
        "total_feature_comparisons": generated_rows * len(ALL_FEATURES),
        "total_mismatches": total_mismatches,
        "mismatches_by_feature": mismatch_counts,
        "matching_method": (
            "Original product_ingredient_match_audit.csv for known catalogue "
            "products, canonical ingredient matrix for feature flags, and "
            "conservative unique-alias fallback for products absent from audit."
        ),
        "note": (
            "This validates feature reconstruction against the saved prototype "
            "v1 dataset. It does not establish clinical validity or validate "
            "the binary model as a medical safety assessment."
        ),
    }

    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if mismatches:
        pd.DataFrame(mismatches).to_csv(MISMATCH_FILE, index=False)
    elif MISMATCH_FILE.exists():
        MISMATCH_FILE.unlink()

    print("\nCLE VASKIN PROTOTYPE V1 FEATURE VALIDATION")
    print("-" * 48)
    print(f"Products checked:              {len(products):,}")
    print(f"Product-profile rows checked:  {generated_rows:,}")
    print(f"Features checked per row:      {len(ALL_FEATURES)}")
    print(f"Total feature comparisons:     {generated_rows * len(ALL_FEATURES):,}")
    print(f"Total mismatches:              {total_mismatches:,}")
    print("\nMismatches by feature:")
    for feature, count in mismatch_counts.items():
        print(f"  {feature}: {count}")
    print(f"\nValidation result: {report['validation']}")
    print(f"Report saved to: {REPORT_FILE}")
    if mismatches:
        print(f"Mismatch details saved to: {MISMATCH_FILE}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
