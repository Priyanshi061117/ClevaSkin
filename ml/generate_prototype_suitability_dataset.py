"""Rebuild ClevaSkin's prototype product-profile feature dataset.

Run from the CLEVASKIN project root:
    python ml/generate_prototype_suitability_dataset.py

Required inputs:
    data/prototype/prototype_products_1000.csv
    data/prototype/ingredient_suitability_matrix_used.csv

Outputs:
    data/prototype/prototype_product_profile_dataset.csv
    data/prototype/prototype_ml_train.csv
    data/prototype/prototype_ml_test.csv
    data/prototype/prototype_dataset_report.json

Labels are transparent heuristic labels generated from the supplied ingredient
matrix. They are NOT dermatologist-validated and are NOT clinical safety labels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "prototype"
PRODUCTS_FILE = DATA_DIR / "prototype_products_1000.csv"
MATRIX_FILE = DATA_DIR / "ingredient_suitability_matrix_used.csv"

FULL_OUTPUT = DATA_DIR / "prototype_product_profile_dataset.csv"
TRAIN_OUTPUT = DATA_DIR / "prototype_ml_train.csv"
TEST_OUTPUT = DATA_DIR / "prototype_ml_test.csv"
REPORT_OUTPUT = DATA_DIR / "prototype_dataset_report.json"

# These are the exact eight profiles used for the trained prototype model.
PROFILES = [
    {"profile_id": "P01", "skin_type": "Oily", "concern": "Acne", "sensitivity": "Low"},
    {"profile_id": "P02", "skin_type": "Oily", "concern": "Blackheads", "sensitivity": "High"},
    {"profile_id": "P03", "skin_type": "Dry", "concern": "Dryness", "sensitivity": "Low"},
    {"profile_id": "P04", "skin_type": "Dry", "concern": "Redness", "sensitivity": "High"},
    {"profile_id": "P05", "skin_type": "Combination", "concern": "Acne", "sensitivity": "Medium"},
    {"profile_id": "P06", "skin_type": "Sensitive", "concern": "Redness", "sensitivity": "High"},
    {"profile_id": "P07", "skin_type": "Normal", "concern": "Texture", "sensitivity": "Low"},
    {"profile_id": "P08", "skin_type": "Oily", "concern": "Pores", "sensitivity": "Medium"},
]

SKIN_FLAG = {
    "Oily": "oily_skin",
    "Dry": "dry_skin",
    "Sensitive": "sensitive_skin",
    "Combination": "combination_skin",
    "Normal": "normal_skin",
}
CONCERN_FLAG = {
    "Acne": "acne_concern",
    "Blackheads": "blackheads_concern",
    "Redness": "redness_concern",
    "Dryness": "dryness_concern",
    "Texture": "texture_concern",
    "Pores": "pores_concern",
}

CATEGORICAL_FEATURES = ["product_type", "profile_id", "skin_type", "concern", "sensitivity"]
NUMERIC_FEATURES = [
    "ingredient_coverage", "matched_ingredient_count", "unmatched_ingredient_count",
    "positive_skin_type_ingredient_count", "positive_concern_ingredient_count",
    "documented_avoid_signal_count", "irritancy_signal_count", "max_comedogenic_rating",
    "fragrance_ingredient_count", "fungal_acne_flagged_ingredient_count",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def norm(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    value = str(value).lower().replace("&", " and ").strip()
    value = re.sub(r"\([^)]*\)", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def split_inci(value: Any) -> list[str]:
    """Split comma-separated INCI names while preserving 1,2-Hexanediol."""
    if value is None or pd.isna(value):
        return []
    text = str(value).replace("\n", " ").replace("\r", " ")
    token = "__CLEVA_12_HEXANEDIOL__"
    text = re.sub(r"\b1\s*,\s*2\s*-\s*hexanediol\b", token, text, flags=re.I)
    parts = []
    for part in text.split(","):
        part = part.strip(" .;\t")
        part = part.replace(token, "1,2-Hexanediol").strip()
        if part:
            parts.append(part)
    return parts


def parse_semicolon_values(value: Any) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    return {norm(x) for x in re.split(r"[;|]", str(value)) if norm(x)}


def truthy(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def number_or_none(value: Any) -> float | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def make_matrix_lookup(matrix: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Index matrix rows by canonical normalized name and all listed aliases."""
    lookup: dict[str, dict[str, Any]] = {}
    for _, row in matrix.iterrows():
        rec = row.to_dict()
        keys = {norm(row.get("normalized_name", "")), norm(row.get("ingredient", ""))}
        keys.update(parse_semicolon_values(row.get("aliases", "")))
        for key in keys:
            if key and key not in lookup:
                lookup[key] = rec
    return lookup


def relevant_avoid_signal(rec: dict[str, Any], profile: dict[str, str]) -> bool:
    """Conservative profile-relevant avoid matching; generic 'Related Allergy' is ignored."""
    terms = parse_semicolon_values(rec.get("should_avoid", ""))
    skin = profile["skin_type"].lower()
    concern = profile["concern"].lower()
    sensitivity = profile["sensitivity"].lower()
    relevant_terms = {
        "oily": {"oily", "oily skin"},
        "dry": {"dry", "dry skin", "dry dehydrated"},
        "sensitive": {"sensitive", "sensitive skin"},
        "combination": {"combination", "combination skin"},
        "normal": {"normal", "normal skin"},
    }
    targets = relevant_terms.get(skin, set())
    if sensitivity == "high":
        targets |= {"sensitive", "sensitive skin"}
    targets |= {"acne"} if concern == "acne" else set()
    targets |= {"blackheads"} if concern == "blackheads" else set()
    targets |= {"redness", "rosacea"} if concern == "redness" else set()
    targets |= {"dryness", "dry dehydrated"} if concern == "dryness" else set()
    targets |= {"texture"} if concern == "texture" else set()
    targets |= {"pores"} if concern == "pores" else set()
    return bool(terms & targets)


def build_row(product: dict[str, Any], profile: dict[str, str], lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ingredients = split_inci(product.get("ingredients", ""))
    matched: list[tuple[str, dict[str, Any]]] = []
    unmatched: list[str] = []
    seen = set()
    for ingredient in ingredients:
        key = norm(ingredient)
        if not key or key in seen:
            continue
        seen.add(key)
        rec = lookup.get(key)
        if rec is None:
            unmatched.append(ingredient)
        else:
            matched.append((ingredient, rec))

    total = len(matched) + len(unmatched)
    coverage = (len(matched) / total) if total else 0.0
    skin_flag = SKIN_FLAG[profile["skin_type"]]
    concern_flag = CONCERN_FLAG[profile["concern"]]

    positive_skin = sum(1 for _, rec in matched if truthy(rec.get(skin_flag)))
    positive_concern = sum(1 for _, rec in matched if truthy(rec.get(concern_flag)))
    avoid_count = sum(1 for _, rec in matched if relevant_avoid_signal(rec, profile))

    # High irritancy is treated as a caution signal only for high-sensitivity profiles.
    irritancy_count = sum(
        1 for _, rec in matched
        if str(rec.get("irritancy", "")).strip().lower() == "high"
        and profile["sensitivity"] == "High"
    )

    comedogenic_values = [number_or_none(rec.get("comedogenic_rating")) for _, rec in matched]
    known_comedogenic = [x for x in comedogenic_values if x is not None]
    max_comedogenic = max(known_comedogenic) if known_comedogenic else 0

    fragrance_count = sum(1 for _, rec in matched if truthy(rec.get("fragrance")))
    fungal_count = sum(1 for _, rec in matched if truthy(rec.get("fa_trigger")))

    # Label rules documented in prototype_dataset_report.json.
    comedogenic_caution = (
        profile["concern"] in {"Acne", "Blackheads"} and max_comedogenic >= 4
    )
    caution_reasons = []
    if avoid_count:
        caution_reasons.append("profile-relevant documented avoid signal")
    if irritancy_count:
        caution_reasons.append("high irritancy signal for high-sensitivity profile")
    if comedogenic_caution:
        caution_reasons.append("comedogenic rating >=4 for acne/blackhead profile")

    if caution_reasons:
        label = "caution"
        reason = "; ".join(caution_reasons)
    elif coverage >= 0.65 and (positive_skin > 0 or positive_concern > 0):
        label = "suitable_under_available_evidence"
        reason = "At least one matched ingredient has an explicit profile-relevant positive tag; no caution signal detected in matched records."
    else:
        label = "insufficient_evidence"
        reason = "Insufficient matched ingredient coverage or no explicit profile-relevant positive ingredient evidence."

    return {
        "product_id": product.get("product_id", ""),
        "brand": product.get("brand", ""),
        "product_name": product.get("product_name", ""),
        "product_type": product.get("product_type", ""),
        **profile,
        "ingredient_coverage": round(coverage, 4),
        "matched_ingredient_count": len(matched),
        "unmatched_ingredient_count": len(unmatched),
        "positive_skin_type_ingredient_count": positive_skin,
        "positive_concern_ingredient_count": positive_concern,
        "documented_avoid_signal_count": avoid_count,
        "irritancy_signal_count": irritancy_count,
        "max_comedogenic_rating": max_comedogenic,
        "fragrance_ingredient_count": fragrance_count,
        "fungal_acne_flagged_ingredient_count": fungal_count,
        "label": label,
        "label_reason": reason,
        "matched_ingredients": "; ".join(name for name, _ in matched),
        "unmatched_ingredients": "; ".join(unmatched),
        "label_source": "ingredient_matrix_rule_v1",
        "label_version": "prototype_v1",
        "is_clinically_validated": False,
    }


def main() -> None:
    if not PRODUCTS_FILE.exists():
        raise FileNotFoundError(f"Missing input: {PRODUCTS_FILE}")
    if not MATRIX_FILE.exists():
        raise FileNotFoundError(f"Missing input: {MATRIX_FILE}")

    products = pd.read_csv(PRODUCTS_FILE, dtype=object).fillna("")
    matrix = pd.read_csv(MATRIX_FILE, dtype=object).fillna("")
    required_product_cols = {"product_id", "brand", "product_name", "product_type", "ingredients"}
    required_matrix_cols = {"ingredient", "normalized_name", "aliases", "should_avoid", "comedogenic_rating", "irritancy", "fragrance", "fa_trigger"}
    missing_p = required_product_cols - set(products.columns)
    missing_m = required_matrix_cols - set(matrix.columns)
    if missing_p or missing_m:
        raise ValueError(f"Missing product columns: {sorted(missing_p)}; missing matrix columns: {sorted(missing_m)}")

    lookup = make_matrix_lookup(matrix)
    rows = []
    for _, product in products.iterrows():
        product_dict = product.to_dict()
        for profile in PROFILES:
            rows.append(build_row(product_dict, profile, lookup))

    full = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    full.to_csv(FULL_OUTPUT, index=False, encoding="utf-8-sig")

    # Split by product ID, so all profile rows for a product remain in one partition.
    train_ids, test_ids = train_test_split(
        full["product_id"].drop_duplicates().to_numpy(),
        test_size=0.20,
        random_state=42,
    )
    train = full[full["product_id"].isin(train_ids)].copy()
    test = full[full["product_id"].isin(test_ids)].copy()

    # Keep insufficient-evidence cases outside the binary classifier training set.
    train = train[train["label"] != "insufficient_evidence"].copy()
    test = test[test["label"] != "insufficient_evidence"].copy()
    train.to_csv(TRAIN_OUTPUT, index=False, encoding="utf-8-sig")
    test.to_csv(TEST_OUTPUT, index=False, encoding="utf-8-sig")

    report = {
        "selected_products": int(products.shape[0]),
        "profile_count": len(PROFILES),
        "product_profile_rows": int(full.shape[0]),
        "label_counts": {str(k): int(v) for k, v in full["label"].value_counts().items()},
        "train_rows": int(train.shape[0]),
        "test_rows": int(test.shape[0]),
        "train_products": int(len(train_ids)),
        "test_products": int(len(test_ids)),
        "model_features": MODEL_FEATURES,
        "label_rules": {
            "caution": "Relevant documented avoid signal, high irritancy for high-sensitivity profile, or max comedogenic rating >=4 for acne/blackhead profiles.",
            "suitable_under_available_evidence": "Ingredient coverage >=65%, at least one explicit skin-type or concern positive flag, and no caution signal.",
            "insufficient_evidence": "Neither suitability nor caution rule is met; excluded from binary ML train/test files.",
        },
        "split_method": "80/20 product-group holdout; all profiles for a product stay in the same split.",
        "random_seed": 42,
        "clinical_validation": False,
        "notes": [
            "This script regenerates features from the selected 1,000-product subset and the supplied ingredient matrix.",
            "It does not repeat the original 18,721-product selection step.",
            "Blank ingredient flags are treated as unknown, not as documented positive evidence.",
            "Labels are heuristic prototype labels, not clinical safety ratings.",
        ],
    }
    REPORT_OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Dataset generation complete.")
    print("Products:", len(products))
    print("Profiles:", len(PROFILES))
    print("Product-profile rows:", len(full))
    print("Label counts:\n", full["label"].value_counts().to_string())
    print("Train rows:", len(train), "| Test rows:", len(test))
    print("Saved files:")
    for path in (FULL_OUTPUT, TRAIN_OUTPUT, TEST_OUTPUT, REPORT_OUTPUT):
        print(" -", path)
    print("\nNOTE: Labels are rule-generated and are not clinically validated.")


if __name__ == "__main__":
    main()
