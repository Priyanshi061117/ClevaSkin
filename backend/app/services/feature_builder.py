"""Prototype v1 product-to-model feature generation for ClevaSkin.

Known catalogue products are resolved through the original product ingredient
match audit. New/unlisted products use conservative exact-name/unique-alias
matching against the prototype ingredient matrix. Ambiguous aliases are left
unmatched rather than guessed.

This module generates the 15 inputs expected by the saved prototype_v1 model.
It does not generate clinical conclusions or the insufficient_evidence label.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import pandas as pd

from backend.app.config import PROJECT_ROOT


MATRIX_PATH = (
    PROJECT_ROOT / "data" / "prototype" / "ingredient_suitability_matrix_used.csv"
)
AUDIT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "product_ingredient_match_audit.csv"
)

PROFILES = {
    "P01": {"skin_type": "Oily", "concern": "Acne", "sensitivity": "Low"},
    "P02": {"skin_type": "Oily", "concern": "Blackheads", "sensitivity": "High"},
    "P03": {"skin_type": "Dry", "concern": "Dryness", "sensitivity": "Low"},
    "P04": {"skin_type": "Dry", "concern": "Redness", "sensitivity": "High"},
    "P05": {"skin_type": "Combination", "concern": "Acne", "sensitivity": "Medium"},
    "P06": {"skin_type": "Sensitive", "concern": "Redness", "sensitivity": "High"},
    "P07": {"skin_type": "Normal", "concern": "Texture", "sensitivity": "Low"},
    "P08": {"skin_type": "Oily", "concern": "Pores", "sensitivity": "Medium"},
}

SKIN_FLAG_COLUMNS = {
    "Oily": "oily_skin",
    "Dry": "dry_skin",
    "Combination": "combination_skin",
    "Sensitive": "sensitive_skin",
    "Normal": "normal_skin",
}

CONCERN_FLAG_COLUMNS = {
    "Acne": "acne_concern",
    "Blackheads": "blackheads_concern",
    "Redness": "redness_concern",
    "Dryness": "dryness_concern",
    "Texture": "texture_concern",
    "Pores": "pores_concern",
}

# The prototype v1 matrix uses this wording in should_avoid for skin-type flags.
SKIN_AVOID_TERMS = {
    "Oily": "Oily",
    "Dry": "Dry Dehydrated",
    "Combination": "Combination",
    "Sensitive": "Sensitive",
    "Normal": "Normal",
}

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


class FeatureGenerationError(ValueError):
    """Raised when product/profile information cannot be converted safely."""


def normalize_name(value: object) -> str:
    """Use the same normalization convention as the fixed ingredient pipeline."""
    if value is None:
        return ""
    text = str(value).lower().replace("&", " and ").strip()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_inci(value: str) -> list[str]:
    """Split comma-delimited INCI while preserving the known 1,2-Hexanediol name."""
    text = str(value or "").replace("\n", " ").replace("\r", " ")
    token = "__CLEVA_12_HEXANEDIOL__"
    text = re.sub(
        r"\b1\s*,\s*2\s*-\s*hexanediol\b",
        token,
        text,
        flags=re.IGNORECASE,
    )
    parts = [part.strip(" .;\t") for part in text.split(",")]
    return [part.replace(token, "1,2-Hexanediol").strip() for part in parts if part]


def _truthy_flag(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _numeric_flag(value: object) -> bool:
    return str(value).strip() in {"1", "1.0"}


def _parse_semicolon_terms(value: object) -> set[str]:
    return {
        term.strip().lower()
        for term in str(value or "").split(";")
        if term.strip()
    }


def _audit_bool(value: object) -> bool:
    return value is True or str(value).strip().lower() in {"true", "1", "1.0"}


@lru_cache(maxsize=1)
def load_ingredient_references():
    """Load the prototype ingredient matrix and original product match audit once."""
    if not MATRIX_PATH.exists():
        raise FileNotFoundError(f"Ingredient matrix not found: {MATRIX_PATH}")
    if not AUDIT_PATH.exists():
        raise FileNotFoundError(f"Product ingredient match audit not found: {AUDIT_PATH}")

    matrix = pd.read_csv(MATRIX_PATH).fillna("")
    audit = pd.read_csv(AUDIT_PATH).fillna("")

    required_matrix_columns = {
        "ingredient", "normalized_name", "aliases", "should_avoid",
        "comedogenic_rating", "irritancy", "fragrance", "fa_trigger",
        *SKIN_FLAG_COLUMNS.values(), *CONCERN_FLAG_COLUMNS.values(),
    }
    missing = required_matrix_columns.difference(matrix.columns)
    if missing:
        raise FeatureGenerationError(
            f"Ingredient matrix is missing required columns: {sorted(missing)}"
        )

    required_audit_columns = {
        "brand", "product_name", "product_type", "product_ingredient",
        "matched", "matched_canonical_ingredient",
    }
    missing = required_audit_columns.difference(audit.columns)
    if missing:
        raise FeatureGenerationError(
            f"Product match audit is missing required columns: {sorted(missing)}"
        )

    # Canonical matrix lookup. A duplicate canonical key is not silently replaced.
    canonical_lookup = {}
    for row in matrix.to_dict(orient="records"):
        keys = {
            normalize_name(row.get("ingredient", "")),
            normalize_name(row.get("normalized_name", "")),
        }
        for key in keys - {""}:
            if key in canonical_lookup and canonical_lookup[key] != row:
                raise FeatureGenerationError(
                    f"Duplicate canonical ingredient key in matrix: {key}"
                )
            canonical_lookup[key] = row

    # Aliases can collide (for example, a common name can refer to multiple
    # canonical records). Keep all candidates and only use aliases when unique.
    alias_candidates: dict[str, dict[str, dict]] = {}
    for row in matrix.to_dict(orient="records"):
        canonical = normalize_name(row.get("ingredient", ""))
        if not canonical:
            continue
        for alias in str(row.get("aliases", "")).split(";"):
            key = normalize_name(alias)
            if key:
                alias_candidates.setdefault(key, {})[canonical] = row

    unique_alias_lookup = {
        key: next(iter(candidates.values()))
        for key, candidates in alias_candidates.items()
        if len(candidates) == 1
    }

    # Product-specific audit lookup for exact reproduction of catalogue matches.
    audit_lookup = {}
    for row in audit.to_dict(orient="records"):
        key = (
            normalize_name(row.get("brand", "")),
            normalize_name(row.get("product_name", "")),
            normalize_name(row.get("product_type", "")),
            normalize_name(row.get("product_ingredient", "")),
        )
        audit_lookup[key] = {
            "matched": _audit_bool(row.get("matched", False)),
            "canonical": str(row.get("matched_canonical_ingredient", "")).strip(),
        }

    return matrix, canonical_lookup, unique_alias_lookup, audit_lookup


def _resolve_ingredient(
    ingredient: str,
    product_identity: tuple[str, str, str],
    canonical_lookup: dict,
    alias_lookup: dict,
    audit_lookup: dict,
):
    """Resolve via the original product audit first, then conservative matrix aliases."""
    brand, product_name, product_type = product_identity
    audit_key = (
        normalize_name(brand),
        normalize_name(product_name),
        normalize_name(product_type),
        normalize_name(ingredient),
    )

    if audit_key in audit_lookup:
        audit_match = audit_lookup[audit_key]
        if not audit_match["matched"]:
            return None
        canonical_key = normalize_name(audit_match["canonical"])
        row = canonical_lookup.get(canonical_key)
        if row is None:
            raise FeatureGenerationError(
                "The product match audit points to a canonical ingredient "
                f"missing from the matrix: {audit_match['canonical']}"
            )
        return row

    ingredient_key = normalize_name(ingredient)
    # Prefer a direct canonical-name match over an alias.
    row = canonical_lookup.get(ingredient_key)
    if row is not None:
        return row

    # Only accept an alias if it maps to exactly one canonical matrix record.
    return alias_lookup.get(ingredient_key)


def build_product_feature_details(
    *,
    brand: str,
    product_name: str,
    product_type: str,
    ingredients: str,
    profile_id: str,
) -> dict:
    """Build exact prototype v1 model features plus ingredient match diagnostics."""
    if profile_id not in PROFILES:
        raise FeatureGenerationError(
            f"Unknown profile_id '{profile_id}'. Expected one of {sorted(PROFILES)}."
        )
    if not str(product_type).strip():
        raise FeatureGenerationError("product_type cannot be empty.")

    ingredient_list = split_inci(ingredients)
    if not ingredient_list:
        raise FeatureGenerationError("At least one product ingredient is required.")

    matrix, canonical_lookup, alias_lookup, audit_lookup = load_ingredient_references()
    identity = (brand, product_name, product_type)

    matched_rows = []
    matched_names = []
    unmatched_names = []

    # Preserve occurrence order and count repeated ingredient occurrences, as v1 did.
    for ingredient in ingredient_list:
        row = _resolve_ingredient(
            ingredient, identity, canonical_lookup, alias_lookup, audit_lookup
        )
        if row is None:
            unmatched_names.append(ingredient)
        else:
            matched_rows.append(row)
            matched_names.append(ingredient)

    total_count = len(ingredient_list)
    matched_count = len(matched_rows)
    unmatched_count = len(unmatched_names)
    profile = PROFILES[profile_id]

    def count_true(column: str) -> int:
        return sum(_truthy_flag(row.get(column, "")) for row in matched_rows)

    def count_numeric_flag(column: str) -> int:
        return sum(_numeric_flag(row.get(column, "")) for row in matched_rows)

    avoid_term = SKIN_AVOID_TERMS[profile["skin_type"]].lower()
    documented_avoid_count = sum(
        avoid_term in _parse_semicolon_terms(row.get("should_avoid", ""))
        for row in matched_rows
    )

    irritancy_count = sum(
        str(row.get("irritancy", "")).strip().lower() in {"medium", "high"}
        for row in matched_rows
    )

    comedogenic_values = []
    for row in matched_rows:
        value = str(row.get("comedogenic_rating", "")).strip()
        if value:
            try:
                comedogenic_values.append(float(value))
            except ValueError:
                continue

    features = {
        "product_type": str(product_type).strip(),
        "profile_id": profile_id,
        "skin_type": profile["skin_type"],
        "concern": profile["concern"],
        "sensitivity": profile["sensitivity"],
        "ingredient_coverage": round(matched_count / total_count, 4),
        "matched_ingredient_count": matched_count,
        "unmatched_ingredient_count": unmatched_count,
        "positive_skin_type_ingredient_count": count_true(
            SKIN_FLAG_COLUMNS[profile["skin_type"]]
        ),
        "positive_concern_ingredient_count": count_true(
            CONCERN_FLAG_COLUMNS[profile["concern"]]
        ),
        "documented_avoid_signal_count": documented_avoid_count,
        "irritancy_signal_count": irritancy_count,
        "max_comedogenic_rating": max(comedogenic_values, default=0.0),
        "fragrance_ingredient_count": count_numeric_flag("fragrance"),
        "fungal_acne_flagged_ingredient_count": count_numeric_flag("fa_trigger"),
    }

    # Guard against accidental schema drift before data reaches the model.
    if list(features) != EXPECTED_FEATURES:
        raise FeatureGenerationError("Generated feature schema/order is incorrect.")

    return {
        "features": features,
        "matched_ingredients": matched_names,
        "unmatched_ingredients": unmatched_names,
    }


def build_product_features(**kwargs) -> dict:
    """Return only the 15 model input features."""
    return build_product_feature_details(**kwargs)["features"]
