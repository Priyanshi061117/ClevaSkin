"""Evidence-aware routine selection for the ClevaSkin prototype catalogue.

This service uses the existing prototype_v1 feature builder and saved classifier.
Its ranking rules are deterministic heuristics over catalogue and ingredient-matrix
signals; they are not clinical validation or a guarantee of product safety.
"""
from functools import lru_cache
from pathlib import Path
from typing import Any
import re

import pandas as pd

from backend.app.config import PROJECT_ROOT
from backend.app.services.feature_builder import (
    build_product_feature_details,
    load_ingredient_references,
    normalize_name,
    split_inci,
    _resolve_ingredient,
)
from backend.app.services.ml_service import load_suitability_model, EXPECTED_FEATURES
from backend.app.services.evidence_service import retrieve_assessment_evidence


PRODUCTS_PATH = PROJECT_ROOT / "data" / "prototype" / "prototype_products_1000.csv"
MIN_INGREDIENT_COVERAGE = 0.50
MIN_SUITABILITY_PROBABILITY = 0.60
SUITABLE_LABEL = "suitable_under_available_evidence"

CATEGORY_TYPES = {
    # Legacy grouped categories remain available to the routine builder.
    "cleanser": {"face cleanser"},
    "treatment": {"serum", "facial treatment", "essence", "toner"},
    "moisturizer": {"general moisturizer", "day moisturizer", "night moisturizer"},
    "sunscreen": {"sunscreen"},
    "oil": {"oil", "facial oil", "face oil"},
    # Product-discovery categories: each catalogue type is independently selectable.
    "serum": {"serum"},
    "general_moisturizer": {"general moisturizer"},
    "face_cleanser": {"face cleanser"},
    "facial_treatment": {"facial treatment"},
    "eye_moisturizer": {"eye moisturizer"},
    "sheet_mask": {"sheet mask"},
    "exfoliator": {"exfoliator"},
    "wet_mask": {"wet mask"},
    "day_moisturizer": {"day moisturizer"},
    "night_moisturizer": {"night moisturizer"},
    "toner": {"toner"},
    "essence": {"essence"},
    "overnight_mask": {"overnight mask"},
}

CATEGORY_FAMILY = {
    "cleanser": "cleanser", "face_cleanser": "cleanser",
    "treatment": "treatment", "serum": "treatment",
    "facial_treatment": "treatment", "toner": "treatment",
    "essence": "treatment", "exfoliator": "treatment",
    "sheet_mask": "treatment", "wet_mask": "treatment",
    "overnight_mask": "treatment",
    "moisturizer": "moisturizer", "general_moisturizer": "moisturizer",
    "eye_moisturizer": "moisturizer", "day_moisturizer": "moisturizer",
    "night_moisturizer": "moisturizer",
    "sunscreen": "sunscreen", "oil": "oil",
}

# Only categories that are intended to target a concern require a recognised
# concern cue. Masks and essences can still be screened on their overall signals.
CONCERN_GATED_CATEGORIES = {"treatment", "serum", "facial_treatment", "toner", "exfoliator"}

# Catalogue product types do not reliably distinguish face from body use.
# Explicit non-facial product wording is therefore excluded from treatment and
# sunscreen selection instead of being inferred as suitable for the face.
NON_FACE_USE_PATTERNS = (
    r"\bbody\b", r"\bingrown\b", r"\bscalp\b", r"\bhair\b",
    r"\bunderarm\b", r"\bfoot\b", r"\bhand\b", r"\bshav(?:e|ing)\b",
    r"\brazo(?:r)?\b",
)

MIN_INCI_INGREDIENTS = {
    "cleanser": 5,
    "treatment": 5,
    "moisturizer": 5,
    # Very short sunscreen lists in this catalogue are likely incomplete records.
    "sunscreen": 8,
    "oil": 5,
}

PROFILE_DETAILS = {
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
    "Oily": "oily_skin", "Dry": "dry_skin", "Combination": "combination_skin",
    "Sensitive": "sensitive_skin", "Normal": "normal_skin",
}
CONCERN_FLAG_COLUMNS = {
    "Acne": "acne_concern", "Blackheads": "blackheads_concern",
    "Redness": "redness_concern", "Dryness": "dryness_concern",
    "Texture": "texture_concern", "Pores": "pores_concern",
}

BROAD_FRAGRANCE_NAMES = {
    "fragrance", "parfum", "perfume", "aroma", "fragrance mix", "perfume mix",
}
FRAGRANCE_TERMS = {"fragrance", "parfum", "perfume", "aroma"}
# Ingredient names commonly used for aromatic/essential oils. This supplements
# the matrix flags; it is intentionally a conservative category screen.
ESSENTIAL_OIL_PATTERNS = (
    r"\b(lavandula|lavender|melaleuca|tea tree|mentha|peppermint|eucalyptus|"
    r"citrus|bergamot|lemon|orange|lime|grapefruit|rosemary|rosmarinus|"
    r"geranium|pelargonium|ylang|cananga|cymbopogon|lemongrass|"
    r"cinnamomum|cinnamon|clove|eugenia|thymus|thyme|sage|salvia|"
    r"juniper|pine|cedarwood|patchouli|vetiver|frankincense|myrrh)\b.*\b(oil|extract)\b",
    r"\b(essential oil|essential oils)\b",
)

# These are ranking cues, not medical claims. A product must still pass the
# trained classifier and coverage gate. Ingredient tokens are matched by name.
CONCERN_CUE_GROUPS = {
    "Acne": {
        "primary": {"salicylic acid", "benzoyl peroxide", "azelaic acid", "sulfur", "sodium ascorbyl phosphate"},
        "supportive": {"zinc pca", "niacinamide"},
    },
    "Blackheads": {
        "primary": {"salicylic acid", "betaine salicylate", "capryloyl salicylic acid", "glycolic acid", "lactic acid", "gluconolactone"},
        "supportive": {"niacinamide"},
    },
    "Redness": {
        "primary": {"panthenol", "allantoin", "centella asiatica", "madecassoside", "bisabolol", "colloidal oatmeal", "dipotassium glycyrrhizate"},
        "supportive": {"beta glucan", "glycerin"},
    },
    "Dryness": {
        "primary": {"glycerin", "hyaluronic acid", "sodium hyaluronate", "urea", "panthenol", "ceramide", "squalane", "beta glucan"},
        "supportive": {"shea butter", "petrolatum", "dimethicone"},
    },
    "Texture": {
        "primary": {"glycolic acid", "lactic acid", "mandelic acid", "gluconolactone", "retinol", "retinal"},
        "supportive": {"niacinamide", "bakuchiol"},
    },
    "Pores": {
        "primary": {"salicylic acid", "retinol", "retinal"},
        "supportive": {"niacinamide", "zinc pca"},
    },
}



def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "1.0", "true", "yes"}


def _numeric_one(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "1.0", "true"}


@lru_cache(maxsize=1)
def load_product_catalogue() -> pd.DataFrame:
    if not PRODUCTS_PATH.exists():
        raise FileNotFoundError(f"Prototype product catalogue not found: {PRODUCTS_PATH}")
    df = pd.read_csv(PRODUCTS_PATH).fillna("")
    required = {"product_id", "brand", "product_name", "product_type", "ingredients", "ingredient_coverage"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Product catalogue is missing columns: {sorted(missing)}")
    return df


def _matched_ingredient_rows(product: dict, refs: tuple) -> tuple[list[dict], list[str]]:
    _, canonical_lookup, alias_lookup, audit_lookup = refs
    identity = (str(product.get("brand", "")), str(product.get("product_name", "")), str(product.get("product_type", "")))
    rows, unmatched = [], []
    for token in split_inci(str(product.get("ingredients", ""))):
        row = _resolve_ingredient(token, identity, canonical_lookup, alias_lookup, audit_lookup)
        if row is None:
            unmatched.append(token)
        else:
            rows.append(row)
    return rows, unmatched


def _resolve_declared_allergen(name: str, refs: tuple) -> tuple[str, dict | None]:
    _, canonical_lookup, alias_lookup, _ = refs
    key = normalize_name(name)
    if key in BROAD_FRAGRANCE_NAMES:
        return "__broad_fragrance__", None
    row = canonical_lookup.get(key) or alias_lookup.get(key)
    if row:
        canonical = normalize_name(row.get("ingredient", ""))
        return canonical or key, row
    return key, None


def _allergen_screen(product: dict, allergens: list[str], refs: tuple) -> dict:
    """Separate confirmed declared-allergen conflicts from incomplete evidence.

    Confirmed conflicts exclude a candidate. Unknown ingredient/allergen metadata
    does not silently clear a candidate and does not erase the entire catalogue:
    it marks the candidate for explicit user verification.
    """
    tokens = split_inci(str(product.get("ingredients", "")))
    raw_keys = {normalize_name(token) for token in tokens}
    rows, unmatched = _matched_ingredient_rows(product, refs)
    conflicts, unresolved = [], []

    for declared in allergens:
        key = normalize_name(declared)
        canonical, allergen_row = _resolve_declared_allergen(declared, refs)
        found = key in raw_keys or canonical in raw_keys
        if not found and allergen_row:
            target = normalize_name(allergen_row.get("ingredient", ""))
            found = any(normalize_name(row.get("ingredient", "")) == target for row in rows)

        if canonical == "__broad_fragrance__":
            found = found or any(
                _numeric_one(row.get("fragrance", "")) or _numeric_one(row.get("eu_allergen", ""))
                for row in rows
            )
            found = found or any(
                any(re.search(pattern, normalize_name(token)) for pattern in ESSENTIAL_OIL_PATTERNS)
                for token in tokens
            )
            found = found or any(
                any(term in normalize_name(token).split() for term in FRAGRANCE_TERMS)
                for token in tokens
            )
            unknown_fragrance = bool(unmatched) or any(
                str(row.get("fragrance", "")).strip() == "" for row in rows
            )
            if unknown_fragrance and not found:
                unresolved.append(str(declared).strip())
        elif allergen_row is None and key not in raw_keys:
            unresolved.append(str(declared).strip())

        if found:
            conflicts.append(str(declared).strip())

    return {
        "conflicts": list(dict.fromkeys(conflicts)),
        "unresolved": list(dict.fromkeys(unresolved)),
        "review_required": bool(unresolved),
    }


def _match_cue_set(tokens: list[str], cues: set[str]) -> list[str]:
    normalized_tokens = [normalize_name(token) for token in tokens]
    found = []
    for cue in cues:
        cue_key = normalize_name(cue)
        if any(cue_key == token_key or cue_key in token_key for token_key in normalized_tokens):
            found.append(cue)
    return sorted(set(found))


def _concern_cue_matches(tokens: list[str], concern: str) -> dict[str, list[str]]:
    groups = CONCERN_CUE_GROUPS.get(concern, {"primary": set(), "supportive": set()})
    return {
        "primary": _match_cue_set(tokens, groups["primary"]),
        "supportive": _match_cue_set(tokens, groups["supportive"]),
    }


def _explicit_non_face_use(product: dict) -> bool:
    text = " ".join([
        str(product.get("product_name", "")),
        str(product.get("product_type", "")),
    ]).lower()
    # Products explicitly labelled for both face and body remain eligible;
    # body-only products are excluded from the facial routine.
    face_and_body = bool(re.search(r"\bface\s*(?:\+|and|&)\s*body\b", text))
    patterns = [pattern for pattern in NON_FACE_USE_PATTERNS if pattern != r"\bbody\b" or not face_and_body]
    return any(re.search(pattern, text) for pattern in patterns)


def _catalogue_inci_check(product: dict, category: str) -> tuple[bool, str]:
    tokens = split_inci(str(product.get("ingredients", "")))
    try:
        declared_count = int(float(product.get("ingredient_count", len(tokens))))
    except (TypeError, ValueError):
        return False, "missing_or_invalid_ingredient_count"
    if not tokens or declared_count != len(tokens):
        return False, "ingredient_count_mismatch"
    family = CATEGORY_FAMILY.get(category, category)
    minimum = MIN_INCI_INGREDIENTS[family]
    if len(tokens) < minimum:
        return False, f"ingredient_list_too_short_for_{category}"
    if family == "sunscreen" and not re.search(r"\bSPF\s*\d", str(product.get("product_name", "")), re.IGNORECASE):
        return False, "catalogue_sunscreen_has_no_explicit_spf_claim"
    return True, "passed_catalogue_inci_checks"


def _product_fit_signals(product: dict, profile_id: str, refs: tuple) -> dict[str, Any]:
    rows, unmatched = _matched_ingredient_rows(product, refs)
    profile = PROFILE_DETAILS[profile_id]
    skin_col = SKIN_FLAG_COLUMNS[profile["skin_type"]]
    concern_col = CONCERN_FLAG_COLUMNS[profile["concern"]]
    tokens = split_inci(str(product.get("ingredients", "")))

    positive_skin = sum(_truthy(row.get(skin_col, "")) for row in rows)
    positive_concern = sum(_truthy(row.get(concern_col, "")) for row in rows)
    avoid_terms = {"Oily": "oily", "Dry": "dry dehydrated", "Combination": "combination", "Sensitive": "sensitive", "Normal": "normal"}
    avoid_term = avoid_terms[profile["skin_type"]]
    documented_avoid = sum(avoid_term in str(row.get("should_avoid", "")).lower() for row in rows)
    irritancy = sum(str(row.get("irritancy", "")).strip().lower() in {"medium", "high"} for row in rows)
    irritancy_unknown = sum(str(row.get("irritancy", "")).strip() == "" for row in rows)
    fragrance = sum(_numeric_one(row.get("fragrance", "")) for row in rows)
    eu_allergens = sum(_numeric_one(row.get("eu_allergen", "")) for row in rows)
    fragrance_unknown = sum(str(row.get("fragrance", "")).strip() == "" for row in rows)
    eu_allergen_unknown = sum(str(row.get("eu_allergen", "")).strip() == "" for row in rows)
    comedogenic = []
    for row in rows:
        try:
            value = float(row.get("comedogenic_rating", ""))
            if pd.notna(value): comedogenic.append(value)
        except (TypeError, ValueError):
            pass

    denominator = max(len(rows), 1)
    sensitivity = profile["sensitivity"]
    sensitivity_multiplier = {"Low": 0.025, "Medium": 0.055, "High": 0.10}[sensitivity]
    unknown_irritancy_multiplier = {"Low": 0.004, "Medium": 0.012, "High": 0.025}[sensitivity]
    sensitivity_penalty = (
        irritancy * sensitivity_multiplier
        + irritancy_unknown * unknown_irritancy_multiplier
        + fragrance * (sensitivity_multiplier * 1.25)
        + eu_allergens * (sensitivity_multiplier * 0.5)
    )
    avoid_rate = documented_avoid / denominator
    comedogenic_penalty = max(comedogenic) / 5.0 if profile["concern"] in {"Acne", "Blackheads", "Pores"} and comedogenic else 0.0
    cue_matches = _concern_cue_matches(tokens, profile["concern"])
    product_name = normalize_name(product.get("product_name", ""))
    skin_label_penalty = 0.12 if any(label in product_name.split() and label != profile["skin_type"].lower() for label in {"oily", "dry", "combination", "sensitive", "normal"}) else 0.0

    return {
        "matched_matrix_ingredient_count": len(rows),
        "unmatched_ingredient_names": unmatched,
        "positive_skin_type_signal_count": positive_skin,
        "positive_concern_signal_count": positive_concern,
        "documented_avoid_signal_count": documented_avoid,
        "medium_or_high_irritancy_signal_count": irritancy,
        "irritancy_status_unknown_count": irritancy_unknown,
        "fragrance_signal_count": fragrance,
        "eu_allergen_signal_count": eu_allergens,
        "fragrance_status_unknown_count": fragrance_unknown,
        "eu_allergen_status_unknown_count": eu_allergen_unknown,
        "max_documented_comedogenic_rating": max(comedogenic, default=None),
        "skin_type_signal_rate": round(positive_skin / denominator, 4),
        "concern_signal_rate": round(positive_concern / denominator, 4),
        "primary_concern_cue_matches": cue_matches["primary"],
        "supportive_concern_cue_matches": cue_matches["supportive"],
        "positive_skin_type_ingredients": list(dict.fromkeys(
            str(row.get("ingredient", "")).strip()
            for row in rows if _truthy(row.get(skin_col, "")) and str(row.get("ingredient", "")).strip()
        ))[:5],
        "positive_concern_ingredients": list(dict.fromkeys(
            str(row.get("ingredient", "")).strip()
            for row in rows if _truthy(row.get(concern_col, "")) and str(row.get("ingredient", "")).strip()
        ))[:5],
        "matched_matrix_ingredients": list(dict.fromkeys(
            str(row.get("ingredient", "")).strip()
            for row in rows if str(row.get("ingredient", "")).strip()
        ))[:5],
        "documented_avoid_ingredients": list(dict.fromkeys(
            str(row.get("ingredient", "")).strip()
            for row in rows
            if avoid_term in str(row.get("should_avoid", "")).lower() and str(row.get("ingredient", "")).strip()
        ))[:5],
        "irritancy_ingredients": list(dict.fromkeys(
            str(row.get("ingredient", "")).strip()
            for row in rows
            if str(row.get("irritancy", "")).strip().lower() in {"medium", "high"}
            and str(row.get("ingredient", "")).strip()
        ))[:5],
        "primary_concern_cue_match_count": len(cue_matches["primary"]),
        "supportive_concern_cue_match_count": len(cue_matches["supportive"]),
        "_ranking_penalty": sensitivity_penalty + (avoid_rate * 0.35) + (comedogenic_penalty * 0.12) + skin_label_penalty,
    }


def _period_type_bonus(product_type: str, period: str | None) -> float:
    kind = str(product_type).strip().lower()
    if period == "morning":
        return 0.08 if kind == "day moisturizer" else (-0.06 if kind == "night moisturizer" else 0.0)
    if period == "evening":
        return 0.08 if kind == "night moisturizer" else (-0.03 if kind == "day moisturizer" else 0.0)
    return 0.0


def _customer_reason(category: str, profile_id: str, signals: dict, screen: dict) -> str:
    """Explain the actual ingredient cues behind this catalogue selection."""
    profile = PROFILE_DETAILS[profile_id]
    skin = profile["skin_type"].lower()
    concern = profile["concern"].lower()
    compatible = signals.get("positive_skin_type_ingredients", [])[:3]
    concern_cues = (
        signals.get("primary_concern_cue_matches", [])
        + signals.get("supportive_concern_cue_matches", [])
    )[:3]
    concern_names = signals.get("positive_concern_ingredients", [])[:3]

    if CATEGORY_FAMILY.get(category, category) == "treatment" and concern_cues:
        reason = (
            f"Its listed ingredients include {', '.join(concern_cues)}, which ClevaSkin's ingredient data "
            f"recognises as cues associated with your {concern} concern. These are ingredient-data "
            "signals, not proof that the product will treat the concern."
        )
    elif category == "treatment" and concern_names:
        reason = (
            f"Ingredient data flags {', '.join(concern_names)} as relevant to your {concern} concern. "
            "This is a reason for considering the product, not proof of a treatment effect."
        )
    elif compatible:
        reason = (
            f"Ingredient data flags {', '.join(compatible)} as compatible signals for {skin} skin. "
            "These signals contributed to the product's ranking; they do not guarantee that it will suit you."
        )
    else:
        matched = signals.get("matched_matrix_ingredients", [])[:3]
        if matched:
            reason = (
                f"The ingredient list includes {', '.join(matched)}, which could be matched to ClevaSkin's "
                f"ingredient data. The data did not identify a named positive compatibility signal for {skin} skin "
                "among these ingredients. The product passed the overall model and screening checks."
            )
        else:
            reason = (
                f"The available ingredient data did not identify a named positive compatibility signal for {skin} skin. "
                "The product passed the overall model and ingredient-screening checks."
            )

    caution = signals.get("documented_avoid_ingredients", [])[:2]
    irritancy = signals.get("irritancy_ingredients", [])[:2]
    if caution:
        reason += f" Ingredient data also records {', '.join(caution)} as caution signals for {skin} skin."
    if irritancy:
        reason += (
            f" {', '.join(irritancy)} have an irritancy flag in the ingredient data, "
            f"which is worth reviewing given your {profile['sensitivity'].lower()} sensitivity setting."
        )
    if screen.get("review_required"):
        reason += " Some allergen details are unavailable, so check the full manufacturer ingredient list."
    return reason


def _rank_category(df: pd.DataFrame, category: str, profile_id: str, allergens: list[str], refs: tuple, period: str | None = None) -> tuple[list[dict], dict[str, Any]]:
    allowed_types = CATEGORY_TYPES[category]
    candidates = df[df["product_type"].astype(str).str.strip().str.lower().isin(allowed_types)]
    diagnostics = {
        "catalogue_candidates": int(len(candidates)), "excluded_allergen_conflict": 0,
        "excluded_unresolved_allergen": 0, "allergen_review_candidates": 0, "excluded_low_coverage": 0,
        "excluded_model_caution": 0, "excluded_low_model_probability": 0,
        "excluded_no_concern_match": 0, "excluded_non_face_use": 0,
        "excluded_incomplete_inci": 0, "excluded_sunscreen_metadata": 0,
        "excluded_evaluation_error": 0, "eligible_candidates": 0,
    }
    prepared = []
    for product in candidates.to_dict(orient="records"):
        if _explicit_non_face_use(product):
            diagnostics["excluded_non_face_use"] += 1
            continue
        inci_ok, inci_reason = _catalogue_inci_check(product, category)
        if not inci_ok:
            if CATEGORY_FAMILY.get(category, category) == "sunscreen" and inci_reason == "catalogue_sunscreen_has_no_explicit_spf_claim":
                diagnostics["excluded_sunscreen_metadata"] += 1
            else:
                diagnostics["excluded_incomplete_inci"] += 1
            continue
        screen = _allergen_screen(product, allergens, refs)
        if screen["conflicts"]:
            diagnostics["excluded_allergen_conflict"] += 1
            continue
        # Unknown status is not a confirmed conflict. Keep the candidate visible
        # with a review warning; only a confirmed conflict is an exclusion.
        if screen["unresolved"]:
            diagnostics["allergen_review_candidates"] += 1
        try:
            feature_result = build_product_feature_details(
                brand=str(product["brand"]), product_name=str(product["product_name"]),
                product_type=str(product["product_type"]), ingredients=str(product["ingredients"]),
                profile_id=profile_id,
            )
            features = feature_result["features"]
            coverage = float(features["ingredient_coverage"])
            if coverage < MIN_INGREDIENT_COVERAGE:
                diagnostics["excluded_low_coverage"] += 1
                continue
            signals = _product_fit_signals(product, profile_id, refs)
            if category in CONCERN_GATED_CATEGORIES and signals["primary_concern_cue_match_count"] == 0 and signals["positive_concern_signal_count"] == 0:
                diagnostics["excluded_no_concern_match"] += 1
                continue
            prepared.append((product, features, coverage, signals, screen))
        except Exception:
            diagnostics["excluded_evaluation_error"] += 1

    if not prepared:
        return [], diagnostics

    # Batch model inference avoids loading/predicting the Random Forest once per
    # catalogue row. It uses the identical saved pipeline and exact feature order.
    model = load_suitability_model()
    feature_frame = pd.DataFrame(
        [{column: item[1][column] for column in EXPECTED_FEATURES} for item in prepared],
        columns=EXPECTED_FEATURES,
    )
    predicted = model.predict(feature_frame)
    probabilities = model.predict_proba(feature_frame)
    class_index = {str(label): index for index, label in enumerate(model.classes_)}
    suitable_index = class_index[SUITABLE_LABEL]

    ranked = []
    for (product, features, coverage, signals, screen), label, probability_row in zip(prepared, predicted, probabilities):
        if str(label) != SUITABLE_LABEL:
            diagnostics["excluded_model_caution"] += 1
            continue
        probability = float(probability_row[suitable_index])
        if probability < MIN_SUITABILITY_PROBABILITY:
            diagnostics["excluded_low_model_probability"] += 1
            continue
        period_bonus = _period_type_bonus(str(product["product_type"]), period)
        # Concern-active cues drive treatment selection. For cleansers and
        # moisturisers, skin compatibility is weighted more heavily so an
        # active-heavy cream is not selected as the moisturiser simply because
        # it contains treatment ingredients.
        family = CATEGORY_FAMILY.get(category, category)
        if family == "treatment":
            skin_weight, concern_weight, cue_weight = 0.10, 0.17, 0.12
        elif family == "moisturizer":
            skin_weight, concern_weight, cue_weight = 0.18, 0.04, 0.0
        elif family == "cleanser":
            skin_weight, concern_weight, cue_weight = 0.16, 0.05, 0.02
        else:
            skin_weight, concern_weight, cue_weight = 0.10, 0.03, 0.01
        score = (
            probability * 0.35 + coverage * 0.18
            + signals["skin_type_signal_rate"] * skin_weight
            + signals["concern_signal_rate"] * concern_weight
            + min(signals["primary_concern_cue_match_count"], 3) * cue_weight
            + min(signals["supportive_concern_cue_match_count"], 3) * (cue_weight * 0.25)
            + period_bonus - signals["_ranking_penalty"]
        )
        diagnostics["eligible_candidates"] += 1
        ranked.append({
            "product_id": str(product["product_id"]), "brand": str(product["brand"]),
            "product_name": str(product["product_name"]), "product_type": str(product["product_type"]),
            "ingredients": str(product["ingredients"]), "predicted_label": str(label),
            "suitability_probability": round(probability, 4), "ingredient_coverage": round(coverage, 4),
            "allergen_review_required": bool(screen.get("review_required")),
            "allergen_review_items": screen.get("unresolved", []),
            "selection_signals": {key: value for key, value in signals.items() if not key.startswith("_")},
            "_score": score,
            "reason": _customer_reason(category, profile_id, signals, screen),
        })
    ranked.sort(key=lambda item: (item["_score"], item["suitability_probability"], item["ingredient_coverage"]), reverse=True)
    return ranked, diagnostics


def _evidence_for_product(product: dict) -> list[dict[str, Any]]:
    try:
        evidence = retrieve_assessment_evidence(
            ingredients=str(product["ingredients"]), brand=str(product["brand"]),
            product_name=str(product["product_name"]), product_type=str(product["product_type"]),
        )
        return [{"ingredient": item.get("canonical_ingredient") or item.get("submitted_ingredient"), "status": item.get("status")} for item in evidence.get("ingredient_status", [])]
    except Exception:
        return [{"status": "evidence_retrieval_unavailable"}]


def _public_product(item: dict, purpose: str, step: int) -> dict:
    result = {key: value for key, value in item.items() if key != "_score"}
    result["purpose"] = purpose
    result["step"] = step
    result["ingredient_evidence"] = _evidence_for_product(item)
    return result


def generate_routine(profile_id: str, allergens: list[str]) -> dict:
    if profile_id not in PROFILE_DETAILS:
        raise ValueError(f"Unsupported profile_id: {profile_id}")
    clean_allergens = list(dict.fromkeys(str(value).strip() for value in (allergens or []) if str(value).strip()))
    catalogue = load_product_catalogue()
    refs = load_ingredient_references()

    cleanser_ranked, cleanser_diag = _rank_category(catalogue, "cleanser", profile_id, clean_allergens, refs)
    treatment_ranked, treatment_diag = _rank_category(catalogue, "treatment", profile_id, clean_allergens, refs, "evening")
    am_ranked, am_diag = _rank_category(catalogue, "moisturizer", profile_id, clean_allergens, refs, "morning")
    pm_ranked, pm_diag = _rank_category(catalogue, "moisturizer", profile_id, clean_allergens, refs, "evening")
    sunscreen_ranked, sunscreen_diag = _rank_category(catalogue, "sunscreen", profile_id, clean_allergens, refs, "morning")

    cleanser = cleanser_ranked[0] if cleanser_ranked else None
    treatment = treatment_ranked[0] if treatment_ranked else None
    am_moisturizer = am_ranked[0] if am_ranked else None
    pm_moisturizer = pm_ranked[0] if pm_ranked else None
    sunscreen = sunscreen_ranked[0] if sunscreen_ranked else None

    # Do not select the same moisturiser twice merely because period bonuses differ.
    # If the same item wins both rankings, keep it as a shared AM/PM product.
    morning, evening = [], []
    if cleanser:
        morning.append(_public_product(cleanser, "Cleanse", len(morning) + 1))
        evening.append(_public_product(cleanser, "Cleanse", len(evening) + 1))
    if am_moisturizer:
        morning.append(_public_product(am_moisturizer, "Moisturize", len(morning) + 1))
    if sunscreen:
        morning.append(_public_product(sunscreen, "Sun protection", len(morning) + 1))
    if treatment:
        evening.append(_public_product(treatment, "Treatment", len(evening) + 1))
    if pm_moisturizer:
        evening.append(_public_product(pm_moisturizer, "Moisturize", len(evening) + 1))

    diagnostics = {
        "cleanser": cleanser_diag, "treatment": treatment_diag,
        "morning_moisturizer": am_diag, "evening_moisturizer": pm_diag,
        "sunscreen": sunscreen_diag,
    }
    missing = []
    for key, value in (("cleanser", cleanser), ("treatment", treatment), ("morning_moisturizer", am_moisturizer), ("evening_moisturizer", pm_moisturizer), ("sunscreen", sunscreen)):
        if value is None: missing.append(key)

    unresolved = []
    for allergen in clean_allergens:
        canonical, row = _resolve_declared_allergen(allergen, refs)
        if row is None and canonical != "__broad_fragrance__":
            unresolved.append(allergen)

    return {
        "profile_id": profile_id,
        "profile_description": PROFILE_DETAILS[profile_id],
        "declared_allergens": clean_allergens,
        "unresolved_declared_allergens": list(dict.fromkeys(unresolved)),
        "allergen_review_required": any(
            bool(item.get("allergen_review_required"))
            for item in morning + evening
        ),
        "allergen_review_notice": (
            "One or more selected products have incomplete fragrance/allergen reference data. They are provisional candidates only; verify the complete manufacturer INCI and declared allergens before use."
            if any(bool(item.get("allergen_review_required")) for item in morning + evening)
            else None
        ),
        "morning": morning,
        "evening": evening,
        "missing_categories": missing,
        "candidate_diagnostics": diagnostics,
        "selection_notes": [
            "Only products from data/prototype/prototype_products_1000.csv were considered.",
            "The saved prototype_v1 model and the existing 15-feature builder were used without retraining or changing the model.",
            "Declared allergens are checked against raw INCI names, canonical matrix names and unique aliases. Broad fragrance declarations also check fragrance/EU-allergen flags and common essential-oil name patterns.",
            "Confirmed declared-allergen conflicts are excluded. Unknown fragrance/allergen metadata is flagged for user verification rather than silently cleared or used to reject the entire catalogue.",
            "Products marked allergen_review_required are provisional candidates only; verify their complete manufacturer INCI and declared allergens before use. This data screen is not a guarantee of allergy safety.",
            "Treatment selection requires a primary concern-related ingredient cue or a positive matrix concern flag. Supportive cues such as niacinamide do not independently qualify an acne treatment.",
            "Explicit body-only, ingrown-hair, scalp, hair, shaving and other non-facial products are excluded from facial routine recommendations; explicitly face-and-body products may remain eligible.",
            "Catalogue INCI lists must pass a token-count consistency check and minimum ingredient-count threshold. Sunscreens additionally require an explicit SPF claim in the catalogue and at least eight listed ingredients; this does not independently validate the SPF rating or complete manufacturer INCI.",
            "Products must have at least 50% ingredient coverage, be classified suitable_under_available_evidence, and have at least 0.60 model probability for that class.",
            "Ranking combines model probability, ingredient coverage, matrix skin/concern flags, named concern cues and conservative sensitivity/avoidance penalties. It is a prototype heuristic, not a calibrated clinical score.",
            "Missing matrix values are unknown, not proof that an ingredient is absent or harmless. Product catalogue tags are not treated as verified clinical evidence.",
            "RAG reference availability is shown per ingredient and does not independently establish safety or harm.",
            "A missing category means no product passed the current filters; no weak substitute is forced into the routine.",
            "Use products according to their labels. This routine does not prescribe treatment frequency or replace professional advice.",
        ],
        "routine_version": "routine_v6",
        "model_version": "prototype_v1",
    }


