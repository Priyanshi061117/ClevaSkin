"""Profile-aware product discovery for the 1,000-product ClevaSkin prototype.

This service deliberately reuses the existing routine screening gates rather than
creating a second, inconsistent suitability pipeline. It adds customer-facing
explanations and ingredient-reference availability metadata.
"""
from typing import Any

from backend.app.services.routine_service import (
    CATEGORY_TYPES, CATEGORY_FAMILY, PROFILE_DETAILS, _rank_category, load_product_catalogue,
    _evidence_for_product,
)
from backend.app.services.feature_builder import load_ingredient_references

EXCLUSION_COPY = {
    "excluded_allergen_conflict": "A declared allergen matched an ingredient in the product, so it was excluded from the recommendations.",
    "excluded_low_coverage": "Too few ingredients could be matched to the ingredient dataset, so there was not enough information to pass the coverage check.",
    "excluded_model_caution": "The prototype model placed the product in its caution category for this saved skin profile.",
    "excluded_low_model_probability": "The model's suitability score did not reach the minimum threshold used for recommendations.",
    "excluded_no_concern_match": "The treatment did not contain a recognised ingredient cue for the main skin concern in the saved profile.",
    "excluded_non_face_use": "The catalogue description indicated that the product may be intended for body, hair or another non-face use.",
    "excluded_incomplete_inci": "The ingredient list appeared incomplete or too short for the product category.",
    "excluded_sunscreen_metadata": "The sunscreen listing did not include a clear SPF claim in its product name.",
    "excluded_evaluation_error": "The product could not be evaluated reliably with the current prototype pipeline.",
}

CATEGORY_LABELS = {
    "cleanser": "cleanser", "treatment": "serum or treatment",
    "moisturizer": "moisturiser", "sunscreen": "sunscreen", "oil": "facial oil",
    "serum": "serum", "general_moisturizer": "general moisturiser",
    "face_cleanser": "face cleanser", "facial_treatment": "facial treatment",
    "eye_moisturizer": "eye moisturiser", "sheet_mask": "sheet mask",
    "exfoliator": "exfoliator", "wet_mask": "wet mask",
    "day_moisturizer": "day moisturiser", "night_moisturizer": "night moisturiser",
    "toner": "toner", "essence": "essence", "overnight_mask": "overnight mask",
}


def _evidence_summary(product: dict[str, Any]) -> dict[str, Any]:
    statuses = _evidence_for_product(product)
    usable = [x for x in statuses if x.get("status") == "reference_found"]
    total = len([x for x in statuses if x.get("status") != "evidence_retrieval_unavailable"])
    if not statuses or any(x.get("status") == "evidence_retrieval_unavailable" for x in statuses):
        level = "unavailable"
        label = "No ingredient references found"
    elif total > 0 and len(usable) == total:
        level = "available"
        label = "Ingredient references found"
    elif usable:
        level = "partial"
        label = "Some ingredient references found"
    else:
        level = "unavailable"
        label = "No ingredient references found"
    return {
        "level": level,
        "label": label,
        "referenced_ingredients": [x.get("ingredient") for x in usable if x.get("ingredient")],
        "ingredients_checked": total,
        "ingredients_with_references": len(usable),
    }


def _customer_explanation(item: dict[str, Any], category: str, profile_id: str, evidence: dict) -> dict:
    profile = PROFILE_DETAILS[profile_id]
    skin = profile["skin_type"].lower()
    concern = profile["concern"].lower()
    signals = item.get("selection_signals", {})
    primary = signals.get("primary_concern_cue_matches", [])
    supportive = signals.get("supportive_concern_cue_matches", [])
    matched = primary[:3] or supportive[:3]
    skin_ingredients = signals.get("positive_skin_type_ingredients", [])[:3]
    caution_ingredients = signals.get("documented_avoid_ingredients", [])[:2]
    irritancy_ingredients = signals.get("irritancy_ingredients", [])[:2]

    if CATEGORY_FAMILY.get(category, category) == "treatment" and matched:
        ingredient_text = ", ".join(matched)
        detail = (
            f"Its listed ingredients include {ingredient_text}, which ClevaSkin's ingredient data "
            f"recognises as cues associated with your {concern} concern. This is a reason for "
            "considering the product, not proof that it will treat the concern."
        )
    elif skin_ingredients:
        ingredient_text = ", ".join(skin_ingredients)
        detail = (
            f"Ingredient data flags {ingredient_text} as compatible signals for {skin} skin. "
            "These signals contributed to the product's ranking alongside the model result and "
            "ingredient-screening checks. They do not guarantee that the product will suit you."
        )
    else:
        known = signals.get("matched_matrix_ingredients", [])[:3]
        if known:
            detail = (
                f"The ingredient list includes {', '.join(known)}, which could be matched to "
                "ClevaSkin's ingredient data. The current data does not mark these as positive "
                f"compatibility signals for {skin} skin; the product passed based on the overall "
                "model result and screening checks."
            )
        else:
            detail = (
                f"The available ingredient data did not identify a named positive compatibility "
                f"signal for {skin} skin in this product. It passed the current model and "
                "ingredient-screening checks, but that is not a guarantee of suitability."
            )

    extra_cautions = []
    if caution_ingredients:
        extra_cautions.append(
            f"Ingredient data also records {', '.join(caution_ingredients)} as caution signals "
            f"for {skin} skin."
        )
    if irritancy_ingredients:
        extra_cautions.append(
            f"{', '.join(irritancy_ingredients)} have an irritancy flag in the ingredient data, "
            "which is worth reviewing given your sensitivity setting."
        )

    if evidence["level"] == "available":
        evidence_text = "Ingredient reference documents were found."
    elif evidence["level"] == "partial":
        evidence_text = "Some ingredient reference documents were found; reference information is not available for every ingredient."
    else:
        evidence_text = "No matching ingredient reference documents were found."

    notes = []
    if item.get("allergen_review_required"):
        notes.append("Some declared-allergen information could not be confirmed; check the full packaging list before use.")
    return {
        "heading": "Why this product was recommended",
        "summary": detail,
        "ingredient_cues": matched,
        "compatible_skin_ingredients": skin_ingredients,
        "additional_cautions": extra_cautions,
        "evidence_note": evidence_text,
        "model_note": "The prototype model and screening rules estimate compatibility from available data. They do not establish clinical effectiveness, predict an individual reaction or guarantee safety.",
        "additional_notes": notes,
    }


def _exclusion_reasons(diagnostics: dict) -> list[dict[str, Any]]:
    results = []
    for key, explanation in EXCLUSION_COPY.items():
        count = int(diagnostics.get(key, 0) or 0)
        if count:
            results.append({"code": key, "count": count, "explanation": explanation})
    return results


def discover_products(profile_id: str, allergens: list[str] | None, product_type: str, limit: int = 3, exclude_product_name: str | None = None) -> dict:
    category = product_type
    if category not in CATEGORY_TYPES:
        raise ValueError("Unsupported product category")
    catalogue = load_product_catalogue()
    refs = load_ingredient_references()
    ranked, diagnostics = _rank_category(catalogue, category, profile_id, allergens or [], refs)
    recommendations = []
    excluded_name = (exclude_product_name or "").strip().casefold()
    for item in ranked:
        if excluded_name and item["product_name"].strip().casefold() == excluded_name:
            continue
        evidence = _evidence_summary(item)
        explanation = _customer_explanation(item, category, profile_id, evidence)
        recommendations.append({
            "product_id": item["product_id"], "brand": item["brand"],
            "product_name": item["product_name"], "product_type": item["product_type"],
            "ingredients": item.get("ingredients", ""),
            "predicted_label": item["predicted_label"],
            "ingredient_coverage": item["ingredient_coverage"],
            "suitability_probability": item["suitability_probability"],
            "allergen_review_required": item["allergen_review_required"],
            "allergen_review_items": item.get("allergen_review_items", []),
            "selection_signals": item.get("selection_signals", {}),
            "ingredient_evidence": evidence,
            "explanation": explanation,
            "reason": explanation["summary"],
        })
        if len(recommendations) >= limit:
            break
    return {
        "category": category,
        "recommendations": recommendations,
        "message": (
            f"These products passed the current profile-aware screening for your {CATEGORY_LABELS[category]} search. They are options to explore, not guaranteed matches."
            if recommendations else
            "No products in this category passed all current screening checks for your saved profile. Review the exclusion reasons below; the system has not relaxed its ingredient, allergen or model thresholds."
        ),
        "screening_diagnostics": diagnostics,
        "excluded_reasons": _exclusion_reasons(diagnostics),
        "catalogue_size": 1000,
        "profile_id": profile_id,
    }
