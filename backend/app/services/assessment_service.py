
import json

from backend.app.services.feature_builder import (
    build_product_feature_details,
)

from backend.app.services.ml_service import (
    predict_suitability_details,
)

from backend.app.services.shap_service import (
    explain_prediction,
)

from backend.app.services.feature_builder import load_ingredient_references, split_inci, _resolve_ingredient

from backend.app.services.rag_service import (
    retrieve_assessment_evidence,
    generate_grounded_answer,
)


def _format_ingredient_status(ingredient_status: list) -> str:
    """
    Convert raw ingredient matching fields into explicit statements.

    ML matching and RAG reference availability are independent
    checks and must not be confused by the explanation model.
    """

    if not ingredient_status:
        return "No ingredient matching status information was supplied."

    lines = []

    for item in ingredient_status:
        if not isinstance(item, dict):
            continue

        ingredient = (
            item.get("submitted_ingredient")
            or item.get("canonical_ingredient")
            or "Unknown ingredient"
        )

        ml_match = item.get("ml_match_found")
        rag_match = item.get("rag_reference_found")

        if ml_match is True:
            ml_text = "FOUND"
        elif ml_match is False:
            ml_text = "NOT FOUND"
        else:
            ml_text = "NOT PROVIDED"

        if rag_match is True:
            rag_text = "FOUND"
        elif rag_match is False:
            rag_text = "NOT FOUND"
        else:
            rag_text = "NOT PROVIDED"

        lines.append(
            f"Ingredient: {ingredient}\n"
            f"ML ingredient match: {ml_text}\n"
            f"RAG ingredient reference: {rag_text}"
        )

    if not lines:
        return "No readable ingredient matching status information was supplied."

    return "\n\n".join(lines)



def _customer_friendly_explanation(
    *,
    features: dict,
    shap_explanation: dict,
    ingredient_status: list[dict],
    ingredients: str,
    brand: str,
    product_name: str,
    product_type: str,
    predicted_label: str,
) -> dict:
    """
    Translate model drivers into concise customer-facing reasons.
    SHAP determines which model signals influenced the prediction;
    the ingredient matrix identifies ingredient names behind those signals.
    This deliberately avoids claiming clinical causation.
    """
    profile_id = features.get("profile_id")
    profile_skin = str(features.get("skin_type", "your skin")).lower()
    concern = str(features.get("concern", "your concern")).lower()
    try:
        _, canonical, aliases, audit = load_ingredient_references()
        identity = (brand, product_name, product_type)
        rows = []
        for token in split_inci(ingredients):
            row = _resolve_ingredient(token, identity, canonical, aliases, audit)
            if row is not None:
                rows.append((token, row))
    except Exception:
        rows = []

    def names_for(predicate):
        found = []
        for submitted, row in rows:
            if predicate(row):
                name = str(row.get("ingredient", submitted)).strip()
                if name and name not in found:
                    found.append(name)
        return found[:4]

    def truth(v):
        return str(v).strip().lower() in {"true", "1", "1.0", "yes"}

    skin_columns = {
        "Oily": "oily_skin", "Dry": "dry_skin", "Combination": "combination_skin",
        "Sensitive": "sensitive_skin", "Normal": "normal_skin",
    }
    concern_columns = {
        "Acne": "acne_concern", "Blackheads": "blackheads_concern",
        "Redness": "redness_concern", "Dryness": "dryness_concern",
        "Texture": "texture_concern", "Pores": "pores_concern",
    }
    skin_col = skin_columns.get(features.get("skin_type"))
    concern_col = concern_columns.get(features.get("concern"))
    shap_factors = (shap_explanation or {}).get("top_factors", [])
    # SHAP is class-relative: positive contribution supports the predicted class.
    ranked = [f for f in shap_factors if f.get("influence") == "increases_predicted_class"]
    ranked.sort(key=lambda x: abs(float(x.get("shap_value", 0))), reverse=True)

    explanations = []
    used = set()
    for factor in ranked:
        key = factor.get("feature")
        names, sentence = [], ""
        if key == "positive_concern_ingredient_count" and concern_col:
            names = names_for(lambda r: truth(r.get(concern_col, "")))
            if names:
                sentence = f"{', '.join(names)} are flagged in our ingredient data as relevant to your {concern} concern."
        elif key == "positive_skin_type_ingredient_count" and skin_col:
            names = names_for(lambda r: truth(r.get(skin_col, "")))
            if names:
                sentence = f"{', '.join(names)} are flagged in our ingredient data as a match for {profile_skin} skin."
        elif key == "documented_avoid_signal_count":
            avoid = {
                "Oily": "oily", "Dry": "dry dehydrated", "Combination": "combination",
                "Sensitive": "sensitive", "Normal": "normal",
            }.get(features.get("skin_type"), "")
            names = names_for(lambda r: avoid in str(r.get("should_avoid", "")).lower()) if avoid else []
            if names:
                sentence = f"{', '.join(names)} carry a skin-type caution flag in our ingredient data for {profile_skin} skin."
        elif key == "irritancy_signal_count":
            names = names_for(lambda r: str(r.get("irritancy", "")).strip().lower() in {"medium", "high"})
            if names:
                sentence = f"{', '.join(names)} have an irritancy flag in our ingredient data, which is relevant to your {features.get('sensitivity', '').lower()} sensitivity setting."
        elif key == "fragrance_ingredient_count":
            names = names_for(lambda r: truth(r.get("fragrance", "")))
            if names:
                sentence = f"{', '.join(names)} are identified as fragrance-related in our ingredient data."
        elif key == "max_comedogenic_rating":
            rated = []
            for submitted, row in rows:
                try:
                    value = float(row.get("comedogenic_rating", ""))
                    if value > 0: rated.append((value, str(row.get("ingredient", submitted))))
                except (TypeError, ValueError):
                    pass
            if rated:
                names = [n for _, n in sorted(rated, reverse=True)[:3]]
                sentence = f"{', '.join(names)} have documented comedogenicity ratings in our ingredient data, a factor considered for your {concern} concern."
        if sentence and sentence not in used:
            explanations.append(sentence)
            used.add(sentence)
        if len(explanations) >= 3:
            break

    # If SHAP's leading factors do not map to an ingredient-level name,
    # provide the strongest transparent concern cue from the ingredient matrix.
    if not explanations and concern_col:
        names = names_for(lambda r: truth(r.get(concern_col, "")))
        if names:
            explanations.append(
                f"{', '.join(names)} are flagged in our ingredient data as relevant to your {concern} concern."
            )

    refs_found = [
        item.get("canonical_ingredient") or item.get("submitted_ingredient")
        for item in ingredient_status
        if item.get("rag_reference_found") is True
    ]
    refs_found = list(dict.fromkeys(x for x in refs_found if x))[:4]

    if predicted_label == "suitable_under_available_evidence":
        heading = "Why it may suit your skin"
        intro = "The model found a generally favourable pattern for your saved skin profile."
    else:
        heading = "What led to the caution"
        intro = "The model identified signals that deserve a closer look for your saved skin profile."

    return {
        "heading": heading,
        "intro": intro,
        "reasons": explanations,
        "ingredient_references": refs_found,
        "evidence_note": (
            "Ingredient reference information is available for the ingredients listed below."
            if refs_found else
            "We do not have enough ingredient reference information to explain individual ingredients confidently."
        ),
        "model_note": "These points explain which ingredient-data signals influenced the prototype model. They are not proof of clinical benefit, harm or safety."
    }


def generate_product_assessment(request_data: dict) -> dict:
    """
    Run the complete ClevaSkin product assessment.

    Workflow:
    1. Generate the 15 ML features.
    2. Predict suitability.
    3. Generate SHAP explanation.
    4. Resolve submitted ingredients using existing ML matching.
    5. Retrieve exact ingredient references and exact product records.
    6. Generate an evidence-grounded explanation or fallback.
    """

    # --------------------------------------------------
    # 1. Generate the 15 ML features
    # --------------------------------------------------

    product_data = {
        key: value
        for key, value in request_data.items()
        if key != "top_k"
    }

    result = build_product_feature_details(**product_data)

    features = result["features"]

    # --------------------------------------------------
    # 2. Generate ML prediction and probabilities
    # --------------------------------------------------

    prediction_result = predict_suitability_details(features)

    predicted_label = prediction_result["predicted_label"]
    probabilities = prediction_result["class_probabilities"]

    # --------------------------------------------------
    # 3. Generate individual SHAP explanation
    # --------------------------------------------------

    shap_explanation = explain_prediction(
        features=features,
        predicted_class=predicted_label,
    )

    # --------------------------------------------------
    # 4. Prepare assessment question
    # --------------------------------------------------

    top_k = request_data.get("top_k", 5)

    ingredient_text = request_data["ingredients"][:1200]

    skin_type = features.get("skin_type", "unknown")
    concern = features.get("concern", "unknown")
    sensitivity = features.get("sensitivity", "unknown")

    question = (
        f"Assess product {request_data['brand']} "
        f"{request_data['product_name']}. "
        f"Product type: {request_data['product_type']}. "
        f"Submitted ingredients: {ingredient_text}. "
        f"User skin profile: skin type {skin_type}, "
        f"concern {concern}, sensitivity {sensitivity}. "
        f"Explain the model assessment separately from "
        f"the retrieved ingredient-level evidence."
    )

    # --------------------------------------------------
    # 5. Retrieve targeted evidence
    # --------------------------------------------------

    evidence_result = retrieve_assessment_evidence(
        ingredients=request_data["ingredients"],
        brand=request_data["brand"],
        product_name=request_data["product_name"],
        product_type=request_data["product_type"],
    )

    classified_evidence = evidence_result["classified_documents"]

    usable_evidence = evidence_result["usable_documents"]

    product_match_found = evidence_result["product_match_found"]

    ingredient_level_evidence_found = (
        evidence_result["ingredient_level_evidence_found"]
    )

    ingredient_status = evidence_result["ingredient_status"]

    missing_ingredient_references = (
        evidence_result["missing_ingredient_references"]
    )

    # --------------------------------------------------
    # 6. Prepare deterministic ingredient status summary
    # --------------------------------------------------

    ingredient_status_summary = _format_ingredient_status(
        ingredient_status
    )

    # --------------------------------------------------
    # 7. Prepare model assessment context
    # --------------------------------------------------

    assessment_context = {
        "product": {
            "brand": request_data["brand"],
            "product_name": request_data["product_name"],
            "product_type": request_data["product_type"],
        },
        "skin_profile": {
            "profile_id": request_data["profile_id"],
            "skin_type": skin_type,
            "concern": concern,
            "sensitivity": sensitivity,
        },
        "predicted_label": predicted_label,
        "class_probabilities": probabilities,
        "shap_explanation": shap_explanation,

        # This is a deterministic, human-readable summary.
        # It replaces raw ingredient status objects in the LLM context.
        "ingredient_matching_summary": ingredient_status_summary,

        "product_match_found": product_match_found,

        "interpretation_rules": {
            "ingredient_matching": (
                "ML ingredient matching and RAG ingredient-reference "
                "availability are separate checks. The "
                "ingredient_matching_summary explicitly reports both. "
                "It is authoritative and must not be reinterpreted."
            ),
            "class_probabilities": (
                "These are model-estimated class probabilities, "
                "not clinical confidence or medical certainty."
            ),
            "shap": (
                "SHAP values explain model behaviour only. "
                "Feature names are technical model inputs, not "
                "proof of clinical effects. Do not infer a direction "
                "unless the supplied SHAP values clearly support it."
            ),
            "fragrance_feature": (
                "A fragrance ingredient count of zero means the "
                "feature generator detected no fragrance-related "
                "ingredient signal. It is not a guarantee that "
                "the product is fragrance-free."
            ),
            "ingredient_evidence": (
                "Ingredient-specific claims require an exact "
                "ingredient-reference document. Missing references "
                "must be reported as unavailable evidence."
            ),
            "product_catalogue": (
                "Product catalogue tags are dataset annotations, "
                "not verified clinical outcomes. They cannot "
                "establish individual ingredient effects."
            ),
        },
        "model_limitation": (
            "This is a prototype model trained on rule-generated "
            "labels. It is not a clinical diagnosis or a guarantee "
            "of product safety."
        ),
    }

    assessment_context_text = json.dumps(
        assessment_context,
        ensure_ascii=False,
        indent=2,
    )

    # --------------------------------------------------
    # 8. Generate grounded explanation or deterministic fallback
    # --------------------------------------------------

    if ingredient_level_evidence_found:

        answer_result = generate_grounded_answer(
            question=question,
            top_k=top_k,
            assessment_context=assessment_context_text,
            retrieved_documents=usable_evidence,
        )

        generated_explanation = answer_result["answer"]
        sources = answer_result["sources"]
        llm_model = answer_result["model"]

    else:

        missing_names = [
            item["submitted_ingredient"]
            for item in missing_ingredient_references
        ]

        missing_text = (
            ", ".join(missing_names)
            if missing_names
            else "No ingredient reference documents were available."
        )

        generated_explanation = (
            "ClevaSkin has generated a model-based suitability "
            "assessment for the submitted product and skin profile. "
            "However, the ingredient-reference library did not "
            "provide sufficient ingredient-level evidence for this "
            "assessment. "
            f"Ingredients without an exact reference document: "
            f"{missing_text}. "
            "An ingredient may still have an ML ingredient match "
            "even when its RAG reference document is unavailable. "
            "No ingredient-specific benefit, risk, irritation, "
            "comedogenicity or safety claims can be made for those "
            "ingredients from the available evidence. "
            "The model prediction is based on features extracted "
            "from the supplied ingredient list and prototype "
            "training data. Model-estimated class probabilities "
            "are not clinical confidence or medical certainty. "
            "SHAP values explain model behaviour, not clinical "
            "ingredient effects. This is not a clinical assessment "
            "or a guarantee of product safety."
        )

        sources = []
        llm_model = None

    # --------------------------------------------------
    # 9. Return complete assessment
    # --------------------------------------------------

    return {
        "brand": request_data["brand"],
        "product_name": request_data["product_name"],
        "product_type": request_data["product_type"],
        "profile_id": request_data["profile_id"],

        "predicted_label": predicted_label,
        "model_version": "prototype_v1",

        "class_probabilities": probabilities,

        "shap_explanation": shap_explanation,

        "generated_explanation": generated_explanation,
        "customer_explanation": _customer_friendly_explanation(
            features=features,
            shap_explanation=shap_explanation,
            ingredient_status=ingredient_status,
            ingredients=request_data["ingredients"],
            brand=request_data["brand"],
            product_name=request_data["product_name"],
            product_type=request_data["product_type"],
            predicted_label=predicted_label,
        ),

        "features": features,

        "matched_ingredients": result["matched_ingredients"],
        "unmatched_ingredients": result["unmatched_ingredients"],

        "ingredient_status": ingredient_status,
        "missing_ingredient_references": missing_ingredient_references,

        "retrieved_count": len(classified_evidence),
        "usable_evidence_count": len(usable_evidence),

        "evidence": classified_evidence,

        "product_match_found": product_match_found,
        "ingredient_level_evidence_found": (
            ingredient_level_evidence_found
        ),

        "evidence_quality": (
            "ingredient_level_evidence_available"
            if ingredient_level_evidence_found
            else "no_ingredient_level_evidence"
        ),

        "sources": sources,
        "llm_model": llm_model,

        "note": (
            "The ML prediction is based on prototype rule-generated "
            "training labels. Class probabilities are model estimates, "
            "not clinical confidence. SHAP explains model behaviour, "
            "not clinical effects. Ingredient-specific claims require "
            "exact ingredient-reference evidence. Product catalogue "
            "tags are dataset annotations, not verified clinical "
            "outcomes. ML ingredient matching and RAG reference "
            "availability are separate checks. Missing evidence is "
            "unknown and does not establish safety or harm."
        ),
    }

