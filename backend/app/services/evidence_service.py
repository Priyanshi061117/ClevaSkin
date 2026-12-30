import re
from pathlib import Path

from backend.app.config import RAG_INDEX_DIR

from backend.app.services.feature_builder import (
    load_ingredient_references,
    normalize_name,
    split_inci,
    _resolve_ingredient,
)

from rag.pipeline import load_index


def _document_title(document: dict) -> str:
    """Extract the Markdown H1 title without trailing metadata."""
    text = document.get("text", "")
    match = re.search(r"^#\s+(.+?)(?=\s+-\s+\*\*|\s+\*\*|$)", text, re.M)

    return match.group(1).strip() if match else ""


def _document_brand(document: dict) -> str:
    """Extract the brand from a product catalogue document."""
    text = document.get("text", "")
    match = re.search(
        r"\*\*Brand:\*\*\s*(.*?)\s+-\s+\*\*Category:",
        text,
        re.I,
    )

    return match.group(1).strip() if match else ""


def classify_assessment_evidence(
    documents: list[dict],
    submitted_brand: str,
    submitted_product_name: str,
) -> dict:
    """
    Classify evidence without treating product catalogue tags
    as ingredient-level evidence.
    """
    classified_documents = []
    usable_documents = []

    expected_brand = normalize_name(submitted_brand)
    expected_product = normalize_name(submitted_product_name)

    product_match_found = False
    ingredient_level_evidence_found = False

    for original in documents:
        document = dict(original)

        category = str(document.get("category", "")).lower()

        if category == "ingredients":
            document.update({
                "evidence_type": "ingredient_reference",
                "ingredient_name": _document_title(document),
                "usable_for_ingredient_claims": True,
                "usable_for_product_specific_claims": False,
                "is_exact_product_match": False,
            })

            ingredient_level_evidence_found = True
            usable_documents.append(document)

        elif category == "products":
            catalogue_brand = normalize_name(
                document.get("catalogue_brand")
                or _document_brand(document)
            )

            catalogue_name = normalize_name(
                document.get("catalogue_product_name")
                or _document_title(document)
            )

            exact_match = (
                bool(expected_brand)
                and bool(expected_product)
                and catalogue_brand == expected_brand
                and catalogue_name == expected_product
            )

            document.update({
                "evidence_type": "product_catalogue",
                "catalogue_brand": (
                    document.get("catalogue_brand")
                    or _document_brand(document)
                ),
                "catalogue_product_name": (
                    document.get("catalogue_product_name")
                    or _document_title(document)
                ),
                "is_exact_product_match": exact_match,
                "usable_for_ingredient_claims": False,
                "usable_for_product_specific_claims": exact_match,
            })

            if exact_match:
                product_match_found = True
                usable_documents.append(document)

        else:
            document.update({
                "evidence_type": "other",
                "usable_for_ingredient_claims": False,
                "usable_for_product_specific_claims": False,
                "is_exact_product_match": False,
            })

        classified_documents.append(document)

    return {
        "classified_documents": classified_documents,
        "usable_documents": usable_documents,
        "product_match_found": product_match_found,
        "ingredient_level_evidence_found": (
            ingredient_level_evidence_found
        ),
    }


def retrieve_assessment_evidence(
    *,
    ingredients: str,
    brand: str,
    product_name: str,
    product_type: str,
) -> dict:
    """
    Retrieve exact ingredient-reference documents and an exact
    product catalogue document for a product assessment.

    Does not use broad semantic retrieval to establish ingredient evidence.
    """
    if not ingredients or not ingredients.strip():
        raise ValueError("Ingredients cannot be empty.")

    # Load the already-cached FAISS metadata.
    # No embedding or index rebuild is performed here.
    _, _, metadata = load_index(Path(RAG_INDEX_DIR))

    # Reuse the existing ML ingredient matching dictionaries.
    _, canonical_lookup, alias_lookup, audit_lookup = (
        load_ingredient_references()
    )

    ingredient_documents = [
        document
        for document in metadata
        if str(document.get("category", "")).lower() == "ingredients"
    ]

    # Build an exact canonical-name -> RAG documents lookup.
    documents_by_ingredient = {}

    for document in ingredient_documents:
        title = normalize_name(_document_title(document))

        if title:
            documents_by_ingredient.setdefault(title, []).append(document)

    # Resolve every submitted INCI ingredient using the same
    # product audit, canonical-name and unique-alias rules as ML.
    submitted_ingredients = split_inci(ingredients)

    product_identity = (brand, product_name, product_type)

    selected_documents = {}
    ingredient_status = []

    for submitted_name in submitted_ingredients:
        matrix_row = _resolve_ingredient(
            submitted_name,
            product_identity,
            canonical_lookup,
            alias_lookup,
            audit_lookup,
        )

        if matrix_row is None:
            ingredient_status.append({
                "submitted_ingredient": submitted_name,
                "canonical_ingredient": None,
                "ml_match_found": False,
                "rag_reference_found": False,
                "status": "not_matched_in_ml_matrix",
            })
            continue

        canonical_name = str(
            matrix_row.get("ingredient", "")
        ).strip()

        canonical_key = normalize_name(canonical_name)

        matching_documents = documents_by_ingredient.get(
            canonical_key,
            [],
        )

        if not matching_documents:
            ingredient_status.append({
                "submitted_ingredient": submitted_name,
                "canonical_ingredient": canonical_name,
                "ml_match_found": True,
                "rag_reference_found": False,
                "status": "missing_rag_reference",
            })
            continue

        ingredient_status.append({
            "submitted_ingredient": submitted_name,
            "canonical_ingredient": canonical_name,
            "ml_match_found": True,
            "rag_reference_found": True,
            "status": "reference_found",
        })

        for document in matching_documents:
            chunk_id = document.get("chunk_id") or document.get("source")

            if chunk_id not in selected_documents:
                selected_documents[chunk_id] = dict(document)

    # Find a product catalogue document only when BOTH brand
    # and product name match exactly after normalization.
    expected_brand = normalize_name(brand)
    expected_product = normalize_name(product_name)

    exact_product_documents = []

    for document in metadata:
        if str(document.get("category", "")).lower() != "products":
            continue

        document_brand = normalize_name(_document_brand(document))
        document_name = normalize_name(_document_title(document))

        if (
            expected_brand
            and expected_product
            and document_brand == expected_brand
            and document_name == expected_product
        ):
            exact_product_documents.append(dict(document))

    # Combine exact ingredient references and exact product records.
    all_documents = list(selected_documents.values())

    seen_chunks = {
        doc.get("chunk_id") or doc.get("source")
        for doc in all_documents
    }

    for document in exact_product_documents:
        chunk_id = document.get("chunk_id") or document.get("source")

        if chunk_id not in seen_chunks:
            all_documents.append(document)
            seen_chunks.add(chunk_id)

    result = classify_assessment_evidence(
        documents=all_documents,
        submitted_brand=brand,
        submitted_product_name=product_name,
    )

    result["ingredient_status"] = ingredient_status
    result["missing_ingredient_references"] = [
        item
        for item in ingredient_status
        if not item["rag_reference_found"]
    ]

    return result
