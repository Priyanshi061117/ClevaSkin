
import json
import re
import random
import argparse
from pathlib import Path

random.seed(42)

def extract_title(text):
    match = re.search(r"^#\s*(.+)", text, re.M)
    return match.group(1).strip() if match else "skincare information"

def classify(rec, text):
    source = str(rec.get("source", "")).lower()
    category = str(rec.get("category", "")).lower()
    combined = source + " " + category + " " + text[:500].lower()

    # Source/category clues first
    if "product" in combined:
        return "products"
    if "interaction" in combined or "conflict" in combined:
        return "interactions"
    if "ingredient" in combined:
        return "ingredients"
    if any(x in combined for x in ["condition", "acne", "eczema", "rosacea",
                                    "dermatitis", "dry skin", "oily skin"]):
        return "conditions"

    return "general"

PRODUCT_PROMPTS = [
    "What is {title}?",
    "Find details about {title}.",
    "What skincare information is available about {title}?",
]

INGREDIENT_PROMPTS = [
    "Explain the skincare relevance of {title}.",
    "Find skincare information about {title}.",
    "What should I know about {title} in skincare?",
]

CONDITION_PROMPTS = [
    "What skincare guidance is available for {title}?",
    "Find information about managing {title} with skincare.",
    "What should someone know about {title} and skincare?",
]

INTERACTION_PROMPTS = [
    "What skincare ingredient or product interactions are described?",
    "Find information about skincare ingredient interactions.",
    "Which skincare ingredients or products should be used cautiously together?",
]

GENERAL_PROMPTS = [
    "Find general skincare guidance about {title}.",
    "What skincare information does this document provide?",
    "Explain the skincare topic covered by this information.",
]

def generate_anchors(category, title):
    title = title[:120]

    if category == "products":
        return [p.format(title=title) for p in PRODUCT_PROMPTS]

    if category == "ingredients":
        return [p.format(title=title) for p in INGREDIENT_PROMPTS]

    if category == "conditions":
        return [p.format(title=title) for p in CONDITION_PROMPTS]

    if category == "interactions":
        return INTERACTION_PROMPTS.copy()

    return [p.format(title=title) for p in GENERAL_PROMPTS]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?",
                        default="rag/minilm_training_pairs.jsonl")
    parser.add_argument("--output",
                        default="rag/minilm_training_pairs_v2.jsonl")
    args = parser.parse_args()

    rows = []
    seen = set()

    with Path(args.input).open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            positive = str(rec.get("positive", "")).strip()
            if not positive:
                continue

            title = extract_title(positive)
            category = classify(rec, positive)
            anchors = generate_anchors(category, title)

            for anchor in anchors:
                anchor = re.sub(r"\s+", " ", anchor).strip()
                key = (anchor.lower(), positive)

                if key in seen:
                    continue

                seen.add(key)

                rows.append({
                    "anchor": anchor,
                    "positive": positive,
                    "source": rec.get("source", ""),
                    "category": category,
                    "pair_type": "synthetic_short_query_v2"
                })

    with Path(args.output).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1

    print("Generated pairs:", len(rows))
    print("Category distribution:", counts)
    print("Output:", args.output)

if __name__ == "__main__":
    main()

