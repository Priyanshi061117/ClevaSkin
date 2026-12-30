#!/usr/bin/env python3
"""Reproducibly clean ClevaSkin CSV/XLSX inputs and generate product/ingredient Markdown.

Curated interaction, condition, and general documents are intentionally preserved.
Usage: python scripts/generate_knowledge_base.py --products products.csv \
       --ingredients ingredientsList.xlsx --out clevaskin_phase1
Requires pandas and openpyxl.
"""
from __future__ import annotations
import argparse
import html
import json
import re
from pathlib import Path
from typing import Any
import pandas as pd

PRODUCT_DEDUPE_COLUMNS = ["brand", "name", "type", "country", "ingredient", "afterUse"]
INGREDIENT_DEDUPE_COLUMN = "name"


def clean_text(value: Any) -> str:
    """Normalize cell text without turning missing values into the string 'nan'."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).replace("_x000D_", "\n").replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = html.unescape(text)
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_list(value: Any, split_pattern: str = r"[,;\n]+") -> str:
    items = [clean_text(part) for part in re.split(split_pattern, clean_text(value))]
    return "; ".join(dict.fromkeys(item for item in items if item))


def slug(value: Any, max_length: int = 90) -> str:
    result = re.sub(r"[^a-zA-Z0-9]+", "-", clean_text(value).lower()).strip("-")
    return (result[:max_length].strip("-") or "unnamed")


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} input is missing required columns: {', '.join(missing)}")


def prepare_products(source: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = source.copy()
    for column in frame.columns:
        frame[column] = frame[column].map(clean_text)
    require_columns(frame, PRODUCT_DEDUPE_COLUMNS, "Products")
    raw_rows = len(frame)
    exact_duplicates = int(frame.duplicated(subset=PRODUCT_DEDUPE_COLUMNS, keep="first").sum())
    frame = frame.drop_duplicates(subset=PRODUCT_DEDUPE_COLUMNS, keep="first").reset_index(drop=True)
    missing_name = int(frame["name"].str.strip().eq("").sum())
    missing_ingredients = int(frame["ingredient"].str.strip().eq("").sum())
    frame = frame[frame["name"].str.strip().ne("") & frame["ingredient"].str.strip().ne("")].copy()
    frame["ingredient"] = frame["ingredient"].map(lambda value: ", ".join(dict.fromkeys(
        part.strip() for part in value.split(",") if part.strip())))
    if "afterUse" in frame:
        frame["afterUse"] = frame["afterUse"].map(normalize_list)
    frame = frame.reset_index(drop=True)
    stats = {"input_rows": raw_rows, "exact_duplicates_removed": exact_duplicates,
             "rows_missing_name_after_dedup": missing_name,
             "rows_missing_ingredients_after_dedup": missing_ingredients,
             "cleaned_rows": len(frame), "rows_removed_for_required_fields": len(source) - exact_duplicates - len(frame)}
    return frame, stats


def prepare_ingredients(source: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = source.copy()
    for column in frame.columns:
        frame[column] = frame[column].map(clean_text)
    require_columns(frame, [INGREDIENT_DEDUPE_COLUMN], "Ingredients")
    raw_rows = len(frame)
    name_key = frame[INGREDIENT_DEDUPE_COLUMN].str.casefold()
    duplicate_names = int(name_key.duplicated(keep="first").sum())
    frame = frame.loc[~name_key.duplicated(keep="first")].reset_index(drop=True)
    missing_name = int(frame[INGREDIENT_DEDUPE_COLUMN].str.strip().eq("").sum())
    frame = frame[frame[INGREDIENT_DEDUPE_COLUMN].str.strip().ne("")].copy()
    for column in ["who_is_it_good_for", "who_should_avoid"]:
        if column in frame:
            frame[column] = frame[column].map(normalize_list)
    frame = frame.reset_index(drop=True)
    stats = {"input_rows": raw_rows, "duplicate_names_removed": duplicate_names,
             "rows_missing_name_after_dedup": missing_name, "cleaned_rows": len(frame),
             "rows_removed_for_missing_name": len(source) - duplicate_names - len(frame)}
    return frame, stats


def write_ingredient_docs(frame: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for old_file in directory.glob("*.md"):
        old_file.unlink()
    for index, row in frame.iterrows():
        name = row["name"]
        document = f"""# {name}

**Scientific name:** {row.get('scientific_name') or 'Not provided'}

## Short description
{row.get('short_description') or 'Not provided'}

## What is it?
{row.get('what_is_it') or 'Not provided'}

## What does it do?
{row.get('what_does_it_do') or 'Not provided'}

## Who may benefit?
{row.get('who_is_it_good_for') or 'Not specified'}

## Who should avoid or use caution?
{row.get('who_should_avoid') or 'Not specified'}

## Source
{row.get('url') or 'Not provided'}
"""
        (directory / f"{index + 1:04d}-{slug(name)}.md").write_text(document, encoding="utf-8")


def write_product_docs(frame: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for old_file in directory.glob("*.md"):
        old_file.unlink()
    for index, row in frame.iterrows():
        name = row["name"]
        document = f"""# {name}

- **Brand:** {row.get('brand') or 'Not provided'}
- **Category:** {row.get('type') or 'Not provided'}
- **Country:** {row.get('country') or 'Not provided'}

## Ingredients
{row.get('ingredient') or 'Not provided'}

## Dataset tags / reported effects
{row.get('afterUse') or 'Not provided'}

## Data provenance
Generated from the supplied ClevaSkin product dataset. Tags are dataset annotations, not verified clinical outcomes.
"""
        filename = f"{index + 1:05d}-{slug(f'{row.get('brand', '')}-{name}')}.md"
        (directory / filename).write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", required=True, help="Input product CSV")
    parser.add_argument("--ingredients", required=True, help="Input ingredient XLSX")
    parser.add_argument("--out", default="clevaskin_phase1", help="Output project directory")
    args = parser.parse_args()
    output = Path(args.out)
    cleaned = output / "cleaned_data"
    products_dir = output / "knowledge_base" / "products"
    ingredients_dir = output / "knowledge_base" / "ingredients"
    cleaned.mkdir(parents=True, exist_ok=True)

    product_source = pd.read_csv(args.products, dtype=str, keep_default_na=False)
    ingredient_source = pd.read_excel(args.ingredients, dtype=str).fillna("")
    products, product_stats = prepare_products(product_source)
    ingredients, ingredient_stats = prepare_ingredients(ingredient_source)
    products.to_csv(cleaned / "products_cleaned.csv", index=False, encoding="utf-8-sig")
    ingredients.to_csv(cleaned / "ingredients_cleaned.csv", index=False, encoding="utf-8-sig")
    write_product_docs(products, products_dir)
    write_ingredient_docs(ingredients, ingredients_dir)

    report = {
        "products": product_stats,
        "ingredients": ingredient_stats,
        "missing_values_cleaned_products": {column: int(products[column].eq("").sum()) for column in products.columns},
        "missing_values_cleaned_ingredients": {column: int(ingredients[column].eq("").sum()) for column in ingredients.columns},
        "generated_markdown": {"products": len(list(products_dir.glob("*.md"))),
                              "ingredients": len(list(ingredients_dir.glob("*.md")))},
        "note": "This report describes dataset cleaning only; it is not clinical validation.",
    }
    (cleaned / "quality_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Cleaned {len(products)} products and {len(ingredients)} ingredients.")
    print(f"Generated product/ingredient Markdown in {output / 'knowledge_base'}.")
    print(f"Curated interactions, conditions, and general docs were left untouched.")


if __name__ == "__main__":
    main()
