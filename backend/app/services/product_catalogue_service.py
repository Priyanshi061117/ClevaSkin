"""Search the full cleaned product catalogue without substituting product variants."""
from functools import lru_cache
import re
import pandas as pd
from backend.app.config import PROJECT_ROOT

PRODUCTS_PATH_CANDIDATES = (
    PROJECT_ROOT / "data" / "processed" / "products_cleaned.csv",
    PROJECT_ROOT / "processed" / "products_cleaned.csv",
)
PROTOTYPE_PATH_CANDIDATES = (
    PROJECT_ROOT / "data" / "prototype" / "prototype_products_1000.csv",
    PROJECT_ROOT / "prototype" / "prototype_products_1000.csv",
)
REQUIRED = {"brand", "name", "type", "country", "ingredient"}


def _normalise(value: str) -> str:
    value = str(value or "").lower().strip()
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


@lru_cache(maxsize=1)
def load_catalogue() -> pd.DataFrame:
    products_path = next((path for path in PRODUCTS_PATH_CANDIDATES if path.exists()), None)
    if products_path is None:
        expected = " or ".join(str(path) for path in PRODUCTS_PATH_CANDIDATES)
        raise FileNotFoundError(f"Product catalogue not found. Expected: {expected}")
    df = pd.read_csv(products_path, dtype=str).fillna("")
    missing = REQUIRED.difference(df.columns)
    if missing:
        raise ValueError(f"Product catalogue is missing columns: {sorted(missing)}")
    df = df.reset_index(drop=True)
    df["_brand_norm"] = df["brand"].map(_normalise)
    df["_name_norm"] = df["name"].map(_normalise)
    df["_type_norm"] = df["type"].map(_normalise)
    return df


def search_products(query: str, brand: str | None = None, product_type: str | None = None, limit: int = 12) -> list[dict]:
    q = _normalise(query)
    b = _normalise(brand or "")
    t = _normalise(product_type or "")
    if len(q) < 2 and not b:
        return []
    df = load_catalogue()
    # Only expose product categories represented in the saved prototype model.
    supported_types = set(product_type_options())
    mask = df["type"].str.strip().isin(supported_types)
    if q:
        mask &= df["_name_norm"].str.contains(re.escape(q), regex=True, na=False) | df["_brand_norm"].str.contains(re.escape(q), regex=True, na=False)
    if b:
        mask &= df["_brand_norm"].str.contains(re.escape(b), regex=True, na=False)
    if t:
        mask &= df["_type_norm"] == t
    found = df.loc[mask].copy()
    if q:
        found["_rank"] = (
            (found["_name_norm"] == q).astype(int) * 4
            + (found["_brand_norm"] == q).astype(int) * 3
            + found["_name_norm"].str.startswith(q).astype(int) * 2
        )
        found = found.sort_values(["_rank", "brand", "name"], ascending=[False, True, True])
    results = []
    for row_id, row in found.head(limit).iterrows():
        results.append({
            "product_id": int(row_id),
            "brand": row["brand"].strip(),
            "product_name": row["name"].strip(),
            "product_type": row["type"].strip(),
            "country": row["country"].strip() or None,
            "ingredient_available": bool(row["ingredient"].strip()),
            "ingredient_source": "clevaskin_product_catalogue",
        })
    return results


def product_type_options() -> list[str]:
    """Return model-supported types present in the prototype training catalogue."""
    prototype_path = next((path for path in PROTOTYPE_PATH_CANDIDATES if path.exists()), None)
    if prototype_path is None:
        expected = " or ".join(str(path) for path in PROTOTYPE_PATH_CANDIDATES)
        raise FileNotFoundError(f"Prototype catalogue not found. Expected: {expected}")
    df = pd.read_csv(prototype_path, usecols=["product_type"], dtype=str).fillna("")
    return sorted({value.strip() for value in df["product_type"] if value.strip()})


def get_catalogue_product(product_id: int) -> dict | None:
    df = load_catalogue()
    if product_id < 0 or product_id >= len(df):
        return None
    row = df.iloc[product_id]
    # Do not let a detail URL bypass the model-supported category gate.
    if row["type"].strip() not in set(product_type_options()):
        return None
    ingredients = row["ingredient"].strip()
    return {
        "product_id": int(product_id),
        "brand": row["brand"].strip(),
        "product_name": row["name"].strip(),
        "product_type": row["type"].strip(),
        "country": row["country"].strip() or None,
        "ingredients": ingredients,
        "ingredient_available": bool(ingredients),
        "ingredient_source": "clevaskin_product_catalogue",
    }
