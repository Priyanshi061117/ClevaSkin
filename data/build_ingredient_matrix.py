"""Build ClevaSkin's merged ingredient knowledge matrix and product match audit.

Place this file in CLEVASKIN/data/ and keep the cleaned input files in
CLEVASKIN/data/processed/. Uses only pandas plus Python standard library.
External sources are downloaded from their published raw URLs at runtime.
"""
from __future__ import annotations
import json, re, urllib.request, csv
from pathlib import Path
from collections import defaultdict
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROCESSED = BASE_DIR / "processed"
EXTERNAL = BASE_DIR / "external"
PRODUCTS_FILE = PROCESSED / "products_cleaned.csv"
OWN_INGREDIENTS_FILE = PROCESSED / "ingredients_cleaned.csv"
SKINCARE_JSON_URL = "https://raw.githubusercontent.com/bsyilmaz/skincare-ingredients-dataset/main/data/ingredients.json"
CURESKIN_CSV_URL = "https://raw.githubusercontent.com/cureskin/indian-skincare-ingredient-flags/main/ingredient-flags.csv"


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size == 0:
        print(f"Downloading {destination.name} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "ClevaSkin-ingredient-research/1.0"})
        with urllib.request.urlopen(req, timeout=60) as response, open(destination, "wb") as out:
            out.write(response.read())
    return destination


def norm(value) -> str:
    if value is None or pd.isna(value): return ""
    s = str(value).lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def as_list(value):
    if value is None: return []
    if isinstance(value, list): return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, float) and pd.isna(value): return []
    s = str(value).strip()
    if not s: return []
    # Parse the legacy semi-colon list representation without evaluating code.
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
        vals = re.split(r"\s*;\s*|\s*,\s*", s)
    else:
        vals = re.split(r"\s*[;|]\s*", s)
    cleaned=[]
    for v in vals:
        v=v.strip().strip("'\" ")
        if v and v.lower() not in {"nan", "none", "null"}: cleaned.append(v)
    return cleaned


def split_inci(text):
    if text is None or pd.isna(text): return []
    s = str(text).replace("\n", " ")
    # Preserve the common INCI token 1,2-Hexanediol before comma separation.
    s = re.sub(r"\b1\s*,\s*2\s*-\s*hexanediol\b", "1,2-Hexanediol", s, flags=re.I)
    parts = [p.strip(" .;\t\r\n") for p in s.split(",")]
    return [p for p in parts if p]


def add_record(store, inci, source, **fields):
    key = norm(inci)
    if not key: return
    rec = store.setdefault(key, {"canonical_name": str(inci).strip(), "source_names": set(), "source_records": set(), "aliases": set()})
    rec["source_names"].add(str(inci).strip())
    rec["source_records"].add(source)
    for k,v in fields.items():
        if v is None or (isinstance(v,float) and pd.isna(v)) or v == "": continue
        if k in {"aliases", "skin_types", "benefits", "concerns", "categories", "avoid_with", "pairs_well_with", "good_for", "should_avoid"}:
            rec.setdefault(k, set()).update(v if isinstance(v,(list,set,tuple)) else [v])
        elif k not in rec or rec[k] in (None, "", []): rec[k] = v
        elif rec[k] != v:
            rec.setdefault(k + "_all_sources", set()).add(str(v))


def main():
    if not PRODUCTS_FILE.exists() or not OWN_INGREDIENTS_FILE.exists():
        raise FileNotFoundError(f"Expected {PRODUCTS_FILE} and {OWN_INGREDIENTS_FILE}. Keep cleaned files in data/processed/.")
    json_path = download(SKINCARE_JSON_URL, EXTERNAL / "skincare_ingredients_128.json")
    cure_path = download(CURESKIN_CSV_URL, EXTERNAL / "cureskin_ingredient_flags.csv")
    with open(json_path, encoding="utf-8") as f: curated = json.load(f)
    cure = pd.read_csv(cure_path)
    own = pd.read_csv(OWN_INGREDIENTS_FILE).fillna("")
    products = pd.read_csv(PRODUCTS_FILE).fillna("")

    records = {}
    # ClevaSkin's existing ingredient reference data.
    for _, r in own.iterrows():
        nm = r.get("name", "")
        aliases = [r.get("scientific_name", "")]
        add_record(records, nm, "clevaskin_ingredients_cleaned", aliases=[a for a in aliases if a],
                   good_for=as_list(r.get("who_is_it_good_for")), should_avoid=as_list(r.get("who_should_avoid")),
                   short_description=r.get("short_description", ""), what_is_it=r.get("what_is_it", ""),
                   what_does_it_do=r.get("what_does_it_do", ""), source_url=r.get("url", ""))
    # Open structured skin-type dataset.
    for item in curated:
        aliases = item.get("also_known_as", [])
        add_record(records, item.get("inci_name") or item.get("common_name"), "open_skincare_ingredients_128",
                   aliases=aliases + [item.get("common_name", "")], skin_types=item.get("skin_types", []),
                   benefits=item.get("benefits", []), concerns=item.get("concerns", []),
                   categories=item.get("category", []), description=item.get("description", ""),
                   comedogenic_rating=item.get("comedogenic_rating"), irritancy=item.get("irritancy"),
                   pregnancy_safe=item.get("pregnancy_safe"), evidence_level=item.get("evidence_level"),
                   pairs_well_with=item.get("pairs_well_with", []), avoid_with=item.get("avoid_with", []),
                   typical_concentration=item.get("typical_concentration"), ph_range=item.get("ph_range"))
    # CureSkin INCI flags.
    for _, r in cure.iterrows():
        inci = r.get("display_name") or r.get("inci_name")
        add_record(records, inci, "cureskin_ingredient_flags_2026",
                   aliases=[r.get("inci_name", "")], function=r.get("function", ""),
                   is_active=r.get("is_active"), fa_trigger=r.get("fa_trigger"),
                   comedogenic_rating_cureskin=r.get("comedogenic"), fragrance=r.get("fragrance"),
                   eu_allergen=r.get("eu_allergen"), alcohol_type=r.get("alcohol_type", ""),
                   pregnancy_caution=r.get("pregnancy_caution"), cure_product_count=r.get("product_count"))

    # Curated high-confidence INCI aliases for common label variants.
    alias_map = {
        "aloe barbadensis leaf water": "aloe vera",
        "aloe barbadensis leaf juice": "aloe vera",
        "aloe barbadensis leaf extract": "aloe vera",
        "tocopherol": "vitamin e",
        "tocopheryl acetate": "vitamin e",
        "nicotinamide": "niacinamide",
        "aqua": "water",
        "glycerol": "glycerin",
        "sodium hyaluronate": "hyaluronic acid",
    }
    # Build normalized lookup for canonical names and aliases. Alias targets only apply when target exists.
    lookup = {}
    for key, rec in records.items():
        lookup[key] = key
        for alias in rec.get("aliases", set()):
            ak = norm(alias)
            if ak: lookup.setdefault(ak, key)
    for alias, target in alias_map.items():
        target_key = norm(target)
        if target_key in records:
            lookup.setdefault(norm(alias), target_key)

    skin_cols = ["acne_prone_skin", "dry_skin", "oily_skin", "sensitive_skin", "combination_skin", "normal_skin"]
    skin_aliases = {
        "acne_prone_skin": {"acne-prone", "acne prone"}, "dry_skin": {"dry"},
        "oily_skin": {"oily"}, "sensitive_skin": {"sensitive"},
        "combination_skin": {"combination"}, "normal_skin": {"normal"},
    }
    rows=[]
    for key, rec in records.items():
        st = {norm(x) for x in rec.get("skin_types", set())}
        row = {"ingredient": rec["canonical_name"], "normalized_name": key,
               "matched_sources": "; ".join(sorted(rec.get("source_records", set()))),
               "aliases": "; ".join(sorted(x for x in rec.get("aliases", set()) if x)),
               "good_for": "; ".join(sorted(rec.get("good_for", set()))),
               "should_avoid": "; ".join(sorted(rec.get("should_avoid", set()))),
               "benefits": "; ".join(sorted(rec.get("benefits", set()))),
               "concerns": "; ".join(sorted(rec.get("concerns", set()))),
               "categories": "; ".join(sorted(rec.get("categories", set()))),
               "function": rec.get("function", ""), "description": rec.get("description", rec.get("short_description", "")),
               "comedogenic_rating": rec.get("comedogenic_rating", ""),
               "comedogenic_rating_cureskin": rec.get("comedogenic_rating_cureskin", ""),
               "irritancy": rec.get("irritancy", ""), "fa_trigger": rec.get("fa_trigger", ""),
               "fragrance": rec.get("fragrance", ""), "eu_allergen": rec.get("eu_allergen", ""),
               "alcohol_type": rec.get("alcohol_type", ""), "pregnancy_safe": rec.get("pregnancy_safe", ""),
               "pregnancy_caution": rec.get("pregnancy_caution", ""),
               "evidence_level": rec.get("evidence_level", ""), "source_url": rec.get("source_url", ""),
               "source_records": "; ".join(sorted(rec.get("source_records", set())))}
        for col, synonyms in skin_aliases.items():
            # TRUE only when a source explicitly lists that skin type; otherwise UNKNOWN (blank), not FALSE.
            row[col] = True if ("all" in st or any(norm(s) in st for s in synonyms)) else ""
        rows.append(row)
    matrix = pd.DataFrame(rows).sort_values("ingredient", key=lambda s:s.str.lower())
    matrix_path = PROCESSED / "ingredient_suitability_matrix.csv"
    matrix.to_csv(matrix_path, index=False, encoding="utf-8-sig")

    # Product-to-ingredient match audit. Keep individual ingredients as rows for easy review.
    audit=[]
    product_seen=set()
    for _, p in products.iterrows():
        brand=str(p.get("brand", "")); pname=str(p.get("name", "")); ptype=str(p.get("type", ""))
        product_key=(brand,pname,ptype)
        ingredients=split_inci(p.get("ingredient", ""))
        for ing in ingredients:
            nk=norm(ing); matched_key=lookup.get(nk, "")
            rec=records.get(matched_key, {}) if matched_key else {}
            audit.append({"brand":brand,"product_name":pname,"product_type":ptype,"product_ingredient":ing,
                          "normalized_product_ingredient":nk,"matched":bool(matched_key),
                          "matched_canonical_ingredient":rec.get("canonical_name", "") if matched_key else "",
                          "match_method":"exact_or_normalized_alias" if matched_key else "unmatched",
                          "matched_sources":"; ".join(sorted(rec.get("source_records", set()))) if matched_key else ""})
    audit_df=pd.DataFrame(audit)
    audit_path=PROCESSED / "product_ingredient_match_audit.csv"
    audit_df.to_csv(audit_path,index=False,encoding="utf-8-sig")

    # Summary report, including unique names and match rates.
    unique=audit_df.drop_duplicates("normalized_product_ingredient")
    matched_unique=unique[unique.matched]
    unmatched_unique=unique[~unique.matched]
    summary={"product_rows":int(len(products)),"ingredient_matrix_rows":int(len(matrix)),
             "product_ingredient_occurrences":int(len(audit_df)),"unique_product_ingredient_names":int(len(unique)),
             "matched_unique_ingredients":int(len(matched_unique)),"unmatched_unique_ingredients":int(len(unmatched_unique)),
             "unique_name_match_rate_percent":round(100*len(matched_unique)/max(1,len(unique)),2),
             "matched_occurrence_count":int(audit_df.matched.sum()),"unmatched_occurrence_count":int((~audit_df.matched).sum()),
             "occurrence_match_rate_percent":round(100*audit_df.matched.mean(),2) if len(audit_df) else 0,
             "sources":{"clevaskin":"Existing cleaned ingredient dataset", "open_dataset":"bsyilmaz/skincare-ingredients-dataset (MIT)",
                        "cureskin":"CureSkin Indian Skincare Ingredient Flags (CC BY 4.0; attribution required)"}}
    (PROCESSED / "ingredient_matrix_build_report.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    unmatched_counts=(audit_df[~audit_df.matched].groupby("product_ingredient").size().sort_values(ascending=False)
                      .rename("product_occurrences").reset_index())
    unmatched_counts.to_csv(PROCESSED / "unmatched_ingredients_after_merge.csv",index=False,encoding="utf-8-sig")
    (EXTERNAL / "SOURCE_ATTRIBUTION.txt").write_text(
        "1) bsyilmaz/skincare-ingredients-dataset, MIT License. Source: https://github.com/bsyilmaz/skincare-ingredients-dataset\n"
        "2) Indian Skincare Ingredient Flags, CureSkin Indian Skincare Decoder (2026), CC BY 4.0. Source: https://cureskin.com/indianskincaredecoder/dataset\n"
        "3) ClevaSkin ingredients_cleaned.csv: user-provided dataset.\n"
        "Note: Source records are educational references, not product-level clinical safety determinations. Blank values mean unknown/not supplied.\n",encoding="utf-8")
    print("\nBUILD COMPLETE")
    for k,v in summary.items(): print(f"{k}: {v}")
    print("\nCreated:")
    for f in [matrix_path,audit_path,PROCESSED/"unmatched_ingredients_after_merge.csv",PROCESSED/"ingredient_matrix_build_report.json",EXTERNAL/"SOURCE_ATTRIBUTION.txt"]: print(f)

if __name__ == "__main__": main()
