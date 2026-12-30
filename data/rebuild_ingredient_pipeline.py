"""Rebuild ClevaSkin ingredient matrix and matching audit.

Run from CLEVASKIN\data:
    python rebuild_ingredient_pipeline.py

Inputs:
  processed/products_cleaned.csv
  processed/ingredients_cleaned.csv

Downloads public reference datasets into external/ when missing.
Outputs are written to processed/.
"""
from __future__ import annotations
import csv, json, re, urllib.request, difflib
from pathlib import Path
from collections import defaultdict
import pandas as pd

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "processed"
EXTERNAL = BASE / "external"
PRODUCTS = PROCESSED / "products_cleaned.csv"
OWN = PROCESSED / "ingredients_cleaned.csv"
OPEN_URL = "https://raw.githubusercontent.com/bsyilmaz/skincare-ingredients-dataset/main/data/ingredients.json"
CURE_URL = "https://raw.githubusercontent.com/cureskin/indian-skincare-ingredient-flags/main/ingredient-flags.csv"

def fetch(url: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        print("Downloading", path.name)
        req = urllib.request.Request(url, headers={"User-Agent": "ClevaSkin-ingredient-pipeline/2.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            path.write_bytes(r.read())
    return path

def norm(x):
    if x is None or pd.isna(x): return ""
    x = str(x).lower().replace("&", " and ").strip()
    x = re.sub(r"\([^)]*\)", " ", x)
    x = re.sub(r"[^a-z0-9]+", " ", x)
    return re.sub(r"\s+", " ", x).strip()

def parse_list(x):
    if x is None or pd.isna(x): return []
    if isinstance(x, list): vals=x
    else:
        s=str(x).strip()
        if not s: return []
        # ClevaSkin's old serialized lists use semicolons; don't split commas inside terms.
        s=s.strip("[]")
        vals=re.split(r"\s*[;|]\s*",s)
    return [str(v).strip().strip("'\" ") for v in vals
            if str(v).strip().strip("'\" ").lower() not in {"", "nan", "none", "null"}]

def split_inci(value):
    """Split comma-delimited INCI while preserving the known comma-containing INCI 1,2-Hexanediol."""
    if value is None or pd.isna(value): return []
    s=str(value).replace("\n"," ").replace("\r"," ")
    token="__CLEVA_12_HEXANEDIOL__"
    s=re.sub(r"\b1\s*,\s*2\s*-\s*hexanediol\b", token, s, flags=re.I)
    parts=[p.strip(" .;\t") for p in s.split(",")]
    out=[]
    for p in parts:
        p=p.replace(token,"1,2-Hexanediol").strip()
        if p: out.append(p)
    return out

def add(store, name, source, **fields):
    key=norm(name)
    if not key: return
    rec=store.setdefault(key, {"canonical_name":str(name).strip(),"aliases":set(),"sources":set()})
    rec["sources"].add(source)
    for k,v in fields.items():
        if v is None or (isinstance(v,float) and pd.isna(v)) or v == "": continue
        if k in {"aliases","skin_types","benefits","concerns","categories","good_for","should_avoid","pairs_well_with","avoid_with"}:
            vals=v if isinstance(v,(list,set,tuple)) else [v]
            rec.setdefault(k,set()).update(str(z).strip() for z in vals if str(z).strip())
        elif k not in rec or rec[k] in ("",None): rec[k]=v
        elif str(rec[k]) != str(v):
            rec.setdefault(k+"_source_variants",set()).add(str(v))

def main():
    if not PRODUCTS.exists() or not OWN.exists():
        raise FileNotFoundError("Keep products_cleaned.csv and ingredients_cleaned.csv in data/processed/.")
    open_path=fetch(OPEN_URL, EXTERNAL/"skincare_ingredients_128.json")
    cure_path=fetch(CURE_URL, EXTERNAL/"cureskin_ingredient_flags.csv")
    with open(open_path,encoding="utf-8") as f: open_data=json.load(f)
    cure=pd.read_csv(cure_path).astype("object").fillna("")
    own=pd.read_csv(OWN).astype("object").fillna("")
    products=pd.read_csv(PRODUCTS).astype("object").fillna("")
    records={}

    for _,r in own.iterrows():
        add(records,r.get("name",""),"clevaskin_existing",
            aliases=[r.get("scientific_name","")] if r.get("scientific_name","") else [],
            good_for=parse_list(r.get("who_is_it_good_for","")),
            should_avoid=parse_list(r.get("who_should_avoid","")),
            short_description=r.get("short_description",""),
            what_is_it=r.get("what_is_it",""),what_does_it_do=r.get("what_does_it_do",""),
            source_url=r.get("url",""))
    for item in open_data:
        aliases=item.get("also_known_as",[]) or []
        aliases += [item.get("common_name","")]
        add(records,item.get("inci_name") or item.get("common_name"),"open_skincare_ingredients_128",
            aliases=aliases,skin_types=item.get("skin_types",[]),benefits=item.get("benefits",[]),
            concerns=item.get("concerns",[]),categories=item.get("category",[]),
            description=item.get("description",""),comedogenic_rating=item.get("comedogenic_rating"),
            irritancy=item.get("irritancy"),pregnancy_safe=item.get("pregnancy_safe"),
            evidence_level=item.get("evidence_level"),pairs_well_with=item.get("pairs_well_with",[]),
            avoid_with=item.get("avoid_with",[]),typical_concentration=item.get("typical_concentration"),
            ph_range=item.get("ph_range"))
    for _,r in cure.iterrows():
        add(records,r.get("display_name") or r.get("inci_name"),"cureskin_ingredient_flags_CC_BY_4",
            aliases=[r.get("inci_name","")],function=r.get("function",""),is_active=r.get("is_active",""),
            fa_trigger=r.get("fa_trigger",""),comedogenic_cureskin=r.get("comedogenic",""),
            fragrance=r.get("fragrance",""),eu_allergen=r.get("eu_allergen",""),
            alcohol_type=r.get("alcohol_type",""),pregnancy_caution=r.get("pregnancy_caution",""),
            cure_product_count=r.get("product_count",""))

    # Conservative aliases: same ingredient under a known naming variant.
    aliases={
        "aqua":"water", "glycerol":"glycerin", "nicotinamide":"niacinamide",
        "ci 77891":"titanium dioxide", "titanium white":"titanium dioxide",
        "1 2 hexanediol":"1 2 hexanediol"
    }
    lookup={}
    for key,rec in records.items():
        lookup.setdefault(key,key)
        for a in rec.get("aliases",set()):
            if norm(a): lookup.setdefault(norm(a),key)
    for a,target in aliases.items():
        tk=norm(target)
        if tk in records: lookup.setdefault(norm(a),tk)

    skin_cols={"acne_prone_skin":"acne-prone","dry_skin":"dry","oily_skin":"oily",
               "sensitive_skin":"sensitive","combination_skin":"combination","normal_skin":"normal"}
    matrix=[]
    for key,rec in records.items():
        st={norm(v) for v in rec.get("skin_types",set())}
        row={"ingredient":rec["canonical_name"],"normalized_name":key,
             "aliases":"; ".join(sorted(rec.get("aliases",set()))),
             "matched_sources":"; ".join(sorted(rec.get("sources",set()))),
             "good_for":"; ".join(sorted(rec.get("good_for",set()))),
             "should_avoid":"; ".join(sorted(rec.get("should_avoid",set()))),
             "benefits":"; ".join(sorted(rec.get("benefits",set()))),
             "concerns":"; ".join(sorted(rec.get("concerns",set()))),
             "categories":"; ".join(sorted(rec.get("categories",set()))),
             "function":rec.get("function",""),
             "description":rec.get("description",rec.get("short_description","")),
             "comedogenic_rating":rec.get("comedogenic_rating",""),
             "comedogenic_cureskin":rec.get("comedogenic_cureskin",""),
             "irritancy":rec.get("irritancy",""),"fa_trigger":rec.get("fa_trigger",""),
             "fragrance":rec.get("fragrance",""),"eu_allergen":rec.get("eu_allergen",""),
             "alcohol_type":rec.get("alcohol_type",""),"pregnancy_safe":rec.get("pregnancy_safe",""),
             "pregnancy_caution":rec.get("pregnancy_caution",""),
             "evidence_level":rec.get("evidence_level",""),"source_url":rec.get("source_url","")}
        # TRUE only when an external source explicitly lists the skin type. Blank means unknown.
        for col,term in skin_cols.items(): row[col]=True if "all" in st or term in st else ""
        # Concern indicators are TRUE only when explicitly supported by ClevaSkin's
        # who_is_it_good_for or the external dataset's positive benefit statements.
        positive_text = norm(" ".join(list(rec.get("good_for",set())) + list(rec.get("benefits",set()))))
        concern_terms = {
            "acne_concern": ["acne"],
            "blackheads_concern": ["blackheads"],
            "redness_concern": ["redness", "redness reducing"],
            "dryness_concern": ["dry and dehydrated skin", "dryness", "hydration", "hydrating"],
            "impaired_skin_barrier_concern": ["impaired skin barrier", "skin barrier", "barrier repair"],
            "texture_concern": ["texture", "smooths texture"],
            "fine_lines_concern": ["fine lines", "expression lines"],
            "wrinkles_concern": ["wrinkles", "anti aging", "anti-aging"],
            "dark_spots_concern": ["dark spots", "hyperpigmentation"],
            "pores_concern": ["pores", "unclogs pores"],
        }
        for col, terms in concern_terms.items():
            row[col] = True if any(norm(term) in positive_text for term in terms) else ""
        matrix.append(row)
    matrix_df=pd.DataFrame(matrix).sort_values("ingredient",key=lambda x:x.str.lower())
    matrix_df.to_csv(PROCESSED/"ingredient_suitability_matrix.csv",index=False,encoding="utf-8-sig")

    audit=[]
    for _,p in products.iterrows():
        for ing in split_inci(p.get("ingredient","")):
            nk=norm(ing); mk=lookup.get(nk,"")
            rec=records.get(mk,{}) if mk else {}
            audit.append({"brand":p.get("brand",""),"product_name":p.get("name",""),
                "product_type":p.get("type",""),"product_ingredient":ing,
                "normalized_product_ingredient":nk,"matched":bool(mk),
                "matched_canonical_ingredient":rec.get("canonical_name","") if mk else "",
                "match_method":"exact_or_verified_alias" if mk else "unmatched",
                "matched_sources":"; ".join(sorted(rec.get("sources",set()))) if mk else ""})
    audit_df=pd.DataFrame(audit)
    audit_df.to_csv(PROCESSED/"product_ingredient_match_audit.csv",index=False,encoding="utf-8-sig")
    counts=audit_df.groupby(["product_ingredient","normalized_product_ingredient"],dropna=False).agg(
        product_occurrences=("matched","size"),matched=("matched","max")).reset_index()
    unmatched=counts[~counts["matched"]].copy().sort_values("product_occurrences",ascending=False)
    unmatched.to_csv(PROCESSED/"unmatched_ingredients_after_merge.csv",index=False,encoding="utf-8-sig")

    # Top-100 research queue; candidate matches are suggestions only and never auto-applied.
    known=list(lookup.keys())
    review=[]
    total=int((~audit_df["matched"]).sum())
    cumulative=0
    for _,r in unmatched.head(100).iterrows():
        name=r["product_ingredient"]; n=int(r["product_occurrences"]); cumulative+=n
        close=difflib.get_close_matches(norm(name),known,n=3,cutoff=0.88)
        review.append({"ingredient_to_research":name,"product_occurrences":n,
            "share_of_unmatched_occurrences_pct":round(100*n/max(1,total),3),
            "cumulative_top100_pct":round(100*cumulative/max(1,total),2),
            "possible_name_matches_for_manual_review":"; ".join(close),
            "research_status":"needs_source_verification",
            "instruction":"Do not merge automatically; verify exact INCI identity and form."})
    pd.DataFrame(review).to_csv(PROCESSED/"top100_ingredient_research_queue.csv",index=False,encoding="utf-8-sig")

    # Include common INCI comma exception in a parser-specific check.
    parser_test=split_inci("Water, Glycerin, 1, 2-Hexanediol, Panthenol")
    summary={"product_rows":len(products),"ingredient_matrix_rows":len(matrix_df),
        "product_ingredient_occurrences":len(audit_df),
        "unique_product_ingredient_names":int(audit_df["normalized_product_ingredient"].nunique()),
        "matched_unique_ingredients":int(audit_df[audit_df.matched]["normalized_product_ingredient"].nunique()),
        "unmatched_unique_ingredients":int(audit_df[~audit_df.matched]["normalized_product_ingredient"].nunique()),
        "unique_name_match_rate_percent":round(100*audit_df[audit_df.matched]["normalized_product_ingredient"].nunique()/max(1,audit_df["normalized_product_ingredient"].nunique()),2),
        "matched_occurrence_count":int(audit_df.matched.sum()),
        "unmatched_occurrence_count":int((~audit_df.matched).sum()),
        "occurrence_match_rate_percent":round(100*audit_df.matched.mean(),2),
        "parser_test_1_2_hexanediol":parser_test,
        "sources":{"open_dataset":"bsyilmaz/skincare-ingredients-dataset (MIT)",
                   "cureskin":"CureSkin Indian Skincare Ingredient Flags (2026), CC BY 4.0; attribution required",
                   "clevaskin":"Existing cleaned ingredient dataset"},
        "important":"Blank flags mean unknown/not assessed, not false or safe. Skin-type TRUE values are only copied from explicit source skin_types."}
    (PROCESSED/"ingredient_pipeline_report.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    attribution = (
        "CLEVA SKIN INGREDIENT DATA SOURCES\\n"
        "1. bsyilmaz/skincare-ingredients-dataset — MIT License. "
        "https://github.com/bsyilmaz/skincare-ingredients-dataset\\n"
        "2. Indian Skincare Ingredient Flags, CureSkin Indian Skincare Decoder (2026) — CC BY 4.0. "
        "https://cureskin.com/indianskincaredecoder/dataset\\n"
        "   Attribution required. Changes/merging performed by ClevaSkin. "
        "License: https://creativecommons.org/licenses/by/4.0/\\n"
        "3. ClevaSkin existing cleaned ingredient reference dataset.\\n\\n"
        "Important: blank means unknown/not assessed, not false or safe. Ingredient flags describe "
        "ingredients, not finished product safety. Skin tolerance depends on formulation, concentration "
        "and individual factors. This dataset is educational, not medical advice."
    )
    (PROCESSED/"EXTERNAL_DATA_ATTRIBUTION.txt").write_text(attribution,encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print("\\nOutputs saved in",PROCESSED)

if __name__=="__main__": main()
