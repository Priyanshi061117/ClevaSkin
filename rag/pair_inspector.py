from pathlib import Path
import json, random, collections, hashlib

ROOT = Path(__file__).resolve().parent
PAIRS = ROOT / "minilm_training_pairs.jsonl"
OUT = ROOT / "pair_inspection_report.json"
SAMPLE = ROOT / "pair_samples_review.txt"

if not PAIRS.exists():
    raise FileNotFoundError(f"Expected {PAIRS}. Place minilm_training_pairs.jsonl beside this script.")

rows=[]
with PAIRS.open("r",encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

def norm(s):
    return " ".join(str(s).lower().split())

anchor_counts=collections.Counter(norm(r.get("anchor","")) for r in rows)
positive_counts=collections.Counter(norm(r.get("positive","")) for r in rows)
source_counts=collections.Counter(r.get("source","") for r in rows)
category_counts=collections.Counter(r.get("category","unknown") for r in rows)
pair_type_counts=collections.Counter(r.get("pair_type","unknown") for r in rows)

dup_anchor=sum(c-1 for c in anchor_counts.values() if c>1)
dup_positive=sum(c-1 for c in positive_counts.values() if c>1)
dup_pair=sum(c-1 for c in collections.Counter((norm(r.get("anchor","")),norm(r.get("positive",""))) for r in rows).values() if c>1)

rng=random.Random(42)
sample=rng.sample(rows,min(100,len(rows)))

report={
 "total_pairs":len(rows),
 "unique_anchors":len(anchor_counts),
 "unique_positive_texts":len(positive_counts),
 "duplicate_anchor_rows":dup_anchor,
 "duplicate_positive_rows":dup_positive,
 "duplicate_exact_pair_rows":dup_pair,
 "unique_sources":len(source_counts),
 "category_distribution":dict(category_counts),
 "pair_type_distribution":dict(pair_type_counts),
 "top_repeated_anchors":anchor_counts.most_common(30),
 "top_repeated_sources":source_counts.most_common(30),
}
OUT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")

with SAMPLE.open("w",encoding="utf-8") as f:
    f.write("RANDOM 100 PAIRS FOR MANUAL REVIEW\n\n")
    for i,r in enumerate(sample,1):
        f.write(f"--- SAMPLE {i} ---\n")
        f.write(f"ANCHOR: {r.get('anchor','')}\n")
        f.write(f"POSITIVE: {r.get('positive','')}\n")
        f.write(f"SOURCE: {r.get('source','')}\n")
        f.write(f"CATEGORY: {r.get('category','')}\n")
        f.write(f"PAIR TYPE: {r.get('pair_type','')}\n\n")

print(json.dumps(report,indent=2,ensure_ascii=False))
print(f"\nReport: {OUT}\nSamples: {SAMPLE}")