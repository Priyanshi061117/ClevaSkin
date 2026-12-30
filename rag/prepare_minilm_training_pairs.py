"""Prepare candidate contrastive pairs for ClevaSkin MiniLM fine-tuning.
Run from project root: python rag/prepare_minilm_training_pairs.py
This is a candidate-pair generator, not a trainer. Review the generated data.
"""
from pathlib import Path
import json, re, random

ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = ROOT / "rag"
METADATA = RAG_DIR / "index" / "metadata.jsonl"
BENCHMARK = RAG_DIR / "rag_retrieval_benchmark.json"
OUT = RAG_DIR / "minilm_training_pairs.jsonl"
SEED = 42

# Hold out all benchmark-relevant sources to reduce direct evaluation leakage.

def title_from_text(text, source):
    match = re.search(r'^#\s+(.+?)\s*$', text, flags=re.MULTILINE)
    if match:
        return match.group(1).strip()
    stem = Path(source).stem.replace('-', ' ').replace('_', ' ')
    return stem.strip()


def make_anchors(title, category, text):
    title = title.strip().rstrip('.')
    # Deterministic, title-conditioned retrieval-style prompts.
    templates = [
        f"What information is available about {title.lower()}?",
        f"Explain skincare guidance related to {title.lower()}.",
        f"Find skincare knowledge about {title.lower()}.",
    ]
    # Avoid repeating identical/empty anchors and use only text-based title cues.
    return list(dict.fromkeys(a for a in templates if len(a) >= 20))


def main():
    if not METADATA.exists():
        raise FileNotFoundError(f"Missing metadata file: {METADATA}")
    benchmark_sources = set()
    if BENCHMARK.exists():
        for item in json.loads(BENCHMARK.read_text(encoding='utf8')):
            benchmark_sources.update(item.get('relevant_sources', []))

    rows, excluded, skipped = [], 0, 0
    with METADATA.open(encoding='utf8') as f:
        for line in f:
            item = json.loads(line)
            source = item.get('source', '')
            text = (item.get('text') or '').strip()
            if not source or not text:
                skipped += 1
                continue
            if source in benchmark_sources:
                excluded += 1
                continue
            title = title_from_text(text, source)
            anchors = make_anchors(title, item.get('category', ''), text)
            for anchor in anchors:
                rows.append({
                    'anchor': anchor,
                    'positive': text,
                    'source': source,
                    'category': item.get('category', ''),
                    'chunk_id': item.get('chunk_id', ''),
                    'pair_type': 'title_prompt_to_chunk',
                })

    random.Random(SEED).shuffle(rows)
    OUT.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8')
    print(json.dumps({
        'output': str(OUT), 'candidate_pairs': len(rows),
        'excluded_benchmark_sources': len(benchmark_sources),
        'excluded_chunks_matching_benchmark_sources': excluded,
        'skipped': skipped,
        'warning': 'Automatically generated weak-supervision pairs. Review quality and duplicates before fine-tuning. This is not a manually verified relevance dataset.'
    }, indent=2))

if __name__ == '__main__':
    main()
