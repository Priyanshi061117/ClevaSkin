"""Evaluate baseline RAG retrieval against manually mapped relevant sources.
Run from the ClevaSkin project root:
    python rag/evaluate_retrieval.py --index rag/index --benchmark rag/rag_retrieval_benchmark.json
"""
import argparse, json
from pathlib import Path
from statistics import mean
from pipeline import retrieve


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, default=Path('rag/index'))
    p.add_argument('--benchmark', type=Path, default=Path('rag/rag_retrieval_benchmark.json'))
    p.add_argument('--ks', type=int, nargs='+', default=[5, 10])
    args = p.parse_args()

    benchmark = json.loads(args.benchmark.read_text(encoding='utf-8'))
    rows = []
    for item in benchmark:
        retrieved = retrieve(args.index, item['query'], max(args.ks))
        sources = [r['source'] for r in retrieved]
        relevant = set(item['relevant_sources'])
        ranks = [i+1 for i, source in enumerate(sources) if source in relevant]
        first_rank = min(ranks) if ranks else None
        row = {'query': item['query'], 'relevant_sources': sorted(relevant),
               'retrieved_sources': sources, 'first_relevant_rank': first_rank,
               'reciprocal_rank': 1.0/first_rank if first_rank else 0.0}
        for k in args.ks:
            row[f'hit_at_{k}'] = int(any(source in relevant for source in sources[:k]))
            row[f'recall_at_{k}'] = len(set(sources[:k]) & relevant) / len(relevant)
        rows.append(row)

    summary = {'model': 'sentence-transformers/all-MiniLM-L6-v2 (baseline)',
               'index': str(args.index), 'queries': len(rows),
               'metrics': {}}
    summary['metrics']['MRR'] = mean(r['reciprocal_rank'] for r in rows)
    for k in args.ks:
        summary['metrics'][f'Hit@{k}'] = mean(r[f'hit_at_{k}'] for r in rows)
        summary['metrics'][f'Recall@{k}'] = mean(r[f'recall_at_{k}'] for r in rows)
    out = args.index.parent / 'baseline_retrieval_evaluation.json'
    out.write_text(json.dumps({'summary': summary, 'per_query': rows}, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'\nDetailed report saved to: {out}')

if __name__ == '__main__':
    main()
