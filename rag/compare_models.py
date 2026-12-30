
import json
import argparse
from pathlib import Path
from statistics import mean

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline import retrieve

BASELINE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def calculate_metrics(rows, ks, model_name):
    summary = {
        "model": model_name,
        "queries": len(rows),
        "metrics": {
            "MRR": mean(r["reciprocal_rank"] for r in rows)
        }
    }

    for k in ks:
        summary["metrics"][f"Hit@{k}"] = mean(
            r[f"hit_at_{k}"] for r in rows
        )
        summary["metrics"][f"Recall@{k}"] = mean(
            r[f"recall_at_{k}"] for r in rows
        )

    return summary

def evaluate_existing_index(index_dir, benchmark, ks):
    print("\nEvaluating baseline using EXISTING FAISS index...")
    rows = []

    for item in benchmark:
        retrieved = retrieve(index_dir, item["query"], max(ks))
        sources = [r["source"] for r in retrieved]
        relevant = set(item["relevant_sources"])

        ranks = [
            i + 1
            for i, source in enumerate(sources)
            if source in relevant
        ]

        first_rank = min(ranks) if ranks else None

        row = {
            "query": item["query"],
            "relevant_sources": sorted(relevant),
            "retrieved_sources": sources,
            "first_relevant_rank": first_rank,
            "reciprocal_rank": 1.0 / first_rank if first_rank else 0.0
        }

        for k in ks:
            top = sources[:k]
            row[f"hit_at_{k}"] = int(
                any(source in relevant for source in top)
            )
            row[f"recall_at_{k}"] = (
                len(set(top) & relevant) / len(relevant)
                if relevant else 0.0
            )

        rows.append(row)

    return calculate_metrics(rows, ks, BASELINE_MODEL), rows

def evaluate_finetuned(model_path, metadata, benchmark, ks, batch_size):
    print(f"\nLoading fine-tuned model: {model_path}")
    model = SentenceTransformer(str(model_path))

    texts = [item["text"] for item in metadata]
    sources = [item["source"] for item in metadata]

    print(f"\nEncoding {len(texts)} knowledge chunks...")
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    rows = []

    print("\nEvaluating benchmark queries...")
    for item in benchmark:
        query_vector = model.encode(
            [item["query"]],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        k = min(max(ks), index.ntotal)
        scores, ids = index.search(query_vector, k)

        retrieved_sources = [
            sources[int(idx)]
            for idx in ids[0]
            if idx >= 0
        ]

        relevant = set(item["relevant_sources"])

        ranks = [
            i + 1
            for i, source in enumerate(retrieved_sources)
            if source in relevant
        ]

        first_rank = min(ranks) if ranks else None

        row = {
            "query": item["query"],
            "relevant_sources": sorted(relevant),
            "retrieved_sources": retrieved_sources,
            "first_relevant_rank": first_rank,
            "reciprocal_rank": 1.0 / first_rank if first_rank else 0.0
        }

        for k in ks:
            top = retrieved_sources[:k]
            row[f"hit_at_{k}"] = int(
                any(source in relevant for source in top)
            )
            row[f"recall_at_{k}"] = (
                len(set(top) & relevant) / len(relevant)
                if relevant else 0.0
            )

        rows.append(row)

    summary = calculate_metrics(
        rows, ks, str(model_path)
    )

    return summary, rows

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--index",
        type=Path,
        default=Path("rag/index")
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("rag/rag_retrieval_benchmark.json")
    )
    parser.add_argument(
        "--finetuned",
        type=Path,
        default=Path("rag/finetuned_minilm_v2")
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[5, 10]
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    args = parser.parse_args()

    metadata_path = args.index / "metadata.jsonl"

    metadata = [
        json.loads(line)
        for line in metadata_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    benchmark = json.loads(
        args.benchmark.read_text(encoding="utf-8")
    )

    print(f"Knowledge chunks: {len(metadata)}")
    print(f"Benchmark queries: {len(benchmark)}")

    baseline_summary, baseline_rows = evaluate_existing_index(
        args.index, benchmark, args.ks
    )

    finetuned_summary, finetuned_rows = evaluate_finetuned(
        args.finetuned,
        metadata,
        benchmark,
        args.ks,
        args.batch_size
    )

    comparison = {}

    for metric, baseline_value in baseline_summary["metrics"].items():
        finetuned_value = finetuned_summary["metrics"][metric]

        comparison[metric] = {
            "baseline": baseline_value,
            "finetuned": finetuned_value,
            "difference": finetuned_value - baseline_value
        }

    report = {
        "benchmark": str(args.benchmark),
        "baseline": {
            "summary": baseline_summary,
            "per_query": baseline_rows
        },
        "finetuned": {
            "summary": finetuned_summary,
            "per_query": finetuned_rows
        },
        "comparison": comparison
    }

    output_path = args.index.parent / "model_comparison.json"

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n========== BASELINE ==========")
    print(json.dumps(baseline_summary, indent=2))

    print("\n========== FINE-TUNED ==========")
    print(json.dumps(finetuned_summary, indent=2))

    print("\n========== COMPARISON ==========")
    print(json.dumps(comparison, indent=2))

    print(f"\nDetailed report saved to: {output_path}")

if __name__ == "__main__":
    main()
