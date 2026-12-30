"""ClevaSkin AI: local Markdown -> chunks -> embeddings -> FAISS -> retrieval.

Run from the project root:
    python -m rag.pipeline build --kb knowledge_base --index rag/index
    python -m rag.pipeline query --index rag/index --question "niacinamide and oily skin" --top-k 5
"""
from __future__ import annotations
from functools import lru_cache

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

@dataclass
class Chunk:
    chunk_id: str
    source: str
    category: str
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    """Split text by words while retaining overlap; sizes are approximate word counts."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(words):
        piece = " ".join(words[start : start + chunk_size]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


def category_for(path: Path, kb_root: Path) -> str:
    try:
        relative = path.relative_to(kb_root)
        return relative.parts[0] if len(relative.parts) > 1 else "general"
    except ValueError:
        return "unknown"


def load_documents(kb_root: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    if not kb_root.exists():
        raise FileNotFoundError(
            f"Knowledge base folder not found: {kb_root}\n"
            "Put your generated Markdown folders under knowledge_base/ first."
        )
    files = sorted(kb_root.rglob("*.md"))
    if not files:
        raise RuntimeError(f"No Markdown files found under {kb_root}")

    records: list[Chunk] = []
    for path in files:
        text = clean_text(path.read_text(encoding="utf-8", errors="replace"))
        if not text:
            continue
        relative = path.relative_to(kb_root).as_posix()
        category = category_for(path, kb_root)
        for idx, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            records.append(Chunk(
                chunk_id=f"{relative}::chunk-{idx:04d}",
                source=relative,
                category=category,
                text=chunk,
            ))
    if not records:
        raise RuntimeError("Markdown files exist, but no usable text was loaded.")
    return records


def build_index(kb_root: Path, index_dir: Path, model_name: str,
               chunk_size: int, overlap: int, batch_size: int = 64) -> dict:
    chunks = load_documents(kb_root, chunk_size, overlap)
    print(f"Loaded {len(chunks)} text chunks. Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    texts = [c.text for c in chunks]
    vectors = model.encode(
        texts, batch_size=batch_size, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")

    # Cosine similarity is inner product when vectors are normalized.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "knowledge.faiss"))
    with (index_dir / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for record in chunks:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    config = {
        "embedding_model": model_name,
        "vector_dimension": int(vectors.shape[1]),
        "chunk_size_words": chunk_size,
        "overlap_words": overlap,
        "chunk_count": len(chunks),
        "document_count": len({c.source for c in chunks}),
        "similarity": "cosine (normalized vectors + inner product)",
    }
    (index_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config



@lru_cache(maxsize=2)
def _load_index_cached(index_dir: str, model_name_override: str | None = None):
    """
    Load and cache the embedding model, FAISS index, and metadata.

    The same index directory and model combination will be loaded
    only once per Python process.
    """
    directory = Path(index_dir)

    index_path = directory / "knowledge.faiss"
    metadata_path = directory / "metadata.jsonl"
    config_path = directory / "config.json"

    for path in (index_path, metadata_path, config_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing index artifact: {path}. "
                "Run the index build command first."
            )

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    model_name = model_name_override or config["embedding_model"]

    model = SentenceTransformer(model_name)
    index = faiss.read_index(str(index_path))

    metadata = [
        json.loads(line)
        for line in metadata_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if index.ntotal != len(metadata):
        raise RuntimeError(
            f"Index vectors ({index.ntotal}) do not match "
            f"metadata rows ({len(metadata)}). Rebuild index."
        )

    return model, index, metadata


def load_index(index_dir: Path, model_name_override: str | None = None):
    """
    Public loader that normalizes the index path before using the cache.
    """
    resolved_directory = str(Path(index_dir).resolve())

    return _load_index_cached(
        resolved_directory,
        model_name_override
    )


def clear_index_cache():
    """
    Clear cached embedding models and FAISS indexes.

    Useful after replacing or rebuilding the index.
    """
    _load_index_cached.cache_clear()



def retrieve(index_dir: Path, question: str, top_k: int = 5,
             model_name_override: str | None = None) -> list[dict]:
    if not question.strip():
        raise ValueError("Question cannot be empty")
    model, index, metadata = load_index(index_dir, model_name_override)
    query_vector = model.encode([question], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    k = min(max(1, top_k), index.ntotal)
    scores, ids = index.search(query_vector, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        item = dict(metadata[int(idx)])
        item["similarity"] = float(score)
        results.append(item)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="ClevaSkin local RAG retrieval prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Load Markdown, chunk, embed, and build FAISS index")
    build.add_argument("--kb", type=Path, default=Path("knowledge_base"))
    build.add_argument("--index", type=Path, default=Path("rag/index"))
    build.add_argument("--model", default=DEFAULT_MODEL)
    build.add_argument("--chunk-size", type=int, default=700)
    build.add_argument("--overlap", type=int, default=120)
    build.add_argument("--batch-size", type=int, default=64)

    query = sub.add_parser("query", help="Retrieve relevant chunks for a question")
    query.add_argument("--index", type=Path, default=Path("rag/index"))
    query.add_argument("--question", required=True)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--model", default=None, help="Optional embedding model override")

    args = parser.parse_args()
    if args.command == "build":
        result = build_index(args.kb, args.index, args.model, args.chunk_size, args.overlap, args.batch_size)
        print("\nIndex build complete:")
        print(json.dumps(result, indent=2))
    else:
        results = retrieve(args.index, args.question, args.top_k, args.model)
        if not results:
            print("No results found.")
            return
        for rank, item in enumerate(results, start=1):
            print(f"\n[{rank}] similarity={item['similarity']:.4f}")
            print(f"Source: {item['source']} | category: {item['category']} | chunk: {item['chunk_id']}")
            print(item["text"])

if __name__ == "__main__":
    main()
