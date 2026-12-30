CLEVA SKIN RAG MINI LM EXPERIMENT (SAFE, SEPARATE MODEL)

1) Put prepare_pairs.py and train_minilm.py in your project root, or use this folder.
2) Install requirements if needed:
   pip install sentence-transformers datasets

3) Recreate improved weak-supervision pairs from the existing JSONL:
   python prepare_pairs.py rag/minilm_training_pairs.jsonl --output rag/minilm_training_pairs_revised.jsonl

   The script extracts product title, tags, and ingredient text from each positive chunk and generates
   shorter query-like anchors. It does NOT overwrite the original pairs.

4) Fine-tune:
   python train_minilm.py --pairs rag/minilm_training_pairs_revised.jsonl --out rag/finetuned_minilm --epochs 2 --batch 32

   If memory is limited, use --batch 16. If CUDA is available, PyTorch/Sentence Transformers should
   use it automatically depending on installed versions.

5) The saved model is separate. Do not replace the original embedding model or FAISS index yet.
   Benchmark baseline and fine-tuned retrieval using the same queries and source relevance labels.

IMPORTANT LIMITATIONS:
- This is synthetic weak supervision, not human-labelled relevance data.
- Prompt variants may be generic; manually review samples.
- Product chunks dominate the source dataset and could bias the model.
- Keep the held-out benchmark queries/source set out of training. Check semantic overlap too.
- Fine-tuning can reduce performance; only integrate if held-out metrics and qualitative results support it.
