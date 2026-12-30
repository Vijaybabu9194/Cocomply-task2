"""Build the offline Hybrid RAG index from data/docs_chunks.jsonl."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag.retriever import HybridRetriever


def main() -> None:
    chunks_path = ROOT / "data" / "docs_chunks.jsonl"
    index_dir = ROOT / "data" / "rag_index"
    HybridRetriever.build_index(chunks_path=chunks_path, index_dir=index_dir)
    print(f"Built offline Hybrid RAG index -> {index_dir}")

    # Verify offline loading and sample retrieval
    retriever = HybridRetriever(index_dir=index_dir, local_files_only=True)
    for q in [
        "What is asset certification?",
        "How do I assign an asset owner?",
        "How do I view audit logs?",
        "How do I manage organization settings?",
    ]:
        hits = retriever.retrieve(q, top_k=3)
        print(f"\nQuery: {q}")
        for h in hits:
            print(f"  [{h.score}] {h.title} -> {h.url}")


if __name__ == "__main__":
    main()
