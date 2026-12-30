"""Offline Hybrid RAG retriever combining BM25 and local BGE embeddings via RRF."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RRF_K = 60


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    title: str
    section: str
    url: str
    text: str
    score: float


class HybridRetriever:
    """Offline hybrid BM25 + dense vector retriever with Reciprocal Rank Fusion."""

    def __init__(
        self,
        index_dir: Path,
        model_name: str = DEFAULT_MODEL_NAME,
        local_files_only: bool = True,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.chunks: list[dict] = []
        with (self.index_dir / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))

        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        self.bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.chunks])
        self.embedder = SentenceTransformer(model_name, local_files_only=local_files_only)

    @classmethod
    def build_index(
        cls,
        chunks_path: Path,
        index_dir: Path,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        """Build and persist the offline embeddings + chunk store (requires model download once)."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        chunks: list[dict] = []
        with Path(chunks_path).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))

        embedder = SentenceTransformer(model_name)
        texts = [c["text"] for c in chunks]
        embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        embeddings = np.asarray(embeddings, dtype=np.float32)

        np.save(index_dir / "embeddings.npy", embeddings)
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Retrieve top_k chunks using Reciprocal Rank Fusion of BM25 and dense similarity."""
        if not self.chunks:
            return []

        # BM25 ranking
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        bm25_order = np.argsort(-bm25_scores)

        # Dense cosine ranking (BGE recommends query prefix for retrieval)
        q_emb = self.embedder.encode(
            f"Represent this sentence for searching relevant passages: {query}",
            normalize_embeddings=True,
        )
        dense_scores = self.embeddings @ np.asarray(q_emb, dtype=np.float32)
        dense_order = np.argsort(-dense_scores)

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_order[:25]):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(dense_order[:25]):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (RRF_K + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[RetrievedChunk] = []
        for idx, score in ranked:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    title=c["title"],
                    section=c["section"],
                    url=c["url"],
                    text=c["text"],
                    score=round(score, 6),
                )
            )
        return results
