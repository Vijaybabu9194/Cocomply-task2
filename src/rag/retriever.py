"""100% offline Hybrid RAG retriever: weighted BM25 + BGE-small-en-v1.5 + RRF + controlled sibling expansion."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RRF_K = 60
CANDIDATE_K = 50
STOPWORDS = {"the", "a", "an", "is", "are", "in", "on", "of", "to", "for", "and", "or", "how", "what", "do", "i", "cocomply"}


def _tokenize(text: str) -> list[str]:
    """Preserve domain hyphen/underscore terms (e.g. policy_status, read-only) and sub-tokens."""
    raw = re.findall(r"[a-z0-9_-]+", text.lower())
    tokens: list[str] = []
    for tok in raw:
        clean = tok.strip("_-")
        if not clean or clean in STOPWORDS:
            continue
        tokens.append(clean)
        if "-" in clean or "_" in clean:
            for part in re.split(r"[-_]+", clean):
                if part and part not in STOPWORDS:
                    tokens.append(part)
    return tokens


@dataclass
class RetrievedChunk:
    chunk_id: str
    title: str
    section: str
    url: str
    text: str
    score: float
    chunk_idx: int = 0
    is_expanded: bool = False


@dataclass
class RetrievalDiagnostics:
    query: str
    bm25_top10: list[dict]
    dense_top10: list[dict]
    rrf_top10: list[dict]
    primary_chunk_ids: list[str]
    expanded_chunk_ids: list[str]
    final_chunks: list[RetrievedChunk]


class HybridRetriever:
    """Offline BM25 + dense vector retriever with Reciprocal Rank Fusion and diagnostics."""

    def __init__(
        self,
        index_dir: Path,
        model_name: str = DEFAULT_MODEL_NAME,
        local_files_only: bool = True,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.chunks: list[dict] = [
            json.loads(line)
            for line in (self.index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        chunk_ids = [c["chunk_id"] for c in self.chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk IDs"
        assert all(c.get("url") for c in self.chunks), "Missing chunk URL"
        assert all(c.get("text", "").strip() for c in self.chunks), "Empty chunk text"
        url_cidx = [(c["url"], c.get("chunk_idx", 0)) for c in self.chunks]
        assert len(url_cidx) == len(set(url_cidx)), "Duplicate (url, chunk_idx) pairs"

        meta_path = self.index_dir / "index_meta.json"
        assert meta_path.exists(), "Missing index_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta.get("embedding_model") == model_name, f"Model mismatch: {meta.get('embedding_model')} != {model_name}"
        assert meta.get("normalized") is True, "Index embeddings must be normalized"
        assert meta.get("chunk_count") == len(self.chunks), "Metadata chunk_count mismatch"
        if "chunks_sha256" in meta:
            actual_sha = hashlib.sha256((self.index_dir / "chunks.jsonl").read_bytes()).hexdigest()
            assert meta["chunks_sha256"] == actual_sha, "chunks.jsonl SHA-256 mismatch with index_meta.json"

        self.embeddings = np.load(self.index_dir / "embeddings.npy")
        assert self.embeddings.ndim == 2, f"Expected 2D embeddings, got {self.embeddings.ndim}D"
        assert self.embeddings.shape[0] == len(self.chunks), "Embedding count mismatch"
        assert self.embeddings.shape[1] == meta.get("embedding_dimension", 384), "Embedding dimension mismatch"
        assert np.isfinite(self.embeddings).all(), "Invalid embedding values (NaN/Inf)"
        norms = np.linalg.norm(self.embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3), "Embeddings must be L2-normalized"

        bm25_corpus = [
            _tokenize(f"{c['title']} {c['title']} {c['section']} {c['section']} {c['text']}")
            for c in self.chunks
        ]
        assert all(len(doc) > 0 for doc in bm25_corpus), "Empty tokenized document in BM25 corpus"
        self.bm25 = BM25Okapi(bm25_corpus)
        self.embedder = SentenceTransformer(model_name, local_files_only=local_files_only)

    def retrieve_with_diagnostics(
        self,
        query: str,
        top_k: int = 3,
        max_page_expansion: int = 2,
    ) -> RetrievalDiagnostics:
        """Run BM25 + Dense + RRF + controlled adjacent sibling expansion with full diagnostics."""
        if not self.chunks:
            return RetrievalDiagnostics(query, [], [], [], [], [], [])

        bm25_scores = self.bm25.get_scores(_tokenize(query))
        bm25_order = [int(i) for i in np.argsort(-bm25_scores)]

        q_emb = self.embedder.encode(
            f"Represent this sentence for searching relevant passages: {query}",
            normalize_embeddings=True,
        )
        dense_scores = self.embeddings @ np.asarray(q_emb, dtype=np.float32)
        dense_order = [int(i) for i in np.argsort(-dense_scores)]

        # Fuse BM25 (top CANDIDATE_K) and Dense (top CANDIDATE_K) via RRF
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_order[:CANDIDATE_K]):
            if bm25_scores[idx] > 0:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, idx in enumerate(dense_order[:CANDIDATE_K]):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        bm25_top10 = [
            {"rank": rank + 1, "chunk_id": self.chunks[i]["chunk_id"], "title": self.chunks[i]["title"], "score": round(float(bm25_scores[i]), 3)}
            for rank, i in enumerate(bm25_order[:10]) if bm25_scores[i] > 0
        ]
        dense_top10 = [
            {"rank": rank + 1, "chunk_id": self.chunks[i]["chunk_id"], "title": self.chunks[i]["title"], "score": round(float(dense_scores[i]), 4)}
            for rank, i in enumerate(dense_order[:10])
        ]
        rrf_top10 = [
            {"rank": rank + 1, "chunk_id": self.chunks[i]["chunk_id"], "title": self.chunks[i]["title"], "score": round(s, 6)}
            for rank, (i, s) in enumerate(ranked[:10])
        ]

        if not ranked:
            return RetrievalDiagnostics(query, bm25_top10, dense_top10, rrf_top10, [], [], [])

        # 1. Independently select top_k across all documentation pages
        selected_indices = [idx for idx, _ in ranked[:top_k]]
        selected_set = set(selected_indices)
        score_map = dict(ranked)

        # 2. Controlled adjacent sibling expansion (context enrichment only, sorted by chunk_idx)
        expanded_indices: list[int] = []
        for idx in selected_indices:
            if len(expanded_indices) >= max_page_expansion:
                break
            cur_url = self.chunks[idx]["url"]
            cur_cidx = self.chunks[idx].get("chunk_idx", 0)
            adj = sorted(
                [
                    i for i, ch in enumerate(self.chunks)
                    if ch["url"] == cur_url
                    and abs(ch.get("chunk_idx", 0) - cur_cidx) == 1
                    and i not in selected_set
                    and i not in expanded_indices
                ],
                key=lambda i: self.chunks[i].get("chunk_idx", 0),
            )
            for sib in adj:
                if len(expanded_indices) >= max_page_expansion:
                    break
                expanded_indices.append(sib)

        # Order final chunks by (first-seen URL rank, chunk_idx) for coherent reading order
        url_order: dict[str, int] = {}
        for i in selected_indices:
            u = self.chunks[i]["url"]
            if u not in url_order:
                url_order[u] = len(url_order)
        all_indices = sorted(
            selected_indices + expanded_indices,
            key=lambda i: (url_order.get(self.chunks[i]["url"], 999), self.chunks[i].get("chunk_idx", 0)),
        )
        final_chunks = [
            RetrievedChunk(
                chunk_id=self.chunks[i]["chunk_id"],
                title=self.chunks[i]["title"],
                section=self.chunks[i]["section"],
                url=self.chunks[i]["url"],
                text=self.chunks[i]["text"],
                score=round(score_map.get(i, 0.0), 6),
                chunk_idx=self.chunks[i].get("chunk_idx", 0),
                is_expanded=(i in expanded_indices),
            )
            for i in all_indices
        ]
        primary_ids = [self.chunks[i]["chunk_id"] for i in selected_indices]
        expanded_ids = [self.chunks[i]["chunk_id"] for i in expanded_indices]
        return RetrievalDiagnostics(query, bm25_top10, dense_top10, rrf_top10, primary_ids, expanded_ids, final_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        max_page_expansion: int = 2,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks plus up to max_page_expansion adjacent sibling chunks."""
        return self.retrieve_with_diagnostics(
            query=query,
            top_k=top_k,
            max_page_expansion=max_page_expansion,
        ).final_chunks
