"""Layer B: Offline Hybrid RAG Evaluation (Recall@K, Precision@K, Source URL)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag.retriever import HybridRetriever

GOLD_CASES = [
    ("What is asset certification?", "https://docs.cocomply.ai/asset-certification/overview"),
    ("How do I assign an asset owner?", "https://docs.cocomply.ai/asset-certification/certification-lifecycle"),
    ("How do I view audit logs?", "https://docs.cocomply.ai/audit-logs/overview"),
    ("How do I manage organization settings?", "https://docs.cocomply.ai/roles/administrator"),
    ("What is SecureShare?", "https://docs.cocomply.ai/secureshare/overview"),
    ("What is the Evidence Vault?", "https://docs.cocomply.ai/evidence-vault/overview"),
    ("How do I prepare for an OCC examination?", "https://docs.cocomply.ai/workflows/prepare-occ-examination"),
    ("Does CoComply support SSO or MFA?", "https://docs.cocomply.ai/faqs/authentication-methods"),
    ("How do I respond to audit findings?", "https://docs.cocomply.ai/workflows/respond-audit-findings"),
    ("What is the Control Library?", "https://docs.cocomply.ai/control-library/overview"),
]


def main() -> None:
    retriever = HybridRetriever(ROOT / "data" / "rag_index", local_files_only=True)
    k = 3
    hits_at_1 = 0
    hits_at_k = 0
    precision_sum = 0.0
    details: list[dict] = []

    for q, expected_url in GOLD_CASES:
        res = retriever.retrieve(q, top_k=k)
        urls = [r.url for r in res]
        top1 = urls[0] == expected_url if urls else False
        ink = expected_url in urls
        prec = sum(1 for u in urls if u == expected_url) / k
        if top1:
            hits_at_1 += 1
        if ink:
            hits_at_k += 1
        precision_sum += prec
        details.append({"query": q, "expected": expected_url, "retrieved": urls, "top1": top1, "recall_at_k": ink})

    out = {
        "k": k,
        "num_queries": len(GOLD_CASES),
        "top1_url_accuracy": round(hits_at_1 / len(GOLD_CASES), 4),
        "recall_at_k": round(hits_at_k / len(GOLD_CASES), 4),
        "precision_at_k": round(precision_sum / len(GOLD_CASES), 4),
        "details": details,
    }
    (ROOT / "eval" / "results_rag.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
