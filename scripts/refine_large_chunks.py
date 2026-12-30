"""Split only chunks > 500 words at numbered step boundaries with ~50-word overlap."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "docs_chunks.jsonl"


def split_workflow_chunk(chunk: dict, target_words: int = 450, overlap_words: int = 50) -> list[dict]:
    """Split a large numbered-step workflow chunk at step boundaries."""
    text = chunk["text"]
    # Split on numbered bold steps like ' 2. **' or ' 3. **'
    parts = re.split(r"(?=\s+\d+\.\s+\*\*)", text)
    if len(parts) <= 1:
        return [chunk]

    header = f"{chunk['title']} — {chunk['section']}"
    subchunks: list[dict] = []
    cur_parts: list[str] = []
    cur_words = 0

    for part in parts:
        w = len(part.split())
        if cur_words + w > target_words and cur_parts:
            body = " ".join(cur_parts).strip()
            if not body.startswith(header):
                body = f"{header}\n{body}"
            subchunks.append(
                {
                    "chunk_id": f"{chunk['chunk_id']}_p{len(subchunks)}",
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "url": chunk["url"],
                    "text": body,
                    "doc_index": chunk.get("doc_index"),
                }
            )
            # Keep ~overlap_words from the end of the previous part
            tail_words = cur_parts[-1].split()[-overlap_words:]
            cur_parts = [" ".join(tail_words), part.strip()]
            cur_words = len(tail_words) + w
        else:
            cur_parts.append(part.strip())
            cur_words += w

    if cur_parts:
        body = " ".join(cur_parts).strip()
        if not body.startswith(header):
            body = f"{header}\n{body}"
        subchunks.append(
            {
                "chunk_id": f"{chunk['chunk_id']}_p{len(subchunks)}",
                "title": chunk["title"],
                "section": chunk["section"],
                "url": chunk["url"],
                "text": body,
                "doc_index": chunk.get("doc_index"),
            }
        )
    return subchunks


def main() -> None:
    chunks = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    refined: list[dict] = []
    split_count = 0
    for c in chunks:
        if len(c["text"].split()) > 500:
            parts = split_workflow_chunk(c)
            if len(parts) > 1:
                split_count += 1
            refined.extend(parts)
        else:
            refined.append(c)

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in refined:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    wcs = sorted(len(c["text"].split()) for c in refined)
    print(f"Split {split_count} large chunks: {len(chunks)} -> {len(refined)} total chunks")
    print(f"New word count min/median/max: {wcs[0]} / {wcs[len(wcs)//2]} / {wcs[-1]}")


if __name__ == "__main__":
    main()
