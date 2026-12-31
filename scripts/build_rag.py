"""Build a clean, section-scoped, integrity-verified offline Hybrid RAG index from docs.cocomply.ai."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

URLS_PATH = ROOT / "data" / "docs_urls.json"
CHUNKS_PATH = ROOT / "data" / "docs_chunks.jsonl"
INDEX_DIR = ROOT / "data" / "rag_index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _clean_ws(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def _split_oversized_block(text: str, max_words: int) -> list[str]:
    """Split a single oversized block at sentence boundaries so it stays <= max_words."""
    if len(text.split()) <= max_words:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    parts: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for s in sentences:
        sw = len(s.split())
        if cur_w + sw > max_words and cur:
            parts.append(" ".join(cur))
            cur = [s]
            cur_w = sw
        else:
            cur.append(s)
            cur_w += sw
    if cur:
        parts.append(" ".join(cur))
    return parts


def extract_sections(url: str, html: str) -> tuple[str, list[tuple[str, list[str]]]]:
    """Parse main documentation HTML into (section_heading, deduplicated_blocks) pairs."""
    soup = BeautifulSoup(html, "html.parser")
    raw_title = soup.title.get_text(" ", strip=True) if soup.title else url
    title = re.sub(r"\s*[·|]\s*CoComply.*$", "", raw_title).strip()

    container = soup.find("main") or soup.find("article") or soup.body
    if not container:
        return title, []

    for tag in container.find_all(["nav", "aside", "footer", "script", "style", "svg"]):
        tag.decompose()

    sections: list[tuple[str, list[str]]] = []
    current_heading = title
    current_blocks: list[str] = []

    def _add_block(blk: str) -> None:
        # Conservative consecutive paragraph deduplication (within section only)
        if blk and (not current_blocks or current_blocks[-1] != blk):
            current_blocks.append(blk)

    for el in container.find_all(["h1", "h2", "h3", "h4", "p", "ul", "ol", "table"], recursive=True):
        if el.find_parent(["ul", "ol", "table"]):
            continue

        name = el.name.lower()
        if name in {"h1", "h2", "h3", "h4"}:
            heading_txt = _clean_ws(el.get_text(" ", strip=True))
            if not heading_txt:
                continue
            if current_blocks:
                sections.append((current_heading, current_blocks))
                current_blocks = []
            current_heading = heading_txt
        elif name == "p":
            _add_block(_clean_ws(el.get_text(" ", strip=True)))
        elif name in {"ul", "ol"}:
            for idx, li in enumerate(el.find_all("li", recursive=False), 1):
                first_strong = li.find(["strong", "b"])
                if first_strong:
                    st_txt = _clean_ws(first_strong.get_text(" ", strip=True))
                    full_txt = _clean_ws(li.get_text(" ", strip=True))
                    rest = full_txt[len(st_txt) :].strip() if full_txt.startswith(st_txt) else full_txt
                    li_txt = f"**{st_txt}** {rest}".strip() if st_txt else full_txt
                else:
                    li_txt = _clean_ws(li.get_text(" ", strip=True))
                if li_txt:
                    prefix = f"{idx}." if name == "ol" else "-"
                    _add_block(f"{prefix} {li_txt}")
        elif name == "table":
            rows_txt: list[str] = []
            for tr in el.find_all("tr"):
                cells = [_clean_ws(td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
                if any(cells):
                    rows_txt.append(" | ".join(cells))
            if rows_txt:
                _add_block("\n".join(rows_txt))

    if current_blocks:
        sections.append((current_heading, current_blocks))

    return title, [(sec, blks) for sec, blks in sections if blks]


def chunk_page(url: str, title: str, sections: list[tuple[str, list[str]]], max_words: int = 320) -> list[dict]:
    """Chunk within section boundaries; merge only tiny (<45w) sections with the next section."""
    total_words = sum(len(b.split()) for _, blks in sections for b in blks)
    if total_words < 35:
        return []

    # Merge tiny (<45w) sections forward so we don't create tiny orphan chunks
    merged_sections: list[tuple[str, list[str]]] = []
    carry_blocks: list[str] = []
    carry_sec: str | None = None
    for sec, blks in sections:
        sec_w = sum(len(b.split()) for b in blks)
        if carry_blocks:
            blks = carry_blocks + blks
            sec = carry_sec or sec
            carry_blocks = []
            carry_sec = None
            sec_w = sum(len(b.split()) for b in blks)
        if sec_w < 45:
            carry_blocks = blks
            carry_sec = sec
        else:
            merged_sections.append((sec, blks))
    if carry_blocks:
        if merged_sections:
            prev_sec, prev_blks = merged_sections[-1]
            merged_sections[-1] = (prev_sec, prev_blks + carry_blocks)
        else:
            merged_sections.append((carry_sec or title, carry_blocks))

    out: list[dict] = []
    for sec, blks in merged_sections:
        expanded_blks: list[str] = []
        for b in blks:
            expanded_blks.extend(_split_oversized_block(b, max_words=max_words - 40))

        buf: list[str] = []
        buf_w = 0
        for blk in expanded_blks:
            w = len(blk.split())
            if buf_w + w > max_words and buf:
                header = f"{title} — {sec}" if sec != title else title
                out.append(
                    {
                        "chunk_id": f"{url}#c{len(out)}",
                        "url": url,
                        "title": title,
                        "section": sec,
                        "chunk_idx": len(out),
                        "text": f"{header}\n" + "\n\n".join(buf),
                    }
                )
                # Include last block as overlap ONLY if overlap + next block stays <= max_words
                last_blk = buf[-1]
                last_w = len(last_blk.split())
                if last_w <= 60 and last_w + w <= max_words - 20:
                    buf = [last_blk, blk]
                    buf_w = last_w + w
                else:
                    buf = [blk]
                    buf_w = w
            else:
                buf.append(blk)
                buf_w += w

        if buf:
            header = f"{title} — {sec}" if sec != title else title
            out.append(
                {
                    "chunk_id": f"{url}#c{len(out)}",
                    "url": url,
                    "title": title,
                    "section": sec,
                    "chunk_idx": len(out),
                    "text": f"{header}\n" + "\n\n".join(buf),
                }
            )
    return out


def main() -> None:
    urls = json.loads(URLS_PATH.read_text(encoding="utf-8"))["urls"]
    session = requests.Session()
    session.headers.update({"User-Agent": "CoComply-RAG-Builder/0.3"})

    all_chunks: list[dict] = []
    report: dict = {
        "total_urls": len(urls),
        "http_failures": [],
        "empty_or_nav_skipped": [],
        "extraction_errors": [],
        "chunks_per_page": {},
        "oversized_chunks": [],
    }

    for url in urls:
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                report["http_failures"].append({"url": url, "status": resp.status_code})
                continue
            title, sections = extract_sections(url, resp.text)
            page_chunks = chunk_page(url, title, sections, max_words=320)
            if not page_chunks:
                report["empty_or_nav_skipped"].append(url)
                continue
            report["chunks_per_page"][url] = len(page_chunks)
            for c in page_chunks:
                wc = len(c["text"].split())
                if wc > 340:
                    report["oversized_chunks"].append({"chunk_id": c["chunk_id"], "words": wc})
            all_chunks.extend(page_chunks)
        except Exception as exc:
            report["extraction_errors"].append({"url": url, "error": str(exc)})

    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks_file = INDEX_DIR / "chunks.jsonl"
    with chunks_file.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    chunks_sha256 = hashlib.sha256(chunks_file.read_bytes()).hexdigest()

    embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    embeddings = np.asarray(
        embedder.encode([c["text"] for c in all_chunks], normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    # Build-time integrity validation
    chunk_ids = [c["chunk_id"] for c in all_chunks]
    url_cidx = [(c["url"], c["chunk_idx"]) for c in all_chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_ids"
    assert len(url_cidx) == len(set(url_cidx)), "Duplicate (url, chunk_idx)"
    assert embeddings.ndim == 2 and embeddings.shape == (len(all_chunks), 384)
    assert np.isfinite(embeddings).all(), "Non-finite embedding values"
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-3), "Non-unit norms"

    np.save(INDEX_DIR / "embeddings.npy", embeddings)
    meta = {
        "embedding_model": EMBED_MODEL,
        "embedding_dimension": int(embeddings.shape[1]),
        "normalized": True,
        "query_instruction": QUERY_INSTRUCTION,
        "document_instruction": "",
        "chunk_count": len(all_chunks),
        "chunks_sha256": chunks_sha256,
    }
    (INDEX_DIR / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (INDEX_DIR / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    wcs = sorted(len(c["text"].split()) for c in all_chunks)
    print(f"Built RAG index: {len(all_chunks)} chunks from {len(report['chunks_per_page'])} pages")
    print(f"HTTP failures: {len(report['http_failures'])} | Skipped nav/empty: {len(report['empty_or_nav_skipped'])} | Oversized: {len(report['oversized_chunks'])}")
    print(f"Chunk words min/median/max: {wcs[0]} / {wcs[len(wcs)//2]} / {wcs[-1]}")


if __name__ == "__main__":
    main()
