"""Scrape docs.cocomply.ai pages discovered in data/docs_urls.json into clean chunks with source URLs."""

import json
import re
from pathlib import Path

import requests
import trafilatura
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
URLS_PATH = ROOT / "data" / "docs_urls.json"
OUT_PATH = ROOT / "data" / "docs_chunks.jsonl"


def extract_page(url: str, html: str) -> tuple[str, str]:
    """Extract clean page title and main markdown/text content."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    title = re.sub(r"\s*\|\s*CoComply.*$", "", title).strip()

    extracted = trafilatura.extract(
        html,
        include_links=False,
        include_tables=True,
        output_format="markdown",
        favor_recall=True,
    )
    if not extracted:
        main = soup.find("main") or soup.find("article") or soup.body
        extracted = main.get_text("\n", strip=True) if main else ""
    return title, (extracted or "").strip()


def chunk_text(text: str, title: str, url: str, max_words: int = 280, overlap_words: int = 50) -> list[dict]:
    """Split text into overlapping word-bounded chunks, preserving section headings and source URL."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[dict] = []
    current_words: list[str] = []
    current_section = title

    for para in paragraphs:
        if para.startswith("#"):
            current_section = para.lstrip("# ").strip()
        words = para.split()
        if len(current_words) + len(words) > max_words and current_words:
            chunk_str = " ".join(current_words)
            chunks.append(
                {
                    "chunk_id": f"{len(chunks)}",
                    "title": title,
                    "section": current_section,
                    "url": url,
                    "text": f"{title} — {current_section}\n{chunk_str}",
                }
            )
            current_words = current_words[-overlap_words:] if overlap_words > 0 else []
        current_words.extend(words)

    if current_words:
        chunks.append(
            {
                "chunk_id": f"{len(chunks)}",
                "title": title,
                "section": current_section,
                "url": url,
                "text": f"{title} — {current_section}\n{' '.join(current_words)}",
            }
        )
    return chunks


def main() -> None:
    url_data = json.loads(URLS_PATH.read_text())
    urls: list[str] = url_data["urls"]

    session = requests.Session()
    session.headers.update({"User-Agent": "CoComply-Docs-Scraper/0.1"})

    all_chunks: list[dict] = []
    for idx, url in enumerate(urls, 1):
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                print(f"[{idx}/{len(urls)}] Skip {url} (HTTP {resp.status_code})")
                continue
            title, text = extract_page(url, resp.text)
            if len(text) < 40:
                continue
            page_chunks = chunk_text(text, title, url)
            for c in page_chunks:
                c["doc_index"] = idx
                c["chunk_id"] = f"doc{idx}_chunk{c['chunk_id']}"
            all_chunks.extend(page_chunks)
        except Exception as exc:
            print(f"[{idx}/{len(urls)}] Error {url}: {exc}")

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Saved {len(all_chunks)} chunks from {len(urls)} URLs -> {OUT_PATH}")


if __name__ == "__main__":
    main()
