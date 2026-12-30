"""Explore docs.cocomply.ai: discover sitemap and all documentation URLs."""

import json
import re
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://docs.cocomply.ai"


def fetch_sitemap_urls(session: requests.Session) -> list[str]:
    """Try sitemap.xml first to get all doc URLs."""
    for candidate in [f"{BASE_URL}/sitemap.xml", f"{BASE_URL}/sitemap-0.xml"]:
        try:
            resp = session.get(candidate, timeout=15)
            if resp.status_code == 200 and "<loc>" in resp.text:
                locs = re.findall(r"<loc>(.*?)</loc>", resp.text)
                if locs:
                    return sorted(set(locs))
        except Exception:
            pass
    return []


def crawl_urls(session: requests.Session, max_pages: int = 200) -> list[str]:
    """BFS crawl internal links starting from BASE_URL."""
    visited: set[str] = set()
    queue: deque[str] = deque([BASE_URL + "/"])
    domain = urlparse(BASE_URL).netloc

    while queue and len(visited) < max_pages:
        url = queue.popleft().split("#")[0].rstrip("/") or BASE_URL
        if url in visited:
            continue
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
                continue
            visited.add(url)
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = urljoin(url + "/", a["href"]).split("#")[0].split("?")[0]
                parsed = urlparse(href)
                if parsed.netloc == domain and parsed.scheme in {"http", "https"}:
                    clean = href.rstrip("/")
                    if clean not in visited and not any(
                        clean.endswith(ext) for ext in (".png", ".jpg", ".svg", ".pdf", ".css", ".js", ".xml")
                    ):
                        queue.append(clean)
        except Exception:
            continue

    return sorted(visited)


def main() -> None:
    session = requests.Session()
    session.headers.update({"User-Agent": "CoComply-Docs-Explorer/0.1"})

    urls = fetch_sitemap_urls(session)
    source = "sitemap.xml"
    if not urls:
        urls = crawl_urls(session)
        source = "bfs_crawl"

    out = {"base_url": BASE_URL, "discovery_method": source, "count": len(urls), "urls": urls}
    out_path = ROOT / "data" / "docs_urls.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Discovered {len(urls)} URLs via {source} -> {out_path}")
    for u in urls[:20]:
        print(f"  - {u}")
    if len(urls) > 20:
        print(f"  ... and {len(urls) - 20} more")


if __name__ == "__main__":
    main()
