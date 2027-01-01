"""Structured MCP response compactor and trace redactor for reliable SLM synthesis."""

from __future__ import annotations

import json
import re
from typing import Any

NOISY_COLUMNS = {"uuid", "link"}
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def redact_sensitive_text(text: str) -> str:
    """Redact email addresses before storing raw MCP previews in execution traces."""
    return EMAIL_RE.sub("[REDACTED_EMAIL]", text)


def _parse_cell(val: str) -> Any:
    """Preserve empty string, booleans, and integers as distinct values."""
    stripped = val.strip()
    if stripped == "":
        return ""
    if stripped == "True":
        return True
    if stripped == "False":
        return False
    if stripped.isdigit():
        return int(stripped)
    return stripped


def compact_mcp_response(raw_text: str, max_rows: int = 10) -> str:
    """Convert large MCP Markdown tables into compact structured JSON while preserving counts & pagination."""
    lines = raw_text.splitlines()
    org_line = next((ln for ln in lines if ln.startswith("Organization:")), None)
    header_line = next((ln for ln in lines if "matches" in ln and "**" in ln), None)

    # Find markdown table header + separator
    table_idx = None
    for i in range(len(lines) - 1):
        if lines[i].startswith("|") and lines[i + 1].startswith("|---"):
            table_idx = i
            break

    if table_idx is None:
        if "0 matches" in raw_text or "_No rows._" in raw_text:
            org_part = f" in {org_line.replace('Organization:', '').strip()}" if org_line else ""
            return f"Query succeeded{org_part}: 0 matching records found (no error)."
        return raw_text[:3500]

    cols = [c.strip() for c in lines[table_idx].strip("|").split("|")]
    keep_indices = [i for i, col in enumerate(cols) if col.lower() not in NOISY_COLUMNS]

    records: list[dict[str, Any]] = []
    for ln in lines[table_idx + 2 :]:
        if not ln.startswith("|"):
            break
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) < len(cols):
            cells.extend([""] * (len(cols) - len(cells)))
        rec = {cols[i]: _parse_cell(cells[i]) for i in keep_indices}
        records.append(rec)

    meta: dict[str, Any] = {}
    if org_line:
        meta["organization"] = org_line.replace("Organization:", "").strip()
    if header_line:
        m_matches = re.search(r"([\d,]+)\s+matches", header_line)
        m_page = re.search(r"page\s+([\d,]+)\s+of\s+([\d,]+)", header_line)
        if m_matches:
            meta["total_matches"] = int(m_matches.group(1).replace(",", ""))
        if m_page:
            meta["page"] = int(m_page.group(1).replace(",", ""))
            meta["total_pages"] = int(m_page.group(2).replace(",", ""))

    returned_rows = len(records)
    compacted = returned_rows > max_rows or len(keep_indices) < len(cols)
    meta["returned_rows_on_page"] = returned_rows
    meta["showing_rows_in_context"] = min(returned_rows, max_rows)
    meta["compacted"] = compacted
    if returned_rows > max_rows:
        meta["note"] = (
            f"Showing first {max_rows} of {returned_rows} rows on this page "
            f"(out of {meta.get('total_matches', returned_rows)} total matches)."
        )
    meta["records"] = records[:max_rows]
    return json.dumps(meta, ensure_ascii=False, indent=2)


def format_mcp_metadata_header(meta: dict[str, Any]) -> str:
    """Build deterministic counts & pagination header from validated compacted metadata."""
    lines: list[str] = []
    if meta.get("organization"):
        lines.append(f"Organization: {meta['organization']}")
    if "total_matches" in meta and meta["total_matches"] is not None:
        lines.append(f"Total matches: {int(meta['total_matches']):,}")
    if "page" in meta and "total_pages" in meta:
        lines.append(f"Page: {int(meta['page']):,} of {int(meta['total_pages']):,}")
    if "returned_rows_on_page" in meta:
        lines.append(f"Returned rows on page: {int(meta['returned_rows_on_page']):,}")
    if "showing_rows_in_context" in meta:
        lines.append(f"Showing rows in context: {int(meta['showing_rows_in_context']):,}")
    return "\n".join(lines)
