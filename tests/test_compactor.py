"""Unit tests for MCP response compactor and trace redaction."""

import json

import pytest

from src.assistant.compactor import (
    compact_mcp_response,
    format_mcp_metadata_header,
    redact_sensitive_text,
)


def test_compactor_preserves_counts_pagination_and_distinct_values() -> None:
    raw = (
        "Organization: CoCo Bank Prod (CCB-PROD)\n\n"
        "**assets** · 105 matches · page 1 of 5 · cql: `assets where owner is empty`\n\n"
        "| uuid | asset_key | name | status | owner | is_certified | link |\n"
        "|---|---|---|---|---|---|---|\n"
        "| abc-123 | C-BA-1 | Ledgerline | Draft |  | False | https://example.test/1 |\n"
        "| def-456 | C-BA-2 | Regulus | Active |  | True | https://example.test/2 |"
    )
    out = json.loads(compact_mcp_response(raw, max_rows=1))
    assert out["total_matches"] == 105
    assert out["page"] == 1
    assert out["total_pages"] == 5
    assert out["returned_rows_on_page"] == 2
    assert out["showing_rows_in_context"] == 1
    assert out["compacted"] is True
    rec = out["records"][0]
    assert "uuid" not in rec and "link" not in rec
    assert rec["owner"] == ""
    assert rec["is_certified"] is False


def test_redact_sensitive_text_masks_emails() -> None:
    redacted = redact_sensitive_text("User vijaybabuarumilli99@gmail.com logged in")
    assert "vijaybabuarumilli99@gmail.com" not in redacted
    assert "[REDACTED_EMAIL]" in redacted


@pytest.mark.parametrize(
    ("raw_count", "expected_int", "expected_str"),
    [
        ("1", 1, "1"),
        ("7", 7, "7"),
        ("10", 10, "10"),
        ("25", 25, "25"),
        ("105", 105, "105"),
        ("1,250", 1250, "1,250"),
    ],
)
def test_numerical_fidelity_and_deterministic_header(
    raw_count: str, expected_int: int, expected_str: str
) -> None:
    raw = (
        "Organization: CoCo Bank Prod (CCB-PROD)\n\n"
        f"**policies** · {raw_count} matches · page 1 of 1 · cql: `policies`\n\n"
        "| policy_id | name | policy_status |\n"
        "|---|---|---|\n"
        "| CCB-POL-001 | Enterprise Data Governance Policy | Active |\n"
    )
    meta = json.loads(compact_mcp_response(raw, max_rows=10))
    assert meta["total_matches"] == expected_int
    header = format_mcp_metadata_header(meta)
    assert f"Total matches: {expected_str}" in header
    assert "Page: 1 of 1" in header
    assert "Returned rows on page: 1" in header
    assert "Showing rows in context: 1" in header


def test_empty_results_and_multiple_pages() -> None:
    empty_raw = (
        "Organization: CoCo Bank Prod (CCB-PROD)\n\n"
        "**assets** · 0 matches · page 1 of 0\n\n"
        "_No rows._"
    )
    empty_out = compact_mcp_response(empty_raw, max_rows=10)
    assert "0 matching records found" in empty_out

    rows = "\n".join(f"| C-BA-{i} | Asset {i} |" for i in range(1, 26))
    paged_raw = (
        "Organization: CoCo Bank Prod (CCB-PROD)\n\n"
        "**assets** · 1,250 matches · page 2 of 50 · cql: `assets`\n\n"
        "| asset_key | name |\n"
        "|---|---|\n"
        f"{rows}\n"
    )
    meta = json.loads(compact_mcp_response(paged_raw, max_rows=10))
    assert meta["total_matches"] == 1250
    assert meta["page"] == 2
    assert meta["total_pages"] == 50
    assert meta["returned_rows_on_page"] == 25
    assert meta["showing_rows_in_context"] == 10
    header = format_mcp_metadata_header(meta)
    assert "Total matches: 1,250" in header
    assert "Page: 2 of 50" in header
    assert "Returned rows on page: 25" in header
    assert "Showing rows in context: 10" in header
