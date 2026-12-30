"""Unit tests for MCP response compactor and trace redaction."""

import json

from src.assistant.compactor import compact_mcp_response, redact_sensitive_text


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
