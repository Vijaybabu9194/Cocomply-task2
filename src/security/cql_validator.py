"""Deterministic CQL schema validator and safe normalizer backed by discovered MCP schemas."""

from __future__ import annotations

import re

# Verified from live cocomply_schema(org="CCB-PROD") responses
ENTITY_FIELDS: dict[str, set[str]] = {
    "policies": {
        "policy_id", "id", "name", "document_type", "policy_status", "owner",
        "approver", "end_date", "approved_date", "is_active", "created_at",
        "updated_at", "purpose", "scope", "applicability", "created_by",
        "updated_by", "approved_by",
    },
    "assets": {
        "asset_key", "uuid", "name", "description", "type", "archetype", "status",
        "owner", "steward", "assigned_to", "line_of_business_level_1",
        "organizational_classification", "is_certified", "is_risky",
        "has_regulatory_impact", "certification_due_date", "recertification_date",
        "production_date", "stage", "tier", "business_stakeholder", "requested_by",
        "line_of_business_level_2", "business_area", "frequency", "scope",
        "privacy_sensitivity", "regulatory_body", "notes", "created_at", "updated_at",
    },
    "controls": {"control_id", "name", "owner", "status", "layer", "created_at", "updated_at"},
    "policy_versions": {"id", "state", "created_at", "updated_at"},
    "processes": {"id", "name", "owner", "state", "frequency"},
    "risks": {"id", "title", "name"},
    "todos": {"id", "stage", "completed"},
    "frameworks": {"id", "name"},
    "requirement_mappings": {"id", "priority", "confidence"},
    "evidence": {"id", "status", "uploader", "owner", "created_at", "updated_at"},
}

POLICY_STATUS_ENUM = {"DRAFT", "ACTIVE", "UNDER_REVIEW", "ARCHIVED", "APPROVED"}


def validate_and_normalize_cql(cql: str) -> tuple[bool, str, str | None]:
    """Validate entity & normalize known schema aliases/quoting safely.
    Returns (is_valid, normalized_cql, error_message).
    """
    text = cql.strip()
    if not text:
        return False, text, "Empty CQL query."

    entity = text.split()[0].lower()
    if entity not in ENTITY_FIELDS:
        return False, text, f"Unknown CQL entity '{entity}'."

    # Normalize accidental underscore aggregation syntax (e.g. count_by_type -> count by type)
    text = re.sub(r"\|\s*count_by_([a-z0-9_]+)", r"| count by \1", text)

    # Safe field normalization on policies: status -> policy_status + uppercase enum value
    if entity == "policies":
        text = re.sub(r"\bstatus\b", "policy_status", text)
        def _upper_status(m: re.Match) -> str:
            op, val = m.group(1), m.group(2).strip().upper().replace(" ", "_")
            return f'policy_status {op} "{val}"' if val in POLICY_STATUS_ENUM else m.group(0)
        text = re.sub(r'\bpolicy_status\s*(=|!=)\s*"?([A-Za-z_]+)"?', _upper_status, text)

    # Quote multi-word tier values like Tier 1 -> "Tier 1"
    text = re.sub(r'(=|!=)\s*(Tier\s+\d+)\b(?!")', r'\1 "\2"', text)

    return True, text, None
