"""Unit tests for deterministic CQL schema validator and normalizer."""

from src.security.cql_validator import validate_and_normalize_cql


def test_normalizes_policy_status_field_and_enum() -> None:
    ok, norm, err = validate_and_normalize_cql("policies where status = Active")
    assert ok and err is None
    assert norm == 'policies where policy_status = "ACTIVE"'


def test_quotes_tier_value() -> None:
    ok, norm, err = validate_and_normalize_cql("assets where tier = Tier 1")
    assert ok and err is None
    assert norm == 'assets where tier = "Tier 1"'


def test_rejects_unknown_entity() -> None:
    ok, _, err = validate_and_normalize_cql("widgets where name = test")
    assert not ok
    assert "Unknown CQL entity" in (err or "")
