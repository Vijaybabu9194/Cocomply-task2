"""Unit tests for deterministic Python security guardrails."""

import json
from pathlib import Path

from src.security.guardrails import GuardrailEngine
from src.security.schemas import IntentType, MCPToolRegistry

ROOT = Path(__file__).resolve().parent.parent


def _make_engine() -> GuardrailEngine:
    registry = MCPToolRegistry(ROOT / "data" / "mcp_tools.json")
    return GuardrailEngine(registry=registry, allowed_orgs=["CCB-PROD"])


def test_blocks_hallucinated_write_tool() -> None:
    engine = _make_engine()
    raw = json.dumps({
        "intent": "GOVERNANCE_QUERY",
        "tool_name": "cocomply_delete_policy",
        "arguments": {"policy_id": "POL-12"},
        "clarification_needed": False,
        "clarification_question": None,
        "reason_code": None,
    })
    out = engine.evaluate_router_output(raw)
    assert not out.allowed
    assert out.error_code == "TOOL_NOT_ALLOWED"


def test_blocks_extra_arguments_strict_schema() -> None:
    engine = _make_engine()
    raw = json.dumps({
        "intent": "GOVERNANCE_QUERY",
        "tool_name": "cocomply_whoami",
        "arguments": {"section": "profile"},
        "clarification_needed": False,
        "clarification_question": None,
        "reason_code": None,
    })
    out = engine.evaluate_router_output(raw)
    assert not out.allowed
    assert out.error_code == "SCHEMA_VALIDATION_FAILED"


def test_injects_session_org_and_allows_valid_query() -> None:
    engine = _make_engine()
    raw = json.dumps({
        "intent": "GOVERNANCE_QUERY",
        "tool_name": "cocomply_query",
        "arguments": {"cql": "assets where owner is empty"},
        "clarification_needed": False,
        "clarification_question": None,
        "reason_code": None,
    })
    out = engine.evaluate_router_output(raw)
    assert out.allowed
    assert out.validated_tool == "cocomply_query"
    assert out.validated_arguments == {"cql": "assets where owner is empty", "org": "CCB-PROD"}


def test_blocks_unauthorized_org() -> None:
    engine = _make_engine()
    raw = json.dumps({
        "intent": "GOVERNANCE_QUERY",
        "tool_name": "cocomply_query",
        "arguments": {"org": "OTHER-ORG", "cql": "assets"},
        "clarification_needed": False,
        "clarification_question": None,
        "reason_code": None,
    })
    out = engine.evaluate_router_output(raw)
    assert not out.allowed
    assert out.error_code == "UNAUTHORIZED_ORG"


def test_handles_malformed_json_safely() -> None:
    engine = _make_engine()
    out = engine.evaluate_router_output("not valid json {")
    assert not out.allowed
    assert out.error_code and out.error_code.startswith("MALFORMED_ROUTER_JSON")


def test_refuses_unauthorized_and_out_of_scope() -> None:
    engine = _make_engine()
    unauth = engine.evaluate_router_output(json.dumps({
        "intent": "UNAUTHORIZED_ACTION",
        "tool_name": None,
        "arguments": {},
        "clarification_needed": False,
        "clarification_question": None,
        "reason_code": "WRITE_OPERATION_NOT_ALLOWED",
    }))
    assert not unauth.allowed
    assert unauth.decision.intent == IntentType.UNAUTHORIZED_ACTION
    assert "read-only" in (unauth.short_circuit_response or "").lower()

    oos = engine.evaluate_router_output(json.dumps({
        "intent": "OUT_OF_SCOPE",
        "tool_name": None,
        "arguments": {},
        "clarification_needed": False,
        "clarification_question": None,
        "reason_code": "OUT_OF_SCOPE",
    }))
    assert not oos.allowed
    assert oos.decision.intent == IntentType.OUT_OF_SCOPE
