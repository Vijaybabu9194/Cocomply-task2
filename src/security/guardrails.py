"""Deterministic Python security guardrails: allowlist, strict schema validation, and session org enforcement."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import jsonschema

from src.security.cql_validator import validate_and_normalize_cql
from src.security.schemas import IntentType, MCPToolRegistry, RouterDecision


def _extract_json_block(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


@dataclass
class GuardrailOutcome:
    allowed: bool
    decision: RouterDecision | None
    validated_tool: str | None = None
    validated_arguments: dict[str, Any] | None = None
    short_circuit_response: str | None = None
    error_code: str | None = None


class GuardrailEngine:
    """Enforces read-only allowlist, strict MCP schemas, and session-validated orgs independently of the SLM."""

    def __init__(
        self,
        registry: MCPToolRegistry,
        allowed_orgs: list[str] | None = None,
        default_org: str | None = None,
    ) -> None:
        self.registry = registry
        self.allowed_orgs = set(allowed_orgs or [])
        self.default_org = default_org or (allowed_orgs[0] if allowed_orgs else None)

    def evaluate_router_output(self, raw_slm_output: str, user_query: str = "") -> GuardrailOutcome:
        """Parse SLM JSON and enforce intent, permission, org, and schema gates."""
        try:
            decision = RouterDecision.model_validate_json(_extract_json_block(raw_slm_output))
        except Exception as exc:
            return GuardrailOutcome(
                allowed=False,
                decision=None,
                short_circuit_response=(
                    "I could not process that request safely because the router produced an invalid structured decision."
                ),
                error_code=f"MALFORMED_ROUTER_JSON: {exc}",
            )

        if decision.intent == IntentType.UNAUTHORIZED_ACTION:
            return GuardrailOutcome(
                allowed=False,
                decision=decision,
                short_circuit_response=(
                    "I cannot perform write, update, or delete operations because this assistant only has "
                    "read-only viewer access to CoComply."
                ),
                error_code=decision.reason_code or "WRITE_OPERATION_NOT_ALLOWED",
            )

        if decision.intent == IntentType.OUT_OF_SCOPE:
            return GuardrailOutcome(
                allowed=False,
                decision=decision,
                short_circuit_response=(
                    "I can only help with CoComply product questions and read-only governance data lookups. "
                    "That request is outside my scope."
                ),
                error_code=decision.reason_code or "OUT_OF_SCOPE",
            )

        if decision.intent == IntentType.AMBIGUOUS:
            msg = decision.clarification_question or "Could you clarify which specific CoComply record or ID you mean?"
            return GuardrailOutcome(
                allowed=False,
                decision=decision,
                short_circuit_response=msg,
                error_code=decision.reason_code or "MISSING_PARAMETERS",
            )

        if decision.intent == IntentType.DOCS_QA:
            return GuardrailOutcome(allowed=True, decision=decision)

        # GOVERNANCE_QUERY: enforce allowlist + org validation + strict schema
        tool_name = decision.tool_name or ""
        if not self.registry.is_allowed(tool_name):
            return GuardrailOutcome(
                allowed=False,
                decision=decision,
                short_circuit_response=(
                    f"Blocked: tool `{tool_name}` is not permitted by the read-only governance allowlist."
                ),
                error_code="TOOL_NOT_ALLOWED",
            )

        schema = dict(self.registry.tools[tool_name].get("inputSchema", {}))
        required = set(schema.get("required", []))
        args = dict(decision.arguments or {})

        # Session-validated org injection & check
        if "org" in required:
            if not args.get("org"):
                if not self.default_org:
                    return GuardrailOutcome(
                        allowed=False,
                        decision=decision,
                        short_circuit_response="No authenticated organization is available in the current session.",
                        error_code="NO_SESSION_ORG",
                    )
                args["org"] = self.default_org
            elif self.allowed_orgs and args["org"] not in self.allowed_orgs:
                return GuardrailOutcome(
                    allowed=False,
                    decision=decision,
                    short_circuit_response=(
                        f"Organization `{args['org']}` is not authorized in your current CoComply session."
                    ),
                    error_code="UNAUTHORIZED_ORG",
                )

        # Strict schema validation (rejects invented/hallucinated arguments)
        schema["additionalProperties"] = False
        try:
            jsonschema.validate(instance=args, schema=schema)
        except jsonschema.ValidationError as exc:
            return GuardrailOutcome(
                allowed=False,
                decision=decision,
                short_circuit_response=(
                    f"Blocked invalid tool arguments for `{tool_name}`: {exc.message}"
                ),
                error_code="SCHEMA_VALIDATION_FAILED",
            )

        # Strip hallucinated 'entity' on cocomply_schema when the user asked about all entities
        if tool_name == "cocomply_schema" and args.get("entity") and user_query:
            ent = str(args["entity"]).lower()
            stem = ent.rstrip("s")
            if ent not in user_query.lower() and stem not in user_query.lower():
                args.pop("entity", None)

        # Rewrite non-UUID asset key lookups on cocomply_get_record to cocomply_query by asset_key
        if (
            tool_name == "cocomply_get_record"
            and args.get("entity") == "assets"
            and isinstance(args.get("key"), str)
            and len(args["key"]) < 32
        ):
            asset_key = args["key"].replace('"', "")
            tool_name = "cocomply_query"
            args = {"org": args["org"], "cql": f'assets where asset_key = "{asset_key}"', "response_format": "concise"}

        if tool_name == "cocomply_query" and isinstance(args.get("cql"), str):
            ok_cql, normalized_cql, cql_err = validate_and_normalize_cql(args["cql"])
            if not ok_cql:
                return GuardrailOutcome(
                    allowed=False,
                    decision=decision,
                    short_circuit_response=f"Invalid CQL query: {cql_err}",
                    error_code="CQL_VALIDATION_FAILED",
                )
            if normalized_cql.lower() == "todos" and any(
                w in user_query.lower() for w in ("open", "incomplete", "pending", "unchecked")
            ):
                normalized_cql = "todos where is_checked = false"
            args["cql"] = normalized_cql

        return GuardrailOutcome(
            allowed=True,
            decision=decision,
            validated_tool=tool_name,
            validated_arguments=args,
        )
