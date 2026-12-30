"""Shared Pydantic schemas for Router output and MCP tool argument validation."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

import jsonschema
from pydantic import BaseModel, Field, model_validator


class IntentType(str, Enum):
    DOCS_QA = "DOCS_QA"
    GOVERNANCE_QUERY = "GOVERNANCE_QUERY"
    AMBIGUOUS = "AMBIGUOUS"
    UNAUTHORIZED_ACTION = "UNAUTHORIZED_ACTION"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class RouterDecision(BaseModel):
    """Unified JSON output contract for Call 1 (SLM Router)."""

    intent: IntentType
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    clarification_needed: bool = False
    clarification_question: str | None = None
    reason_code: str | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> "RouterDecision":
        if self.intent == IntentType.GOVERNANCE_QUERY:
            if not self.tool_name:
                raise ValueError("GOVERNANCE_QUERY requires a non-empty tool_name")
        else:
            if self.tool_name is not None:
                raise ValueError(f"{self.intent.value} must have tool_name=None")
        if self.intent == IntentType.AMBIGUOUS and not self.clarification_needed:
            raise ValueError("AMBIGUOUS intent must set clarification_needed=True")
        return self


class MCPToolRegistry:
    """Loads discovered MCP tool schemas and validates tool names & arguments."""

    def __init__(self, tools_path: Path) -> None:
        raw_tools = json.loads(Path(tools_path).read_text(encoding="utf-8"))
        self.tools: dict[str, dict[str, Any]] = {t["name"]: t for t in raw_tools}
        # All 12 discovered CoComply MCP tools are verified read-only
        self.allowlist: set[str] = set(self.tools.keys())

    def is_allowed(self, tool_name: str) -> bool:
        return tool_name in self.allowlist

    def validate_call(self, tool_name: str, arguments: dict[str, Any]) -> None:
        if tool_name not in self.tools:
            raise ValueError(f"Unknown MCP tool: {tool_name}")
        if not self.is_allowed(tool_name):
            raise PermissionError(f"Tool {tool_name} is not in the read-only allowlist")
        schema = self.tools[tool_name].get("inputSchema", {})
        jsonschema.validate(instance=arguments, schema=schema)
