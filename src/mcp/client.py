"""Official MCP Python SDK client for CoComply with OAuth 2.1 token refresh and session org discovery."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider
from mcp.client.auth.oauth2 import TokenStorage
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken

CALLBACK_PORT = 8765
REDIRECT_URI = f"http://127.0.0.1:{CALLBACK_PORT}/callback"


class SecureFileTokenStorage(TokenStorage):
    """Stores OAuth tokens in a 0600-protected JSON file; never logs token values."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _read(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {}

    def _write(self, data: dict) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.chmod(self.path, 0o600)

    async def get_tokens(self) -> OAuthToken | None:
        raw = self._read().get("tokens")
        return OAuthToken.model_validate(raw) if raw else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        data = self._read()
        data["tokens"] = tokens.model_dump(mode="json")
        self._write(data)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        raw = self._read().get("client_info")
        return OAuthClientInformationFull.model_validate(raw) if raw else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        data = self._read()
        data["client_info"] = client_info.model_dump(mode="json")
        self._write(data)


@dataclass
class MCPCallResult:
    ok: bool
    tool_name: str
    arguments: dict[str, Any]
    output_text: str
    latency_ms: float
    error: str | None = None


class CoComplyMCPClient:
    """Read-only MCP client wrapper using cached OAuth credentials."""

    def __init__(
        self,
        mcp_url: str | None = None,
        token_file: Path | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        root = Path(__file__).resolve().parent.parent.parent
        load_dotenv(root / ".env")
        self.mcp_url = mcp_url or os.environ["COCOMPLY_MCP_URL"]
        self.token_file = token_file or (root / ".mcp_tokens.json")
        self.timeout_seconds = timeout_seconds

    def _build_oauth(self) -> OAuthClientProvider:
        storage = SecureFileTokenStorage(self.token_file)
        metadata = OAuthClientMetadata(
            client_name="cocomply-governance-assistant",
            redirect_uris=[REDIRECT_URI],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            scope="cocomply.read",
        )
        return OAuthClientProvider(
            server_url=self.mcp_url,
            client_metadata=metadata,
            storage=storage,
        )

    async def _call_tool_async(self, tool_name: str, arguments: dict[str, Any]) -> MCPCallResult:
        t0 = time.perf_counter()
        last_err = ""
        for attempt in range(2):
            oauth = self._build_oauth()
            try:
                async with httpx2.AsyncClient(auth=oauth, timeout=self.timeout_seconds) as http_client:
                    async with streamable_http_client(self.mcp_url, http_client=http_client) as (read, write):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            res = await session.call_tool(tool_name, arguments)
                            texts = [c.text for c in res.content if getattr(c, "type", None) == "text"]
                            output = "\n".join(texts).strip()
                            latency = round((time.perf_counter() - t0) * 1000, 1)
                            if res.is_error:
                                return MCPCallResult(
                                    ok=False,
                                    tool_name=tool_name,
                                    arguments=arguments,
                                    output_text=output,
                                    latency_ms=latency,
                                    error=output or "MCP tool returned an error.",
                                )
                            return MCPCallResult(
                                ok=True,
                                tool_name=tool_name,
                                arguments=arguments,
                                output_text=output,
                                latency_ms=latency,
                            )
            except BaseException as exc:
                inner = exc.exceptions[0] if isinstance(exc, BaseExceptionGroup) and exc.exceptions else exc
                last_err = f"{type(inner).__name__}: {inner}"
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
        latency = round((time.perf_counter() - t0) * 1000, 1)
        return MCPCallResult(
            ok=False,
            tool_name=tool_name,
            arguments=arguments,
            output_text=f"Error: {last_err}",
            latency_ms=latency,
            error=last_err,
        )

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> MCPCallResult:
        """Synchronous wrapper to execute an MCP tool call."""
        return asyncio.run(self._call_tool_async(tool_name, arguments))

    def discover_session_orgs(self) -> list[str]:
        """Query cocomply_whoami to establish the authenticated session's allowed org codes."""
        res = self.call_tool("cocomply_whoami", {})
        if not res.ok:
            return []
        # Parse markdown table rows like: | CoCo Bank Prod | CCB-PROD |
        orgs: list[str] = []
        for line in res.output_text.splitlines():
            m = re.match(r"^\|\s*[^|]+\|\s*([A-Z0-9][A-Z0-9_-]+)\s*\|$", line.strip())
            if m:
                orgs.append(m.group(1))
        return orgs
