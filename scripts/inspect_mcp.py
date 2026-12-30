"""Inspect the CoComply MCP server using OAuth 2.1 PKCE, list tools, and capture sample responses."""

import asyncio
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx2
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider
from mcp.client.auth.oauth2 import TokenStorage
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MCP_URL = os.environ["COCOMPLY_MCP_URL"]
TOKEN_FILE = ROOT / ".mcp_tokens.json"
CALLBACK_PORT = 8765
REDIRECT_URI = f"http://127.0.0.1:{CALLBACK_PORT}/callback"


class FileTokenStorage(TokenStorage):
    """Persists OAuth tokens and client registration locally in a gitignored JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {}

    def _write(self, data: dict) -> None:
        self.path.write_text(json.dumps(data, indent=2))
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


async def run_oauth_and_inspect() -> None:
    """Authenticate via OAuth 2.1 PKCE (opening browser if needed) and inspect MCP tools."""
    storage = FileTokenStorage(TOKEN_FILE)
    auth_result_holder: dict[str, AuthorizationCodeResult] = {}
    auth_event = threading.Event()

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.end_headers()
                return
            qs = parse_qs(parsed.query)
            code = qs.get("code", [""])[0]
            state = qs.get("state", [None])[0]
            iss = qs.get("iss", [None])[0]
            auth_result_holder["result"] = AuthorizationCodeResult(code=code, state=state, iss=iss)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<html><body><h2>CoComply MCP Login Complete</h2>"
                b"<p>You can close this tab and return to your terminal.</p></body></html>"
            )
            auth_event.set()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", CALLBACK_PORT), CallbackHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    async def redirect_handler(auth_url: str) -> None:
        from urllib.parse import urlencode, urlunparse
        parsed = urlparse(auth_url)
        qs = parse_qs(parsed.query, keep_blank_values=True)
        qs.pop("redirect_uri", None)
        clean_url = urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))
        print(f"\nOpening browser for CoComply MCP login:\n  {clean_url}\n", flush=True)
        webbrowser.open(clean_url)

    async def callback_handler() -> AuthorizationCodeResult:
        while not auth_event.is_set():
            await asyncio.sleep(0.2)
        return auth_result_holder["result"]

    client_metadata = OAuthClientMetadata(
        client_name="cocomply-governance-assistant",
        redirect_uris=[REDIRECT_URI],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        scope="cocomply.read",
    )

    oauth_provider = OAuthClientProvider(
        server_url=MCP_URL,
        client_metadata=client_metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )

    try:
        async with httpx2.AsyncClient(auth=oauth_provider, timeout=30.0) as http_client:
            async with streamable_http_client(MCP_URL, http_client=http_client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools_resp = await session.list_tools()
                    tools = [
                        {
                            "name": t.name,
                            "description": t.description,
                            "inputSchema": t.input_schema,
                        }
                        for t in tools_resp.tools
                    ]
                    out_path = ROOT / "data" / "mcp_tools.json"
                    out_path.write_text(json.dumps(tools, indent=2))
                    print(f"\nDiscovered {len(tools)} MCP tools -> {out_path}")
                    for t in tools:
                        print(f"  - {t['name']}: {(t['description'] or '').splitlines()[0]}")
    finally:
        server.shutdown()


if __name__ == "__main__":
    asyncio.run(run_oauth_and_inspect())
