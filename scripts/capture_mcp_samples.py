"""Capture real read-only MCP schemas and sanitized sample responses for dataset & guardrail design."""

import asyncio
import json
import os
from pathlib import Path

import httpx2
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientMetadata

from inspect_mcp import FileTokenStorage, REDIRECT_URI

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
MCP_URL = os.environ["COCOMPLY_MCP_URL"]
TOKEN_FILE = ROOT / ".mcp_tokens.json"


async def call_and_extract(session: ClientSession, name: str, args: dict) -> dict:
    res = await session.call_tool(name, args)
    texts = [c.text for c in res.content if getattr(c, "type", None) == "text"]
    raw = "\n".join(texts)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = raw
    return {"tool": name, "arguments": args, "is_error": res.is_error, "response": parsed}


async def main() -> None:
    storage = FileTokenStorage(TOKEN_FILE)
    client_metadata = OAuthClientMetadata(
        client_name="cocomply-governance-assistant",
        redirect_uris=[REDIRECT_URI],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        scope="cocomply.read",
    )
    oauth = OAuthClientProvider(
        server_url=MCP_URL,
        client_metadata=client_metadata,
        storage=storage,
    )

    samples: dict = {}
    async with httpx2.AsyncClient(auth=oauth, timeout=30.0) as http_client:
        async with streamable_http_client(MCP_URL, http_client=http_client) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                whoami = await call_and_extract(session, "cocomply_whoami", {})
                samples["whoami"] = whoami
                print("whoami:", json.dumps(whoami["response"], indent=2)[:800])

                # Extract first org identifier if available (fallback to CCB-PROD)
                org_val = "CCB-PROD"
                resp = whoami["response"]
                if isinstance(resp, dict):
                    orgs = resp.get("organizations") or resp.get("orgs") or []
                    if orgs and isinstance(orgs, list):
                        first = orgs[0]
                        org_val = first.get("org") or first.get("slug") or first.get("id") or first.get("name") or org_val

                if org_val:
                    print(f"\nUsing org={org_val!r}")
                    samples["schema_all"] = await call_and_extract(session, "cocomply_schema", {"org": org_val})
                    samples["schema_assets"] = await call_and_extract(
                        session, "cocomply_schema", {"org": org_val, "entity": "assets"}
                    )
                    samples["query_assets_sample"] = await call_and_extract(
                        session, "cocomply_query", {"org": org_val, "cql": "assets"}
                    )
                    samples["settings"] = await call_and_extract(session, "cocomply_settings", {"org": org_val})
                    samples["browse_files"] = await call_and_extract(session, "cocomply_browse_files", {"org": org_val})
                    samples["audit_logs"] = await call_and_extract(session, "cocomply_audit_logs", {"org": org_val})

    out_path = ROOT / "data" / "mcp_samples.json"
    out_path.write_text(json.dumps(samples, indent=2, ensure_ascii=False))
    print(f"\nSaved MCP samples -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
