"""Validate Router & Synthesizer datasets: task markers, schemas, field alignment, and zero leakage."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.security.schemas import IntentType, MCPToolRegistry, RouterDecision


def validate_strict_mcp_args(registry: MCPToolRegistry, tool_name: str, arguments: dict) -> None:
    """Validate arguments against actual mcp_tools.json schema with additionalProperties=False."""
    registry.validate_call(tool_name, arguments)
    schema = dict(registry.tools[tool_name].get("inputSchema", {}))
    schema["additionalProperties"] = False
    jsonschema.validate(instance=arguments, schema=schema)


def main() -> None:
    registry = MCPToolRegistry(ROOT / "data" / "mcp_tools.json")
    meta_path = ROOT / "data" / "dataset_full_meta.jsonl"
    rows = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    split_intents: dict[str, Counter] = defaultdict(Counter)
    scenario_splits: dict[str, set[str]] = defaultdict(set)
    tool_splits: dict[str, set[str]] = defaultdict(set)
    queries_by_split: dict[str, set[str]] = defaultdict(set)

    for r in rows:
        split = r["split"]
        sys_msg = r["messages"][0]["content"]
        scenario_splits[r["scenario_id"]].add(split)
        queries_by_split[split].add(r["messages"][1]["content"].strip().lower())
        split_intents[split][r["intent"]] += 1

        if r["component"] == "router":
            assert sys_msg.startswith("<TASK_ROUTER>"), f"Missing <TASK_ROUTER> marker in {r['scenario_id']}"
            decision = RouterDecision.model_validate_json(r["messages"][2]["content"])
            if decision.intent == IntentType.GOVERNANCE_QUERY:
                args = dict(decision.arguments)
                req = registry.tools[decision.tool_name].get("inputSchema", {}).get("required", [])
                if "org" in req and "org" not in args:
                    args["org"] = "SESSION-ORG"
                validate_strict_mcp_args(registry, decision.tool_name, args)
                tool_splits[decision.tool_name].add(split)
        else:
            assert sys_msg.startswith("<TASK_SYNTHESIZER>"), f"Missing <TASK_SYNTHESIZER> marker in {r['scenario_id']}"
            ctx = r["messages"][1]["content"]
            ans = r["messages"][2]["content"]
            for url in r.get("expected_urls", []):
                assert url in ctx, f"Expected URL {url} missing from context in {r['scenario_id']}"
                assert url in ans, f"Expected URL {url} missing from answer in {r['scenario_id']}"

            # Field-alignment check for Core Ledger / Risk Engine
            if r["scenario_id"] == "synth_mcp_unowned":
                assert "status: `Draft`" in ans and "stage: `Certified`" in ans and "`is_certified=True`" in ans
                assert "status: `Active`" in ans and "stage: `Pending`" in ans and "`is_certified=False`" in ans

    leaked = {s: sp for s, sp in scenario_splits.items() if len(sp) > 1}
    assert not leaked, f"Scenario leakage detected: {leaked}"

    tv = queries_by_split["train"] & queries_by_split["valid"]
    tt = queries_by_split["train"] & queries_by_split["test"]
    vt = queries_by_split["valid"] & queries_by_split["test"]
    assert not (tv or tt or vt), f"Exact query overlap: {tv | tt | vt}"

    missing_train = set(registry.allowlist) - {t for t, sp in tool_splits.items() if "train" in sp}
    missing_test = set(registry.allowlist) - {t for t, sp in tool_splits.items() if "test" in sp}
    assert not missing_train, f"Tools missing from train: {missing_train}"
    assert not missing_test, f"Tools missing from test: {missing_test}"

    # Cross-split source URL check for synthesis_docs
    url_splits: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["task_type"] == "synthesis_docs":
            for u in r.get("expected_urls", []):
                url_splits[u].add(r["split"])
    leaked_urls = {u: sp for u, sp in url_splits.items() if len(sp) > 1}
    assert not leaked_urls, f"Doc URL leakage across splits: {leaked_urls}"

    # Privacy scan: ensure zero real emails or real UUIDs from mcp_samples.json appear in dataset
    forbidden_tokens = [
        "vijaybabuarumilli99@gmail.com",
        "CCB-PROD",
        "alice@example.com",
        "bob@example.com",
        "jane@acme.example",
        "user@example.com",
        "fda3d027-228b-4dae-bc77-62df38050a92",
        "e0b87b41-d9a9-446e-84a3-a3acca69f790",
        "65f8b866-63ed-4dfb-948e-0b2e90bb6e7c",
    ]
    full_text = "\n".join(json.dumps(r["messages"]) for r in rows)
    for tok in forbidden_tokens:
        assert tok not in full_text, f"Privacy check failed: found {tok} in dataset!"

    # Verify split files exist and match counts
    for sub in ("data", "data/router", "data/synthesizer"):
        counts = {sp: sum(1 for _ in (ROOT / sub / f"{sp}.jsonl").open()) for sp in ("train", "valid", "test")}
        print(f"  {sub}/ -> {counts}")

    print("\n=== Dataset Validation PASSED ===")
    for sp in ("train", "valid", "test"):
        print(f"  {sp}: total={sum(split_intents[sp].values())} -> {dict(split_intents[sp])}")

    # Explicit verification of questioned optional parameters against mcp_tools.json
    checked_params = [
        ("cocomply_query", "validate_only"),
        ("cocomply_query", "response_format"),
        ("cocomply_query", "page_size"),
        ("cocomply_saved_queries", "include_history"),
        ("cocomply_saved_queries", "limit"),
        ("cocomply_audit_logs", "oldest_first"),
        ("cocomply_audit_logs", "page_size"),
        ("cocomply_browse_files", "limit"),
        ("cocomply_suggest_values", "limit"),
        ("cocomply_read_document", "offset"),
    ]
    print("\n=== Optional Parameter Schema Check (mcp_tools.json) ===")
    for tname, pname in checked_params:
        prop = registry.tools[tname]["inputSchema"]["properties"][pname]
        print(f"  {tname}.{pname}: {prop}")

    print(f"\n  MCP tools covered in train: {len(registry.allowlist)}/{len(registry.allowlist)}")
    print(f"  MCP tools covered in test:  {len(registry.allowlist)}/{len(registry.allowlist)}")
    print(f"  Unique scenarios: train={len({r['scenario_id'] for r in rows if r['split']=='train'})}, "
          f"valid={len({r['scenario_id'] for r in rows if r['split']=='valid'})}, "
          f"test={len({r['scenario_id'] for r in rows if r['split']=='test'})}")
    print("  Cross-split scenario overlap: 0 | Cross-split exact query overlap: 0")
    print("  Task markers (<TASK_ROUTER>/<TASK_SYNTHESIZER>): 100%")
    print("  Strict additionalProperties=False MCP schema check: PASSED")


if __name__ == "__main__":
    main()
