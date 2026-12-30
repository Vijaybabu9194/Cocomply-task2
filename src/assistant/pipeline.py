"""End-to-end CoComply Governance Assistant orchestrator."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from src.assistant.compactor import compact_mcp_response, redact_sensitive_text
from src.assistant.prompts import (
    ROUTER_SYSTEM_PROMPT,
    SYNTH_DOCS_SYSTEM_PROMPT,
    SYNTH_MCP_SYSTEM_PROMPT,
)
from src.mcp.client import CoComplyMCPClient
from src.rag.retriever import HybridRetriever, RetrievedChunk
from src.security.guardrails import GuardrailEngine
from src.security.schemas import IntentType, MCPToolRegistry

DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


@dataclass
class AssistantResponse:
    query: str
    answer: str
    intent: str
    reason_code: str | None = None
    tool_name: str | None = None
    tool_arguments: dict[str, Any] | None = None
    doc_sources: list[str] = field(default_factory=list)
    mcp_raw_preview: str | None = None
    guardrail_blocked: bool = False
    error_code: str | None = None
    latency_ms: float = 0.0


class GovernanceAssistant:
    """Local fine-tuned SLM + offline Hybrid RAG + allowlisted MCP client."""

    def __init__(
        self,
        root: Path | None = None,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_path: str | None = "adapters",
        offline_mcp_orgs: list[str] | None = None,
    ) -> None:
        self.root = Path(root) if root else Path(__file__).resolve().parent.parent.parent
        resolved_adapter = str(self.root / adapter_path) if adapter_path and (self.root / adapter_path).exists() else None

        # Pin MLX load & generate to one dedicated thread so Streamlit worker reruns never hit missing-stream errors
        self._mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-worker")
        self.model, self.tokenizer = self._mlx_executor.submit(
            load, model_id, adapter_path=resolved_adapter
        ).result()
        self.sampler = make_sampler(temp=0.0)
        self.logits_processors = make_logits_processors(repetition_penalty=1.15)
        self.retriever = HybridRetriever(self.root / "data" / "rag_index", local_files_only=True)
        self.registry = MCPToolRegistry(self.root / "data" / "mcp_tools.json")
        self.mcp_client = CoComplyMCPClient()

        orgs = offline_mcp_orgs if offline_mcp_orgs is not None else self.mcp_client.discover_session_orgs()
        self.guardrails = GuardrailEngine(registry=self.registry, allowed_orgs=orgs)
        self.log_path = self.root / "logs" / "traces.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _run_slm(self, system_prompt: str, user_content: str, max_tokens: int = 380) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self._mlx_executor.submit(
            generate,
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=self.sampler,
            logits_processors=self.logits_processors,
            verbose=False,
        ).result().strip()

    def _log_trace(self, resp: AssistantResponse) -> None:
        # Never log credentials or tokens; only sanitized execution metadata
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(resp), ensure_ascii=False) + "\n")

    def answer(self, query: str) -> AssistantResponse:
        t0 = time.perf_counter()
        normalized = query.strip().lower().rstrip("!.?")
        if normalized in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "help", "what can you do"}:
            resp = AssistantResponse(
                query=query,
                answer=(
                    "Hello! I am the CoComply Governance Assistant (read-only). I can:\n"
                    "- Answer CoComply product & workflow questions from documentation (with source links)\n"
                    "- Look up live governance data (assets, policies, controls, audit logs, files, settings) via MCP\n"
                    "- Clarify ambiguous requests and decline write/delete or out-of-scope requests."
                ),
                intent="GREETING",
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            self._log_trace(resp)
            return resp

        # Call 1: SLM Router
        raw_router = self._run_slm(ROUTER_SYSTEM_PROMPT, query, max_tokens=220)
        gate = self.guardrails.evaluate_router_output(raw_router, user_query=query)

        if not gate.allowed or gate.decision is None:
            resp = AssistantResponse(
                query=query,
                answer=gate.short_circuit_response or "Request declined.",
                intent=gate.decision.intent.value if gate.decision else "INVALID",
                reason_code=gate.decision.reason_code if gate.decision else gate.error_code,
                guardrail_blocked=True,
                error_code=gate.error_code,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            self._log_trace(resp)
            return resp

        decision = gate.decision

        # Branch A: Offline Hybrid RAG + Call 2 (Docs Synthesizer)
        if decision.intent == IntentType.DOCS_QA:
            chunks: list[RetrievedChunk] = self.retriever.retrieve(query, top_k=2)
            urls = list(dict.fromkeys(c.url for c in chunks))
            context_blocks = "\n\n---\n\n".join(
                f"Title: {c.title}\nURL: {c.url}\nContent: {c.text[:1200]}" for c in chunks
            )
            synth_input = f"Question: {query}\n\nContext:\n{context_blocks}"
            answer_text = self._run_slm(SYNTH_DOCS_SYSTEM_PROMPT, synth_input, max_tokens=420)
            if urls and "http" not in answer_text and "does not" not in answer_text.lower():
                answer_text = f"{answer_text}\n\nSource: {urls[0]}"
            resp = AssistantResponse(
                query=query,
                answer=answer_text,
                intent=decision.intent.value,
                doc_sources=urls,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            self._log_trace(resp)
            return resp

        # Branch B: Allowlisted MCP Tool + Call 2 (MCP Synthesizer)
        tool_name = gate.validated_tool or ""
        tool_args = gate.validated_arguments or {}
        mcp_res = self.mcp_client.call_tool(tool_name, tool_args)
        compacted_output = compact_mcp_response(mcp_res.output_text, max_rows=10)
        if mcp_res.ok and compacted_output.startswith("Query succeeded"):
            answer_text = compacted_output.replace("Query succeeded", "No matching records were found", 1)
        else:
            synth_input = (
                f"Question: {query}\n\nMCP Tool: {tool_name}\nOutput:\n{compacted_output}\n\n"
                "Include the total match count, pagination if present, and list the key returned records."
            )
            answer_text = self._run_slm(SYNTH_MCP_SYSTEM_PROMPT, synth_input, max_tokens=450)
            # If the compacted output has structured records and the SLM omitted them, append the grounded rows
            if mcp_res.ok and compacted_output.startswith("{"):
                try:
                    meta = json.loads(compacted_output)
                    recs = meta.get("records") or []
                    if recs and not any(
                        str(recs[0].get(k, "")) in answer_text
                        for k in ("asset_key", "policy_id", "control_id", "todo_id", "name", "description")
                        if recs[0].get(k)
                    ):
                        lines = [f"\n\nReturned sample ({len(recs)} of {meta.get('total_matches', len(recs))} matches):"]
                        for idx, rec in enumerate(recs[:5], 1):
                            summary_kv = ", ".join(f"{k}: {v}" for k, v in rec.items() if v not in ("", None))
                            lines.append(f"{idx}. {summary_kv}")
                        answer_text = answer_text + "\n".join(lines)
                except Exception:
                    pass

        resp = AssistantResponse(
            query=query,
            answer=answer_text,
            intent=decision.intent.value,
            tool_name=tool_name,
            tool_arguments=tool_args,
            mcp_raw_preview=redact_sensitive_text(mcp_res.output_text[:500]),
            error_code=None if mcp_res.ok else "MCP_EXECUTION_ERROR",
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        self._log_trace(resp)
        return resp
