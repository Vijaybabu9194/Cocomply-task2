"""End-to-end CoComply Governance Assistant orchestrator."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from src.assistant.compactor import (
    compact_mcp_response,
    format_mcp_metadata_header,
    redact_sensitive_text,
)
from src.assistant.prompts import (
    ROUTER_SYSTEM_PROMPT,
    SYNTH_DOCS_BASE_PROMPT,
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
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    mcp_raw_preview: str | None = None
    guardrail_blocked: bool = False
    error_code: str | None = None
    latency_ms: float = 0.0


def _format_structured_output(text: str) -> str:
    """Break inline markdown headings/bullets onto clean lines so responses are readable."""
    cleaned = text.strip()
    # Put inline '## Heading' or ' - item' onto separate lines
    cleaned = re.sub(r"\s+(#{1,3}\s+)", r"\n\n\1", cleaned)
    cleaned = re.sub(r"\s+-\s+(?=[A-Z0-9*`])", "\n- ", cleaned)
    cleaned = re.sub(r"\s+(\d+\.\s+\*\*)", r"\n\1", cleaned)
    cleaned = re.sub(r"\s*(Source:\s*https?://)", r"\n\n\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # Deduplicate repeated bullet/numbered lines if the model looped
    deduped: list[str] = []
    seen: set[str] = set()
    for ln in cleaned.splitlines():
        key = ln.strip().lower()
        if key and key in seen and (key.startswith("-") or re.match(r"^\d+\.", key)):
            continue
        if key:
            seen.add(key)
        deduped.append(ln)
    return "\n".join(deduped).strip()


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
        loaded = self._mlx_executor.submit(
            load, model_id, adapter_path=resolved_adapter
        ).result()
        self.model, self.tokenizer = loaded[0], loaded[1]
        self.sampler = make_sampler(temp=0.0)
        self.logits_processors = make_logits_processors(repetition_penalty=1.2, repetition_context_size=120)
        self._lora_layers = [
            (mod, mod.scale)
            for _, mod in self.model.named_modules()
            if hasattr(mod, "scale") and hasattr(mod, "lora_a")
        ]
        self.retriever = HybridRetriever(self.root / "data" / "rag_index", local_files_only=True)
        self.registry = MCPToolRegistry(self.root / "data" / "mcp_tools.json")
        self.mcp_client = CoComplyMCPClient()

        orgs = offline_mcp_orgs if offline_mcp_orgs is not None else self.mcp_client.discover_session_orgs()
        self.guardrails = GuardrailEngine(registry=self.registry, allowed_orgs=orgs)
        self.log_path = self.root / "logs" / "traces.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _run_slm(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: int = 380,
        use_adapters: bool = True,
        use_rep_penalty: bool = True,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        def _invoke() -> str:
            if not use_adapters:
                for mod, _ in self._lora_layers:
                    mod.scale = 0.0
            try:
                return generate(
                    self.model,
                    self.tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=self.sampler,
                    logits_processors=self.logits_processors if use_rep_penalty else None,
                    verbose=False,
                ).strip()
            finally:
                if not use_adapters:
                    for mod, orig_scale in self._lora_layers:
                        mod.scale = orig_scale

        return self._mlx_executor.submit(_invoke).result()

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
        raw_router = self._run_slm(ROUTER_SYSTEM_PROMPT, query, max_tokens=220, use_rep_penalty=False)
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
            chunks: list[RetrievedChunk] = self.retriever.retrieve(query, top_k=3, max_page_expansion=2)
            if not chunks:
                resp = AssistantResponse(
                    query=query,
                    answer="The retrieved CoComply documentation does not contain relevant information to answer that question.",
                    intent=decision.intent.value,
                    doc_sources=[],
                    retrieved_chunk_ids=[],
                    latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                )
                self._log_trace(resp)
                return resp
            urls = list(dict.fromkeys(c.url for c in chunks))
            chunk_ids = [c.chunk_id for c in chunks]
            context_blocks = "\n\n---\n\n".join(
                f"Title: {c.title}\nURL: {c.url}\nContent: {c.text}"
                for c in chunks
            )
            synth_input = (
                f"Question: {query}\n\nContext:\n{context_blocks}\n\n"
                "Answer clearly based ONLY on the context above."
            )
            answer_text = self._run_slm(SYNTH_DOCS_BASE_PROMPT, synth_input, max_tokens=420, use_adapters=False)
            # Only append step titles if the SLM failed to produce a multi-step numbered list
            step_titles = re.findall(r"(?m)^(\d+\.\s+\*\*[^*]+\*\*)", context_blocks)
            has_numbered_list = ("1." in answer_text and "2." in answer_text)
            if step_titles and not has_numbered_list and "does not" not in answer_text.lower():
                unique_steps = list(dict.fromkeys(step_titles))
                missing_steps = [
                    s for s in unique_steps
                    if s.split(".", 1)[-1].replace("**", "").strip().lower() not in answer_text.lower()
                ]
                if missing_steps:
                    steps_block = "\n".join(missing_steps)
                    if "Source:" in answer_text:
                        idx = answer_text.rfind("Source:")
                        answer_text = f"{answer_text[:idx].strip()}\n\n**Remaining Key Steps:**\n{steps_block}\n\n{answer_text[idx:].strip()}"
                    else:
                        answer_text = f"{answer_text.strip()}\n\n**Remaining Key Steps:**\n{steps_block}"
            if urls and "http" not in answer_text and "does not" not in answer_text.lower():
                # Trim incomplete trailing sentence if generation hit max_tokens
                last_end = max(answer_text.rfind("."), answer_text.rfind("\n"))
                if last_end > len(answer_text) // 2:
                    answer_text = answer_text[: last_end + 1].strip()
                answer_text = f"{answer_text}\n\nSource: {urls[0]}"
            answer_text = _format_structured_output(answer_text)
            resp = AssistantResponse(
                query=query,
                answer=answer_text,
                intent=decision.intent.value,
                doc_sources=urls,
                retrieved_chunk_ids=chunk_ids,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            self._log_trace(resp)
            return resp

        # Branch B: Allowlisted MCP Tool + Schema-verified error retry + Compactor + Base Qwen Synthesizer
        tool_name = gate.validated_tool or ""
        tool_args = dict(gate.validated_arguments or {})
        mcp_res = self.mcp_client.call_tool(tool_name, tool_args)

        # Step 6: If cocomply_query reports an unknown field with a hint, verify against live schema before 1 retry
        if not mcp_res.ok and tool_name == "cocomply_query" and mcp_res.output_text:
            m_unk = re.search(r'Unknown field "([^"]+)" on (\w+)', mcp_res.output_text)
            m_hint = re.search(r'Did you mean "([^"]+)"\?', mcp_res.output_text)
            if m_unk and m_hint:
                bad_field, entity, suggested = m_unk.group(1), m_unk.group(2), m_hint.group(1)
                schema_res = self.mcp_client.call_tool("cocomply_schema", {"org": tool_args["org"], "entity": entity})
                if schema_res.ok and f"| {suggested} |" in schema_res.output_text:
                    tool_args["cql"] = re.sub(rf"\b{re.escape(bad_field)}\b", suggested, tool_args["cql"])
                    mcp_res = self.mcp_client.call_tool(tool_name, tool_args)

        if not mcp_res.ok:
            answer_text = (
                f"The live MCP query (`{tool_name}`) returned an error and no records could be retrieved:\n\n"
                f"{(mcp_res.output_text or mcp_res.error or 'Unknown MCP error').strip()}"
            )
        else:
            compacted_output = compact_mcp_response(mcp_res.output_text, max_rows=10)
            if compacted_output.startswith("Query succeeded"):
                answer_text = compacted_output.replace("Query succeeded", "No matching records were found", 1)
            elif compacted_output.startswith("{"):
                meta = json.loads(compacted_output)
                header = format_mcp_metadata_header(meta)
                synth_input = (
                    f"Question: {query}\n\nMCP Tool: {tool_name}\nOutput:\n{compacted_output}\n\n"
                    "Explain and list the key returned records clearly using ONLY the fields in Output."
                )
                slm_body = self._run_slm(
                    SYNTH_MCP_SYSTEM_PROMPT,
                    synth_input,
                    max_tokens=450,
                    use_adapters=False,
                    use_rep_penalty=False,
                )
                if len(slm_body) > 100 and slm_body[-1] not in ".!?\n`|":
                    last_nl = slm_body.rfind("\n")
                    if last_nl > len(slm_body) // 2:
                        slm_body = slm_body[:last_nl].strip()
                # Strip any model-emitted count/pagination header lines so Python's deterministic header is authoritative
                filtered_lines: list[str] = []
                in_leading_header = True
                for ln in slm_body.splitlines():
                    low = ln.strip().lower()
                    if in_leading_header and (
                        not low
                        or low.startswith(("organization:", "total matches", "pagination", "- page", "page:", "returned rows", "showing rows", "records:"))
                    ):
                        continue
                    in_leading_header = False
                    filtered_lines.append(ln)
                body_clean = "\n".join(filtered_lines).strip()
                recs = meta.get("records") or []
                if recs and not any(
                    str(recs[0].get(k, "")) in body_clean
                    for k in ("asset_key", "policy_id", "control_id", "todo_id", "name", "description", "field", "entity")
                    if recs[0].get(k)
                ):
                    lines = [f"\n\nReturned sample ({len(recs)} of {meta.get('total_matches', len(recs))} matches):"]
                    for idx, rec in enumerate(recs[:5], 1):
                        summary_kv = ", ".join(f"{k}: {v}" for k, v in rec.items() if v not in ("", None))
                        lines.append(f"{idx}. {summary_kv}")
                    body_clean = (body_clean + "\n" + "\n".join(lines)).strip()
                answer_text = f"{header}\n\nRecords:\n{body_clean}" if header else body_clean
            else:
                synth_input = (
                    f"Question: {query}\n\nMCP Tool: {tool_name}\nOutput:\n{compacted_output}\n\n"
                    "Summarize the returned information clearly using ONLY the Output above."
                )
                answer_text = self._run_slm(
                    SYNTH_MCP_SYSTEM_PROMPT,
                    synth_input,
                    max_tokens=450,
                    use_adapters=False,
                    use_rep_penalty=False,
                )

        resp = AssistantResponse(
            query=query,
            answer=_format_structured_output(answer_text),
            intent=decision.intent.value,
            tool_name=tool_name,
            tool_arguments=tool_args,
            mcp_raw_preview=redact_sensitive_text(mcp_res.output_text[:500]),
            error_code=None if mcp_res.ok else "MCP_EXECUTION_ERROR",
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        self._log_trace(resp)
        return resp
