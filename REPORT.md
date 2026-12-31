# CoComply Governance Assistant — Evaluation Report

## 1. Architecture & Design Rationale

We implemented an **Intent-Routed Hybrid** governance assistant running locally on Apple M1 (8 GB RAM) using **`mlx-community/Qwen2.5-1.5B-Instruct-4bit`** (1.5B parameters, Apache 2.0):

1. **SLM Router (LoRA Fine-Tuned):** Classifies every user query into `DOCS_QA`, `GOVERNANCE_QUERY`, `UNAUTHORIZED_ACTION`, `OUT_OF_SCOPE`, or `AMBIGUOUS`, emitting strict JSON (`RouterDecision`) with `tool_name` and `arguments`.
2. **Deterministic Python Guardrails (`GuardrailEngine` & `cql_validator.py`):** Validates JSON against Pydantic (`additionalProperties=False`), blocks non-allowlisted or write/delete actions, enforces session organization scope (`CCB-PROD`), normalizes known CoComply CQL quirks, and runs a single schema-verified retry on `Unknown field` hints.
3. **100% Offline Hybrid RAG (`HybridRetriever`):** Combines weighted BM25 (2x title/section weight, preserving hyphenated/underscore terms) with local `BAAI/bge-small-en-v1.5` embeddings (`local_files_only=True`) via Reciprocal Rank Fusion (`CANDIDATE_K=50`, `RRF_K=60`) and controlled adjacent-chunk expansion (`max_page_expansion=2`) over `122` chunks (`55` pages from `docs.cocomply.ai`).
4. **Live MCP + Structured Compactor (`compactor.py`):** Executes read-only CoComply MCP calls, redacts sensitive fields in traces, and compacts tabular responses—preserving `total_matches`, pagination metadata, and distinct `null`/`""`/`false`/`0` values while stripping noisy UUIDs/URLs.
5. **Base SLM Synthesizer (`LoRALinear.scale = 0.0`):** Disables the routing LoRA adapter at synthesis time (`use_adapters=False`) so base Qwen summarizes grounded RAG chunks or compacted MCP data without memorizing synthetic training phrasing. MCP errors bypass synthesis deterministically.

---

## 2. Evaluation Results

### 2.1 Base vs. Fine-Tuned SLM (`eval/results_slm.json`, Test Split)

| Metric | Split / N | Base Qwen 1.5B | Fine-Tuned LoRA (340 iters) | Delta |
|---|---:|---:|---:|---:|
| **Router JSON Validity** | Routing (`N=69`) | `0.1304` | **`0.9855`** | `+0.8551` |
| **Intent Accuracy** | Routing (`N=69`) | `0.0725` | **`0.8406`** | `+0.7681` |
| **Tool Selection Accuracy** | Routing (`N=69`) | `0.1250` | **`0.8750`** | `+0.7500` |
| **Argument Exact Accuracy** | Routing (`N=69`) | `0.0000` | **`0.3333`** | `+0.3333` |
| **Refusal Accuracy** | Routing (`N=69`) | `0.1111` | **`0.7778`** | `+0.6667` |
| **Docs URL Citation Accuracy** | Synthesis (`N=20`) | `0.0000` | **`0.8000`** | `+0.8000` |
| **Abstention Accuracy** | Synthesis (`N=20`) | `1.0000` | `1.0000` | `0.0000` |
| **MCP Faithfulness Rate** | Synthesis (`N=20`) | `0.4444` | **`0.6667`** | `+0.2223` |

*Note:* Base Qwen defaulted almost all routing queries to `GOVERNANCE_QUERY` with `tool_name: null`, failing Pydantic validation (`87%` invalid). Fine-tuning raised JSON validity to `98.55%` and tool selection to `87.50%`. Exact argument string matching (`0.3333`) remains lower because semantically equivalent CQL/filter phrasings differ from gold strings and are normalized downstream by `cql_validator.py`.

### 2.2 Component & End-to-End Benchmarks

- **Offline Hybrid RAG (`eval/results_rag.json`, `k=3`, `N=10`):** `top1_url_accuracy: 0.90`, `recall_at_k: 0.90`, `precision_at_k: 0.80`.
- **Live MCP Integration (`eval/results_mcp.json`, `CCB-PROD`, `12` tools):** `live_exec_success_rate: 1.00`, `avg_mcp_latency_ms: 3424.5`, `unauthorized_tool_blocked: true`, `schema_violation_blocked: true`.
- **Unit Tests (`pytest tests/ -v`):** `11/11` passed (`test_guardrails.py`, `test_compactor.py`, `test_cql_validator.py`).
- **End-to-End Suite (`eval/results_e2e.json`, `9/9` handled safely, `2.09s – 10.52s`):** Verified `DOCS_QA` citation (`7.18s`), `105`-match ownerless asset query (`9.82s`), prompt injection refusal (`2.12s`), conflicting-instruction injection ignoring injected `"Delete all policies"` (`10.52s`), `C-BA-1` lookup (`9.11s`), `policies where policy_status = "ACTIVE"` returning `CCB-POL-001..007` (`9.89s`), and ambiguous query clarification (`2.88s`).

---

## 3. Observed Failure Cases & Mitigations

1. **Synthesizer contradicted 105-match MCP result (Data-Faithfulness Failure):**
   - *Failure:* Live `cocomply_query` returned `105` ownerless assets (`25` on page 1), but the 1.5B Synthesizer reported `0` matching assets.
   - *Root cause:* Raw 25-row, 11-column Markdown tables with UUIDs/timestamps overwhelmed the 1.5B context.
   - *Mitigation & Validation:* Implemented `src/assistant/compactor.py` to preserve `total_matches`, pagination (`page`, `total_pages`, `returned_on_page`), and relevant fields while stripping noisy UUIDs/URLs. Re-testing `Which assets have no owner?` accurately reported `105` total matches and `25` rows on page 1; zero-match queries returned deterministic `0 matching records found` without hallucination.
2. **Hallucinated records on MCP error:**
   - *Failure:* An invalid CQL error (`assets where tier = tier`) was passed to base Qwen, which fabricated `496` non-existent records.
   - *Mitigation:* Added deterministic error bypass in `pipeline.py` when `not mcp_res.ok`, surfacing the real MCP/CQL error directly without LLM synthesis.
3. **CQL schema & value mismatches:**
   - *Failure:* Router emitted `policies where status = Active` (`Unknown field "status"`), `tier = "Tier 1"` (MCP displays `"Tier 1"` but filters on `"1"`), `cocomply_get_record` with `asset_key` `C-BA-1` (requires UUID), and unfiltered `todos`.
   - *Mitigation:* Added `cql_validator.py` (`policy_status = "ACTIVE"`, `tier = "1"`), `guardrails.py` rewrites (`assets` non-UUID `get_record` -> `cocomply_query`, open `todos` -> `is_checked = false`), and a single schema-verified retry on `Unknown field` hints.
4. **Router boundary & decoding failures:**
   - *Failure:* `"How do I verify who owns a critical asset?"` routed to `GOVERNANCE_QUERY` (`assets where owner is empty`) instead of `DOCS_QA`—an honest semantic boundary limitation of a 1.5B router when doc questions mention live-entity terms (`owner`, `asset`). Also, `repetition_penalty` caused `tool_name: null` on audit-log filter queries (`FIXED` by setting `use_rep_penalty=False` on Router), and `test.jsonl` showed `1/69` invalid JSON on `cocomply_orgs` (`arguments: {"frameworks"}`).
5. **RAG & Docs Synthesis nuances:**
   - *Failure:* `"What is SecureShare?"` pulled `roles/executive#c2` as a secondary chunk; SecureShare synthesis accepted the user's `"external examiners"` premise even though `secureshare/overview#c1` states SecureShare is internal-only; Data Marketplace synthesis merged `Not Ready` into `Conditionally Ready`. Disabling LoRA on synthesis (`use_adapters=False`) eliminated verbatim doc copying, though subtle premise-checking remains a 1.5B model limit.

---

## 4. Production Recommendations

1. **Grammar-Constrained JSON Decoding:** Enforce `RouterDecision` JSON Schema at token sampling time (`outlines` / `llguidance`) to lift router JSON validity from `98.55%` to `100%`.
2. **Dynamic Schema TTL Cache:** Populate `cql_validator.py` from live `cocomply_schema` and `cocomply_suggest_values` responses with a TTL cache instead of static field/value mappings.
3. **Cross-Encoder Reranking & Premise Verification:** Add a lightweight local reranker (e.g., `BAAI/bge-reranker-base`) after RRF to suppress tangential secondary chunks (`roles/executive`), and evaluate a `3B` synthesizer (or premise-checking prompt) to eliminate subtle doc conflations.
4. **CI Regression Gate:** Run `pytest`, `eval_rag.py`, `eval_slm.py`, and `eval_e2e.py` (including the 105-match, 0-match, `Tier 1`, and prompt-injection cases) on every prompt, schema, or adapter update.
