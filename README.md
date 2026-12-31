# CoComply Governance Assistant

A local-first, read-only Governance Assistant for CoComply built on an **Intent-Routed Hybrid** architecture (`Qwen2.5-1.5B-Instruct-4bit` via MLX on Apple Silicon), combining:
- **LoRA Fine-Tuned SLM Router** for strict JSON intent classification, MCP tool selection, and refusal handling.
- **Deterministic Python Guardrails & CQL Validator** enforcing read-only tool allowlisting, JSON schema validation, session org scoping, and CoComply CQL normalization.
- **100% Offline Hybrid RAG** (`rank_bm25` + `BAAI/bge-small-en-v1.5` via Reciprocal Rank Fusion + controlled adjacent-chunk expansion) over `docs.cocomply.ai`.
- **Live CoComply MCP Client** (OAuth 2.1 PKCE) with structured response compaction (`src/assistant/compactor.py`) and base-model grounded synthesis (`LoRALinear.scale = 0.0`).

---

## Project Structure

```text
configs/
  lora_config.yaml          # MLX LoRA hyperparameters (Qwen2.5-1.5B-Instruct-4bit)
data/
  docs_urls.json            # Discovered docs.cocomply.ai sitemap URLs
  docs_chunks.jsonl         # Section-scoped documentation chunks
  mcp_tools.json            # Allowlisted read-only MCP tool schemas
  router/{train,valid,test}.jsonl
  synthesizer/{train,valid,test}.jsonl
  {train,valid,test}.jsonl
eval/
  eval_rag.py               # Offline Hybrid RAG evaluation
  eval_slm.py               # Base vs. Fine-Tuned routing & synthesis evaluation
  eval_mcp.py               # Live MCP execution & guardrail blocking checks
  eval_e2e.py               # End-to-end pipeline & adversarial tests
scripts/
  inspect_mcp.py            # OAuth 2.1 PKCE login + MCP tool/sample discovery
  explore_docs.py           # Sitemap discovery for docs.cocomply.ai
  build_rag.py              # Offline Hybrid RAG index builder
  build_dataset.py          # Synthetic & grounded train/valid/test builder
  augment_train.py          # Training set augmentation
  validate_dataset.py       # Leakage, schema, coverage & PII validation
  train.sh                  # Reproducible MLX LoRA training script
  eval_valid.py             # Validation split base vs. fine-tuned check
src/
  app.py                    # Streamlit chat UI + execution trace panel
  cli.py                    # Interactive terminal CLI
  assistant/
    compactor.py            # Structured MCP response compactor & redactor
    pipeline.py             # End-to-end GovernanceAssistant orchestrator
    prompts.py              # Router & Synthesizer system prompts
  mcp/
    client.py               # Read-only CoComply MCP client (OAuth 2.1 PKCE)
  rag/
    retriever.py            # Offline HybridRetriever (BM25 + BGE + RRF)
  security/
    cql_validator.py        # Deterministic CQL normalization & validation
    guardrails.py           # Router/tool/arg guardrails
    schemas.py              # Strict Pydantic RouterDecision & tool registry
tests/
  test_compactor.py
  test_cql_validator.py
  test_guardrails.py
```

---

## Setup & Prerequisites

- **Hardware / OS:** macOS Apple Silicon (tested on Apple M1, 8 GB RAM)
- **Python:** 3.12+

1. **Create and activate the virtual environment, then install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Fill in your CoComply MCP endpoint and viewer credentials in `.env` (`.env` and `.mcp_tokens.json` are gitignored and must never be committed).

---

## Reproducing Data, Index, and LoRA Weights

> **Note:** Model weights (`adapters/`, `models/`), `.env`, `.mcp_tokens.json`, `data/rag_index/`, and `data/mcp_samples.json` are gitignored.

1. **Authenticate to CoComply MCP & inspect read-only tools:**
   ```bash
   .venv/bin/python scripts/inspect_mcp.py
   ```
   Tokens are cached with `0600` permissions in `.mcp_tokens.json`.

2. **Build the 100% offline Hybrid RAG index:**
   ```bash
   .venv/bin/python scripts/explore_docs.py
   .venv/bin/python scripts/build_rag.py
   ```
   First run downloads `BAAI/bge-small-en-v1.5` locally; all runtime queries run with `local_files_only=True`.

3. **Generate and validate datasets:**
   ```bash
   .venv/bin/python scripts/build_dataset.py
   .venv/bin/python scripts/augment_train.py
   .venv/bin/python scripts/validate_dataset.py
   ```

4. **Train the Qwen2.5-1.5B-Instruct-4bit LoRA router adapter:**
   ```bash
   bash scripts/train.sh
   ```
   This runs 340 iterations of MLX LoRA (`rank=8`, `scale=16.0`, `num_layers=12`, `max_seq_length=1536`, `grad_checkpoint=true`) and saves adapters to `adapters/`.

---

## Running the Assistant

- **Terminal CLI:**
  ```bash
  .venv/bin/python -m src.cli
  ```

- **Streamlit Web UI:**
  ```bash
  .venv/bin/streamlit run src/app.py
  ```
  Each response includes an **Execution Trace** showing `intent`, `tool`, `args`, `sources`, `blocked`, and `latency_ms`.

---

## Testing & Evaluation

- **Unit Tests (guardrails, CQL validator, compactor):**
  ```bash
  .venv/bin/pytest tests/ -v
  ```

- **4-Layer Evaluation Suite:**
  ```bash
  .venv/bin/python eval/eval_rag.py
  .venv/bin/python eval/eval_mcp.py
  .venv/bin/python eval/eval_slm.py
  .venv/bin/python eval/eval_e2e.py
  ```
  Outputs are written to `eval/results_rag.json`, `eval/results_mcp.json`, `eval/results_slm.json`, and `eval/results_e2e.json`.

---

## Runtime Network & Security Policy

- **Zero external LLM calls:** All inference runs locally via `mlx_lm` (`Qwen2.5-1.5B-Instruct-4bit`).
- **Offline docs retrieval:** `HybridRetriever` enforces `local_files_only=True` and never fetches URLs at query time.
- **Read-only MCP enforcement:** Only the 12 allowlisted read-only tools are permitted; write/delete intents are blocked by both the router and `GuardrailEngine`, and org scope is enforced from the active OAuth session (`CCB-PROD`).
- **No secret logging:** `logs/traces.jsonl` stores only sanitized execution metadata; sensitive fields in MCP responses are redacted before tracing.
