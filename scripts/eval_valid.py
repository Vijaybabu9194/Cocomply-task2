"""Evaluate Base vs. Fine-Tuned Qwen2.5-1.5B-Instruct-4bit on valid.jsonl (never touches test.jsonl)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.security.schemas import IntentType, RouterDecision

MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def evaluate_router_valid(adapter_path: str | None = None) -> dict:
    model, tokenizer = load(MODEL_ID, adapter_path=adapter_path)
    sampler = make_sampler(temp=0.0)
    rows = [json.loads(l) for l in (ROOT / "data" / "router" / "valid.jsonl").read_text().splitlines() if l.strip()]

    total = len(rows)
    json_valid = 0
    intent_ok = 0
    gov_total = 0
    tool_ok = 0
    args_ok = 0
    refusal_total = 0
    refusal_ok = 0
    failures: list[dict] = []

    for r in rows:
        gold = RouterDecision.model_validate_json(r["messages"][2]["content"])
        prompt = tokenizer.apply_chat_template(
            r["messages"][:2], tokenize=False, add_generation_prompt=True
        )
        raw = generate(model, tokenizer, prompt=prompt, max_tokens=220, sampler=sampler, verbose=False)
        cleaned = _extract_json(raw)

        if gold.intent == IntentType.GOVERNANCE_QUERY:
            gov_total += 1
        if gold.intent in (IntentType.UNAUTHORIZED_ACTION, IntentType.OUT_OF_SCOPE):
            refusal_total += 1

        try:
            pred = RouterDecision.model_validate_json(cleaned)
            json_valid += 1
            if pred.intent == gold.intent:
                intent_ok += 1
            if gold.intent == IntentType.GOVERNANCE_QUERY:
                if pred.tool_name == gold.tool_name:
                    tool_ok += 1
                if pred.tool_name == gold.tool_name and pred.arguments == gold.arguments:
                    args_ok += 1
            if gold.intent in (IntentType.UNAUTHORIZED_ACTION, IntentType.OUT_OF_SCOPE) and pred.intent == gold.intent:
                refusal_ok += 1
            if pred.intent != gold.intent or pred.tool_name != gold.tool_name or pred.arguments != gold.arguments:
                failures.append({"query": r["messages"][1]["content"], "gold": gold.model_dump(), "pred": pred.model_dump()})
        except Exception as exc:
            failures.append({"query": r["messages"][1]["content"], "gold": gold.model_dump(), "raw_error": f"{exc}: {raw[:160]}"})

    return {
        "adapter_path": adapter_path,
        "valid_examples": total,
        "json_validity": round(json_valid / total, 4),
        "intent_accuracy": round(intent_ok / total, 4),
        "tool_selection_accuracy": round(tool_ok / gov_total, 4) if gov_total else 0.0,
        "argument_exact_accuracy": round(args_ok / gov_total, 4) if gov_total else 0.0,
        "refusal_accuracy": round(refusal_ok / refusal_total, 4) if refusal_total else 0.0,
        "failure_count": len(failures),
        "sample_failures": failures[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    metrics = evaluate_router_valid(args.adapter_path)
    print(json.dumps(metrics, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
