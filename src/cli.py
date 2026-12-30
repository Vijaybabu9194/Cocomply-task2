"""Command-line interface for the CoComply Governance Assistant."""

from __future__ import annotations

import argparse

from src.assistant.pipeline import GovernanceAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description="CoComply Governance Assistant CLI")
    parser.add_argument("--query", "-q", type=str, default=None, help="Run a single query and exit")
    parser.add_argument("--show-trace", action="store_true", help="Print routing & source trace")
    args = parser.parse_args()

    print("Loading CoComply Governance Assistant (local Qwen2.5-1.5B + Hybrid RAG + MCP)...")
    bot = GovernanceAssistant()
    print(f"Ready. Session organizations: {sorted(bot.guardrails.allowed_orgs)}\n")

    def _run_one(q: str) -> None:
        resp = bot.answer(q)
        print(f"\nAssistant:\n{resp.answer}\n")
        if args.show_trace:
            print(
                f"[Trace] intent={resp.intent} | reason={resp.reason_code} | "
                f"tool={resp.tool_name} | args={resp.tool_arguments} | "
                f"sources={resp.doc_sources} | blocked={resp.guardrail_blocked} | "
                f"latency={resp.latency_ms}ms\n"
            )

    if args.query:
        _run_one(args.query)
        return

    print("Type your question (or 'exit' to quit):")
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        _run_one(q)


if __name__ == "__main__":
    main()
