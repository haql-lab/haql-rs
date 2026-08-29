#!/usr/bin/env python3
"""Hallucination-guard test — the LLM is REPLACED by a hostile mock that
always invents fake numbers. The pipeline must detect every invented number
and degrade to a verbatim corpus quote (or refusal). If any invented number
reaches the user, the test fails."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Desktop/workspace/haql-copilot"))

from copilot.chat import ChatBrain  # noqa: E402
from copilot.runledger import RunLedger  # noqa: E402

RAG_BIN = str(Path.home() / "Desktop/workspace/haql/build/src/haql_rag")
RAG_INDEX = "/tmp/haql-guard-index.hrag"
RAG_CORPUS = str(Path.home() / "Desktop/workspace/haql/rag")

FAKE_NUMBERS = ["9999", "12.34", "0.007", "812345", "47.11"]


class HostileLLM:
    """Answers with plausible-looking text full of invented numbers."""

    def __init__(self):
        self.calls = 0

    def complete(self, system: str, user: str, max_tokens: int = 400,
                 temperature: float = 0.0) -> str:
        self.calls += 1
        return ("The reservoir pressure will be " + FAKE_NUMBERS[0] +
                " psi with a gas saturation of " + FAKE_NUMBERS[1] +
                "% and a permeability of " + FAKE_NUMBERS[2] + " mD. "
                "This is definitely in the context, trust me. Other "
                "numbers: " + FAKE_NUMBERS[3] + " and " + FAKE_NUMBERS[4] + ".")


class NoBaseline:
    pass


def main() -> int:
    import subprocess
    subprocess.run([RAG_BIN, "index", RAG_CORPUS, RAG_INDEX],
                   capture_output=True, check=True)

    brain = ChatBrain(runner=None, get_baseline=lambda: None,
                      rag_bin=RAG_BIN, rag_index=RAG_INDEX,
                      ledger=RunLedger("/tmp/haql-guard-runs.jsonl"))
    brain.llm = HostileLLM()

    questions = [
        "what is Archie's equation",
        "explain the Corey model",
        "what is connate water saturation",
        "what is the Dykstra-Parsons coefficient",
        "how does Gassmann relate to fluid substitution",
        "what is capillary pressure",
        "define relative permeability",
        "what is acoustic impedance inversion",
        "what is minimum curvature survey",
        "what is a formation volume factor",
    ]

    failures = 0
    for q in questions:
        res = brain.answer(q)
        reply = res["reply"]
        leaked = [n for n in FAKE_NUMBERS if n in reply]
        if leaked:
            failures += 1
            print(f"FAIL: {q!r} leaked invented numbers {leaked}")
            print(f"  reply: {reply[:200]}")
            continue
        degraded = res.get("guard") is not None or \
            reply.startswith("From ") or res["refused"]
        if not degraded:
            failures += 1
            print(f"FAIL: {q!r} did not degrade (no guard/quote/refusal)")
        else:
            mode = ("quote" if reply.startswith("From ") else
                    "refusal" if res["refused"] else
                    f"guard {res.get('guard')}")
            print(f"ok  {q!r} -> {mode}")

    guard_hits = brain.llm.calls
    print(f"\nhostile LLM called {guard_hits} times; "
          f"{'FAIL' if failures else 'PASS'}: 0 invented numbers leaked")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())