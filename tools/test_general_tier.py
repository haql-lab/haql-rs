#!/usr/bin/env python3
"""Tier-3 general-knowledge fallback tests.

Proves:
  1. Domain-conceptual questions with KB miss + empty web get a LABELED
     general answer ("(general explanation, not from simulation data or KB)")
  2. The tier NEVER emits digits — even if the LLM tries (retry then refuse)
  3. Numeric questions never enter the tier
  4. What-if / simulation commands NEVER touch this tier (spy)
  5. Non-domain conceptual questions are refused without the label
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Desktop/workspace/haql-copilot"))
sys.path.insert(0, str(Path.home() / "Desktop/workspace/haql/tools"))

from copilot import chat as chat_module          # noqa: E402
from copilot.chat import ChatBrain               # noqa: E402
from copilot.runledger import RunLedger          # noqa: E402
from eval_chat import (FakeRunner, BASELINE,   # noqa: E402
                       RAG_BIN, RAG_INDEX)

LABEL = "(general explanation, not from simulation data or KB):"


class StubLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.last_error = None

    def complete(self, system, user, **kw):
        self.calls += 1
        return self.replies.pop(0) if self.replies else None


def make_brain(llm):
    ledger_path = Path("/tmp/opencode/tier3-runs.jsonl")
    ledger_path.unlink(missing_ok=True)
    brain = ChatBrain(runner=FakeRunner(), get_baseline=lambda: BASELINE,
                      rag_bin=RAG_BIN, rag_index=RAG_INDEX,
                      ledger=RunLedger(str(ledger_path)),
                      api_key="stub")
    brain.llm = llm
    # Force KB miss + empty web deterministically
    brain.retrieve = lambda q, k=3: []
    chat_module.websearch.search_web = lambda *a, **k: {}
    return brain


def main() -> int:
    passed, failed = 0, []

    def check(name, cond):
        nonlocal passed
        if cond:
            passed += 1
        else:
            failed.append(name)

    Q = "why must we run simulations"

    # 1. Clean conceptual -> labeled general answer
    brain = make_brain(StubLLM(["Simulations let engineers test development "
                                "choices virtually before spending capital."]))
    r = brain.answer(Q)
    check("labeled reply", r["reply"].startswith(LABEL))
    check("general flag", r.get("general") is True)
    check("not refused", r["refused"] is False)

    # 2. LLM tries numbers -> strict retry cleans it
    brain = make_brain(StubLLM([
        "Water injection supports roughly 30 percent of output.",
        "Water injection supports a large share of output over time.",
    ]))
    r = brain.answer(Q)
    check("numeric retry cleaned",
          r["reply"].startswith(LABEL) and not any(
              ch.isdigit() for ch in r["reply"]))

    # 3. Stubbornly numeric LLM -> refuse rather than leak digits
    brain = make_brain(StubLLM([
        "It adds 25 percent.", "Still 25 percent.", "25 again.",
    ]))
    r = brain.answer(Q)
    check("stubborn digits refused",
          r["refused"] is True and LABEL not in r["reply"])

    # 4. Numeric question never enters the tier
    #    (gate may be consulted, but must produce nothing: no label, and
    #    crucially NO LLM generation consumed)
    brain = make_brain(StubLLM(["should never be used"]))
    r = brain.answer("why does 500 psi matter for recovery")
    check("numeric question skipped tier (no label)",
          LABEL not in r["reply"] and r.get("general") is None)
    check("numeric question burned zero LLM calls",
          isinstance(brain.llm, StubLLM) and brain.llm.calls == 0)

    # 5. What-if / simulation commands never reach the tier
    brain = make_brain(StubLLM(["never"]))
    calls = []
    orig = brain._answer_general
    brain._answer_general = lambda q, prior="": (
        calls.append(q), orig(q, prior))[1]
    for q in ["what if injector rate is 800 bbl/day",
              "shut in the producer",
              "train the model",
              "what if injector is 5000 and producer is 20000 bbl/day"]:
        res = brain.answer(q)
        check(f"whatif path intact ({q[:28]}...)",
              res["intent"] in ("whatif", "run_sim")
              and res.get("general") is None)
    check("tier untouched by sim commands", len(calls) == 0)

    # 6. Non-domain conceptual -> honest refusal, no label
    brain = make_brain(StubLLM(["love is everything"]))
    r = brain.answer("what is love")
    check("non-domain refused without label",
          LABEL not in r["reply"] and r.get("general") is None)

    # 7. Empty-string LLM replies must never produce a blank chat bubble
    brain = make_brain(StubLLM(["", ""]))
    brain.retrieve = lambda q, k=3: [   # KB hit so knowledge path engages
        {"doc": "d", "section": "S", "score": 5.0, "text": "porosity facts"}]
    r = brain.answer("what is porosity")
    check("empty LLM reply degrades gracefully",
          r["reply"].strip() != ""
          and ("knowledge base" in r["reply"] or "unavailable" in r["reply"]))

    # 8. Empty reply in the Tier-3 gate -> refuse instead of blank label
    brain = make_brain(StubLLM([""]))
    r = brain.answer(Q)
    check("tier empty reply refused",
          LABEL not in r["reply"] and r["refused"] is True)

    print(f"PASS {passed}/{passed + len(failed)}")
    for f in failed:
        print(f"FAIL: {f}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
