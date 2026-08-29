#!/usr/bin/env python3
"""What-if parser phrase-coverage suite — diagnostic mode.

Tests parse_intent() across: case, word order, unit format (incl. no-space,
aliases, unicode, comma numbers), missing articles, and messy whitespace.
Exits 0 only if every case passes; failures are listed with got-vs-want so
they can be triaged. Run: python3.12 tools/test_whatif_parser.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Desktop/workspace/haql-copilot"))

from copilot.chat import (parse_intent, _scenario_failure_reason,  # noqa: E402
                          _unsupported_config_reply)
from pathlib import Path as _Path

# ── conceptual questions: full-brain check for labeled Tier-3 answers ──
sys.path.insert(0, str(_Path.home() / "Desktop/workspace/haql-copilot"))

_LABEL = "(general explanation, not from simulation data or KB):"

CONCEPTUAL_CASES = [
    "why run simulations",
    "why does rate affect pressure",
    "what's the point of a baseline run",
]


class _StubLLM:
    def __init__(self, reply):
        self._reply = reply
        self.calls = 0
        self.last_error = None

    def complete(self, system, user, **kw):
        self.calls += 1
        return self._reply


def _conceptual_brain():
    """ChatBrain with deterministic KB-miss + empty-web + canned LLM."""
    from copilot.chat import ChatBrain
    from copilot.runledger import RunLedger
    from copilot import chat as chat_module
    p = _Path("/tmp/opencode/wifp-tier3-runs.jsonl")
    p.unlink(missing_ok=True)
    brain = ChatBrain(runner=None, get_baseline=lambda: None,
                      rag_bin=str(_Path.home() /
                                  "Desktop/workspace/haql/build/src/haql_rag"),
                      rag_index="/tmp/opencode/wifp-index.hrag",
                      ledger=RunLedger(str(p)),
                      api_key="stub")
    brain.llm = _StubLLM("They test choices safely before capital is spent.")
    brain.retrieve = lambda q, k=3: []          # force KB miss
    chat_module.websearch.search_web = lambda *a, **k: {}   # force web miss
    return brain

BBL_PER_M3 = 6.28981


def P(kind="whatif", well=None, rate=None, mult=False):
    """Expected parse result (rate compared with tolerance 1e-9)."""
    return {"kind": kind, "well": well, "rate": rate, "multiplier": mult}


def U(reason="unparsed scenario"):
    """Expect an 'unknown' parse with the given reason."""
    return {"kind": "unknown", "well": None, "rate": None,
            "multiplier": False, "reason": reason}


CASES: list[tuple[str, dict]] = [
    # ── baseline sanity ──
    ("what if injector rate is 800 bbl/day",
     P(well="injector", rate=800.0)),
    # ── case handling ──
    ("WHAT IF INJECTOR RATE IS 800 BBL/DAY",
     P(well="injector", rate=800.0)),
    ("What If Injector Rate Is 800 Bbl/Day",
     P(well="injector", rate=800.0)),
    ("Shut-In THE PRODUCER", P(well="producer", rate=0.0)),
    # ── unit formats ──
    ("what if injector rate is 400bbl/day",       P(well="injector", rate=400.0)),
    ("what if injector rate is 400 bbl/d",        P(well="injector", rate=400.0)),
    ("what if injector rate is 400bpd",           P(well="injector", rate=400.0)),
    ("what if producer is 5000 STB/day",          P(well="producer", rate=5000.0)),
    ("what if we inject at 1000 m3/day",
     P(well="injector", rate=1000.0 * BBL_PER_M3)),
    ("what if injector at 750m³",
     P(well="injector", rate=750.0 * BBL_PER_M3)),
    ("what if injector rate is 1,200 bbl/day",    P(well="injector", rate=1200.0)),
    ("reduce the injector to 2,500 bbl/day",      P(well="injector", rate=2500.0)),
    # ── missing article "the" ──
    ("what if injector rate is 900 bbl/day",
     P(well="injector", rate=900.0)),
    ("shut in producer", P(well="producer", rate=0.0)),
    ("increase injector to 4500 bbl/day",
     P(well="injector", rate=4500.0)),
    ("decrease producer rate by 1500 bbl/day",
     P(well="producer", rate=1500.0)),
    # ── extra whitespace ──
    ("   what   if   producer   rate   is   3000   bbl/day   ",
     P(well="producer", rate=3000.0)),
    ("what if\tproducer\trate\nis 3200 bbl/day",
     P(well="producer", rate=3200.0)),
    ("halve  the  injector",
     P(well="injector", rate=0.5, mult=True)),
    # ── word order / verb-first ──
    ("drop injector rate down to 5500 bbl/day",
     P(well="injector", rate=5500.0)),
    ("cut the producer to 10000 bbl/day",
     P(well="producer", rate=10000.0)),
    ("set the injector to 7000 bbl/day",
     P(well="injector", rate=7000.0)),
    # ── fuzzy unit matching (edit distance 1-2) ──
    ("what if injector rate is 500bl/day",        P(well="injector", rate=500.0)),
    ("what if injector rate is 500 bpd",          P(well="injector", rate=500.0)),
    ("what if producer rate is 2000 bbl/dya",     P(well="producer", rate=2000.0)),
    ("reduce the injector to 300 bbld",           P(well="injector", rate=300.0)),
    # NOT fuzzy-matched: garbage unit must ask for clarification
    ("what if injector rate is 500 xyz", U()),
    ("what if injector rate is 800 gpm", U()),
    # ── requested typo/case variants (spaced + caps forms) ──
    ("what if injector rate is 500 bl/day",       P(well="injector", rate=500.0)),
    ("what if producer rate is 600 bpd",          P(well="producer", rate=600.0)),
    ("reduce the injector to 450 bbld",           P(well="injector", rate=450.0)),
    ("WHAT IF INJECTOR RATE IS 700 BBL/DAY",      P(well="injector", rate=700.0)),
    # connector "in" (user-typed variant of "is")
    ("hi what if the injector rate in 800 bbl/day?",
     P(well="injector", rate=800.0)),
    ("what if producer rate in 6000 stb/day",
     P(well="producer", rate=6000.0)),
]

# Failure messages must name the unrecognized unit and suggest a fix.
MESSAGE_CASES: list[tuple[str, list[str]]] = [
    # unrecognized unit, no close alias -> accept-list
    ("what if injector rate is 500 xyz",
     ["injector + 500", "unit 'xyz'", "bbl/day"]),
    # beyond fuzzy threshold but nearest alias exists -> "did you mean"
    ("what if injector rate is 500 cqw/day",
     ["injector + 500", "unit 'cqw/day'", "did you mean"]),
    # unrecognized unit with close alias -> "did you mean"
    ("producer 5000 bpm",
     ["producer + 5000", "unit 'bpm'", "did you mean bbl/day"]),
    # known-alias token that failed for phrasing reasons -> not blamed on unit
    ("producer 5000 barrels per fortnight",
     ["producer + 5000", "couldn't read it as a rate"]),
]

# ── run-verb regression (silent-baseline substitution bug) ──────────────
# "run a sim with <rates>" must route to the scenario path with the parsed
# rates, or clarify — never fall back to a baseline run of current config.
RUNVERB_CASES = [
    ("run a sim with 2 injectors at 12000 bbl/d and show me if we beat "
     "baseline",
     P(kind="unsupported_config")),
    ("run a sim with 2 producers at 5000 bbl/d",
     P(kind="unsupported_config")),
    ("simulate both injectors at 8000 bbl/day",
     P(kind="unsupported_config")),
    ("run a sim with injector at 12000 bbl/d",
     P(well="injector", rate=12000.0)),
    ("run the simulation with producer at 25000 bbl/d and compare to "
     "baseline",
     P(well="producer", rate=25000.0)),
    ("run it with injector rate 9000 bbl/day and producer rate 22000 bbl/day",
     P(kind="whatif_both")),
    ("what if the injectors rate is 12000 bbl/d",
     P(well="injector", rate=12000.0)),
    # pure run requests must STILL reach the baseline path
    ("run the simulation", P(kind="run_sim")),
    ("train the model for 40 epochs", P(kind="run_sim")),
]


def main() -> int:
    passed, failed = [], []
    for text, want in CASES:
        got = parse_intent(text)
        problems = []
        if got.get("kind") != want["kind"]:
            problems.append(f"kind={got.get('kind')!r} want {want['kind']!r}")
        if "reason" in want and got.get("reason") != want["reason"]:
            problems.append(f"reason={got.get('reason')!r} "
                            f"want {want['reason']!r}")
        if want["well"] is not None and got.get("well") != want["well"]:
            problems.append(f"well={got.get('well')!r} want {want['well']!r}")
        wr, gr = want["rate"], got.get("rate")
        if wr is not None and (gr is None or abs(gr - wr) > 1e-9):
            problems.append(f"rate={gr!r} want {wr!r}")
        if want["multiplier"] != bool(got.get("multiplier")):
            problems.append(
                f"multiplier={bool(got.get('multiplier'))} "
                f"want {want['multiplier']}")

        tag = "PASS" if not problems else "FAIL"
        row = f"[{tag}] {text!r}\n      -> {got}"
        if problems:
            row += "\n      problems: " + "; ".join(problems)
            failed.append(row)
        else:
            passed.append(row)

    for text, want in RUNVERB_CASES:
        got = parse_intent(text)
        problems = []
        if got.get("kind") != want["kind"]:
            problems.append(f"kind={got.get('kind')!r} want {want['kind']!r}")
        if want["well"] is not None and got.get("well") != want["well"]:
            problems.append(f"well={got.get('well')!r} want {want['well']!r}")
        wr, gr = want["rate"], got.get("rate")
        if wr is not None and (gr is None or abs(gr - wr) > 1e-9):
            problems.append(f"rate={gr!r} want {wr!r}")
        if want["multiplier"] != bool(got.get("multiplier")):
            problems.append(
                f"multiplier={bool(got.get('multiplier'))} "
                f"want {want['multiplier']}")
        tag = "PASS" if not problems else "FAIL"
        row = f"[{tag}] {text!r}\n      -> {got}"
        if problems:
            row += "\n      problems: " + "; ".join(problems)
            failed.append(row)
        else:
            passed.append(row)

    # the multi-well clarification must echo the USER'S OWN rate, never a
    # suggested/invented one
    echo = _unsupported_config_reply(
        "run a sim with 2 injectors at 12000 bbl/d")
    if "12000" in echo and "bbl/d" in echo:
        passed.append("[PASS] unsupported_config echoes user rate 12000")
    else:
        failed.append("[FAIL] unsupported_config echo: " + echo)

    for row in passed:
        print(row)
    print()
    for row in failed:
        print(row)
    print(f"\n{len(passed)}/{len(CASES)} passed, {len(failed)} failed")

    # ── failure-message specificity checks ──
    msg_failed = []
    for text, needles in MESSAGE_CASES:
        detail = _scenario_failure_reason(text.lower())
        missing = [n for n in needles if n not in detail]
        if missing:
            msg_failed.append((text, missing, detail))
    print(f"\nmessage checks: {len(MESSAGE_CASES) - len(msg_failed)}"
          f"/{len(MESSAGE_CASES)} passed")
    for text, missing, detail in msg_failed:
        print(f"[FAIL-MSG] {text!r}\n      missing {missing}\n"
              f"      got: {detail}")

    # ── conceptual questions must get the labeled Tier-3 answer ──
    conc_failed = []
    brain = _conceptual_brain()
    for text in CONCEPTUAL_CASES:
        r = brain.answer(text)
        ok = (r["reply"].startswith(_LABEL)
              and r.get("general") is True
              and r["refused"] is False
              and not any(ch.isdigit() for ch in r["reply"]))
        if not ok:
            conc_failed.append((text, r))
    print(f"conceptual tier checks: "
          f"{len(CONCEPTUAL_CASES) - len(conc_failed)}"
          f"/{len(CONCEPTUAL_CASES)} passed")
    for text, r in conc_failed:
        print(f"[FAIL-CONCEPTUAL] {text!r}\n"
              f"      intent={r['intent']} refused={r['refused']}\n"
              f"      reply: {r['reply'][:110]}")

    if failed or msg_failed or conc_failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
