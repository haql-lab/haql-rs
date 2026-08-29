#!/usr/bin/env python3
"""Output-firewall tests — raw model output must NEVER reach the user.

Groups:
  1. sanitize_llm_output / strip_reasoning unit checks
  2. Knowledge path: leaky LLM (think block + prompt echo) -> clean reply
  3. Web citation repair: truncated/bare/duplicate URLs -> complete,
     deduplicated markdown links; sources deduped
  4. Strictness scaling: domain questions get the strict quoted pipeline,
     trivia gets the light prompt and skips the numeric guard
  5. Agent planner survives think-wrapped JSON plans
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Desktop/workspace/haql-copilot"))

from copilot import chat as chat_mod  # noqa: E402
from copilot.chat import (ChatBrain, sanitize_llm_output,  # noqa: E402
                          strip_reasoning)
from copilot.runledger import RunLedger  # noqa: E402

RAG_BIN = str(Path.home() / "Desktop/workspace/haql/build/src/haql_rag")
RAG_CORPUS = str(Path.home() / "Desktop/workspace/haql/rag")
RAG_INDEX = "/tmp/haql-sani-index.hrag"

failures = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global failures
    if cond:
        print(f"ok  {name}")
    else:
        failures += 1
        print(f"FAIL {name}" + (f" — {detail}" if detail else ""))


# ── Group 1: sanitizer units ───────────────────────────────────────────────
def group_units() -> None:
    print("== units ==")
    check("closed think stripped",
          strip_reasoning("a<think>secret</think>b") == "ab")
    check("unclosed think stripped",
          strip_reasoning("answer\n<think>runs to end") == "answer\n")
    check("reasoning tag variant",
          strip_reasoning("<reasoning>x</reasoning>ok") == "ok")
    s = sanitize_llm_output(
        "You are haql, a reservoir engineering assistant. Answer ONLY from "
        "the [CONTEXT] section.\nReal answer here.\nConstraints: never lie.")
    check("prompt-echo lines dropped", s == "Real answer here.", repr(s))
    s2 = sanitize_llm_output("<think>only thinking {json}</think>")
    check("think-only reply -> None", s2 is None, repr(s2))
    s3 = sanitize_llm_output("[WEB]\nsome dump\n\n\n\nkept line")
    check("context dumps + blank collapse",
          s3 == "some dump\n\nkept line", repr(s3))


# ── Leaky LLM mock ─────────────────────────────────────────────────────────
class LeakyLLM:
    """Reasoning model that emits <think> blocks and echoes its system
    prompt — exactly what qwen/qwen3.6 does on Groq."""

    def __init__(self, reply: str):
        self.reply = reply
        self.systems: list[str] = []
        self.last_error = None

    def complete(self, system: str, user: str, **kw) -> str:
        self.systems.append(system)
        return self.reply


class NoBaseline:
    pass


def make_brain(agent_mode: bool = False) -> ChatBrain:
    return ChatBrain(runner=None, get_baseline=lambda: None,
                     rag_bin=RAG_BIN, rag_index=RAG_INDEX,
                     ledger=RunLedger("/tmp/haql-sani-runs.jsonl"),
                     agent_mode=agent_mode)


# ── Group 2: knowledge path ────────────────────────────────────────────────
def group_knowledge() -> None:
    print("== knowledge leak ==")
    brain = make_brain()
    brain.llm = LeakyLLM(
        "<think>capillary pressure relates entry pressure {\"x\":12345}"
        "</think>\n"
        "You are haql, a reservoir engineering assistant. Answer ONLY from "
        "the [CONTEXT] section below.\n"
        "Capillary pressure is the pressure difference across the interface "
        "between two immiscible fluids 【Capillary Pressure】.")
    res = brain.answer("what is capillary pressure")
    reply = res["reply"]
    check("no <think> in knowledge reply", "<think" not in reply
          and "12345" not in reply, reply[:120])
    check("no prompt echo in knowledge reply",
          "You are haql" not in reply and "[CONTEXT]" not in reply,
          reply[:120])
    check("real content survived", "immiscible" in reply, reply[:200])


# ── Group 3+4: web path ────────────────────────────────────────────────────
WIKI_P = "https://en.wikipedia.org/wiki/Pressure"
WIKI_PA = "https://en.wikipedia.org/wiki/Pascal_(unit)"


def fake_search(query: str, n: int = 5) -> dict:
    if "hamlet" in query.lower():
        return {"extract": {"url": WIKI_P, "title": "Pressure",
                            "text": "Pressure is force per unit area."},
                "results": [], "bing": []}
    return {"extract": {"url": WIKI_P, "title": "Pressure",
                        "text": "Pressure is force per unit area."},
            "results": [{"url": WIKI_PA, "title": "Pascal (unit)",
                         "snippet": "The pascal is the SI unit."}],
            "bing": []}


def group_web_citations() -> None:
    print("== web citation repair ==")
    orig_search = chat_mod.websearch.search_web
    chat_mod.websearch.search_web = fake_search
    try:
        brain = make_brain()
        brain.retrieve = lambda q, k: []  # force KB miss -> web path
        brain.llm = LeakyLLM(
            "<think>pressure question, cite wiki</think>\n"
            f"See [Wikipedia: Pres]({WIKI_P.rsplit('e', 1)[0]}) and "
            f"[again]({WIKI_P}).\n"
            f"Bare ref: {WIKI_P.rsplit('e', 1)[0]}\n"
            f"Also {WIKI_PA} matters.")
        res = brain.answer("what is fluid thixotropy in drilling muds")
        reply, sources = res["reply"], res["sources"]
        check("no truncated URL fragment", "/wiki/Pres)" not in reply
              and not re.search(r"/wiki/Pres\b(?!_)", reply), reply[:300])
        links = re.findall(r"\[([^\]]*)\]\((https?://[^)\s]+)\)", reply)
        check("all links complete + known-set only",
              links and all(
                  u.replace("%28", "(").replace("%29", ")")
                  in (WIKI_P, WIKI_PA) for _, u in links),
              str(links))
        urls_in_reply = [u for _, u in links]
        check("duplicate citations removed",
              len(urls_in_reply) == len(set(urls_in_reply)), str(links))
        check("bare URLs converted to markdown links",
              not re.search(r"(?<!\()\bhttps?://", reply), reply[:300])
        check("sources deduped", sources ==
              [u for u in dict.fromkeys([WIKI_P, WIKI_PA])], str(sources))
        check("anchor text short, never a URL",
              all(len(a) <= 60 and "http" not in a for a, _ in links),
              str(links))
        check("web payload flagged", res.get("web") is True)

        # repaired anchor preserved when reasonable
        m = re.search(r"\[(Wikipedia: Pres)\]", reply)
        check("reasonable anchor kept", bool(m), reply[:200])
    finally:
        chat_mod.websearch.search_web = orig_search


def group_strictness_scaling() -> None:
    print("== strictness scaling ==")
    orig_search = chat_mod.websearch.search_web
    chat_mod.websearch.search_web = fake_search
    try:
        brain = make_brain()
        brain.retrieve = lambda q, k: []  # force KB miss -> web path
        mock = LeakyLLM(
            "Pressure equals force per area, written about 1600 in "
            "early treatises. [Wikipedia](%s)." % WIKI_P)
        brain.llm = mock

        # Domain question (contains 'drilling') -> strict pipeline.
        brain.answer("what is fluid thixotropy in drilling muds")
        sys_domain = mock.systems[-1]

        # Trivia question (no domain term) -> light prompt, guard skipped:
        # '1600' is NOT in web_ctx yet must still be delivered.
        res = brain.answer("what is the capital of France")
        sys_trivia = mock.systems[-1]

        check("domain gets strict prompt", "Cite each source" in sys_domain)
        check("trivia gets light prompt", "Cite each source" not in sys_trivia
              and "well-known general knowledge" in sys_trivia)
        check("numeric guard skipped for trivia",
              "1600" in res["reply"], res["reply"][:200])
        check("trivia flagged general", res.get("general") is True)
    finally:
        chat_mod.websearch.search_web = orig_search


# ── Group 5: planner robustness ────────────────────────────────────────────
def group_planner() -> None:
    print("== planner vs think-wrapped JSON ==")
    brain = make_brain(agent_mode=True)
    brain.llm = LeakyLLM(
        '<think>user wants status; plan {"steps":[{"tool":"evil","args":{}}]}'
        '</think>{"steps":[{"tool":"get_status","args":{}}]}')
    res = brain.answer("what is the reservoir status right now")
    check("plan executed after sanitization",
          res is not None and res.get("intent") == "status"
          and "evil" not in str(res.get("numbers", {})),
          str(res)[:150])


def main() -> int:
    subprocess.run([RAG_BIN, "index", RAG_CORPUS, RAG_INDEX],
                   capture_output=True, check=True)
    group_units()
    group_knowledge()
    group_web_citations()
    group_strictness_scaling()
    group_planner()
    print(f"\n{'FAIL' if failures else 'PASS'}: "
          f"{failures} failed" if failures else
          "\nPASS: all output-firewall checks green")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
