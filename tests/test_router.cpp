#include "haql/cli/router.h"

#include <iostream>
#include <string>

using namespace haql;

int failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  } else {
    std::cout << "ok: " << msg << "\n";
  }
}

int main() {
  // ── edit distance sanity ──────────────────────────────────────────
  check(edit_distance("kitten", "sitting") == 3, "lev kitten/sitting == 3");
  check(edit_distance("", "") == 0, "lev empty == 0");
  check(edit_distance("run", "!run") == 1, "lev run/!run == 1");
  check(edit_distance("pkrun", "!run") == 2, "lev pkrun/!run == 2");
  check(edit_distance("pkrun", "/run") == 2, "lev pkrun//run == 2");
  check(edit_distance("okrun", "!run") == 2, "lev okrun/!run == 2");

  // ── valid flags still exec directly ───────────────────────────────
  {
    RouteResult r = route_input("!run -e 10 -n 500 -q");
    check(r.action == RouteAction::ExecDirect,
          "!run -e 10 -n 500 -q => ExecDirect");
  }
  {
    RouteResult r = route_input("/run -e 10 -n 500 -q");
    check(r.action == RouteAction::ExecDirect,
          "/run -e 10 -n 500 -q => ExecDirect");
  }
  {
    RouteResult r = route_input("/status");
    check(r.action == RouteAction::ExecDirect, "/status => ExecDirect");
  }

  // ── NL-translate path: never exec unparsed text ───────────────────
  {
    // Mock exec gate: only exec when the router says ExecDirect AND the
    // trial parse succeeds. Count exec calls.
    int exec_calls = 0;
    auto gated_exec = [&](const RouteResult& routed) {
      if (routed.action == RouteAction::ExecDirect &&
          try_parse_cli_tokens(routed.cli_tokens)) {
        ++exec_calls;
      }
    };
    RouteResult r = route_input("!run the model with 20 epochs");
    check(r.action == RouteAction::NlTranslate,
          "!run NL text => NlTranslate");
    check(!try_parse_cli_tokens(r.cli_tokens),
          "NL remainder fails trial parse");
    gated_exec(r);
    check(exec_calls == 0,
          "NL path never reaches exec() with unparsed text");
    // The agent contract string must stay verbatim.
    const std::string instr = nl_translate_instruction();
    check(instr.find("translate this into haql-rs run flags only") !=
              std::string::npos,
          "NL system instruction present");
    check(instr.find("output flags as a single line, no prose") !=
              std::string::npos,
          "NL instruction demands single-line flags, no prose");
  }
  {
    RouteResult r = route_input("/run the model with 20 epochs");
    check(r.action == RouteAction::NlTranslate,
          "/run NL text => NlTranslate");
  }

  // ── fuzzy-match prompt, not silent chat ───────────────────────────
  {
    RouteResult r = route_input("pk run -e 10 -n 500 -q");
    check(r.action == RouteAction::FuzzyPrompt,
          "pk run ... => FuzzyPrompt (not chat)");
    check(r.fuzzy_match == "!run" || r.fuzzy_match == "/run",
          "pk fuzzy match is !run or /run");
  }
  {
    RouteResult r = route_input("ok run -e 10 -n 500 -q");
    check(r.action == RouteAction::FuzzyPrompt,
          "ok run ... => FuzzyPrompt (not chat)");
    check(r.fuzzy_match == "!run" || r.fuzzy_match == "/run",
          "ok fuzzy match is !run or /run");
  }
  {
    // Corrected tokens from a fuzzy hit must trial-parse cleanly.
    const std::vector<std::string> corrected =
        corrected_run_tokens("pk run -e 10 -n 500 -q");
    check(!corrected.empty() && corrected[0] == "run",
          "fuzzy correction starts with run");
    check(try_parse_cli_tokens(corrected),
          "fuzzy corrected tokens parse cleanly");
  }

  // ── fuzzy-confirm chains to NL-translate, never straight to chat ──
  {
    // "run the baseline model" fuzzy-matches "!run": answering "y" must
    // hit NL-translate, not chat.
    RouteResult r = route_input("run the baseline model");
    check(r.action == RouteAction::FuzzyPrompt,
          "run the baseline model => FuzzyPrompt");
    check(r.fuzzy_match == "!run",
          "fuzzy match for baseline model is !run");
    const std::vector<std::string> corrected =
        corrected_run_tokens("run the baseline model");
    check(!try_parse_cli_tokens(corrected),
          "baseline-model correction fails strict parse");
    check(fuzzy_confirm_outcome(corrected) ==
              FuzzyYesOutcome::kNlTranslate,
          "fuzzy y on unparseable correction => NlTranslate (not chat)");
  }
  {
    // Parseable correction still executes directly.
    const std::vector<std::string> corrected =
        corrected_run_tokens("pk run -e 10");
    check(fuzzy_confirm_outcome(corrected) == FuzzyYesOutcome::kExecute,
          "fuzzy y on parseable correction => Execute");
  }

  // ── plain chat still routes to chat ───────────────────────────────
  {
    RouteResult r = route_input("what is porosity?");
    check(r.action == RouteAction::Chat, "plain question => Chat");
  }
  {
    RouteResult r = route_input("hello world");
    check(r.action == RouteAction::Chat, "hello world => Chat (no fuzzy)");
  }

  if (failures == 0) {
    std::cout << "All router tests passed.\n";
  } else {
    std::cerr << failures << " router test(s) FAILED.\n";
  }
  return failures;
}
