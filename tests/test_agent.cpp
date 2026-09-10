#include "haql/cli/agent.h"

#include <iostream>
#include <string>

using namespace haql::agent;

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
  // Basic TOOL parse at line start.
  {
    auto tc = parse_tool_call("TOOL: {\"name\":\"run_sim\",\"args\":\"-e 10\"}");
    check(tc.has_value(), "tool parses at pos 0");
    check(tc && tc->name == "run_sim", "tool name kept");
    check(tc && tc->args == "-e 10", "tool args kept");
  }
  // TOOL after a newline (prose + tool on next line).
  {
    auto tc = parse_tool_call("thinking out loud\nTOOL: {\"name\":\"predict\","
                              "\"args\":\"--x 0.5\"}");
    check(tc.has_value(), "tool parses after newline");
    check(tc && tc->name == "predict", "second tool name kept");
  }
  // Leading spaces before TOOL: still a line start.
  {
    auto tc = parse_tool_call("  TOOL: {\"name\":\"validate\",\"args\":\"\"}");
    check(tc.has_value(), "indented TOOL parses");
  }
  // Inline xTOOL: must not parse.
  {
    auto tc = parse_tool_call("xTOOL: {\"name\":\"run_sim\",\"args\":\"\"}");
    check(!tc.has_value(), "inline TOOL rejected");
  }
  // Missing name -> nullopt.
  {
    auto tc = parse_tool_call("TOOL: {\"args\":\"-e 10\"}");
    check(!tc.has_value(), "nameless TOOL rejected");
  }
  // Strip removes the wire protocol for display.
  {
    const std::string in =
        "Hello! Running now.\nTOOL: {\"name\":\"run_sim\",\"args\":\"-e 10\"}\nDone.";
    const std::string out = strip_tool_line(in);
    check(out.find("TOOL:") == std::string::npos, "strip hides TOOL line");
    check(out.find("Hello!") != std::string::npos, "strip keeps prose");
    check(out.find("Done.") != std::string::npos, "strip keeps trailing prose");
  }
  {
    const std::string only =
        "TOOL: {\"name\":\"run_sim\",\"args\":\"-e 10 -n 500\"}";
    check(strip_tool_line(only).empty(), "tool-only strips to empty");
  }
  // Clamp keeps agent runs quick.
  {
    std::vector<std::string> toks = {"-e", "200", "-n", "5000"};
    bool clamped = false;
    clamp_agent_tokens(toks, clamped);
    check(clamped, "oversize run is clamped");
    check(toks[1] == "50", "epochs capped to 50");
    check(toks[3] == "2000", "interior capped to 2000");
    bool has_quiet = false;
    for (const auto& t : toks) {
      if (t == "-q") {
        has_quiet = true;
      }
    }
    check(has_quiet, "agent forces quiet");
  }
  // Unknown tool reports help, does not crash.
  {
    int rc = 0;
    const std::string out = run_agent_tool(ToolCall{"nope", ""}, rc);
    check(rc == 2, "unknown tool exit 2");
    check(out.find("Available") != std::string::npos, "unknown tool lists help");
  }

  if (failures == 0) {
    std::cout << "All agent tests passed.\n";
  } else {
    std::cerr << failures << " agent test(s) FAILED.\n";
  }
  return failures;
}
