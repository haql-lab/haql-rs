#ifndef HAQL_CLI_AGENT_H
#define HAQL_CLI_AGENT_H

// Dedicated simulation agent that the chat calls to run simulations.
//
// Mirrors the Claude pattern: the chat (orchestrator) never execs raw model
// text itself. It delegates to this worker via a single structured line:
//
//   TOOL: {"name":"run_sim","args":"-e 10 -n 500 --perm 100"}
//
// The agent owns parsing, clamping, execution and display-cleaning, so both
// the full-screen TUI and the line-mode fallback share one implementation.
//
// Reasoning separation (how Claude handles it):
//   Anthropic streams `thinking_delta` blocks separately from `text_delta`.
//   The client renders ONLY text as the answer; thinking is never promoted
//   to answer text, never saved into chat history, and never shown as the
//   assistant reply. The same rule applies here for OpenAI/DeepSeek/Groq
//   `reasoning_content` / `reasoning` / `thinking` fields: they are a
//   separate channel. If a turn yields ONLY reasoning and no content, that
//   is a parse error (suggest a non-reasoning model), not an answer.

#include <optional>
#include <string>
#include <vector>

namespace haql {
namespace agent {

struct ToolCall {
  std::string name;
  std::string args;
};

// Parse the first line-starting `TOOL:` JSON call. Returns nullopt when
// absent or malformed. Leading whitespace before `TOOL:` is allowed; the
// marker must still start a line (pos 0 or right after '\n').
std::optional<ToolCall> parse_tool_call(const std::string& text);

// Remove `TOOL:` lines for display so the transcript never shows raw JSON.
// The system receipt ("running… / exit N") is the visible UI instead,
// matching Claude Code's separate tool-use block.
std::string strip_tool_line(const std::string& text);

// Clamp agent runs for speed: force quiet, cap -e/--epochs to 50 and
// -n/--interior to 2000. Sets `clamped` when a cap was applied.
void clamp_agent_tokens(std::vector<std::string>& toks, bool& clamped);

// Execute one parsed tool call (`run_sim`/`predict`/`validate`) in-process,
// capturing stdout/stderr (last 6000 chars). Returns the captured output and
// sets `rc` to the subcommand exit code.
std::string run_agent_tool(const ToolCall& tc, int& rc);

// One-line help naming the tools the model may call.
inline std::string available_tools_help() {
  return "Available: run_sim, predict, validate.";
}

}  // namespace agent
}  // namespace haql

#endif
