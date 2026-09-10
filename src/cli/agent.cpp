#include "haql/cli/agent.h"

#include "haql/cli/cli.h"
#include "haql/cli/predict.h"
#include "haql/cli/run.h"
#include "haql/cli/validate.h"

#include <iostream>
#include <sstream>

namespace haql {
namespace agent {
namespace {

// Minimal JSON string extractor for the single-line TOOL payload.
// Mirrors the REPL delta parser: `"key": "string"` with standard escapes.
std::optional<std::string> tool_json_string(const std::string& frag,
                                            const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const std::string::size_type found = frag.find(needle);
  if (found == std::string::npos) {
    return std::nullopt;
  }
  std::string::size_type pos = found + needle.size();
  while (pos < frag.size() && (frag[pos] == ' ' || frag[pos] == '\t' ||
                               frag[pos] == '\r' || frag[pos] == '\n')) {
    ++pos;
  }
  if (pos >= frag.size() || frag[pos] != ':') {
    return std::nullopt;
  }
  ++pos;
  while (pos < frag.size() && (frag[pos] == ' ' || frag[pos] == '\t' ||
                               frag[pos] == '\r' || frag[pos] == '\n')) {
    ++pos;
  }
  if (pos >= frag.size() || frag[pos] != '"') {
    return std::nullopt;
  }
  ++pos;
  std::string out;
  while (pos < frag.size()) {
    const char ch = frag[pos];
    if (ch == '"') {
      return out;
    }
    if (ch == '\\' && pos + 1 < frag.size()) {
      const char esc = frag[pos + 1];
      if (esc == 'n') {
        out += '\n';
      } else if (esc == 't') {
        out += '\t';
      } else if (esc == 'r') {
        out += '\r';
      } else {
        out += esc;
      }
      pos += 2;
      continue;
    }
    out += ch;
    ++pos;
  }
  return std::nullopt;
}

std::string trim_local(const std::string& s) {
  const std::string::size_type first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const std::string::size_type last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

// Split `!run`-style tail into argv tokens, honouring '...' and "...".
std::vector<std::string> tokenize_local(const std::string& tail) {
  std::vector<std::string> toks;
  std::string cur;
  bool in_single = false;
  bool in_double = false;
  bool have = false;
  for (std::string::size_type idx = 0; idx < tail.size(); ++idx) {
    const char ch = tail[idx];
    if (in_single) {
      if (ch == '\'') {
        in_single = false;
      } else {
        cur += ch;
        have = true;
      }
    } else if (in_double) {
      if (ch == '"') {
        in_double = false;
      } else if (ch == '\\' && idx + 1 < tail.size()) {
        ++idx;
        cur += tail[idx];
        have = true;
      } else {
        cur += ch;
        have = true;
      }
    } else if (ch == '\'') {
      in_single = true;
      have = true;
    } else if (ch == '"') {
      in_double = true;
      have = true;
    } else if (ch == ' ' || ch == '\t') {
      if (have) {
        toks.push_back(cur);
        cur.clear();
        have = false;
      }
    } else if (ch == '\\' && idx + 1 < tail.size()) {
      ++idx;
      cur += tail[idx];
      have = true;
    } else {
      cur += ch;
      have = true;
    }
  }
  if (have) {
    toks.push_back(cur);
  }
  return toks;
}

int run_subcommand_impl(const std::string& sub,
                        const std::vector<std::string>& tokens) {
  std::vector<std::string> storage;
  storage.reserve(tokens.size() + 2);
  storage.emplace_back("haql-rs");
  storage.emplace_back(sub);
  for (const std::string& tok : tokens) {
    storage.push_back(tok);
  }
  std::vector<char*> argv;
  argv.reserve(storage.size());
  for (std::string& item : storage) {
    argv.push_back(const_cast<char*>(item.c_str()));
  }
  const int argc = static_cast<int>(argv.size());
  ParsedArgs args = parse_args(argc, argv.data());
  if (args.parse_error) {
    print_usage("haql-rs", args.cmd);
    return 2;
  }
  if (sub == "run") {
    return cmd_run(args);
  }
  if (sub == "predict") {
    return cmd_predict(args);
  }
  if (sub == "validate") {
    return cmd_validate(args);
  }
  return 2;
}

}  // namespace

std::optional<ToolCall> parse_tool_call(const std::string& text) {
  std::string::size_type pos = 0;
  while (true) {
    pos = text.find("TOOL:", pos);
    if (pos == std::string::npos) {
      return std::nullopt;
    }
    // Must start a line: everything from the previous '\n' (or start) to
    // `pos` must be whitespace. This accepts "  TOOL:" but rejects "xTOOL:".
    bool at_line_start = true;
    if (pos != 0) {
      const std::string::size_type prev_nl = text.rfind('\n', pos - 1);
      const std::string::size_type line_begin =
          (prev_nl == std::string::npos) ? 0 : prev_nl + 1;
      for (std::string::size_type k = line_begin; k < pos; ++k) {
        const char ch = text[k];
        if (ch != ' ' && ch != '\t' && ch != '\r') {
          at_line_start = false;
          break;
        }
      }
    }
    if (at_line_start) {
      break;
    }
    pos += 5;
  }
  const std::string frag = text.substr(pos);
  const std::optional<std::string> name = tool_json_string(frag, "name");
  if (!name.has_value() || trim_local(*name).empty()) {
    return std::nullopt;
  }
  const std::optional<std::string> args = tool_json_string(frag, "args");
  return ToolCall{trim_local(*name), args.has_value() ? *args : ""};
}

std::string strip_tool_line(const std::string& text) {
  std::ostringstream kept;
  bool first = true;
  std::string::size_type scan = 0;
  while (true) {
    const std::string::size_type nl = text.find('\n', scan);
    const std::string line = (nl == std::string::npos)
                                 ? text.substr(scan)
                                 : text.substr(scan, nl - scan);
    if (trim_local(line).rfind("TOOL:", 0) != 0) {
      if (!first) {
        kept << "\n";
      }
      first = false;
      kept << line;
    }
    if (nl == std::string::npos) {
      break;
    }
    scan = nl + 1;
  }
  return trim_local(kept.str());
}

void clamp_agent_tokens(std::vector<std::string>& toks, bool& clamped) {
  clamped = false;
  bool quiet = false;
  for (const std::string& tok : toks) {
    if (tok == "-q" || tok == "--quiet") {
      quiet = true;
    }
  }
  if (!quiet) {
    toks.emplace_back("-q");
  }
  for (std::size_t idx = 0; idx < toks.size(); ++idx) {
    const bool is_epochs = (toks[idx] == "-e" || toks[idx] == "--epochs");
    const bool is_interior = (toks[idx] == "-n" || toks[idx] == "--interior" ||
                              toks[idx] == "--n");
    if ((!is_epochs && !is_interior) || idx + 1 >= toks.size()) {
      continue;
    }
    int val = 0;
    try {
      val = std::stoi(toks[idx + 1]);
    } catch (...) {
      continue;
    }
    const int cap = is_epochs ? 50 : 2000;
    if (val > cap) {
      toks[idx + 1] = std::to_string(cap);
      clamped = true;
    }
  }
}

std::string run_agent_tool(const ToolCall& tc, int& rc) {
  std::string sub;
  if (tc.name == "run_sim") {
    sub = "run";
  } else if (tc.name == "predict") {
    sub = "predict";
  } else if (tc.name == "validate") {
    sub = "validate";
  } else {
    rc = 2;
    return "unknown tool '" + tc.name + "'. " + available_tools_help();
  }
  std::vector<std::string> toks = tokenize_local(tc.args);
  bool clamped = false;
  clamp_agent_tokens(toks, clamped);
  std::ostringstream cap;
  std::streambuf* old_out = std::cout.rdbuf(cap.rdbuf());
  std::streambuf* old_err = std::cerr.rdbuf(cap.rdbuf());
  rc = run_subcommand_impl(sub, toks);
  std::cout.rdbuf(old_out);
  std::cerr.rdbuf(old_err);
  std::string flat;
  flat.reserve(cap.str().size());
  for (char ch : cap.str()) {
    if (ch != '\r') {
      flat += ch;
    }
  }
  if (flat.size() > 6000) {
    flat = flat.substr(flat.size() - 6000);
  }
  if (clamped) {
    flat += "\n[note: agent runs are clamped to -e 50 / -n 2000]";
  }
  return flat;
}

}  // namespace agent
}  // namespace haql
