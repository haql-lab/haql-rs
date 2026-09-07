#include "haql/cli/router.h"

#include "haql/cli/cli.h"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <sstream>
#include <vector>

namespace haql {
namespace {

std::string trim_local(const std::string& str) {
  std::string::size_type first = str.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  std::string::size_type last = str.find_last_not_of(" \t\r\n");
  return str.substr(first, last - first + 1);
}

// Whitespace split for fuzzy candidate extraction (no quote handling:
// we only need the leading command-like words).
std::vector<std::string> split_ws(const std::string& str) {
  std::vector<std::string> out;
  std::string cur;
  for (char ch : str) {
    bool space = (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
    if (space) {
      if (!cur.empty()) {
        out.push_back(cur);
        cur.clear();
      }
    } else {
      cur += ch;
    }
  }
  if (!cur.empty()) {
    out.push_back(cur);
  }
  return out;
}

bool fuzzy_match_prefix_impl(const std::string& trimmed, std::string& best_out) {
  const std::vector<std::string> toks = split_ws(trimmed);
  if (toks.empty()) {
    return false;
  }
  std::vector<std::string> candidates;
  candidates.reserve(3);
  candidates.push_back(toks[0]);
  if (toks.size() >= 2) {
    candidates.push_back(toks[0] + toks[1]);
    candidates.push_back(toks[0] + " " + toks[1]);
  }
  std::size_t best_dist = static_cast<std::size_t>(-1);
  std::string best;
  for (const std::string& cand : candidates) {
    for (const std::string& known : known_prefixes()) {
      const std::size_t dist = edit_distance(cand, known);
      if (dist < best_dist) {
        best_dist = dist;
        best = known;
      }
    }
  }
  if (best_dist <= static_cast<std::size_t>(kFuzzyThreshold)) {
    best_out = best;
    return true;
  }
  return false;
}

}  // namespace

std::size_t edit_distance(const std::string& lhs, const std::string& rhs) {
  const std::size_t num_a = lhs.size();
  const std::size_t num_b = rhs.size();
  if (num_a == 0) {
    return num_b;
  }
  if (num_b == 0) {
    return num_a;
  }
  std::vector<std::size_t> prev(num_b + 1, 0);
  std::vector<std::size_t> cur(num_b + 1, 0);
  for (std::size_t col = 0; col <= num_b; ++col) {
    prev[col] = col;
  }
  for (std::size_t row = 1; row <= num_a; ++row) {
    cur[0] = row;
    for (std::size_t col = 1; col <= num_b; ++col) {
      const std::size_t cost =
          (lhs[row - 1] == rhs[col - 1]) ? static_cast<std::size_t>(0)
                                         : static_cast<std::size_t>(1);
      const std::size_t deletion = prev[col] + 1;
      const std::size_t insertion = cur[col - 1] + 1;
      const std::size_t substitution = prev[col - 1] + cost;
      std::size_t best = deletion;
      if (insertion < best) {
        best = insertion;
      }
      if (substitution < best) {
        best = substitution;
      }
      cur[col] = best;
    }
    prev.swap(cur);
  }
  return prev[num_b];
}

std::vector<std::string> tokenize_cli_tail(const std::string& tail) {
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

bool try_parse_cli_tokens(const std::vector<std::string>& tokens_incl_sub) {
  // Build argv ["haql-rs", ...tokens] and trial-parse with diagnostics muted
  // so REPL/tests stay clean on expected NL failures.
  std::vector<std::string> storage;
  storage.reserve(tokens_incl_sub.size() + 1);
  storage.emplace_back("haql-rs");
  for (const std::string& tok : tokens_incl_sub) {
    storage.push_back(tok);
  }
  std::vector<char*> argv;
  argv.reserve(storage.size());
  for (std::string& item : storage) {
    argv.push_back(const_cast<char*>(item.c_str()));
  }
  std::ostringstream muted;
  std::streambuf* saved = std::cerr.rdbuf(muted.rdbuf());
  ParsedArgs args =
      parse_args(static_cast<int>(argv.size()), argv.data());
  std::cerr.rdbuf(saved);
  return !args.parse_error;
}

RouteResult route_input(const std::string& raw_input) {
  RouteResult res;
  res.trimmed = trim_local(raw_input);
  if (res.trimmed.empty()) {
    res.action = RouteAction::Chat;
    return res;
  }
  const char first = res.trimmed[0];
  if (first == '!' || first == '/') {
    const std::string stripped = trim_local(res.trimmed.substr(1));
    res.cli_tokens = tokenize_cli_tail(stripped);
    const bool ok = try_parse_cli_tokens(res.cli_tokens);
    res.action =
        ok ? RouteAction::ExecDirect : RouteAction::NlTranslate;
    return res;
  }
  std::string match;
  if (fuzzy_match_prefix_impl(res.trimmed, match)) {
    res.action = RouteAction::FuzzyPrompt;
    res.fuzzy_match = match;
    return res;
  }
  res.action = RouteAction::Chat;
  return res;
}

std::vector<std::string> corrected_run_tokens(const std::string& raw_input) {
  const std::string trimmed = trim_local(raw_input);
  const std::vector<std::string> toks = tokenize_cli_tail(trimmed);
  std::vector<std::string> out;
  if (toks.empty()) {
    out.emplace_back("run");
    return out;
  }
  // Already prefixed (should not normally reach here) — strip the prefix char
  // handling is done by callers; keep the subcommand if present.
  if (!toks[0].empty() && (toks[0][0] == '!' || toks[0][0] == '/')) {
    // e.g. "!run" -> "run"
    std::string first = toks[0].substr(1);
    if (first.empty()) {
      first = "run";
    }
    out.push_back(first);
    for (std::size_t idx = 1; idx < toks.size(); ++idx) {
      out.push_back(toks[idx]);
    }
    return out;
  }
  if (toks[0] == "run" || toks[0] == "predict" || toks[0] == "validate") {
    return toks;
  }
  if (toks.size() >= 2 && toks[1] == "run") {
    // "pk run -e ..." -> "run -e ..."
    out.emplace_back("run");
    for (std::size_t idx = 2; idx < toks.size(); ++idx) {
      out.push_back(toks[idx]);
    }
    return out;
  }
  // Default: replace the typo word with "run", keep the rest as flags.
  out.emplace_back("run");
  for (std::size_t idx = 1; idx < toks.size(); ++idx) {
    out.push_back(toks[idx]);
  }
  return out;
}

}  // namespace haql
