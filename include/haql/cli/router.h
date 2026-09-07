#ifndef HAQL_CLI_ROUTER_H
#define HAQL_CLI_ROUTER_H

#include <string>
#include <vector>

namespace haql {

// Single pre-dispatch router for REPL input.
//
// Runs BEFORE dispatch to `!`, `/`, or chat:
//  - Input starting with `!` or `/`: strip the prefix char, tokenize the
//    remainder, and trial-parse it with the same parser used by `haql-rs run`
//    (parse_args). parse_error==false => ExecDirect (execute as today).
//    parse_error==true  => NlTranslate (do NOT exec; ask the agent to
//    translate with kNlTranslateInstruction, show proposed flags, require y/n).
//  - Input NOT starting with `!`/`/`: fuzzy-match the leading command words
//    against kKnownPrefixes with Levenshtein distance <= kFuzzyThreshold.
//    On a close match => FuzzyPrompt ("did you mean <match>? [y/n]").
//    Answering "y" runs the SAME fallback as the `!`/`/` path: the corrected
//    tokens are strict-parsed, and on failure they go to NL-translate
//    (propose + y/n), never straight to chat. Chat happens only if the
//    user declines the translated proposal.
//    Otherwise => Chat.
//
// Pure decision function: never execs, never touches the network. The REPL
// layers (TUI / fallback / windows) own exec + agent + y/n prompting.
enum class RouteAction {
  ExecDirect,  // parsing succeeded — execute as today
  NlTranslate,  // `!`/`/` parsing failed — NL-translate path, never exec raw
  FuzzyPrompt,  // non-prefixed close to !run//run — prompt did-you-mean
  Chat         // route to chat as today
};

struct RouteResult {
  RouteAction action{RouteAction::Chat};
  // Set when action == FuzzyPrompt: the matched known prefix.
  std::string fuzzy_match;
  // Remainder tokens after stripping `!`/`/` (includes subcommand word,
  // e.g. {"run","-e","10"}). Set for ExecDirect/NlTranslate.
  std::vector<std::string> cli_tokens;
  // Trimmed original input.
  std::string trimmed;
};

// Known command prefixes for fuzzy matching.
inline const std::vector<std::string>& known_prefixes() {
  static const std::vector<std::string> k{"!run", "/run"};
  return k;
}

// System instruction for the NL-translate agent call. Must stay verbatim:
// tests and reviewers grep for it.
inline const char* nl_translate_instruction() {
  return "translate this into haql-rs run flags only, output flags as a "
         "single line, no prose.";
}

constexpr int kFuzzyThreshold = 2;

// Standard Levenshtein edit distance (case-sensitive, byte-wise).
std::size_t edit_distance(const std::string& lhs, const std::string& rhs);

// Pure router. Never execs.
RouteResult route_input(const std::string& raw_input);

// Trial-parse remainder tokens (including subcommand word, e.g.
// {"run","-e","10"}) with parse_args. Returns true when parsing succeeds
// (parse_error == false). Silences parse_args diagnostics.
bool try_parse_cli_tokens(const std::vector<std::string>& tokens_incl_sub);

// Tokenize a tail honouring '...' and "..." (same rules as the REPL).
std::vector<std::string> tokenize_cli_tail(const std::string& tail);

// Build corrected ["run", ...flags] tokens from a fuzzy-matched raw input.
// e.g. "pk run -e 10" -> {"run","-e","10"}; "run -e 10" -> {"run","-e","10"}.
std::vector<std::string> corrected_run_tokens(const std::string& raw_input);

// Outcome of answering "y" to a FuzzyPrompt ("did you mean <match>?").
// Pure decision function mirroring the `!`/`/` fallback exactly: a confirmed
// fuzzy command whose corrected tokens strict-parse goes to kExecute;
// anything else goes to kNlTranslate (show proposed flags, require y/n).
// There is deliberately no chat outcome here — chat happens only if the
// user declines the translated proposal.
enum class FuzzyYesOutcome { kExecute, kNlTranslate };

inline FuzzyYesOutcome fuzzy_confirm_outcome(
    const std::vector<std::string>& corrected_tokens_incl_sub) {
  return try_parse_cli_tokens(corrected_tokens_incl_sub)
             ? FuzzyYesOutcome::kExecute
             : FuzzyYesOutcome::kNlTranslate;
}

}  // namespace haql

#endif
