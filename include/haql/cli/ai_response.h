#ifndef HAQL_CLI_AI_RESPONSE_H
#define HAQL_CLI_AI_RESPONSE_H

// Post-HTTP error model for the haql-rs CLI client.
//
// Root cause it exists to fix: a 200 response whose body did not match the
// expected SSE schema (no `content`/`text` delta) left `answer` empty, and
// the shared `answer.empty()` handler reported it as
// "API request failed (HTTP 200)" — a transport message for a transport
// success. The failure was JSON parse / schema validation, not transport.
//
// Split, explicitly:
//  - TransportError     — non-2xx status, timeout, connection failure.
//                         Message: "API request failed (HTTP <code>)".
//  - ResponseParseError — 2xx status but the body doesn't match the expected
//                         schema. Message includes the parse problem and a
//                         truncated raw body for debugging:
//                         "Got <code> but couldn't parse response:
//                          <problem>. Raw body: <first 300 chars>".
//
// Rule: a 2xx status must never reach the TransportError message path.
// Pure header-only helpers so tests can feed synthetic responses without
// network access.

#include <string>

namespace haql {

enum class ApiErrorKind { None, Transport, Parse };

struct ApiError {
  ApiErrorKind kind{ApiErrorKind::None};
  std::string message;
};

inline bool is_success_status(int http_code) {
  return http_code >= 200 && http_code < 300;
}

inline std::string ai_response_trim(const std::string& value) {
  const std::string::size_type first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const std::string::size_type last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

inline std::string ai_response_snippet(const std::string& trimmed,
                                       std::size_t max_chars = 300) {
  if (trimmed.size() <= max_chars) {
    return trimmed;
  }
  return trimmed.substr(0, max_chars) + "...";
}

// Plays the role of the "parse exception" in ResponseParseError messages:
// why SSE/JSON extraction produced no answer text.
inline std::string describe_parse_problem(const std::string& trimmed_body) {
  if (trimmed_body.find("data:") == std::string::npos) {
    return "no SSE 'data:' lines in response body";
  }
  return "SSE 'data:' lines present but no 'content'/'text' delta field";
}

inline ApiError make_transport_error(int http_code, const std::string& detail,
                                     const std::string& hint) {
  ApiError err;
  err.kind = ApiErrorKind::Transport;
  err.message =
      "API request failed (HTTP " + std::to_string(http_code) + ")";
  if (!detail.empty()) {
    err.message += ": " + detail;
  }
  if (!hint.empty()) {
    err.message += "\n" + hint;
  }
  return err;
}

inline ApiError make_parse_error(int http_code, const std::string& raw_body) {
  const std::string trimmed = ai_response_trim(raw_body);
  ApiError err;
  err.kind = ApiErrorKind::Parse;
  err.message = "Got " + std::to_string(http_code) +
                " but couldn't parse response: " +
                describe_parse_problem(trimmed) +
                ". Raw body: " + ai_response_snippet(trimmed);
  return err;
}

// Central classifier for the `answer.empty()` path. `hint` is only used for
// TransportError (pass "" when there is none). Never maps 2xx to transport.
inline ApiError classify_empty_answer(int http_code,
                                      const std::string& raw_pending,
                                      const std::string& hint) {
  const std::string trimmed = ai_response_trim(raw_pending);
  if (is_success_status(http_code)) {
    return make_parse_error(http_code, trimmed);
  }
  if (http_code != 0) {
    return make_transport_error(http_code, ai_response_snippet(trimmed), hint);
  }
  if (trimmed.empty()) {
    ApiError err;
    err.kind = ApiErrorKind::Transport;
    err.message = "empty response from API (no body, no stream)";
    return err;
  }
  ApiError err;
  err.kind = ApiErrorKind::Parse;
  err.message = "could not parse API response: " + ai_response_snippet(trimmed);
  return err;
}

}  // namespace haql

#endif
