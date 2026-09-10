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
//
// Reasoning separation (Claude-style): `reasoning_content` / `reasoning` /
// `thinking` fields are a separate channel and are NEVER answer text. A body
// carrying only those fields is still "no text" — the message says so
// explicitly so users know to pick a non-reasoning model.
inline std::string describe_parse_problem(const std::string& trimmed_body) {
  if (trimmed_body.find("data:") == std::string::npos) {
    return "no SSE 'data:' lines in response body";
  }
  const bool has_thinking =
      trimmed_body.find("\"reasoning_content\"") != std::string::npos ||
      trimmed_body.find("\"reasoning\"") != std::string::npos ||
      trimmed_body.find("\"thinking\"") != std::string::npos ||
      trimmed_body.find("thinking_delta") != std::string::npos ||
      trimmed_body.find("reasoning_content") != std::string::npos;
  if (trimmed_body.find("\"content\"") != std::string::npos ||
      trimmed_body.find("\"text\"") != std::string::npos) {
    return "SSE 'content'/'text' fields present but all empty — model "
           "returned no text";
  }
  if (has_thinking) {
    return "SSE carried only reasoning/thinking deltas and no 'content'/'text' "
           "— model returned no answer text (use a non-reasoning model)";
  }
  return "SSE 'data:' lines present but no 'content'/'text' delta field";
}

// ── Content-Type-aware body handling ──────────────────────────────────
// The client always requests SSE ("stream":true on every chat/NL call), but
// some endpoints (custom HAQL_BASE_URL gateways, error pages) answer plain
// JSON or text. Never assume SSE: branch on the response Content-Type
// captured from the curl -D - header block.
inline std::string normalize_content_type(const std::string& raw_value) {
  std::string value = ai_response_trim(raw_value);
  for (std::string::size_type i = 0; i < value.size(); ++i) {
    const char ch = value[i];
    if (ch >= 'A' && ch <= 'Z') {
      value[i] = static_cast<char>(ch - 'A' + 'a');
    }
  }
  const std::string::size_type semi = value.find(';');
  if (semi != std::string::npos) {
    value = ai_response_trim(value.substr(0, semi));
  }
  return value;
}

inline bool is_sse_content_type(const std::string& normalized) {
  return normalized.find("text/event-stream") != std::string::npos;
}

// Parses a JSON string literal starting at `pos` (which must point at the
// opening quote). On success sets `val`/`end` (one past closing quote).
inline bool ai_response_scan_string(const std::string& body,
                                    std::string::size_type pos,
                                    std::string& val,
                                    std::string::size_type& end) {
  val.clear();
  if (pos >= body.size() || body[pos] != '"') {
    return false;
  }
  ++pos;
  while (pos < body.size()) {
    const char ch = body[pos];
    if (ch == '"') {
      end = pos + 1;
      return true;
    }
    if (ch != '\\' || pos + 1 >= body.size()) {
      if (ch == '\\') {
        return false;  // dangling backslash: not a valid literal
      }
      val += ch;
      ++pos;
      continue;
    }
    const char esc = body[pos + 1];
    switch (esc) {
      case '"': val += '"'; pos += 2; break;
      case '\\': val += '\\'; pos += 2; break;
      case '/': val += '/'; pos += 2; break;
      case 'b': val += '\b'; pos += 2; break;
      case 'f': val += '\f'; pos += 2; break;
      case 'n': val += '\n'; pos += 2; break;
      case 'r': val += '\r'; pos += 2; break;
      case 't': val += '\t'; pos += 2; break;
      case 'u': {
        if (pos + 5 >= body.size()) {
          return false;
        }
        unsigned int code = 0;
        for (std::string::size_type k = 2; k <= 5; ++k) {
          const char h = body[pos + k];
          code <<= 4U;
          if (h >= '0' && h <= '9') {
            code |= static_cast<unsigned int>(h - '0');
          } else if (h >= 'a' && h <= 'f') {
            code |= static_cast<unsigned int>(h - 'a' + 10);
          } else if (h >= 'A' && h <= 'F') {
            code |= static_cast<unsigned int>(h - 'A' + 10);
          } else {
            return false;
          }
        }
        // BMP escape (mirrors the REPL delta parser; no surrogate pairing).
        if (code < 0x80U) {
          val += static_cast<char>(code);
        } else if (code < 0x800U) {
          val += static_cast<char>(0xC0U | (code >> 6U));
          val += static_cast<char>(0x80U | (code & 0x3FU));
        } else {
          val += static_cast<char>(0xE0U | (code >> 12U));
          val += static_cast<char>(0x80U | ((code >> 6U) & 0x3FU));
          val += static_cast<char>(0x80U | (code & 0x3FU));
        }
        pos += 6;
        break;
      }
      default:
        return false;  // invalid escape: not a valid literal here
    }
  }
  return false;  // unterminated
}

// Scans `body` for the first `"key": "string"` value. Non-string values
// (arrays, objects, numbers, null) are skipped so the scan keeps looking.
// Returns true and sets `out` on success.
inline bool ai_response_extract_string(const std::string& body,
                                       const std::string& key,
                                       std::string& out) {
  const std::string needle = "\"" + key + "\"";
  std::string::size_type scan = 0;
  while (scan < body.size()) {
    const std::string::size_type found = body.find(needle, scan);
    if (found == std::string::npos) {
      return false;
    }
    scan = found + 1;
    std::string::size_type pos = found + needle.size();
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' ||
                                 body[pos] == '\r' || body[pos] == '\n')) {
      ++pos;
    }
    if (pos >= body.size() || body[pos] != ':') {
      continue;
    }
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' ||
                                 body[pos] == '\r' || body[pos] == '\n')) {
      ++pos;
    }
    if (pos >= body.size() || body[pos] != '"') {
      continue;
    }
    std::string::size_type end = pos;
    if (ai_response_scan_string(body, pos, out, end)) {
      return true;
    }
  }
  return false;
}

// Extracts answer text from a non-streaming JSON body. Prefers "content"
// (OpenAI `choices[].message.content`), then "text" (Anthropic
// `content[].text`, where "content" itself is an array and is skipped).
// Returns "" when no usable field exists.
//
// Reasoning separation: `reasoning_content` / `reasoning` / `thinking` are
// NEVER answers (Claude streams thinking_delta separately from text_delta).
// A reasoning-only body extracts to "" so the caller reports a Parse error
// instead of presenting chain-of-thought as the reply.
inline std::string extract_plain_json_answer(const std::string& body) {
  std::string out;
  if (ai_response_extract_string(body, "content", out) && !out.empty()) {
    return out;
  }
  out.clear();
  if (ai_response_extract_string(body, "text", out) && !out.empty()) {
    return out;
  }
  return "";
}

inline std::string describe_non_sse_problem(
    const std::string& content_type) {
  return "response is not SSE (Content-Type: " +
         (content_type.empty() ? std::string("unknown") : content_type) +
         ") and has no 'content'/'text' field";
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
// `content_type` is the normalized response Content-Type ("", when unknown,
// preserves the legacy SSE-assuming messages). Callers must pass the FULL
// response body — never a leftover fragment — so the message can surface
// what the server actually returned.
inline ApiError classify_empty_answer(int http_code,
                                      const std::string& raw_pending,
                                      const std::string& hint,
                                      const std::string& content_type = "") {
  const std::string trimmed = ai_response_trim(raw_pending);
  if (is_success_status(http_code)) {
    if (!content_type.empty() && !is_sse_content_type(content_type)) {
      ApiError err;
      err.kind = ApiErrorKind::Parse;
      err.message = "Got " + std::to_string(http_code) +
                    " but couldn't parse response: " +
                    describe_non_sse_problem(content_type) +
                    ". Raw body: " + ai_response_snippet(trimmed);
      return err;
    }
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

// Pure glue for the client's answer.empty() path. Non-SSE bodies get one
// plain-JSON extraction attempt; anything still empty becomes an ApiError
// whose message carries the full body for debugging.
struct EmptyResolve {
  bool answered{false};
  std::string answer;
  ApiError error;
};

inline EmptyResolve resolve_empty_response(int http_code,
                                           const std::string& body,
                                           const std::string& content_type,
                                           const std::string& hint) {
  EmptyResolve out;
  if (!content_type.empty() && !is_sse_content_type(content_type)) {
    const std::string plain = extract_plain_json_answer(body);
    if (!plain.empty()) {
      out.answered = true;
      out.answer = plain;
      return out;
    }
  }
  out.answered = false;
  out.error = classify_empty_answer(http_code, body, hint, content_type);
  return out;
}

}  // namespace haql

#endif
