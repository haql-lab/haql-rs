#include "haql/cli/ai_response.h"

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
  // ── status classifier boundaries ──────────────────────────────────
  check(!is_success_status(199), "199 is not success");
  check(is_success_status(200), "200 is success");
  check(is_success_status(299), "299 is success");
  check(!is_success_status(300), "300 is not success");
  check(!is_success_status(0), "0 is not success");

  // ── core regression: 200 + malformed/unexpected body ──────────────
  // Simulates a 200 whose SSE lines carry an unexpected schema (no
  // `content`/`text` delta), which left `answer` empty and used to be
  // reported as "API request failed (HTTP 200)".
  {
    const std::string body =
        "data: {\"unexpected\":\"schema\"}\n\ndata: {\"choices\":[]}\n\n";
    const ApiError err = classify_empty_answer(200, body, "");
    check(err.kind == ApiErrorKind::Parse, "200 malformed => Parse kind");
    check(err.kind != ApiErrorKind::Transport,
          "200 malformed is never Transport");
    check(err.message.find("Got 200") != std::string::npos,
          "parse message names the 200 status");
    check(err.message.find("couldn't parse") != std::string::npos,
          "parse message says couldn't parse");
    check(err.message.find("Raw body:") != std::string::npos,
          "parse message includes raw body");
    check(err.message.find("unexpected") != std::string::npos,
          "parse message shows truncated body content");
    check(err.message.find("API request failed") == std::string::npos,
          "200 malformed never says API request failed");
  }
  // 200 + non-SSE JSON body.
  {
    const std::string body = "{\"choices\":[]}";
    const ApiError err = classify_empty_answer(200, body, "");
    check(err.kind == ApiErrorKind::Parse, "200 non-SSE => Parse kind");
    check(err.message.find("no SSE 'data:'") != std::string::npos,
          "non-SSE problem names missing data lines");
    check(err.message.find("API request failed") == std::string::npos,
          "200 non-SSE never says API request failed");
  }
  // 200 + empty body.
  {
    const ApiError err = classify_empty_answer(200, "", "");
    check(err.kind == ApiErrorKind::Parse, "200 empty => Parse kind");
    check(err.message.find("Got 200") != std::string::npos,
          "200 empty names the status");
    check(err.message.find("API request failed") == std::string::npos,
          "200 empty never says API request failed");
  }
  // No 2xx status may ever reach the TransportError message path.
  {
    bool clean = true;
    for (int code = 200; code < 300; ++code) {
      const ApiError err = classify_empty_answer(code, "garbage", "");
      if (err.kind == ApiErrorKind::Transport ||
          err.message.find("API request failed") != std::string::npos) {
        clean = false;
        break;
      }
    }
    check(clean, "no 2xx reaches TransportError path");
  }
  // Long body is truncated to the first 300 chars.
  {
    const std::string body(500, 'x');
    const ApiError err = classify_empty_answer(200, body, "");
    check(err.message.find(std::string(300, 'x')) != std::string::npos,
          "parse message keeps first 300 chars");
    check(err.message.find(std::string(301, 'x')) == std::string::npos,
          "parse message truncates past 300 chars");
  }

  // ── TransportError path unchanged for real failures ───────────────
  {
    const ApiError err = classify_empty_answer(401, "denied", "HINT");
    check(err.kind == ApiErrorKind::Transport, "401 => Transport kind");
    check(err.message.find("API request failed (HTTP 401)") !=
              std::string::npos,
          "401 keeps transport message");
    check(err.message.find("denied") != std::string::npos,
          "401 keeps body detail");
    check(err.message.find("HINT") != std::string::npos, "401 keeps hint");
  }
  {
    const ApiError err = classify_empty_answer(429, "", "HINT");
    check(err.kind == ApiErrorKind::Transport, "429 => Transport kind");
    check(err.message.find("API request failed (HTTP 429)") !=
              std::string::npos,
          "429 keeps transport message");
  }
  {
    const ApiError err = classify_empty_answer(500, "oops", "");
    check(err.kind == ApiErrorKind::Transport, "500 => Transport kind");
    check(err.message.find("API request failed (HTTP 500)") !=
              std::string::npos,
          "500 keeps transport message");
  }
  // Unknown status with no body keeps the legacy empty message.
  {
    const ApiError err = classify_empty_answer(0, "   ", "");
    check(err.message.find("empty response from API") != std::string::npos,
          "code 0 empty keeps legacy message");
  }

  if (failures == 0) {
    std::cout << "All ai_response tests passed.\n";
  } else {
    std::cerr << failures << " ai_response test(s) FAILED.\n";
  }
  return failures;
}
