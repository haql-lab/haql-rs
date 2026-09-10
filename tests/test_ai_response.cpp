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

  // ── Content-Type handling (Prompt B) ──────────────────────────────
  {
    check(normalize_content_type("text/event-stream") == "text/event-stream",
          "ct already normalized");
    check(normalize_content_type("text/event-stream; charset=utf-8") ==
              "text/event-stream",
          "ct strips parameters");
    check(normalize_content_type("  Application/JSON ; charset=UTF-8 ") ==
              "application/json",
          "ct lowercases and trims");
    check(normalize_content_type("") == "", "ct empty stays empty");
  }
  {
    check(is_sse_content_type("text/event-stream"), "sse ct detected");
    check(is_sse_content_type("text/event-stream; charset=utf-8"),
          "sse ct with params detected");
    check(!is_sse_content_type("application/json"), "json ct is not sse");
    check(!is_sse_content_type("text/html"), "html ct is not sse");
    check(!is_sse_content_type(""), "unknown ct is not sse");
  }
  // Plain-JSON extraction across provider shapes.
  {
    const std::string openai =
        "{\"id\":\"x\",\"choices\":[{\"message\":{\"content\":\"hello "
        "there\"}}]}";
    check(extract_plain_json_answer(openai) == "hello there",
          "openai non-streaming content extracted");
  }
  {
    const std::string anthropic =
        "{\"content\":[{\"text\":\"hi back\"}],\"model\":\"m\"}";
    check(extract_plain_json_answer(anthropic) == "hi back",
          "anthropic non-streaming text extracted");
  }
  {
    check(extract_plain_json_answer("not json at all") == "",
          "junk body extracts nothing");
    check(extract_plain_json_answer("{\"choices\":[]}") == "",
          "json without fields extracts nothing");
    check(extract_plain_json_answer("{\"content\":\"\"}") == "",
          "empty content extracts nothing");
  }
  // End-to-end glue: non-SSE JSON with an answer resolves without error.
  {
    const EmptyResolve r = resolve_empty_response(
        200, "{\"choices\":[{\"message\":{\"content\":\"done\"}}]}",
        "application/json", "");
    check(r.answered, "json body with content answers");
    check(r.answer == "done", "json answer text kept");
  }
  // Non-SSE JSON without fields: Parse error names the content type and
  // surfaces the FULL body (never an SSE-specific complaint).
  {
    const std::string body =
        "{\"error\":{\"message\":\"boom happened here\"}}";
    const EmptyResolve r =
        resolve_empty_response(200, body, "application/json", "");
    check(!r.answered, "fieldless json does not answer");
    check(r.error.kind == ApiErrorKind::Parse, "fieldless json => Parse");
    check(r.error.message.find("application/json") != std::string::npos,
          "parse error names the content type");
    check(r.error.message.find("boom happened here") != std::string::npos,
          "parse error surfaces the full body");
    check(r.error.message.find("no SSE 'data:'") == std::string::npos,
          "non-sse error never blames missing SSE lines");
  }
  // Unknown/missing Content-Type keeps the legacy SSE-assuming path.
  {
    const EmptyResolve r =
        resolve_empty_response(200, "garbage", "", "");
    check(!r.answered, "unknown ct garbage does not answer");
    check(r.error.message.find("no SSE 'data:'") != std::string::npos,
          "unknown ct keeps legacy SSE message");
  }
  // Classifier honors an explicit non-SSE content type directly.
  {
    const ApiError err =
        classify_empty_answer(200, "plain failure text", "", "text/plain");
    check(err.kind == ApiErrorKind::Parse, "text/plain => Parse kind");
    check(err.message.find("text/plain") != std::string::npos,
          "error names the content type");
    check(err.message.find("plain failure text") != std::string::npos,
          "error surfaces the body text");
  }

  // ── Reasoning separation (Claude-style) ─────────────────────────────
  // Thinking is NEVER answer text. A reasoning-only body extracts to ""
  // so the caller reports a Parse error instead of leaking
  // chain-of-thought ("We need to respond politely…") as the reply.
  {
    check(extract_plain_json_answer(
              "{\"reasoning_content\":\"thought here\"}") == "",
          "reasoning_content is not an answer");
    check(extract_plain_json_answer("{\"reasoning\":\"r1\"}") == "",
          "reasoning is not an answer");
    check(extract_plain_json_answer("{\"thinking\":\"t\"}") == "",
          "thinking is not an answer");
    // Real content still extracts normally.
    check(extract_plain_json_answer(
              "{\"content\":\"hi\",\"reasoning_content\":\"think\"}") == "hi",
          "content still extracts with thinking present");
  }
  {
    // Stream of data lines whose content fields are all empty: the error
    // must say the model returned no text, not blame missing fields.
    const std::string body =
        "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\","
        "\"content\":\"\"}}]}\n\n";
    const ApiError err = classify_empty_answer(200, body, "");
    check(err.kind == ApiErrorKind::Parse, "all-empty deltas => Parse kind");
    check(err.message.find("all empty") != std::string::npos,
          "all-empty error says fields were empty");
  }
  {
    // Same via the end-to-end glue with a JSON content type: reasoning-only
    // must NOT answer — it is a Parse error naming the reasoning problem.
    const EmptyResolve r = resolve_empty_response(
        200, "{\"choices\":[{\"message\":{\"reasoning_content\":\"plan\"}}]}",
        "application/json", "");
    check(!r.answered, "reasoning-only json does not answer");
    check(r.error.kind == ApiErrorKind::Parse, "reasoning-only => Parse");
  }
  {
    // SSE carrying only reasoning deltas reports no answer text (never the
    // thinking itself).
    const std::string body =
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan "
        "here\"}}]}\n\n";
    const ApiError err = classify_empty_answer(200, body, "");
    check(err.kind == ApiErrorKind::Parse, "reasoning-only SSE => Parse");
    check(err.message.find("reasoning") != std::string::npos ||
              err.message.find("thinking") != std::string::npos,
          "reasoning-only error names the thinking channel");
  }

  if (failures == 0) {
    std::cout << "All ai_response tests passed.\n";
  } else {
    std::cerr << failures << " ai_response test(s) FAILED.\n";
  }
  return failures;
}
