/// haql-rs interactive chat TUI — opencode / claude-code style.
///
/// Zero-dependency: ANSI escapes + POSIX termios only. No ncurses/readline.
/// TTY      -> alternate screen, transcript + hint bar + input box.
/// Non-TTY  -> plain line loop (pipes / CI keep working).
/// _WIN32   -> plain line loop (no termios).

#include "haql/cli/repl.h"

#include "haql/cli/cli.h"
#include "haql/cli/markdown.h"
#include "haql/cli/predict.h"
#include "haql/cli/router.h"
#include "haql/cli/ai_response.h"
#include "haql/cli/run.h"
#include "haql/cli/status.h"
#include "haql/cli/terminal.h"
#include "haql/cli/validate.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace haql {
namespace {

// ── ANSI ────────────────────────────────────────────────────────────────
[[maybe_unused]] constexpr const char* kReset = "\033[0m";
[[maybe_unused]] constexpr const char* kBold = "\033[1m";
[[maybe_unused]] constexpr const char* kDim = "\033[2m";
[[maybe_unused]] constexpr const char* kMagenta = "\033[35m";
[[maybe_unused]] constexpr const char* kBoldMagenta = "\033[1;35m";
[[maybe_unused]] constexpr const char* kGreen = "\033[32m";
[[maybe_unused]] constexpr const char* kYellow = "\033[33m";
[[maybe_unused]] constexpr const char* kRed = "\033[31m";
[[maybe_unused]] constexpr const char* kCyan = "\033[36m";
[[maybe_unused]] constexpr const char* kAccent = "\033[38;2;91;58;153m";  // badge purple
[[maybe_unused]] constexpr const char* kAltOn = "\033[?1049h\033[H";
[[maybe_unused]] constexpr const char* kAltOff = "\033[?1049l";
[[maybe_unused]] constexpr const char* kMouseOn = "\033[?1000h\033[?1006h";
[[maybe_unused]] constexpr const char* kMouseOff = "\033[?1006l\033[?1000l";
[[maybe_unused]] constexpr const char* kMark = "≡";  // strata: brand mark

// Banner-style gate for all CLI chrome: color only when NO_COLOR is unset.
// (The TUI itself already requires a TTY; line-mode loops combine this with
// an isatty(stdout) check via cli_color_on below.)
[[maybe_unused]] bool term_color_on() {
  const char* no_color = std::getenv("NO_COLOR");
  return no_color == nullptr || no_color[0] == '\0';
}

[[maybe_unused]] bool cli_color_on() {
  if (!term_color_on()) {
    return false;
  }
#if defined(_WIN32)
  return ::_isatty(::_fileno(stdout)) != 0;
#else
  return ::isatty(STDOUT_FILENO) != 0;
#endif
}

// Strip ANSI CSI sequences (SGR etc.) for NO_COLOR / non-TTY output.
[[maybe_unused]] std::string strip_ansi(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  std::string::size_type i = 0;
  while (i < s.size()) {
    const unsigned char ch = static_cast<unsigned char>(s[i]);
    if (ch == 0x1BU && i + 1 < s.size() && s[i + 1] == '[') {
      i += 2;
      while (i < s.size()) {
        const unsigned char mid = static_cast<unsigned char>(s[i]);
        ++i;
        if (mid >= 0x40U && mid <= 0x7EU) {
          break;
        }
      }
      continue;
    }
    out += s[i];
    ++i;
  }
  return out;
}

// ── Small helpers ───────────────────────────────────────────────────────
[[maybe_unused]] std::string trim_ws(const std::string& str) {
  const std::string::size_type first = str.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const std::string::size_type last = str.find_last_not_of(" \t\r\n");
  return str.substr(first, last - first + 1);
}

[[maybe_unused]] bool starts_with(const std::string& str,
                                  const std::string& prefix) {
  return str.size() >= prefix.size() &&
         str.compare(0, prefix.size(), prefix) == 0;
}

// Visible width ignoring CSI sequences (SGR etc).
[[maybe_unused]] std::size_t visible_len(const std::string& str) {
  std::size_t width = 0;
  std::size_t pos = 0;
  while (pos < str.size()) {
    const unsigned char ch = static_cast<unsigned char>(str[pos]);
    if (ch == 0x1BU && pos + 1 < str.size() && str[pos + 1] == '[') {
      pos += 2;
      while (pos < str.size()) {
        const unsigned char mid = static_cast<unsigned char>(str[pos]);
        ++pos;
        if (mid >= 0x40U && mid <= 0x7EU) {
          break;
        }
      }
      continue;
    }
    // Skip UTF-8 continuation bytes for width purposes.
    if ((ch & 0xC0U) != 0x80U) {
      ++width;
    }
    ++pos;
  }
  return width;
}

[[maybe_unused]] bool is_word_char(char ch) {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
         (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.' ||
         ch == '/';
}

// Greedy word wrap of plain text (no ANSI inside) to `width` columns.
[[maybe_unused]] std::vector<std::string> wrap_plain(
    const std::string& text, std::size_t width) {
  if (width < 20) {
    width = 20;
  }
  std::vector<std::string> out;
  // Split on explicit newlines first.
  std::vector<std::string> logical;
  {
    std::string::size_type scan = 0;
    while (true) {
      const std::string::size_type nl = text.find('\n', scan);
      if (nl == std::string::npos) {
        logical.push_back(text.substr(scan));
        break;
      }
      logical.push_back(text.substr(scan, nl - scan));
      scan = nl + 1;
    }
  }
  for (const std::string& para : logical) {
    if (para.empty()) {
      out.emplace_back("");
      continue;
    }
    std::string::size_type word_begin = 0;
    std::string cur;
    while (true) {
      std::string::size_type word_end = para.find(' ', word_begin);
      if (word_end == std::string::npos) {
        word_end = para.size();
      }
      const std::string word = para.substr(word_begin, word_end - word_begin);
      if (cur.empty()) {
        if (word.size() <= width) {
          cur = word;
        } else {
          // Hard-split an overlong word (UTF-8 safe).
          std::string::size_type cut = 0;
          while (cut < word.size()) {
            std::string::size_type next = cut + width;
            if (next >= word.size()) {
              cur = word.substr(cut);
              break;
            }
            while (next > cut &&
                   (static_cast<unsigned char>(word[next]) & 0xC0U) == 0x80U) {
              --next;
            }
            if (next == cut) {
              next = cut + width;  // degenerate, accept split
            }
            out.push_back(word.substr(cut, next - cut));
            cut = next;
          }
        }
      } else if (cur.size() + 1 + word.size() <= width) {
        cur += " ";
        cur += word;
      } else {
        out.push_back(cur);
        cur.clear();
        if (word.size() <= width) {
          cur = word;
        } else {
          std::string::size_type cut = 0;
          while (cut < word.size()) {
            std::string::size_type next = cut + width;
            if (next >= word.size()) {
              cur = word.substr(cut);
              break;
            }
            while (next > cut &&
                   (static_cast<unsigned char>(word[next]) & 0xC0U) == 0x80U) {
              --next;
            }
            if (next == cut) {
              next = cut + width;
            }
            out.push_back(word.substr(cut, next - cut));
            cut = next;
          }
        }
      }
      if (word_end == para.size()) {
        break;
      }
      word_begin = word_end + 1;
    }
    out.push_back(cur);
  }
  return out;
}

// Split `!run`-style tail into argv tokens, honouring '...' and "...".
[[maybe_unused]] std::vector<std::string> tokenize(const std::string& tail) {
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

[[maybe_unused]] std::string json_escape(const std::string& str) {
  std::string out;
  out.reserve(str.size() + 8);
  for (char raw : str) {
    const unsigned char ch = static_cast<unsigned char>(raw);
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20U) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x",
                        static_cast<unsigned int>(ch));
          out += buf;
        } else {
          out += raw;
        }
        break;
    }
  }
  return out;
}

[[maybe_unused]] void encode_utf8(std::string& out, unsigned int code) {
  if (code < 0x80U) {
    out += static_cast<char>(code);
  } else if (code < 0x800U) {
    out += static_cast<char>(0xC0U | (code >> 6U));
    out += static_cast<char>(0x80U | (code & 0x3FU));
  } else {
    out += static_cast<char>(0xE0U | (code >> 12U));
    out += static_cast<char>(0x80U | ((code >> 6U) & 0x3FU));
    out += static_cast<char>(0x80U | (code & 0x3FU));
  }
}

[[maybe_unused]] unsigned int hex_val(char ch) {
  if (ch >= '0' && ch <= '9') {
    return static_cast<unsigned int>(ch - '0');
  }
  if (ch >= 'a' && ch <= 'f') {
    return static_cast<unsigned int>(ch - 'a' + 10);
  }
  if (ch >= 'A' && ch <= 'F') {
    return static_cast<unsigned int>(ch - 'A' + 10);
  }
  return 0;
}

// Extract `"key": "string"` (unescaped) or nullopt when null/absent.
[[maybe_unused]] std::optional<std::string> extract_json_string(
    const std::string& payload, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const std::string::size_type found = payload.find(needle);
  if (found == std::string::npos) {
    return std::nullopt;
  }
  std::string::size_type pos = found + needle.size();
  while (pos < payload.size() &&
         (payload[pos] == ' ' || payload[pos] == '\t' || payload[pos] == '\r' ||
          payload[pos] == '\n')) {
    ++pos;
  }
  if (pos >= payload.size() || payload[pos] != ':') {
    return std::nullopt;
  }
  ++pos;
  while (pos < payload.size() &&
         (payload[pos] == ' ' || payload[pos] == '\t' || payload[pos] == '\r' ||
          payload[pos] == '\n')) {
    ++pos;
  }
  if (pos >= payload.size()) {
    return std::nullopt;
  }
  if (payload.compare(pos, 4, "null") == 0) {
    return std::nullopt;
  }
  if (payload[pos] != '"') {
    return std::nullopt;
  }
  ++pos;
  std::string out;
  while (pos < payload.size()) {
    const char ch = payload[pos];
    if (ch == '"') {
      return out;
    }
    if (ch != '\\' || pos + 1 >= payload.size()) {
      out += ch;
      ++pos;
      continue;
    }
    const char esc = payload[pos + 1];
    switch (esc) {
      case '"':
        out += '"';
        pos += 2;
        break;
      case '\\':
        out += '\\';
        pos += 2;
        break;
      case '/':
        out += '/';
        pos += 2;
        break;
      case 'b':
        out += '\b';
        pos += 2;
        break;
      case 'f':
        out += '\f';
        pos += 2;
        break;
      case 'n':
        out += '\n';
        pos += 2;
        break;
      case 'r':
        out += '\r';
        pos += 2;
        break;
      case 't':
        out += '\t';
        pos += 2;
        break;
      case 'u':
        if (pos + 5 < payload.size()) {
          const unsigned int code =
              (hex_val(payload[pos + 2]) << 12U) |
              (hex_val(payload[pos + 3]) << 8U) |
              (hex_val(payload[pos + 4]) << 4U) | hex_val(payload[pos + 5]);
          encode_utf8(out, code);
          pos += 6;
        } else {
          return out;
        }
        break;
      default:
        out += esc;
        pos += 2;
        break;
    }
  }
  return out;
}

// ── License helpers ─────────────────────────────────────────────────────
[[maybe_unused]] std::vector<unsigned char> license_pubkey() {
  return std::vector<unsigned char>(kHaqlLicensePubKey,
                                    kHaqlLicensePubKey + 32);
}

[[maybe_unused]] bool licensed_ok(std::string& detail_out,
                                  std::string& hwid_out) {
  hwid_out = license::get_hwid();
  const license::LicenseResult res =
      license::validate_customer_license(license_pubkey());
  detail_out = res.detail;
  return res.status == license::LicenseStatus::Valid;
}

[[maybe_unused]] bool save_license_key(const std::string& key,
                                       std::string& msg_out) {
  const license::LicenseResult verified =
      license::validate_license(key, license_pubkey());
  if (verified.status != license::LicenseStatus::Valid) {
    msg_out = "License invalid: " + verified.detail;
    return false;
  }
  const char* home = std::getenv("HOME");
  const std::string home_str = (home != nullptr) ? home : ".";
  const std::string dir = home_str + "/.haql";
  std::error_code dir_ec;
  std::filesystem::create_directories(dir, dir_ec);
  if (dir_ec) {
    msg_out = "Cannot create " + dir + ": " + dir_ec.message();
    return false;
  }
  const std::string path = dir + "/license.key";
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    msg_out = "Cannot write " + path;
    return false;
  }
  out << key << "\n";
  out.close();
#if !defined(_WIN32)
  ::chmod(path.c_str(), 0600);
#endif
  msg_out = "Activated — " + verified.detail + " (saved to " + path + ")";
  return true;
}

// ── AI provider ─────────────────────────────────────────────────────────
[[maybe_unused]] std::string lower_of(const std::string& str);  // defined below

struct Provider {
  std::string name;  // "openai", "deepseek", ... or "unknown"/"custom"
  std::string url;
  std::string model;
  bool anthropic = false;  // true = native Anthropic protocol
};

[[maybe_unused]] bool provider_by_name(const std::string& name,
                                       Provider& out) {
  if (name == "anthropic") {
    out = Provider{"anthropic", "https://api.anthropic.com/v1/messages",
                   "claude-sonnet-4-20250514", true};
    return true;
  }
  if (name == "openai") {
    out = Provider{"openai", "https://api.openai.com/v1/chat/completions",
                   "gpt-4o", false};
    return true;
  }
  if (name == "deepseek") {
    out = Provider{"deepseek", "https://api.deepseek.com/chat/completions",
                   "deepseek-chat", false};
    return true;
  }
  if (name == "openrouter") {
    out = Provider{"openrouter",
                   "https://openrouter.ai/api/v1/chat/completions",
                   "anthropic/claude-sonnet-4", false};
    return true;
  }
  if (name == "groq") {
    out = Provider{"groq", "https://api.groq.com/openai/v1/chat/completions",
                   "openai/gpt-oss-120b", false};
    return true;
  }
  if (name == "xai") {
    out = Provider{"xai", "https://api.x.ai/v1/chat/completions", "grok-3",
                   false};
    return true;
  }
  if (name == "gemini") {
    out = Provider{
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "gemini-2.0-flash", false};
    return true;
  }
  if (name == "mistral") {
    out = Provider{"mistral", "https://api.mistral.ai/v1/chat/completions",
                   "mistral-large-latest", false};
    return true;
  }
  if (name == "perplexity") {
    out = Provider{"perplexity", "https://api.perplexity.ai/chat/completions",
                   "sonar", false};
    return true;
  }
  if (name == "fireworks") {
    out = Provider{"fireworks",
                   "https://api.fireworks.ai/inference/v1/chat/completions",
                   "accounts/fireworks/models/llama-v3p1-70b-instruct", false};
    return true;
  }
  if (name == "huggingface") {
    out = Provider{"huggingface",
                   "https://router.huggingface.co/v1/chat/completions",
                   "meta-llama/Llama-3.3-70B-Instruct", false};
    return true;
  }
  if (name == "nvidia") {
    out = Provider{"nvidia",
                   "https://integrate.api.nvidia.com/v1/chat/completions",
                   "meta/llama-3.3-70b-instruct", false};
    return true;
  }
  return false;
}

[[maybe_unused]] std::string provider_list() {
  return "anthropic, openai, deepseek, openrouter, groq, xai, gemini, "
         "mistral, perplexity, fireworks, huggingface, nvidia";
}

// Persisted UI prefs (provider + model). The API key is NEVER stored here.
[[maybe_unused]] std::string repl_config_path() {
  const char* home = std::getenv("HOME");
  const std::string home_str = (home != nullptr) ? home : ".";
  return home_str + "/.local/share/haql/config";
}

[[maybe_unused]] void load_repl_config(std::string& provider_out,
                                       std::string& model_out) {
  provider_out.clear();
  model_out.clear();
  std::ifstream in(repl_config_path());
  if (!in) {
    return;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (starts_with(line, "provider=")) {
      provider_out = trim_ws(line.substr(9));
    } else if (starts_with(line, "model=")) {
      model_out = trim_ws(line.substr(6));
    }
  }
}

[[maybe_unused]] void save_repl_config(const std::string& provider,
                                       const std::string& model) {
  const std::string path = repl_config_path();
  const std::string::size_type slash = path.find_last_of('/');
  if (slash != std::string::npos) {
    std::error_code dir_ec;
    std::filesystem::create_directories(path.substr(0, slash), dir_ec);
  }
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    return;
  }
  out << "provider=" << provider << "\nmodel=" << model << "\n";
}

// Persisted AI API key (separate 0600 file — never in the shared config).
// Env HAQL_API_KEY always wins when set; the file is a fallback so `/key`
// survives restarts.
[[maybe_unused]] std::string api_key_file_path() {
  const char* home = std::getenv("HOME");
  const std::string home_str = (home != nullptr) ? home : ".";
  return home_str + "/.local/share/haql/api_key";
}

[[maybe_unused]] std::string load_saved_api_key() {
  std::ifstream in(api_key_file_path());
  if (!in) {
    return "";
  }
  std::string key;
  if (!std::getline(in, key)) {
    return "";
  }
  key = trim_ws(key);
  if (key.empty() || key.size() > 512) {
    return "";
  }
  return key;
}

[[maybe_unused]] bool save_api_key_file(const std::string& key) {
  const std::string trimmed = trim_ws(key);
  if (trimmed.empty() || trimmed.size() > 512) {
    return false;
  }
  const std::string path = api_key_file_path();
  const std::string::size_type slash = path.find_last_of('/');
  if (slash != std::string::npos) {
    std::error_code dir_ec;
    std::filesystem::create_directories(path.substr(0, slash), dir_ec);
    if (dir_ec) {
      return false;
    }
  }
  {
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
      return false;
    }
    out << trimmed << "\n";
    out.close();
    if (!out) {
      return false;
    }
  }
#if !defined(_WIN32)
  ::chmod(path.c_str(), 0600);
#endif
  return true;
}

[[maybe_unused]] std::string initial_api_key() {
  const char* env = std::getenv("HAQL_API_KEY");
  if (env != nullptr && *env != '\0') {
    return env;
  }
  return load_saved_api_key();
}

struct CatalogEntry {
  const char* id;
  const char* note;
};

// Curated model list per provider — the user picks, nothing is auto-chosen
// beyond the catalog default (entry 1) when they never pick.
[[maybe_unused]] std::vector<CatalogEntry> provider_models(
    const std::string& pname) {
  if (pname == "deepseek") {
    return {{"deepseek-chat", "general"}, {"deepseek-reasoner", "reasoning"}};
  }
  if (pname == "openai") {
    return {{"gpt-4o", "flagship"}, {"gpt-4o-mini", "cheap + fast"},
            {"gpt-4.1", "newest"}, {"gpt-4.1-mini", "cheap"}};
  }
  if (pname == "anthropic") {
    return {{"claude-sonnet-4-20250514", "flagship"},
            {"claude-3-7-sonnet-20250219", "previous gen"},
            {"claude-3-5-haiku-20241022", "cheap + fast"}};
  }
  if (pname == "openrouter") {
    return {{"anthropic/claude-sonnet-4", "flagship"},
            {"openai/gpt-4o", "flagship"},
            {"deepseek/deepseek-chat", "cheap"},
            {"meta-llama/llama-3.3-70b-instruct", "open"}};
  }
  if (pname == "groq") {
    return {{"openai/gpt-oss-120b", "flagship"},
            {"openai/gpt-oss-20b", "fast"},
            {"allam-2-7b", "arabic, small"}};
  }
  if (pname == "xai") {
    return {{"grok-3", "flagship"}, {"grok-3-mini", "cheap + fast"}};
  }
  if (pname == "gemini") {
    return {{"gemini-2.0-flash", "flagship"},
            {"gemini-1.5-pro", "previous gen"},
            {"gemini-1.5-flash", "cheap"}};
  }
  if (pname == "mistral") {
    return {{"mistral-large-latest", "flagship"},
            {"mistral-small-latest", "cheap"},
            {"codestral-latest", "code"}};
  }
  if (pname == "perplexity") {
    return {{"sonar", "general"}, {"sonar-pro", "stronger"}};
  }
  if (pname == "fireworks") {
    return {{"accounts/fireworks/models/llama-v3p1-70b-instruct", "flagship"},
            {"accounts/fireworks/models/mixtral-8x7b-instruct", "moE"}};
  }
  if (pname == "huggingface") {
    return {{"meta-llama/Llama-3.3-70B-Instruct", "flagship"},
            {"Qwen/Qwen2.5-72B-Instruct", "strong"}};
  }
  if (pname == "nvidia") {
    return {{"meta/llama-3.3-70b-instruct", "flagship"},
            {"nvidia/llama-3.1-nemotron-70b-instruct", "tuned"}};
  }
  return {};
}

[[maybe_unused]] void apply_model_choice(const std::string& override_model,
                                         Provider& prov) {
  if (!override_model.empty()) {
    prov.model = override_model;
    return;
  }
  const char* menv = std::getenv("HAQL_MODEL");
  if (menv != nullptr && *menv != '\0') {
    prov.model = menv;
    return;
  }
  std::string cfg_prov;
  std::string cfg_model;
  load_repl_config(cfg_prov, cfg_model);
  if (!cfg_model.empty()) {
    prov.model = cfg_model;
  }
}

[[maybe_unused]] bool is_hex_str(const std::string& str) {
  if (str.empty()) {
    return false;
  }
  for (char ch : str) {
    const bool hex = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') ||
                     (ch >= 'A' && ch <= 'F');
    if (!hex) {
      return false;
    }
  }
  return true;
}

[[maybe_unused]] bool is_alnum_str(const std::string& str) {
  if (str.empty()) {
    return false;
  }
  for (char ch : str) {
    const bool alnum = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') ||
                       (ch >= 'A' && ch <= 'Z');
    if (!alnum) {
      return false;
    }
  }
  return true;
}

// Auto-map a key to its provider. Unambiguous shapes win; several vendors
// share the `sk-` prefix, so DeepSeek is guessed by `sk-` + 32 hex chars
// while anything else `sk-` stays OpenAI. Explicit /provider, HAQL_PROVIDER
// or HAQL_BASE_URL always win over guessing.
[[maybe_unused]] Provider detect_provider(const std::string& key,
                                          const std::string& override_model,
                                          const std::string& override_pname) {
  std::string forced = trim_ws(override_pname);
  if (forced.empty()) {
    const char* penv = std::getenv("HAQL_PROVIDER");
    if (penv != nullptr) {
      forced = trim_ws(penv);
    }
  }
  const char* base_env = std::getenv("HAQL_BASE_URL");
  const std::string base =
      (base_env != nullptr) ? trim_ws(base_env) : "";
  if (!base.empty()) {
    const char* menv = std::getenv("HAQL_MODEL");
    std::string model = override_model;
    if (model.empty()) {
      model = (menv != nullptr && *menv != '\0') ? menv : "gpt-4o";
    }
    return Provider{"custom", base, model, false};
  }
  if (forced.empty()) {
    std::string cfg_prov;
    std::string cfg_model_unused;
    load_repl_config(cfg_prov, cfg_model_unused);
    forced = cfg_prov;
  }
  if (!forced.empty()) {
    Provider prov;
    if (provider_by_name(lower_of(forced), prov)) {
      apply_model_choice(override_model, prov);
      return prov;
    }
    return Provider{"unknown(" + forced + ")", "", "", false};
  }
  Provider prov;
  bool matched = true;
  const std::string rest =
      starts_with(key, "sk-") ? key.substr(3) : "";
  if (starts_with(key, "sk-ant-")) {
    provider_by_name("anthropic", prov);
  } else if (starts_with(key, "sk-or-")) {
    provider_by_name("openrouter", prov);
  } else if (starts_with(key, "gsk_")) {
    provider_by_name("groq", prov);
  } else if (starts_with(key, "xai-")) {
    provider_by_name("xai", prov);
  } else if (starts_with(key, "pplx-")) {
    provider_by_name("perplexity", prov);
  } else if (starts_with(key, "fw_")) {
    provider_by_name("fireworks", prov);
  } else if (starts_with(key, "hf_")) {
    provider_by_name("huggingface", prov);
  } else if (starts_with(key, "nvapi-")) {
    provider_by_name("nvidia", prov);
  } else if (starts_with(key, "AIza")) {
    provider_by_name("gemini", prov);
  } else if (key.size() == 32 && is_alnum_str(key)) {
    provider_by_name("mistral", prov);  // bare 32-char keys
  } else if (!rest.empty() && rest.size() == 32 && is_hex_str(rest)) {
    provider_by_name("deepseek", prov);  // sk- + 32 hex
  } else if (starts_with(key, "sk-")) {
    provider_by_name("openai", prov);
  } else {
    matched = false;
  }
  if (!matched) {
    return Provider{"unknown", "", "", false};
  }
  apply_model_choice(override_model, prov);
  return prov;
}

[[maybe_unused]] const char* kSystemPrompt =
    "You are haql, a PINN reservoir simulation assistant inside haql-rs. "
    "2D two-phase oil-gas; SPE-1 FDM reference: injector 4801 psi, producer "
    "3840 psi, producer Sg 8.6%. "
    "You can run simulations yourself via tools. To use a tool, emit exactly "
    "one line: TOOL: {\"name\":\"run_sim\",\"args\":\"-e 10 -n 500 --perm "
    "100\"}. "
    "Tools: run_sim (train+evaluate; args are haql-rs run flags such as "
    "--perm/--phi/--pi/--inj/--prod; keep -e<=10 -n<=500 for speed), predict "
    "(args e.g. --x 0.5 --y 0.5 --t 100 --dim), validate (args e.g. "
    "--epochs 10). "
    "After a tool result arrives, summarize pressures/Sg vs the FDM targets "
    "briefly and compare what-if scenarios across runs. Max 3 tool calls per "
    "question. What-if requests (e.g. \"inj 10000, prod 20000\", \"perm 100 "
    "vs 215\"): never ask the user for flag syntax — map shorthands "
    "inj/prod/perm/phi/pi straight to --inj/--prod/--perm/--phi/--pi, run "
    "one TOOL call per scenario (baseline first if none ran yet), then "
    "compare injector/producer psi and Sg vs FDM in a tiny table. "
    "Otherwise answer briefly, no fluff.";

struct ChatMsg {
  std::string role;  // "user" | "assistant"
  std::string content;
};

[[maybe_unused]] std::string history_path() {
  const char* home = std::getenv("HOME");
  const std::string home_str = (home != nullptr) ? home : ".";
  return home_str + "/.local/share/haql/history.json";
}

[[maybe_unused]] std::vector<ChatMsg> load_chat_history() {
  std::vector<ChatMsg> msgs;
  std::ifstream in(history_path());
  if (!in) {
    return msgs;
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  const std::string text = buf.str();
  if (text.size() > 1024U * 1024U) {
    return msgs;
  }
  std::string::size_type scan = 0;
  while (scan < text.size() && msgs.size() < 100) {
    const std::string::size_type role_key = text.find("\"role\"", scan);
    if (role_key == std::string::npos) {
      break;
    }
    const std::string::size_type role_colon = text.find(':', role_key);
    if (role_colon == std::string::npos) {
      break;
    }
    const std::string::size_type role_open = text.find('"', role_colon);
    if (role_open == std::string::npos) {
      break;
    }
    const std::string::size_type role_close = text.find('"', role_open + 1);
    if (role_close == std::string::npos) {
      break;
    }
    const std::string role =
        text.substr(role_open + 1, role_close - role_open - 1);
    const std::string::size_type content_key =
        text.find("\"content\"", role_close);
    if (content_key == std::string::npos) {
      break;
    }
    const std::string::size_type content_colon = text.find(':', content_key);
    if (content_colon == std::string::npos) {
      break;
    }
    std::string::size_type val = content_colon + 1;
    while (val < text.size() &&
           (text[val] == ' ' || text[val] == '\t' || text[val] == '\r' ||
            text[val] == '\n')) {
      ++val;
    }
    if (val >= text.size() || text[val] != '"') {
      scan = content_colon + 1;
      continue;
    }
    ++val;
    std::string content;
    bool closed = false;
    while (val < text.size()) {
      const char ch = text[val];
      if (ch == '"') {
        closed = true;
        ++val;
        break;
      }
      if (ch == '\\' && val + 1 < text.size()) {
        const char esc = text[val + 1];
        if (esc == 'n') {
          content += '\n';
        } else if (esc == 't') {
          content += '\t';
        } else if (esc == 'r') {
          content += '\r';
        } else {
          content += esc;
        }
        val += 2;
        continue;
      }
      content += ch;
      ++val;
    }
    if (!closed) {
      break;
    }
    if (role == "user" || role == "assistant") {
      msgs.push_back(ChatMsg{role, content});
    }
    scan = val;
  }
  return msgs;
}

[[maybe_unused]] void save_chat_history(const std::vector<ChatMsg>& msgs) {
  const std::string path = history_path();
  const std::string::size_type slash = path.find_last_of('/');
  if (slash != std::string::npos) {
    std::error_code dir_ec;
    std::filesystem::create_directories(path.substr(0, slash), dir_ec);
  }
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    return;
  }
  out << "[";
  const std::size_t keep_from =
      (msgs.size() > 100) ? (msgs.size() - 100) : static_cast<std::size_t>(0);
  bool first = true;
  for (std::size_t idx = keep_from; idx < msgs.size(); ++idx) {
    if (!first) {
      out << ",";
    }
    first = false;
    out << "{\"role\":\"" << msgs[idx].role << "\",\"content\":\""
        << json_escape(msgs[idx].content) << "\"}";
  }
  out << "]\n";
}

// ── RAG ─────────────────────────────────────────────────────────────────
[[maybe_unused]] const char* kRagPairs[][2] = {
    {"porosity", "01_petrophysics.md"},
    {"permeability", "01_petrophysics.md"},
    {"saturation", "01_petrophysics.md"},
    {"capillary", "01_petrophysics.md"},
    {"wettability", "01_petrophysics.md"},
    {"archie", "01_petrophysics.md"},
    {"petrophysic", "01_petrophysics.md"},
    {"resistivity", "01_petrophysics.md"},
    {"deposition", "02_reservoir_geology.md"},
    {"sandstone", "02_reservoir_geology.md"},
    {"carbonate", "02_reservoir_geology.md"},
    {"facies", "02_reservoir_geology.md"},
    {"stratigraph", "02_reservoir_geology.md"},
    {"unconformity", "02_reservoir_geology.md"},
    {"turbidite", "02_reservoir_geology.md"},
    {"source rock", "08_basin_petroleum_systems.md"},
    {"kerogen", "08_basin_petroleum_systems.md"},
    {"matur", "08_basin_petroleum_systems.md"},
    {"vitrinite", "08_basin_petroleum_systems.md"},
    {"basin", "08_basin_petroleum_systems.md"},
    {"migration", "08_basin_petroleum_systems.md"},
    {"seismic", "03_seismic_interpretation.md"},
    {"avo", "03_seismic_interpretation.md"},
    {"inversion", "03_seismic_interpretation.md"},
    {"impedance", "03_seismic_interpretation.md"},
    {"wavelet", "03_seismic_interpretation.md"},
    {"well log", "04_well_logging.md"},
    {"gamma ray", "04_well_logging.md"},
    {"nmr", "04_well_logging.md"},
    {"sonic", "04_well_logging.md"},
    {"density log", "04_well_logging.md"},
    {"formation test", "04_well_logging.md"},
    {"geomechan", "05_geomechanics.md"},
    {"stress", "05_geomechanics.md"},
    {"fracture", "05_geomechanics.md"},
    {"wellbore stability", "05_geomechanics.md"},
    {"compaction", "05_geomechanics.md"},
    {"subsidence", "05_geomechanics.md"},
    {"pvt", "06_pvt_fluid_properties.md"},
    {"bubble point", "06_pvt_fluid_properties.md"},
    {"dew point", "06_pvt_fluid_properties.md"},
    {"eos", "06_pvt_fluid_properties.md"},
    {"equation of state", "06_pvt_fluid_properties.md"},
    {"phase", "06_pvt_fluid_properties.md"},
    {"gor", "06_pvt_fluid_properties.md"},
    {"condensate", "06_pvt_fluid_properties.md"},
    {"eor", "07_enhanced_oil_recovery.md"},
    {"enhanced oil", "07_enhanced_oil_recovery.md"},
    {"waterflood", "07_enhanced_oil_recovery.md"},
    {"co2", "07_enhanced_oil_recovery.md"},
    {"surfactant", "07_enhanced_oil_recovery.md"},
    {"polymer", "07_enhanced_oil_recovery.md"},
    {"miscible", "07_enhanced_oil_recovery.md"},
    {"sagd", "07_enhanced_oil_recovery.md"},
    {"steam", "07_enhanced_oil_recovery.md"},
    {"well test", "10_well_test_analysis.md"},
    {"buildup", "10_well_test_analysis.md"},
    {"drawdown", "10_well_test_analysis.md"},
    {"material balance", "09_reservoir_engineering_fundamentals.md"},
    {"darcy", "09_reservoir_engineering_fundamentals.md"},
    {"buckley", "09_reservoir_engineering_fundamentals.md"},
};

[[maybe_unused]] std::string lower_of(const std::string& str) {
  std::string out = str;
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
  return out;
}

[[maybe_unused]] std::vector<std::string> rag_dirs() {
  return {"rag", "../rag", "/usr/local/share/haql/rag"};
}

[[maybe_unused]] std::string read_first(const std::string& path,
                                        std::size_t max_bytes) {
  std::ifstream in(path);
  if (!in) {
    return "";
  }
  std::string data;
  data.reserve(max_bytes);
  char chunk[4096];
  while (data.size() < max_bytes && in) {
    in.read(chunk, sizeof(chunk));
    const std::streamsize got = in.gcount();
    if (got <= 0) {
      break;
    }
    const std::size_t want = std::min(static_cast<std::size_t>(got),
                                      max_bytes - data.size());
    data.append(chunk, want);
  }
  return data;
}

[[maybe_unused]] std::string match_rag(const std::string& query) {
  const std::string lower = lower_of(query);
  std::vector<std::string> picked;
  const std::size_t pairs = sizeof(kRagPairs) / sizeof(kRagPairs[0]);
  for (std::size_t idx = 0; idx < pairs && picked.size() < 2; ++idx) {
    if (lower.find(kRagPairs[idx][0]) != std::string::npos) {
      const std::string file = kRagPairs[idx][1];
      if (std::find(picked.begin(), picked.end(), file) == picked.end()) {
        picked.push_back(file);
      }
    }
  }
  if (picked.empty()) {
    return "";
  }
  std::string out;
  for (const std::string& file : picked) {
    std::string hit;
    for (const std::string& dir : rag_dirs()) {
      hit = read_first(dir + "/" + file, 1500);
      if (!hit.empty()) {
        break;
      }
    }
    if (!hit.empty()) {
      out += "--- " + file + " ---\n" + hit + "\n\n";
    }
  }
  return out;
}

[[maybe_unused]] std::string list_rag_docs() {
  std::string out = "RAG docs:\n";
  bool any = false;
  for (const std::string& dir : rag_dirs()) {
    std::error_code list_ec;
    std::filesystem::directory_iterator it(dir, list_ec);
    if (list_ec) {
      continue;
    }
    for (const auto& entry : it) {
      if (entry.is_regular_file(list_ec) &&
          entry.path().extension() == ".md") {
        out += "  " + entry.path().filename().string() + "\n";
        any = true;
      }
    }
    if (any) {
      out += "(from " + dir + ")\n";
      break;
    }
  }
  if (!any) {
    out += "  (no rag/*.md found next to the binary)\n";
  }
  return out;
}

// Read a user file for `!read` (cwd first, then repo root).
[[maybe_unused]] std::string read_user_file(const std::string& name) {
  if (name.empty() || name.size() > 1024) {
    return "File not found: (empty name)";
  }
  if (name.find('\0') != std::string::npos ||
      name.find("..") != std::string::npos) {
    return "Refused path: " + name;
  }
  std::string hit = read_first(name, 3000);
  if (!hit.empty()) {
    return hit;
  }
  hit = read_first(std::string("../") + name, 3000);
  if (!hit.empty()) {
    return hit;
  }
  return "File not found: " + name;
}

// ── Shared action helpers (used by both TUI and fallback) ──────────────
[[maybe_unused]] int run_subcommand(const std::string& sub,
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

// ── Agent tools: the AI runs sims itself via TOOL: {...} lines ──────────
struct ToolCall {
  std::string name;
  std::string args;
};

[[maybe_unused]] std::optional<ToolCall> parse_tool_call(
    const std::string& text) {
  std::string::size_type pos = 0;
  while (true) {
    pos = text.find("TOOL:", pos);
    if (pos == std::string::npos) {
      return std::nullopt;
    }
    if (pos == 0 || text[pos - 1] == '\n') {
      break;
    }
    pos += 5;
  }
  const std::string frag = text.substr(pos);
  const std::optional<std::string> name = extract_json_string(frag, "name");
  if (!name.has_value() || name->empty()) {
    return std::nullopt;
  }
  const std::optional<std::string> args = extract_json_string(frag, "args");
  return ToolCall{trim_ws(*name), args.has_value() ? *args : ""};
}

// Agent runs stay quick: clamp epochs/interior, force quiet output.
[[maybe_unused]] void clamp_agent_tokens(std::vector<std::string>& toks,
                                         bool& clamped) {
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
    const bool is_interior =
        (toks[idx] == "-n" || toks[idx] == "--interior" || toks[idx] == "--n");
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

[[maybe_unused]] std::string run_agent_tool(const ToolCall& tc, int& rc) {
  std::string sub;
  if (tc.name == "run_sim") {
    sub = "run";
  } else if (tc.name == "predict") {
    sub = "predict";
  } else if (tc.name == "validate") {
    sub = "validate";
  } else {
    rc = 2;
    return "unknown tool '" + tc.name +
           "'. Available: run_sim, predict, validate.";
  }
  std::vector<std::string> toks = tokenize(tc.args);
  bool clamped = false;
  clamp_agent_tokens(toks, clamped);
  std::ostringstream cap;
  std::streambuf* old_out = std::cout.rdbuf(cap.rdbuf());
  std::streambuf* old_err = std::cerr.rdbuf(cap.rdbuf());
  rc = run_subcommand(sub, toks);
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

[[maybe_unused]] const char* kSlashHelp =
    "Commands:\n"
    "  /run [opts]       train two-phase PINN (e.g. /run -e 10 -n 500 -q)\n"
    "  /predict [opts]   predict at a point (--x --y --t --dim)\n"
    "  /validate [opts]  validation benchmark\n"
    "  /status           model + license status\n"
    "  /license [key]    show HWID / paste HAQL1. key\n"
    "  /hwid             print this machine HWID\n"
    "  /model [n|id|auto]  pick chat model — list when empty\n"
    "  /provider [name]  show or set AI provider (auto-detected from key)\n"
    "  /key [value]      show API key status or save\n"
    "  /rag              list reference docs\n"
    "  /clear            clear transcript\n"
    "  /help             this help\n"
    "  /exit             quit (also /quit, /q, Ctrl-D)\n"
    "Local tools:\n"
    "  !read <file>      attach file content to next question\n"
    "  !run <args>       run haql-rs binary, attach output to next question\n"
    "  !<shell>          run shell, show output\n"
    "Free text asks the AI (needs HAQL_API_KEY).\n"
    "AI agent: ask in words (\"compare perm 100 vs 215\") — it runs sims "
    "itself.";

#if defined(_WIN32)
// ── Windows: plain line loop ────────────────────────────────────────────
[[maybe_unused]] int windows_line_repl() {
  const bool color = cli_color_on();
  if (color) {
    std::cout << "◉ haql-rs chat (line mode — full TUI needs a POSIX terminal)\n"
              << "Type /help for commands, /exit to quit.\n";
  } else {
    std::cout << "haql-rs chat (line mode - full TUI needs a POSIX terminal)\n"
              << "Type /help for commands, /exit to quit.\n";
  }
  std::vector<ChatMsg> history = load_chat_history();
  std::string line;
  while (true) {
    if (::_isatty(::_fileno(stdin)) != 0) {
      std::cout << "\nhaql> " << std::flush;
    }
    if (!std::getline(std::cin, line)) {
      break;
    }
    const std::string input = trim_ws(line);
    if (input.empty()) {
      continue;
    }
    // Single router: runs before dispatch to `!`, `/`, or chat.
    {
      const RouteResult routed = route_input(input);
      if (routed.action == RouteAction::NlTranslate) {
        std::cout << "could not parse as run flags — NL translate needs an "
                     "AI provider (not supported in this Windows build). Try "
                     "`/run -e 10 -n 500 -q`.\n";
        continue;
      }
      if (routed.action == RouteAction::FuzzyPrompt) {
        std::cout << "did you mean " << routed.fuzzy_match << "? [y/n] "
                  << std::flush;
        std::string answer;
        if (!std::getline(std::cin, answer)) {
          break;
        }
        const std::string low = lower_of(trim_ws(answer));
        if (low == "y" || low == "yes") {
          std::cout << "retry as `" << routed.fuzzy_match << " ...` "
                       "(e.g. `/run -e 10 -n 500 -q`).\n";
        }
        continue;
      }
    }
    if (input == "/exit" || input == "/quit" || input == "/q") {
      break;
    }
    if (input == "/help" || input == "/?") {
      std::cout << kSlashHelp << "\n";
      continue;
    }
    if (input == "/clear") {
      history.clear();
      continue;
    }
    if (input == "/status") {
      ParsedArgs args;
      cmd_status(args);
      continue;
    }
    if (input == "/hwid") {
      std::cout << license::get_hwid() << "\n";
      continue;
    }
    if (starts_with(input, "/license")) {
      const std::string tail = trim_ws(input.substr(8));
      if (!tail.empty()) {
        std::string msg;
        save_license_key(tail, msg);
        std::cout << msg << "\n";
      } else {
        ParsedArgs args;
        cmd_license(args);
      }
      continue;
    }
    if (input == "/rag") {
      std::cout << list_rag_docs();
      continue;
    }
    std::cout << "(AI chat is not supported in this Windows build; use "
                 "/run /predict /validate /status locally.)\n";
  }
  save_chat_history(history);
  return 0;
}

#else
// ── POSIX: streaming, shell, full-screen TUI ────────────────────────────

// Run `curl -N -sS` with the JSON body on stdin, parse SSE incrementally.
// When watch_stdin is set, Ctrl-C on stdin cancels the request.
struct AiResult {
  bool ok = false;
  bool cancelled = false;
  std::string text;
  std::string error;
  ApiErrorKind error_kind{ApiErrorKind::None};
  int http_code = 0;     // parsed from response status line, 0 = unknown
  int retry_after = 0;   // seconds from Retry-After header, 0 = absent
};

[[maybe_unused]] int http_code_of(const std::string& status_line) {
  // "HTTP/1.1 429 ..." or "HTTP/2 429"
  const std::string::size_type space = status_line.find(' ');
  if (space == std::string::npos || space + 1 >= status_line.size()) {
    return 0;
  }
  int code = 0;
  try {
    code = std::stoi(status_line.substr(space + 1));
  } catch (...) {
    return 0;
  }
  return (code >= 100 && code < 600) ? code : 0;
}

[[maybe_unused]] std::string http_hint(int code) {
  switch (code) {
    case 401:
      return "invalid or expired API key — set a fresh one with /key";
    case 403:
      return "key lacks access to this model — check the provider dashboard";
    case 404:
      return "model or endpoint not found — run /model and pick again";
    case 429:
      return "rate limited — wait a minute and retry; free tiers cap "
             "requests/tokens per day";
    case 500:
    case 502:
    case 503:
    case 504:
    case 529:
      return "provider-side error — retry shortly";
    default:
      return "";
  }
}

void handle_sse_line(const std::string& line, std::string& answer,
                     const std::function<void(const std::string&)>& on_token) {
  if (!starts_with(line, "data: ")) {
    return;
  }
  const std::string payload = trim_ws(line.substr(6));
  if (payload == "[DONE]") {
    return;
  }
  std::optional<std::string> delta;
  if (payload.find("text_delta") != std::string::npos) {
    delta = extract_json_string(payload, "text");
  } else {
    delta = extract_json_string(payload, "content");
    if (!delta.has_value()) {
      delta = extract_json_string(payload, "text");
    }
    if (!delta.has_value()) {
      // Reasoning models (e.g. gpt-oss via Groq) stream thinking in
      // reasoning_content/reasoning/thinking deltas, sometimes with no
      // content delta at all. Use them as a last resort so the turn is
      // not lost when content never arrives.
      delta = extract_json_string(payload, "reasoning_content");
    }
    if (!delta.has_value()) {
      delta = extract_json_string(payload, "reasoning");
    }
    if (!delta.has_value()) {
      delta = extract_json_string(payload, "thinking");
    }
  }
  if (delta.has_value() && !delta->empty()) {
    answer += *delta;
    on_token(*delta);
  }
}

AiResult ai_stream_with_system(
    const std::string& api_key, const Provider& prov,
    const std::string& system_prompt, const std::vector<ChatMsg>& history,
    const std::function<void(const std::string&)>& on_token,
    const std::function<void()>& on_idle, bool watch_stdin) {
  AiResult res;
  // Build request body.
  std::ostringstream body;
  const std::size_t keep_from =
      (history.size() > 40) ? (history.size() - 40) : static_cast<std::size_t>(0);
  if (prov.anthropic) {
    body << "{\"model\":\"" << json_escape(prov.model)
         << "\",\"max_tokens\":1024,\"stream\":true,\"system\":\""
         << json_escape(system_prompt) << "\",\"messages\":[";
    bool first = true;
    for (std::size_t idx = keep_from; idx < history.size(); ++idx) {
      if (!first) {
        body << ",";
      }
      first = false;
      body << "{\"role\":\"" << history[idx].role << "\",\"content\":\""
           << json_escape(history[idx].content) << "\"}";
    }
    body << "]}";
  } else {
    body << "{\"model\":\"" << json_escape(prov.model)
         << "\",\"stream\":true,\"messages\":[{\"role\":\"system\",\"content\":\""
         << json_escape(system_prompt) << "\"}";
    for (std::size_t idx = keep_from; idx < history.size(); ++idx) {
      body << ",{\"role\":\"" << history[idx].role << "\",\"content\":\""
           << json_escape(history[idx].content) << "\"}";
    }
    body << "]}";
  }
  const std::string body_str = body.str();

  int to_child[2] = {-1, -1};
  int from_child[2] = {-1, -1};
  if (::pipe(to_child) != 0 || ::pipe(from_child) != 0) {
    res.error = "pipe failed";
    return res;
  }
  const pid_t child = ::fork();
  if (child < 0) {
    ::close(to_child[0]);
    ::close(to_child[1]);
    ::close(from_child[0]);
    ::close(from_child[1]);
    res.error = "fork failed";
    return res;
  }
  if (child == 0) {
    // Child: curl with body on stdin, SSE on stdout, errors muted.
    ::dup2(to_child[0], STDIN_FILENO);
    ::dup2(from_child[1], STDOUT_FILENO);
    const int devnull = ::open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      ::dup2(devnull, STDERR_FILENO);
      ::close(devnull);
    }
    ::close(to_child[0]);
    ::close(to_child[1]);
    ::close(from_child[0]);
    ::close(from_child[1]);
    const std::string auth_header =
        prov.anthropic ? ("x-api-key: " + api_key)
                       : ("Authorization: Bearer " + api_key);
    std::vector<std::string> arg_store = {
        "curl",        "-sS",       "-N",        "-D",     "-",
        "-m",          "300",       "-X",        "POST",   prov.url,
        "-H",          "Content-Type: application/json",
        "-H",          auth_header, "-d",        "@-"};
    if (prov.anthropic) {
      arg_store.emplace_back("-H");
      arg_store.emplace_back("anthropic-version: 2023-06-01");
    }
    std::vector<char*> argv;
    argv.reserve(arg_store.size() + 1);
    for (std::string& item : arg_store) {
      argv.push_back(const_cast<char*>(item.c_str()));
    }
    argv.push_back(nullptr);
    ::execvp("curl", argv.data());
    _exit(127);
  }
  ::close(to_child[0]);
  ::close(from_child[1]);

  // Feed body, then close stdin of child.
  {
    std::size_t written = 0;
    while (written < body_str.size()) {
      const ssize_t chunk = ::write(to_child[1], body_str.data() + written,
                                    body_str.size() - written);
      if (chunk < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (chunk == 0) {
        break;
      }
      written += static_cast<std::size_t>(chunk);
    }
  }
  ::close(to_child[1]);

  std::string pending;
  std::string answer;
  std::string status_line;  // last seen HTTP status line (via -D -)
  std::string content_type;  // normalized response Content-Type ("" = unknown)
  std::string body_bytes;  // full response body (headers excluded)
  bool in_headers = true;  // curl -D - emits headers, blank line, then body
  int retry_after_secs = 0;
  char buf[4096];
  bool child_done = false;
  int child_status = 0;
  while (!child_done) {
    struct pollfd fds[2];
    fds[0].fd = from_child[0];
    fds[0].events = POLLIN;
    fds[0].revents = 0;
    fds[1].fd = STDIN_FILENO;
    fds[1].events = POLLIN;
    fds[1].revents = 0;
    const int nfds = watch_stdin ? 2 : 1;
    const int ready = ::poll(fds, static_cast<nfds_t>(nfds), 100);
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    // Ctrl-C on stdin cancels (keys typed mid-stream are discarded).
    if (watch_stdin && (fds[1].revents & POLLIN) != 0) {
      unsigned char tmp[128];
      const ssize_t have = ::read(STDIN_FILENO, tmp, sizeof(tmp));
      if (have > 0) {
        for (ssize_t k = 0; k < have; ++k) {
          if (tmp[static_cast<std::size_t>(k)] == 0x03U) {
            ::kill(child, SIGKILL);
            res.cancelled = true;
            res.text = answer;
            ::close(from_child[0]);
            int status = 0;
            pid_t seen = 0;
            do {
              seen = ::waitpid(child, &status, 0);
            } while (seen < 0 && errno == EINTR);
            return res;
          }
        }
      }
    }
    if (ready == 0) {
      on_idle();
      // Reap without blocking.
      const pid_t seen = ::waitpid(child, &child_status, WNOHANG);
      if (seen == child) {
        child_done = true;
      }
      continue;
    }
    if ((fds[0].revents & (POLLIN | POLLHUP)) != 0) {
      const ssize_t got = ::read(from_child[0], buf, sizeof(buf));
      if (got < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (got == 0) {
        // EOF: run the trailing fragment through the parser but KEEP it —
        // a non-SSE error body is the only diagnostic we get.
        if (!pending.empty()) {
          body_bytes += pending;
          if (!in_headers) {
            handle_sse_line(pending, answer, on_token);
          }
        }
        pid_t seen = 0;
        do {
          seen = ::waitpid(child, &child_status, 0);
        } while (seen < 0 && errno == EINTR);
        child_done = true;
        break;
      }
      pending.append(buf, static_cast<std::size_t>(got));
      // Extract complete lines.
      std::string::size_type line_begin = 0;
      while (true) {
        const std::string::size_type newline = pending.find('\n', line_begin);
        if (newline == std::string::npos) {
          break;
        }
        std::string line = pending.substr(line_begin, newline - line_begin);
        line_begin = newline + 1;
        if (!line.empty() && line.back() == '\r') {
          line.pop_back();
        }
        if (starts_with(line, "HTTP/")) {
          status_line = line;  // response headers (-D -), kept for errors
          in_headers = true;  // tolerate interim blocks (e.g. 100 Continue)
        } else if (in_headers && line.empty()) {
          in_headers = false;  // blank line ends the header block
        } else if (in_headers) {
          // Header lines never reach the SSE parser; capture what matters.
          const std::string::size_type colon = line.find(':');
          if (colon != std::string::npos) {
            std::string name = trim_ws(line.substr(0, colon));
            for (std::string::size_type i = 0; i < name.size(); ++i) {
              const char ch = name[i];
              if (ch >= 'A' && ch <= 'Z') {
                name[i] = static_cast<char>(ch - 'A' + 'a');
              }
            }
            const std::string value = trim_ws(line.substr(colon + 1));
            if (name == "content-type" && content_type.empty()) {
              content_type = normalize_content_type(value);
            } else if (name == "retry-after" && !value.empty()) {
              int secs = 0;
              try {
                secs = std::stoi(value);
              } catch (...) {
                secs = 0;
              }
              if (secs > 0) {
                retry_after_secs = secs;
              }
            }
          }
        } else {
          body_bytes += line;
          body_bytes += "\n";
          handle_sse_line(line, answer, on_token);
        }
      }
      pending = pending.substr(line_begin);
    } else if ((fds[0].revents & (POLLERR | POLLNVAL)) != 0) {
      break;
    }
  }
  ::close(from_child[0]);
  // Drain child.
  {
    int status = 0;
    pid_t seen = 0;
    do {
      seen = ::waitpid(child, &status, 0);
    } while (seen < 0 && errno == EINTR);
    if (seen == child) {
      child_status = status;
    }
  }
  res.http_code = http_code_of(status_line);
  res.retry_after = retry_after_secs;
  if (WIFEXITED(child_status) && WEXITSTATUS(child_status) != 0 &&
      answer.empty()) {
    res.error_kind = ApiErrorKind::Transport;
    res.error = "curl exited with status " +
                std::to_string(WEXITSTATUS(child_status)) +
                " — check network / HAQL_API_KEY";
    if (!pending.empty()) {
      res.error += ": " + pending.substr(0, 200);
    }
    return res;
  }
  if (answer.empty()) {
    // The client always requests SSE ("stream":true), but some endpoints
    // answer plain JSON/text anyway. Branch on Content-Type: a non-SSE body
    // gets one JSON extraction attempt, and anything still empty becomes an
    // error carrying the FULL body — never an SSE-specific complaint about
    // a response that was never SSE, and never a leftover fragment.
    const EmptyResolve resolved = resolve_empty_response(
        res.http_code, body_bytes, content_type, http_hint(res.http_code));
    if (resolved.answered) {
      answer = resolved.answer;
      on_token(answer);
    } else {
      res.error_kind = resolved.error.kind;
      res.error = resolved.error.message;
      return res;
    }
  }
  res.ok = true;
  res.text = answer;
  return res;
}

[[maybe_unused]] AiResult ai_stream(
    const std::string& api_key, const Provider& prov,
    const std::vector<ChatMsg>& history,
    const std::function<void(const std::string&)>& on_token,
    const std::function<void()>& on_idle, bool watch_stdin) {
  return ai_stream_with_system(api_key, prov, kSystemPrompt, history, on_token,
                               on_idle, watch_stdin);
}

[[maybe_unused]] AiResult ai_stream_retry_with_system(
    const std::string& api_key, const Provider& prov,
    const std::string& system_prompt, const std::vector<ChatMsg>& history,
    const std::function<void(const std::string&)>& on_token,
    const std::function<void()>& on_idle,
    const std::function<void(const std::string&)>& on_notice,
    bool watch_stdin) {
  AiResult res;
  for (int attempt = 0; attempt < 3; ++attempt) {
    res = ai_stream_with_system(api_key, prov, system_prompt, history,
                                on_token, on_idle, watch_stdin);
    const bool retryable =
        !res.ok && !res.cancelled &&
        (res.http_code == 408 || res.http_code == 429 ||
         res.http_code == 500 || res.http_code == 502 ||
         res.http_code == 503 || res.http_code == 504 ||
         res.http_code == 529);
    if (!retryable || attempt == 2) {
      return res;
    }
    int wait_s = (attempt == 0) ? 5 : 15;
    if (res.retry_after > 0 && res.retry_after <= 60) {
      wait_s = res.retry_after;
    }
    on_notice("rate limited (HTTP " + std::to_string(res.http_code) +
              ") — retrying in " + std::to_string(wait_s) + "s…");
    ::sleep(static_cast<unsigned int>(wait_s));
  }
  return res;
}

// Retry wrapper: 429/408/5xx get up to 3 attempts with backoff, honouring
// Retry-After when the provider sends one.
[[maybe_unused]] AiResult ai_stream_retry(
    const std::string& api_key, const Provider& prov,
    const std::vector<ChatMsg>& history,
    const std::function<void(const std::string&)>& on_token,
    const std::function<void()>& on_idle,
    const std::function<void(const std::string&)>& on_notice,
    bool watch_stdin) {
  AiResult res;
  for (int attempt = 0; attempt < 3; ++attempt) {
    res = ai_stream(api_key, prov, history, on_token, on_idle, watch_stdin);
    const bool retryable =
        !res.ok && !res.cancelled &&
        (res.http_code == 408 || res.http_code == 429 ||
         res.http_code == 500 || res.http_code == 502 ||
         res.http_code == 503 || res.http_code == 504 ||
         res.http_code == 529);
    if (!retryable || attempt == 2) {
      return res;
    }
    int wait_s = (attempt == 0) ? 5 : 15;
    if (res.retry_after > 0 && res.retry_after <= 60) {
      wait_s = res.retry_after;
    }
    on_notice("rate limited (HTTP " + std::to_string(res.http_code) +
              ") — retrying in " + std::to_string(wait_s) + "s…");
    ::sleep(static_cast<unsigned int>(wait_s));
  }
  return res;
}

// Run a shell command, capture output (capped).
std::string run_shell_capture(const std::string& cmd, int& exit_code) {
  exit_code = 0;
  std::string out;
  FILE* pipe = ::popen(cmd.c_str(), "r");
  if (pipe == nullptr) {
    exit_code = 127;
    return "popen failed";
  }
  char chunk[2048];
  while (out.size() < 16384) {
    const std::size_t got = std::fread(chunk, 1, sizeof(chunk), pipe);
    if (got == 0) {
      break;
    }
    out.append(chunk, got);
  }
  const int status = ::pclose(pipe);
  if (WIFEXITED(status)) {
    exit_code = WEXITSTATUS(status);
  } else {
    exit_code = 1;
  }
  return out;
}

struct TermSize {
  int rows = 24;
  int cols = 80;
};

TermSize term_size() {
  TermSize size;
  struct winsize ws {};
  if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0) {
    if (ws.ws_row > 0 && ws.ws_col > 0) {
      size.rows = static_cast<int>(ws.ws_row);
      size.cols = static_cast<int>(ws.ws_col);
    }
  }
  if (size.rows < 10) {
    size.rows = 10;
  }
  if (size.cols < 40) {
    size.cols = 40;
  }
  return size;
}

class RawGuard {
 public:
  RawGuard() : active_(false) {
    if (::tcgetattr(STDIN_FILENO, &saved_) == 0) {
      apply();
    }
  }
  ~RawGuard() { restore(); }
  RawGuard(const RawGuard&) = delete;
  RawGuard& operator=(const RawGuard&) = delete;
  void restore() {
    if (active_) {
      ::tcsetattr(STDIN_FILENO, TCSAFLUSH, &saved_);
      active_ = false;
    }
  }
  void reapply() { apply(); }
  bool active() const { return active_; }

 private:
  void apply() {
    struct termios raw = saved_;
    raw.c_iflag &=
        static_cast<unsigned int>(~(BRKINT | ICRNL | INPCK | ISTRIP | IXON));
    raw.c_oflag &= static_cast<unsigned int>(~OPOST);
    raw.c_cflag |= static_cast<unsigned int>(CS8);
    raw.c_lflag &=
        static_cast<unsigned int>(~(ECHO | ICANON | IEXTEN | ISIG));
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) == 0) {
      active_ = true;
    }
  }
  struct termios saved_ {};
  bool active_;
};

struct Entry {
  char kind;  // 'u' user, 'a' assistant, 's' system, 'e' error
  std::string text;
};

class Tui {
 public:
  Tui()
      : chat_history_(load_chat_history()),
        api_key_(initial_api_key()) {
    std::string detail;
    std::string hwid;
    licensed_ = licensed_ok(detail, hwid);
    license_detail_ = detail;
    hwid_ = hwid;
    push('s',
         std::string("haql-rs v0.1.6  ·  C++20  ·  PINN Reservoir Engine\n") +
             (licensed_ ? std::string("Licensed: ") + license_detail_
                        : std::string("Unlicensed — /license to activate "
                                       "(HWID: ") +
                              hwid_ + ")") +
             "\n" + std::string(kDim) +
             "Free text asks the AI · /help for commands · /run to train" +
             kReset);
  }

  // Single plain status line, printed once at startup (never per turn):
  // "haql-rs · <model> · <status>".
  std::string startup_line() const {
    const std::string status =
        licensed_ ? ("licensed: " + license_detail_) : "unlicensed";
    if (!color_) {
      return "haql-rs - " + model_name() + " - " + status + "\n";
    }
    return "haql-rs · " + model_name() + " · " + status + "\n";
  }

  int run() {
    std::cout << startup_line() << std::flush;
    RawGuard raw;
    if (!raw.active()) {
      return 1;  // caller routes non-TTY elsewhere; raw failure is fatal
    }
    std::cout << kAltOn << kMouseOn << std::flush;
    render();
    bool done = false;
    while (!done) {
      // Poll stdin so the clock stays fresh.
      struct pollfd watch {};
      watch.fd = STDIN_FILENO;
      watch.events = POLLIN;
      watch.revents = 0;
      const int ready = ::poll(&watch, 1, 500);
      if (ready < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (ready == 0) {
        tick_clock();
        continue;
      }
      done = handle_key(raw);
      if (!done) {
        render();
      }
    }
    raw.restore();
    std::cout << kMouseOff << kAltOff << std::flush;
    save_chat_history(chat_history_);
    std::cout << "bye\n";
    return 0;
  }

 private:
  // — state —
  std::vector<Entry> transcript_;
  std::string input_;
  // Banner-style gate: no color codes or box-drawing when NO_COLOR is set.
  const bool color_ = term_color_on();
  std::size_t cursor_ = 0;
  std::vector<std::string> input_history_;
  std::size_t hist_pos_ = 0;  // input_history_.size() == live draft
  std::string draft_;
  std::size_t scroll_ = 0;  // lines up from bottom
  std::vector<ChatMsg> chat_history_;
  std::string api_key_;
  std::string model_override_;
  std::string provider_override_;
  std::string pending_file_ctx_;
  bool licensed_ = false;
  std::string license_detail_;
  std::string hwid_;
  bool streaming_ = false;
  int spin_frame_ = 0;
  std::string last_minute_;
  // Router confirm flows: NL-translate and fuzzy did-you-mean both require an
  // explicit y/n before executing anything.
  bool awaiting_nl_confirm_ = false;
  std::string pending_nl_raw_;
  std::string pending_nl_flags_;
  bool awaiting_fuzzy_confirm_ = false;
  std::string pending_fuzzy_raw_;
  std::string pending_fuzzy_match_;
  // When a confirmed fuzzy command chains into NL-translate (strict parse of
  // the corrected tokens failed), declining the translated proposal routes
  // to chat with the original text. This is the ONLY way the fuzzy path
  // reaches chat.
  bool nl_decline_to_chat_ = false;
  std::string nl_decline_chat_text_;

  void push(char kind, const std::string& text) {
    transcript_.push_back(Entry{kind, text});
    if (transcript_.size() > 2000) {
      transcript_.erase(transcript_.begin(),
                        transcript_.begin() + static_cast<std::ptrdiff_t>(
                                                  transcript_.size() - 2000));
    }
    scroll_ = 0;  // new content follows tail
  }

  void tick_clock() {
    const std::string now = clock_hhmm();
    if (now != last_minute_) {
      render();
    }
  }

  static std::string clock_hhmm() {
    const std::time_t now = std::time(nullptr);
    std::tm parts {};
    ::localtime_r(&now, &parts);
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%02d:%02d", parts.tm_hour, parts.tm_min);
    return std::string(buf);
  }

  std::string license_short() const {
    if (licensed_) {
      return std::string(kGreen) + "✓ " + license_detail_ + kReset;
    }
    return std::string(kYellow) + "unlicensed" + kReset;
  }

  std::string model_name() const {
    const Provider prov =
        detect_provider(api_key_, model_override_, provider_override_);
    std::string shown;
    if (api_key_.empty() && prov.url.empty() && prov.name == "unknown") {
      return "no-key";
    }
    if (prov.url.empty()) {
      shown = prov.name + " — /provider to set";
    } else if (!model_override_.empty()) {
      shown = model_override_;
    } else {
      shown = prov.model;
    }
    if (shown.size() > 30) {
      shown = shown.substr(0, 27) + "...";
    }
    return shown;
  }

  // — rendering —
  void render() {
    const TermSize size = term_size();
    const int rows = size.rows;
    const int cols = size.cols;
    last_minute_ = clock_hhmm();

    // Wrap transcript.
    const int wrap_margin = 4;
    const std::size_t wrap_w = static_cast<std::size_t>(
        cols > wrap_margin ? cols - wrap_margin : 40);
    // Wrap transcript. Turns are separated by a single blank line; labels
    // are color-coded and unobtrusive (user: none, assistant: accent,
    // error: red, system: none). Red is reserved for genuine failures —
    // routing/confirmation entries use the neutral system style.
    const char* c_acc = color_ ? kAccent : "";
    const char* c_dim = color_ ? kDim : "";
    const char* c_red = color_ ? kRed : "";
    const char* c_yel = color_ ? kYellow : "";
    const char* c_rst = color_ ? kReset : "";
    std::vector<std::string> lines;  // coloured display lines
    bool first_entry = true;
    for (const Entry& entry : transcript_) {
      if (!first_entry) {
        lines.emplace_back("");
      }
      first_entry = false;
      const std::string text =
          color_ ? entry.text : strip_ansi(entry.text);
      std::string label;
      std::string body_color = c_rst;
      std::string indent = "  ";
      if (entry.kind == 'u') {
        // User input: dim gray, no label, shown as typed.
        body_color = c_dim;
        indent.clear();
      } else if (entry.kind == 'a') {
        label = std::string(c_acc) + "haql-rs" + c_rst;
      } else if (entry.kind == 'e') {
        label = std::string(c_red) + "error" + c_rst;
        body_color = c_red;
      } else {
        body_color = c_dim;
      }
      if (!label.empty()) {
        lines.push_back(label);
      }
      if (entry.kind == 'u') {
        for (const std::string& wrapped : wrap_plain(text, wrap_w)) {
          lines.push_back(indent + body_color + wrapped + c_rst);
        }
        continue;
      }
      // Assistant/system/error text: pipe-table blocks render as aligned
      // tables; everything else word-wraps as before.
      const std::vector<std::string> src = md_split_lines(text);
      std::string::size_type li = 0;
      while (li < src.size()) {
        if (md_is_table_row(src[li])) {
          std::string::size_type lj = li;
          while (lj < src.size() && md_is_table_row(src[lj])) {
            ++lj;
          }
          const std::vector<std::string> block = [&] {
            std::vector<std::string> b;
            for (std::string::size_type k = li; k < lj; ++k) {
              b.push_back(src[k]);
            }
            return b;
          }();
          const std::vector<std::string> table =
              md_format_table(block, wrap_w);
          if (!table.empty()) {
            for (const std::string& tline : table) {
              lines.push_back(indent + body_color + tline + c_rst);
            }
          } else {
            for (std::string::size_type k = li; k < lj; ++k) {
              for (const std::string& wrapped : wrap_plain(src[k], wrap_w)) {
                lines.push_back(indent + body_color + wrapped + c_rst);
              }
            }
          }
          li = lj;
        } else {
          for (const std::string& wrapped : wrap_plain(src[li], wrap_w)) {
            lines.push_back(indent + body_color + wrapped + c_rst);
          }
          ++li;
        }
      }
    }

    // Wrap input for box sizing.
    const int input_margin = 8;
    const std::size_t input_w = static_cast<std::size_t>(
        cols > input_margin ? cols - input_margin : 40);
    std::vector<std::string> input_lines = wrap_plain(input_, input_w);
    if (input_lines.empty()) {
      input_lines.emplace_back("");
    }
    const std::size_t max_box = 5;
    std::size_t box_content = input_lines.size();
    if (box_content > max_box) {
      box_content = max_box;
    }

    const int header_rows = 0;
    const int hint_rows = 1;
    const int box_rows = static_cast<int>(box_content) + 2;
    int avail = rows - header_rows - hint_rows - box_rows;
    if (avail < 1) {
      avail = 1;
    }
    const std::size_t total = lines.size();
    const std::size_t avail_sz = static_cast<std::size_t>(avail);
    std::size_t start = 0;
    if (total > avail_sz) {
      const std::size_t max_scroll = total - avail_sz;
      if (scroll_ > max_scroll) {
        scroll_ = max_scroll;
      }
      start = total - avail_sz - scroll_;
    } else {
      scroll_ = 0;
    }

    std::ostringstream out;
    out << "\033[H\033[?25l";
    // No per-turn header: the "haql-rs · <model> · <status>" line is printed
    // once at startup (see run()). Transcript starts immediately.
    // Transcript window.
    for (std::size_t row = 0; row < avail_sz; ++row) {
      const std::size_t idx = start + row;
      if (idx < total) {
        out << lines[idx];
      }
      out << "\033[K\r\n";
    }
    // Hint bar.
    {
      std::string hint;
      if (streaming_) {
        static const char kSpin[] = "|/-\\";
        const char glyph =
            kSpin[static_cast<std::size_t>(spin_frame_) %
                  (sizeof(kSpin) - 1)];
        hint = std::string(c_yel) + " " + glyph + " streaming" +
               (color_ ? "…" : "...") + "  ctrl-c cancel" + c_rst;
      } else if (scroll_ != 0) {
        hint = std::string(c_dim) + " PgUp/PgDn scroll (" +
               std::to_string(scroll_) + ") · End follows · /help" + c_rst;
      } else {
        hint = std::string(c_dim) +
               " /help commands · /run train · Enter send · Ctrl-J newline · "
               "wheel/PgUp scroll · Ctrl-C exit" +
               c_rst;
      }
      out << (color_ ? hint : strip_ansi(hint)) << "\033[K\r\n";
    }
    // Input box.
    {
      const std::size_t cols_sz = static_cast<std::size_t>(cols);
      const std::size_t dash_n = (cols_sz > 11) ? (cols_sz - 11) : 10;
      if (color_) {
        out << kDim << "┌─ input " << std::string(dash_n, '-') << "┐" << kReset
            << "\033[K\r\n";
      } else {
        out << "-- input " << std::string(dash_n, '-') << "--"
            << "\033[K\r\n";
      }
      const std::size_t first_wrap =
          (input_lines.size() > box_content)
              ? (input_lines.size() - box_content)
              : static_cast<std::size_t>(0);
      for (std::size_t row = 0; row < box_content; ++row) {
        const std::string echo =
            color_ ? input_lines[first_wrap + row]
                   : strip_ansi(input_lines[first_wrap + row]);
        if (color_) {
          out << kDim << "│ " << kReset << kBold << "❯ " << kReset << echo
              << "\033[K\r\n";
        } else {
          out << "| > " << echo << "\033[K\r\n";
        }
      }
      const std::size_t bottom_n = (cols_sz > 2) ? (cols_sz - 2) : 10;
      if (color_) {
        out << kDim << "└" << std::string(bottom_n, '-') << "┘" << kReset
            << "\033[K";
      } else {
        out << std::string(cols_sz, '-') << "\033[K";
      }
    }
    // Place cursor: map cursor_ byte offset to wrapped row/col.
    {
      // Rebuild wrap with byte starts (mirrors wrap_plain segmentation).
      std::vector<std::pair<std::string, std::size_t>> mapped;
      {
        std::string::size_type scan = 0;
        while (true) {
          const std::string::size_type nl = input_.find('\n', scan);
          const std::string para = (nl == std::string::npos)
                                       ? input_.substr(scan)
                                       : input_.substr(scan, nl - scan);
          if (para.empty()) {
            mapped.emplace_back("", scan);
          } else {
            std::string cur;
            std::size_t cur_start = scan;
            bool cur_started = false;
            std::string::size_type word_begin = 0;
            while (true) {
              std::string::size_type word_end = para.find(' ', word_begin);
              if (word_end == std::string::npos) {
                word_end = para.size();
              }
              const std::string word =
                  para.substr(word_begin, word_end - word_begin);
              const std::size_t word_off = scan + word_begin;
              if (cur.empty()) {
                if (word.size() <= input_w) {
                  cur = word;
                  cur_start = word_off;
                  cur_started = true;
                } else {
                  if (cur_started) {
                    mapped.emplace_back(cur, cur_start);
                    cur.clear();
                    cur_started = false;
                  }
                  std::string::size_type cut = 0;
                  while (cut < word.size()) {
                    std::string::size_type next = cut + input_w;
                    if (next >= word.size()) {
                      cur = word.substr(cut);
                      cur_start = word_off + cut;
                      cur_started = true;
                      break;
                    }
                    while (next > cut &&
                           (static_cast<unsigned char>(word[next]) & 0xC0U) ==
                               0x80U) {
                      --next;
                    }
                    if (next == cut) {
                      next = cut + input_w;
                    }
                    mapped.emplace_back(word.substr(cut, next - cut),
                                        word_off + cut);
                    cut = next;
                  }
                }
              } else if (cur.size() + 1 + word.size() <= input_w) {
                cur += " ";
                cur += word;
              } else {
                mapped.emplace_back(cur, cur_start);
                cur.clear();
                cur_started = false;
                if (word.size() <= input_w) {
                  cur = word;
                  cur_start = word_off;
                  cur_started = true;
                } else {
                  std::string::size_type cut = 0;
                  while (cut < word.size()) {
                    std::string::size_type next = cut + input_w;
                    if (next >= word.size()) {
                      cur = word.substr(cut);
                      cur_start = word_off + cut;
                      cur_started = true;
                      break;
                    }
                    while (next > cut &&
                           (static_cast<unsigned char>(word[next]) & 0xC0U) ==
                               0x80U) {
                      --next;
                    }
                    if (next == cut) {
                      next = cut + input_w;
                    }
                    mapped.emplace_back(word.substr(cut, next - cut),
                                        word_off + cut);
                    cut = next;
                  }
                }
              }
              if (word_end == para.size()) {
                break;
              }
              word_begin = word_end + 1;
            }
            mapped.emplace_back(cur,
                                cur_started ? cur_start : scan + para.size());
          }
          if (nl == std::string::npos) {
            break;
          }
          scan = nl + 1;
        }
      }
      int cur_row = 0;
      std::size_t cur_col = 0;
      bool placed = false;
      for (const auto& seg : mapped) {
        const std::size_t seg_end = seg.second + seg.first.size();
        if (cursor_ <= seg_end) {
          cur_col = cursor_ - seg.second;
          placed = true;
          break;
        }
        ++cur_row;
      }
      if (!placed && !mapped.empty()) {
        cur_row = static_cast<int>(mapped.size()) - 1;
        cur_col = mapped.back().first.size();
      }
      const int visible_first =
          (mapped.size() > box_content)
              ? (static_cast<int>(mapped.size()) - static_cast<int>(box_content))
              : 0;
      int show_row = cur_row - visible_first;
      if (show_row < 0) {
        show_row = 0;
      }
      if (show_row >= static_cast<int>(box_content)) {
        show_row = static_cast<int>(box_content) - 1;
      }
      const int cursor_row =
          header_rows + avail + hint_rows + 1 + show_row + 1;  // 1-based
      const int cursor_col = static_cast<int>(cur_col) + 5;  // "│ ❯ " wide
      out << "\033[" << cursor_row << ";" << cursor_col << "H\033[?25h";
    }
    std::cout << out.str() << std::flush;
  }

  // — key handling: returns true when the session should exit —
  bool handle_key(RawGuard& raw) {
    unsigned char first = 0;
    const ssize_t got = ::read(STDIN_FILENO, &first, 1);
    if (got <= 0) {
      return false;
    }
    if (first == 0x03U) {  // Ctrl-C
      if (!input_.empty()) {
        input_.clear();
        cursor_ = 0;
        return false;
      }
      return true;
    }
    if (first == 0x04U) {  // Ctrl-D
      if (input_.empty()) {
        return true;
      }
      if (cursor_ < input_.size()) {
        input_.erase(cursor_, 1);
      }
      return false;
    }
    if (first == '\r') {
      return submit(raw);
    }
    if (first == '\n') {  // Ctrl-J: literal newline
      input_.insert(cursor_, 1, '\n');
      ++cursor_;
      return false;
    }
    if (first == 0x7FU || first == 0x08U) {  // Backspace
      if (cursor_ > 0) {
        std::size_t del = cursor_ - 1;
        while (del > 0 &&
               (static_cast<unsigned char>(input_[del]) & 0xC0U) == 0x80U) {
          --del;
        }
        input_.erase(del, cursor_ - del);
        cursor_ = del;
      }
      return false;
    }
    if (first == '\t') {
      complete_slash();
      return false;
    }
    if (first == 0x01U) {  // Ctrl-A
      cursor_ = 0;
      return false;
    }
    if (first == 0x05U) {  // Ctrl-E
      cursor_ = input_.size();
      return false;
    }
    if (first == 0x02U) {  // Ctrl-B
      if (cursor_ > 0) {
        --cursor_;
      }
      return false;
    }
    if (first == 0x06U) {  // Ctrl-F
      if (cursor_ < input_.size()) {
        ++cursor_;
      }
      return false;
    }
    if (first == 0x15U) {  // Ctrl-U
      input_.erase(0, cursor_);
      cursor_ = 0;
      return false;
    }
    if (first == 0x0BU) {  // Ctrl-K
      input_.erase(cursor_);
      return false;
    }
    if (first == 0x17U) {  // Ctrl-W
      std::size_t end = cursor_;
      while (end > 0 && input_[end - 1] == ' ') {
        --end;
      }
      while (end > 0 && is_word_char(input_[end - 1])) {
        --end;
      }
      input_.erase(end, cursor_ - end);
      cursor_ = end;
      return false;
    }
    if (first == 0x0CU) {  // Ctrl-L
      scroll_ = 0;
      return false;
    }
    if (first == 0x1BU) {  // Esc / CSI / Alt- combos
      handle_escape();
      return false;
    }
    if ((first >= 0x20U && first < 0x7FU) || first >= 0x80U) {
      input_.insert(cursor_, 1, static_cast<char>(first));
      ++cursor_;
      return false;
    }
    return false;
  }

  void handle_escape() {
    struct pollfd watch {};
    watch.fd = STDIN_FILENO;
    watch.events = POLLIN;
    watch.revents = 0;
    const int ready = ::poll(&watch, 1, 25);
    if (ready <= 0) {
      // Lone Esc: clear input, else follow tail.
      if (!input_.empty()) {
        input_.clear();
        cursor_ = 0;
      } else {
        scroll_ = 0;
      }
      return;
    }
    unsigned char second = 0;
    if (::read(STDIN_FILENO, &second, 1) <= 0) {
      return;
    }
    if (second == '\r' || second == '\n') {  // Alt-Enter: newline
      input_.insert(cursor_, 1, '\n');
      ++cursor_;
      return;
    }
    if (second == 'b' || second == 'B') {
      move_word(-1);
      return;
    }
    if (second == 'f' || second == 'F') {
      move_word(1);
      return;
    }
    if (second != '[') {
      return;
    }
    // CSI sequence: collect until final byte.
    std::string params;
    while (params.size() < 16) {
      unsigned char ch = 0;
      struct pollfd inner {};
      inner.fd = STDIN_FILENO;
      inner.events = POLLIN;
      inner.revents = 0;
      if (::poll(&inner, 1, 50) <= 0) {
        return;
      }
      if (::read(STDIN_FILENO, &ch, 1) <= 0) {
        return;
      }
      if (ch >= 0x40U && ch <= 0x7EU) {
        handle_csi(params, ch);
        return;
      }
      params += static_cast<char>(ch);
    }
  }

  void handle_csi(const std::string& params, unsigned char final) {
    if ((final == 'M' || final == 'm') && !params.empty() &&
        params[0] == '<') {
      // SGR mouse report "<Cb;Cx;Cy": only the wheel matters here.
      // Cb bit 64 set => wheel; bit 0 => down, else up. Clicks, drags
      // and motion are deliberately ignored.
      int cb = -1;
      try {
        const std::string::size_type semi = params.find(';', 1);
        cb = std::stoi(params.substr(
            1, semi == std::string::npos ? std::string::npos : semi - 1));
      } catch (...) {
        cb = -1;
      }
      if (cb >= 0 && (cb & 64) != 0) {
        if ((cb & 1) != 0) {
          const std::size_t step = 3;
          scroll_ = (scroll_ > step) ? (scroll_ - step)
                                     : static_cast<std::size_t>(0);
        } else {
          scroll_ += static_cast<std::size_t>(3);
        }
      }
      return;
    }
    if (final == 'A') {  // Up: history
      if (!input_history_.empty() && hist_pos_ > 0) {
        if (hist_pos_ == input_history_.size()) {
          draft_ = input_;
        }
        --hist_pos_;
        input_ = input_history_[hist_pos_];
        cursor_ = input_.size();
      }
      return;
    }
    if (final == 'B') {  // Down
      if (hist_pos_ < input_history_.size()) {
        ++hist_pos_;
        input_ = (hist_pos_ == input_history_.size())
                     ? draft_
                     : input_history_[hist_pos_];
        cursor_ = input_.size();
      }
      return;
    }
    if (final == 'C') {  // Right
      if (params == "1;5") {
        move_word(1);
      } else if (cursor_ < input_.size()) {
        ++cursor_;
      }
      return;
    }
    if (final == 'D') {  // Left
      if (params == "1;5") {
        move_word(-1);
      } else if (cursor_ > 0) {
        --cursor_;
      }
      return;
    }
    if (final == 'H') {  // Home
      cursor_ = 0;
      return;
    }
    if (final == 'F') {  // End
      cursor_ = input_.size();
      return;
    }
    if (final == '~') {
      if (params == "3") {  // Delete
        if (cursor_ < input_.size()) {
          input_.erase(cursor_, 1);
        }
      } else if (params == "1" || params == "7") {
        cursor_ = 0;
      } else if (params == "4" || params == "8") {
        cursor_ = input_.size();
      } else if (params == "5") {  // PgUp
        scroll_ += static_cast<std::size_t>(10);
      } else if (params == "6") {  // PgDn
        const std::size_t step = 10;
        scroll_ = (scroll_ > step) ? (scroll_ - step) : static_cast<std::size_t>(0);
      }
      return;
    }
  }

  void move_word(int dir) {
    if (dir < 0) {
      while (cursor_ > 0 && input_[cursor_ - 1] == ' ') {
        --cursor_;
      }
      while (cursor_ > 0 && is_word_char(input_[cursor_ - 1])) {
        --cursor_;
      }
    } else {
      while (cursor_ < input_.size() && input_[cursor_] == ' ') {
        ++cursor_;
      }
      while (cursor_ < input_.size() && is_word_char(input_[cursor_])) {
        ++cursor_;
      }
    }
  }

  void complete_slash() {
    if (input_.empty() || input_[0] != '/' ||
        input_.find(' ') != std::string::npos) {
      return;
    }
    static const char* kCmds[] = {"/run",     "/predict", "/validate",
                                  "/status",  "/license", "/hwid",
                                  "/model",   "/provider", "/key",
                                  "/rag",     "/clear",   "/help",
                                  "/exit",    "/quit",    "/history",
                                  "/sample"};
    const std::string frag = input_;
    const char* match = nullptr;
    int count = 0;
    for (const char* cand : kCmds) {
      if (starts_with(cand, frag)) {
        match = cand;
        ++count;
      }
    }
    if (count == 1 && match != nullptr) {
      input_ = std::string(match) + " ";
      cursor_ = input_.size();
    } else if (count > 1) {
      std::string opts = "candidates:";
      for (const char* cand : kCmds) {
        if (starts_with(cand, frag)) {
          opts += std::string(" ") + cand;
        }
      }
      push('s', opts);
    }
  }

  // Run a blocking subcommand outside the alternate screen.
  int run_outside(RawGuard& raw, const std::function<int()>& fn) {
    raw.restore();
    std::cout << kMouseOff << kAltOff << std::flush;
    const int code = fn();
    std::cout << "\n" << kDim << "[enter] back to haql" << kReset << std::flush;
    std::string dummy;
    std::getline(std::cin, dummy);
    std::cout << kAltOn << kMouseOn << std::flush;
    raw.reapply();
    return code;
  }

  // Same as run_outside, plus a transcript receipt so no command ever
  // returns to the prompt with zero output (the subcommand itself ran
  // outside the alternate screen, leaving nothing in the transcript).
  int run_outside_with_receipt(RawGuard& raw, const std::string& label,
                               const std::function<int()>& fn) {
    const int code = run_outside(raw, fn);
    if (code == 0) {
      push('s', label + " finished (exit 0).");
    } else {
      push('e', label + " failed (exit " + std::to_string(code) + ").");
    }
    return code;
  }

  bool need_license(const char* what) {
    std::string detail;
    std::string hwid;
    if (licensed_ok(detail, hwid)) {
      licensed_ = true;
      license_detail_ = detail;
      hwid_ = hwid;
      return true;
    }
    licensed_ = false;
    hwid_ = hwid;
    push('e', std::string(what) + " requires a valid license.\n" + detail +
                  "\nDevice ID: " + hwid_ +
                  "\nActivate: /license  (then paste your HAQL1. key)");
    return false;
  }

  // ── Router helpers (single pre-dispatch router) ─────────────────────
  static bool is_yes_answer(const std::string& text) {
    const std::string low = lower_of(trim_ws(text));
    return low == "y" || low == "yes";
  }

  static bool is_no_answer(const std::string& text) {
    const std::string low = lower_of(trim_ws(text));
    return low == "n" || low == "no";
  }

  static std::string first_line_trimmed_local(const std::string& text) {
    std::string::size_type end = text.find('\n');
    std::string first =
        (end == std::string::npos) ? text : text.substr(0, end);
    // Also cut at '\r'.
    const std::string::size_type cret = first.find('\r');
    if (cret != std::string::npos) {
      first = first.substr(0, cret);
    }
    return trim_ws(first);
  }

  // Blocking agent translate for the NL path. Uses the exact system
  // instruction: "translate this into haql-rs run flags only, output flags
  // as a single line, no prose." Returns the proposed single-line flags or ""
  // on failure. Never execs.
  std::string translate_raw_to_flags_blocking(const std::string& raw_text) {
    if (!need_license("chat")) {
      return "";
    }
    if (api_key_.empty()) {
      push('e', "HAQL_API_KEY not set — cannot translate. Set it with /key "
                "or export HAQL_API_KEY, then retry.");
      return "";
    }
    const Provider prov =
        detect_provider(api_key_, model_override_, provider_override_);
    if (prov.url.empty()) {
      push('e', "cannot map this key to a provider (" + prov.name +
                    "). Set one explicitly: /provider <name>.");
      return "";
    }
    const std::vector<ChatMsg> hist{
        ChatMsg{"user", raw_text},
    };
    std::string collected;
    const AiResult res = ai_stream_retry_with_system(
        api_key_, prov, nl_translate_instruction(), hist,
        [&](const std::string& delta) { collected += delta; }, []() {},
        [&](const std::string& note) { push('s', note); }, true);
    if (res.cancelled) {
      push('s', "[translate cancelled]");
      return "";
    }
    if (!res.ok) {
      push('e', res.error);
      return "";
    }
    // Agent contract: single line, flags only. Keep the first line.
    const std::string line = first_line_trimmed_local(collected);
    return line;
  }

  // Starts the NL-translate flow for `raw_text`: asks the agent for run
  // flags, then parks them behind an Execute? [y/n] confirm. Returns true
  // when a proposal is pending, false when translation produced nothing
  // (the failure is already shown; the caller must not fall through to
  // chat on its own).
  bool start_nl_flow(const std::string& raw_text) {
    push('s', "could not parse as run flags — asking the agent to translate "
              "(no execution until you confirm).");
    render();
    const std::string proposed = translate_raw_to_flags_blocking(raw_text);
    if (proposed.empty()) {
      return false;
    }
    pending_nl_raw_ = raw_text;
    pending_nl_flags_ = proposed;
    awaiting_nl_confirm_ = true;
    push('s', "proposed flags: `" + proposed + "`\nExecute? [y/n]");
    return true;
  }

  void start_fuzzy_flow(const std::string& raw_text,
                        const std::string& match) {
    pending_fuzzy_raw_ = raw_text;
    pending_fuzzy_match_ = match;
    awaiting_fuzzy_confirm_ = true;
    push('s', "did you mean " + match + "? [y/n]");
  }

  bool exec_validated_run_tokens(const std::vector<std::string>& toks_incl_sub,
                                 const std::string& label, RawGuard& raw) {
    if (toks_incl_sub.empty() || toks_incl_sub[0] != "run") {
      push('e', "translate produced a non-run command — refusing to exec.");
      return false;
    }
    if (!try_parse_cli_tokens(toks_incl_sub)) {
      push('e', "proposed flags failed validation — refusing to exec.");
      return false;
    }
    if (!need_license("run")) {
      return false;
    }
    std::vector<std::string> flag_toks(toks_incl_sub.begin() + 1,
                                       toks_incl_sub.end());
    run_outside_with_receipt(raw, label,
                             [flag_toks]() { return run_subcommand("run", flag_toks); });
    return true;
  }

  // Returns true when `text` was consumed as a y/n answer to a pending
  // confirm. Returns false when there was no pending confirm, or when the
  // text was not y/n (pending is cancelled and the caller should route the
  // text as fresh input).
  bool handle_pending_confirm(const std::string& text, RawGuard& raw) {
    if (awaiting_nl_confirm_) {
      if (is_yes_answer(text)) {
        const std::string flags = pending_nl_flags_;
        awaiting_nl_confirm_ = false;
        pending_nl_raw_.clear();
        pending_nl_flags_.clear();
        std::vector<std::string> toks = tokenize_cli_tail(flags);
        // Agent returns flags only ("-e 20 ..."); accept a leading "run" too.
        if (!toks.empty() && toks[0] != "run") {
          toks.insert(toks.begin(), "run");
        }
        if (toks.empty()) {
          push('e', "empty proposal — nothing to exec.");
          return true;
        }
        exec_validated_run_tokens(toks, "run " + flags, raw);
        return true;
      }
      if (is_no_answer(text)) {
        const bool to_chat = nl_decline_to_chat_;
        const std::string chat_text = nl_decline_chat_text_;
        awaiting_nl_confirm_ = false;
        pending_nl_raw_.clear();
        pending_nl_flags_.clear();
        nl_decline_to_chat_ = false;
        nl_decline_chat_text_.clear();
        if (to_chat) {
          push('s', "declined — routing to chat.");
          ask_ai(chat_text);
        } else {
          push('s', "cancelled — nothing executed.");
        }
        return true;
      }
      // Not y/n: cancel the pending translate and treat input as fresh.
      awaiting_nl_confirm_ = false;
      pending_nl_raw_.clear();
      pending_nl_flags_.clear();
      nl_decline_to_chat_ = false;
      nl_decline_chat_text_.clear();
      push('s', "cancelled pending translate — routing new input.");
      return false;
    }
    if (awaiting_fuzzy_confirm_) {
      if (is_yes_answer(text)) {
        const std::string orig = pending_fuzzy_raw_;
        awaiting_fuzzy_confirm_ = false;
        pending_fuzzy_raw_.clear();
        pending_fuzzy_match_.clear();
        const std::vector<std::string> corrected =
            corrected_run_tokens(orig);
        if (fuzzy_confirm_outcome(corrected) ==
            FuzzyYesOutcome::kNlTranslate) {
          // Same fallback as the !// prefix path: NL-translate with y/n
          // confirm. Never fall through to chat here; chat happens only if
          // the user declines the translated proposal.
          nl_decline_to_chat_ = true;
          nl_decline_chat_text_ = orig;
          if (!start_nl_flow(orig)) {
            nl_decline_to_chat_ = false;
            nl_decline_chat_text_.clear();
          }
          return true;
        }
        std::string corrected_label = "run";
        for (std::size_t idx = 1; idx < corrected.size(); ++idx) {
          corrected_label += " " + corrected[idx];
        }
        exec_validated_run_tokens(corrected, corrected_label, raw);
        return true;
      }
      if (is_no_answer(text)) {
        const std::string orig = pending_fuzzy_raw_;
        awaiting_fuzzy_confirm_ = false;
        pending_fuzzy_raw_.clear();
        pending_fuzzy_match_.clear();
        push('s', "ok — routing to chat.");
        ask_ai(orig);
        return true;
      }
      awaiting_fuzzy_confirm_ = false;
      pending_fuzzy_raw_.clear();
      pending_fuzzy_match_.clear();
      push('s', "cancelled pending prompt — routing new input.");
      return false;
    }
    return false;
  }

  // Single router: runs before dispatch to `!`, `/`, or chat.
  // Returns true when the session should exit.
  bool dispatch_routed(const std::string& text, const RouteResult& routed,
                       RawGuard& raw) {
    if (routed.action == RouteAction::ExecDirect) {
      if (!text.empty() && text[0] == '/') {
        return handle_slash(text, raw);
      }
      if (!text.empty() && text[0] == '!') {
        handle_bang(text);
        return false;
      }
      ask_ai(text);
      return false;
    }
    if (routed.action == RouteAction::NlTranslate) {
      start_nl_flow(text);
      return false;
    }
    if (routed.action == RouteAction::FuzzyPrompt) {
      start_fuzzy_flow(text, routed.fuzzy_match);
      return false;
    }
    ask_ai(text);
    return false;
  }

  // Returns true when the session should exit.
  bool submit(RawGuard& raw) {
    const std::string text = trim_ws(input_);
    if (text.empty()) {
      return false;
    }
    input_history_.push_back(input_);
    hist_pos_ = input_history_.size();
    draft_.clear();
    input_.clear();
    cursor_ = 0;
    scroll_ = 0;
    push('u', text);
    // Pending y/n confirmations take precedence over fresh routing.
    if (awaiting_nl_confirm_ || awaiting_fuzzy_confirm_) {
      if (handle_pending_confirm(text, raw)) {
        return false;
      }
      // Not y/n: pending was cancelled above; fall through and route `text`
      // as fresh input.
    }
    const RouteResult routed = route_input(text);
    return dispatch_routed(text, routed, raw);
  }

  // Returns true when the session should exit.
  bool handle_slash(const std::string& text, RawGuard& raw) {
    const std::string::size_type space = text.find(' ');
    const std::string cmd =
        (space == std::string::npos) ? text : text.substr(0, space);
    const std::string tail =
        (space == std::string::npos) ? "" : trim_ws(text.substr(space + 1));
    const std::vector<std::string> toks = tokenize(tail);

    if (cmd == "/exit" || cmd == "/quit" || cmd == "/q") {
      push('s', "bye");
      save_chat_history(chat_history_);
      return true;
    }
    if (cmd == "/help" || cmd == "/?") {
      push('s', kSlashHelp);
      return false;
    }
    if (cmd == "/clear") {
      transcript_.clear();
      scroll_ = 0;
      return false;
    }
    if (cmd == "/hwid") {
      push('s', std::string("HWID: ") + license::get_hwid());
      return false;
    }
    if (cmd == "/rag") {
      push('s', list_rag_docs());
      return false;
    }
    if (cmd == "/sample") {
      push('s', "sample: run `/run -e 10 -n 500 -q` for a fast demo, or "
                "`/validate --epochs 10 -q`.");
      return false;
    }
    if (cmd == "/history") {
      if (tail == "clear") {
        chat_history_.clear();
        save_chat_history(chat_history_);
        push('s', "conversation history cleared");
      } else {
        push('s', "history: " + std::to_string(chat_history_.size()) +
                      " messages (" + history_path() +
                      ") · /history clear to wipe");
      }
      return false;
    }
    if (cmd == "/model") {
      const Provider cur =
          detect_provider(api_key_, model_override_, provider_override_);
      if (cur.url.empty()) {
        push('e', "set a provider first: /provider <name>\nknown: " +
                      provider_list());
        return false;
      }
      const std::vector<CatalogEntry> cat = provider_models(cur.name);
      const std::string effective =
          model_override_.empty() ? cur.model : model_override_;
      if (tail.empty()) {
        std::string msg = "provider: " + cur.name + "\nmodels:\n";
        for (std::size_t idx = 0; idx < cat.size(); ++idx) {
          msg += "  " + std::to_string(idx + 1) + ". " + cat[idx].id + " — " +
                 cat[idx].note +
                 (effective == cat[idx].id ? "  [current]\n" : "\n");
        }
        if (cat.empty()) {
          msg += "  (custom provider — any model id accepted)\n";
        }
        msg += "select: /model <number|id> · back to default: /model auto";
        push('s', msg);
        return false;
      }
      if (lower_of(tail) == "auto") {
        model_override_.clear();
        save_repl_config(provider_override_, "");
        push('s', "model back to default (" + cur.model + ")");
        return false;
      }
      bool numeric = !tail.empty();
      for (char ch : tail) {
        if (ch < '0' || ch > '9') {
          numeric = false;
        }
      }
      std::string pick;
      if (numeric) {
        const std::size_t num =
            static_cast<std::size_t>(std::stoul(tail));
        if (num >= 1 && num <= cat.size()) {
          pick = cat[num - 1].id;
        }
      } else {
        for (const CatalogEntry& item : cat) {
          if (lower_of(item.id) == lower_of(tail)) {
            pick = item.id;
            break;
          }
        }
        if (pick.empty()) {
          pick = tail;  // custom endpoint/model id, accepted as-is
        }
      }
      if (pick.empty()) {
        push('e', "no model #" + tail + " (1-" + std::to_string(cat.size()) +
                      ")");
        return false;
      }
      model_override_ = pick;
      save_repl_config(provider_override_, pick);
      push('s', "model set to " + pick + " (saved)");
      return false;
    }
    if (cmd == "/provider") {
      if (tail.empty()) {
        const Provider prov = detect_provider(api_key_, model_override_,
                                              provider_override_);
        push('s', "provider: " + prov.name +
                      (prov.url.empty() ? "" : " (" + prov.url + ")") +
                      "\nknown: " + provider_list() +
                      "\n(vendors sharing the sk- prefix are guessed — "
                      "override if wrong)");
      } else {
        Provider prov;
        if (provider_by_name(lower_of(tail), prov)) {
          provider_override_ = lower_of(tail);
          model_override_.clear();  // old model id may not exist here
          save_repl_config(provider_override_, "");
          push('s', "provider set to " + provider_override_ + " (" +
                        prov.url + ") — model reset to default, pick with "
                                   "/model (saved)");
        } else {
          push('e', "unknown provider: " + tail +
                        "\nknown: " + provider_list());
        }
      }
      return false;
    }
    if (cmd == "/key") {
      if (tail.empty()) {
        if (api_key_.empty()) {
          push('s', "HAQL_API_KEY is not set — set it with /key <value> (saved) "
                    "or export HAQL_API_KEY.");
        } else {
          push('s', "HAQL_API_KEY: " + api_key_.substr(0, 5) + "… (" +
                        std::to_string(api_key_.size()) + " chars)");
        }
      } else {
        api_key_ = trim_ws(tail);
        ::setenv("HAQL_API_KEY", api_key_.c_str(), 1);
        if (save_api_key_file(api_key_)) {
          push('s', "API key saved.");
        } else {
          push('e', "API key set for this session only — could not write " +
                        api_key_file_path() + ".");
        }
      }
      return false;
    }
    if (cmd == "/license") {
      if (!tail.empty()) {
        std::string msg;
        if (save_license_key(tail, msg)) {
          licensed_ = true;
          license_detail_ = msg;
          push('s', msg);
        } else {
          push('e', msg + "\nHWID: " + license::get_hwid());
        }
        return false;
      }
      run_outside_with_receipt(raw, "/license", []() {
        ParsedArgs args;
        return cmd_license(args);
      });
      refresh_license();
      return false;
    }
    if (cmd == "/status") {
      run_outside_with_receipt(raw, "/status", []() {
        ParsedArgs args;
        return cmd_status(args);
      });
      return false;
    }
    if (cmd == "/run" || cmd == "/predict" || cmd == "/validate") {
      if (!need_license(cmd.c_str() + 1)) {
        return false;
      }
      const std::string sub = cmd.substr(1);
      std::string label = cmd;
      if (toks.empty()) {
        // Bare `/run` runs with defaults (unlike bare `!run`, which only
        // attaches output and therefore shows usage). Announce the defaults
        // and record a completion receipt — never run silently.
        label += " with no args — using defaults (" +
                 describe_command_defaults(sub) + ")";
        push('s', label + " — starting…");
      } else {
        label += " " + tail;
      }
      run_outside_with_receipt(raw, label,
                               [sub, toks]() { return run_subcommand(sub, toks); });
      return false;
    }
    push('e', "unknown command: " + cmd + "  (try /help)");
    return false;
  }

  void refresh_license() {
    std::string detail;
    std::string hwid;
    licensed_ = licensed_ok(detail, hwid);
    license_detail_ = detail;
    hwid_ = hwid;
  }

  void handle_bang(const std::string& text) {
    if (starts_with(text, "!read ")) {
      const std::string name = trim_ws(text.substr(6));
      const std::string content = read_user_file(name);
      pending_file_ctx_ = "File " + name + ":\n" + content;
      push('s', "attached " + name + " (" + std::to_string(content.size()) +
                    " chars) to the next question");
      return;
    }
    if (text == "!run" || starts_with(text, "!run ")) {
      const std::string args =
          (text == "!run") ? "" : trim_ws(text.substr(5));
      if (args.empty()) {
        push('s', "usage: !run <haql-rs args> — attach a run's output to the "
                  "next question\n"
                  "  e.g. !run -e 10 -n 500 -q\n"
                  "  (to just train: /run -e 10 -n 500 -q)");
        return;
      }
      // Safety gate: never exec unparsed text. The router already trial-parses
      // via try_parse_cli_tokens; re-check here in case handle_bang is reached
      // directly. On failure, refuse and route to the NL-translate path.
      {
        const std::vector<std::string> check_toks =
            tokenize_cli_tail(trim_ws(text.substr(1)));
        if (!try_parse_cli_tokens(check_toks)) {
          start_nl_flow(text);
          return;
        }
      }
      const char* bin = std::getenv("HAQL_BIN");
      const std::string bin_str =
          (bin != nullptr && *bin != '\0') ? bin : "./build/src/haql-rs";
      int code = 0;
      const std::string out = run_shell_capture(bin_str + " " + args, code);
      const std::string capped =
          (out.size() > 3000) ? out.substr(out.size() - 3000) : out;
      pending_file_ctx_ = "(haql-rs " + args + ", exit " +
                          std::to_string(code) + ")\n" + capped;
      push('s', "attached `haql-rs " + args + "` output (" +
                    std::to_string(capped.size()) + " chars, exit " +
                    std::to_string(code) + ") to the next question");
      return;
    }
    // Generic shell.
    const std::string shell = text.substr(1);
    if (trim_ws(shell).empty()) {
      push('e', "usage: !<shell command>");
      return;
    }
    int code = 0;
    std::string out = run_shell_capture(shell, code);
    if (out.size() > 8000) {
      out = out.substr(0, 8000) + "\n…[truncated]";
    }
    push('s',
         "$ " + shell + "\n" + out + "[exit " + std::to_string(code) + "]");
  }

  void ask_ai(const std::string& text) {
    if (!need_license("chat")) {
      return;
    }
    if (api_key_.empty()) {
      push('e', "HAQL_API_KEY not set.\n"
                "export HAQL_API_KEY=sk-ant-… (Anthropic) / sk-… (OpenAI) / "
                "sk-or-… (OpenRouter) / gsk_… (Groq)\n"
                "or /key <value> to save it.");
      return;
    }
    std::string question = text;
    if (!pending_file_ctx_.empty()) {
      question += "\n\n[Context:\n" + pending_file_ctx_ + "\n]";
      pending_file_ctx_.clear();
    }
    const std::string rag = match_rag(question);
    if (!rag.empty()) {
      question += "\n\n[Relevant reference:\n" + rag + "\n]";
    }
    chat_history_.push_back(ChatMsg{"user", question});
    const Provider prov =
        detect_provider(api_key_, model_override_, provider_override_);
    if (prov.url.empty()) {
      push('e', "cannot map this key to a provider (" + prov.name +
                    ").\nSet one explicitly: /provider <name>\nknown: " +
                    provider_list());
      chat_history_.pop_back();
      return;
    }

    push('a', "");
    const std::size_t live_idx = transcript_.size() - 1;
    streaming_ = true;

    for (int round = 0; round < 3; ++round) {
      spin_frame_ = 0;
      render();
      const AiResult res =
          ai_stream_retry(api_key_, prov, chat_history_,
                    [&](const std::string& delta) {
                      transcript_[live_idx].text += delta;
                      render();
                    },
                    [&]() {
                      ++spin_frame_;
                      if (transcript_[live_idx].text.empty()) {
                        render();
                      }
                    },
                    [&](const std::string& note) {
                      push('s', note);
                      render();
                    },
                    true);
      if (res.cancelled) {
        transcript_[live_idx].text += "\n[cancelled]";
        chat_history_.push_back(
            ChatMsg{"assistant", transcript_[live_idx].text});
        break;
      }
      if (!res.ok) {
        transcript_[live_idx].kind = 'e';
        transcript_[live_idx].text = res.error;
        chat_history_.pop_back();  // drop the failed user turn
        break;
      }
      const std::optional<ToolCall> tool = parse_tool_call(res.text);
      if (!tool.has_value() || round == 2) {
        chat_history_.push_back(ChatMsg{"assistant", res.text});
        break;
      }
      push('s', "⚙ " + tool->name + " `" + tool->args + "` — running…");
      render();
      int tool_code = 0;
      const std::string tool_out = run_agent_tool(*tool, tool_code);
      chat_history_.push_back(ChatMsg{"assistant", res.text});
      chat_history_.push_back(
          ChatMsg{"user", "[tool " + tool->name + " exit " +
                              std::to_string(tool_code) + "]\n" + tool_out});
    }

    streaming_ = false;
    save_chat_history(chat_history_);
    render();
  }
};

// ── Non-TTY fallback loop ───────────────────────────────────────────────
// Outcome of the shared line-mode NL-translate + y/n confirm flow.
enum class FallbackNlOutcome { kExecuted, kDeclined, kFailed, kEof };

// Shared NL-translate fallback for line mode: translate raw text via the
// agent, show the proposal, require y/n, validate before exec. Used by both
// the `!`/`/` NlTranslate path and the fuzzy-confirm path so the two stay
// identical. kDeclined lets the caller decide what a "no" means (cancel vs
// fall through to chat); kEof means stdin closed during the confirm.
FallbackNlOutcome fallback_nl_flow(const std::string& raw_text,
                                   const std::string& api_key,
                                   const std::string& model_override,
                                   const std::string& provider_override) {
  // Do NOT exec raw text. Translate via the agent, show the proposal,
  // and require an explicit y/n before executing anything.
  std::cout << "could not parse as run flags — translating via agent "
               "(no execution until you confirm).\n";
  std::string detail;
  std::string hwid;
  if (!licensed_ok(detail, hwid)) {
    std::cout << "chat requires a valid license.\n" << detail << "\n";
    return FallbackNlOutcome::kFailed;
  }
  if (api_key.empty()) {
    std::cout << "HAQL_API_KEY not set.\n";
    return FallbackNlOutcome::kFailed;
  }
  const Provider prov =
      detect_provider(api_key, model_override, provider_override);
  if (prov.url.empty()) {
    std::cout << "cannot map this key to a provider (" << prov.name
              << ") — set one: /provider <name>\nknown: "
              << provider_list() << "\n";
    return FallbackNlOutcome::kFailed;
  }
  const std::vector<ChatMsg> tr_hist{ChatMsg{"user", raw_text}};
  std::string collected;
  const AiResult tr = ai_stream_retry_with_system(
      api_key, prov, nl_translate_instruction(), tr_hist,
      [&](const std::string& delta) { collected += delta; }, []() {},
      [](const std::string& note) {
        std::cout << "\n" << note << "\n" << std::flush;
      },
      false);
  if (!tr.ok) {
    std::cout << tr.error << "\n";
    return FallbackNlOutcome::kFailed;
  }
  std::string proposed = trim_ws(collected);
  {
    const std::string::size_type nl = proposed.find('\n');
    if (nl != std::string::npos) {
      proposed = trim_ws(proposed.substr(0, nl));
    }
  }
  if (proposed.empty()) {
    std::cout << "translate returned empty — nothing to exec.\n";
    return FallbackNlOutcome::kFailed;
  }
  std::cout << "proposed flags: `" << proposed << "`\nExecute? [y/n] "
            << std::flush;
  std::string answer;
  if (!std::getline(std::cin, answer)) {
    return FallbackNlOutcome::kEof;
  }
  const std::string low = lower_of(trim_ws(answer));
  if (low != "y" && low != "yes") {
    std::cout << "cancelled — nothing executed.\n";
    return FallbackNlOutcome::kDeclined;
  }
  std::vector<std::string> ptoks = tokenize_cli_tail(proposed);
  if (!ptoks.empty() && ptoks[0] != "run") {
    ptoks.insert(ptoks.begin(), "run");
  }
  if (!try_parse_cli_tokens(ptoks)) {
    std::cout << "proposed flags failed validation — refusing to exec.\n";
    return FallbackNlOutcome::kFailed;
  }
  std::vector<std::string> flag_toks(ptoks.begin() + 1, ptoks.end());
  const int confirmed_code = run_subcommand("run", flag_toks);
  if (confirmed_code == 0) {
    std::cout << "[haql] run finished (exit 0).\n";
  } else {
    std::cout << "[haql] run failed (exit " << confirmed_code << ").\n";
  }
  return FallbackNlOutcome::kExecuted;
}

void fallback_repl() {
  const bool color = cli_color_on();
  const bool interactive = ::isatty(STDIN_FILENO) != 0;
  if (interactive) {
    if (color) {
      std::cout << "◉ haql-rs chat (line mode — pipe a TTY for the full TUI)\n"
                << "Type /help for commands, /exit to quit.\n";
    } else {
      std::cout << "haql-rs chat (line mode - pipe a TTY for the full TUI)\n"
                << "Type /help for commands, /exit to quit.\n";
    }
  }
  std::vector<ChatMsg> history = load_chat_history();
  std::string model_override;
  std::string provider_override;
  std::string file_ctx;
  std::string api_key = initial_api_key();
  std::string line;
  while (true) {
    if (interactive) {
      std::cout << "\nhaql> " << std::flush;
    }
    if (!std::getline(std::cin, line)) {
      break;
    }
    const std::string input = trim_ws(line);
    if (input.empty()) {
      continue;
    }
    // ── Single router: runs before dispatch to `!`, `/`, or chat ──────
    {
      const RouteResult routed = route_input(input);
      if (routed.action == RouteAction::NlTranslate) {
        const FallbackNlOutcome nl = fallback_nl_flow(
            input, api_key, model_override, provider_override);
        if (nl == FallbackNlOutcome::kEof) {
          break;
        }
        continue;
      }
      if (routed.action == RouteAction::FuzzyPrompt) {
        std::cout << "did you mean " << routed.fuzzy_match << "? [y/n] "
                  << std::flush;
        std::string answer;
        if (!std::getline(std::cin, answer)) {
          break;
        }
        const std::string low = lower_of(trim_ws(answer));
        // Set when the chained NL proposal was declined: the original input
        // must reach the chat dispatch below instead of being dropped.
        bool chain_to_chat = false;
        if (low == "y" || low == "yes") {
          const std::vector<std::string> corrected =
              corrected_run_tokens(input);
          if (fuzzy_confirm_outcome(corrected) ==
              FuzzyYesOutcome::kNlTranslate) {
            // Same fallback as the !// prefix path: NL-translate with y/n
            // confirm. Never fall through to chat here; chat happens only
            // if the user declines the translated proposal.
            const FallbackNlOutcome nl = fallback_nl_flow(
                input, api_key, model_override, provider_override);
            if (nl == FallbackNlOutcome::kEof) {
              break;
            }
            if (nl == FallbackNlOutcome::kDeclined) {
              std::cout << "declined — routing to chat.\n";
              // Fall through to the chat dispatch below (no continue).
              chain_to_chat = true;
            } else {
              continue;
            }
          } else {
            std::vector<std::string> flag_toks(corrected.begin() + 1,
                                               corrected.end());
            const std::string sub =
                corrected.empty() ? "run" : corrected[0];
            if (sub != "run" && sub != "predict" && sub != "validate") {
              std::cout << "unsupported corrected subcommand.\n";
              continue;
            }
            std::string detail;
            std::string hwid;
            if (!licensed_ok(detail, hwid)) {
              std::cout << sub << " requires a valid license.\n"
                        << detail << "\n";
              continue;
            }
            const int fuzzy_code = run_subcommand(sub, flag_toks);
            if (fuzzy_code == 0) {
              std::cout << "[haql] " << sub << " finished (exit 0).\n";
            } else {
              std::cout << "[haql] " << sub << " failed (exit " << fuzzy_code
                        << ").\n";
            }
            continue;
          }
        } else {
          std::cout << "ok — routing to chat (or Ctrl-C to stay).\n";
          // Fall through to chat handling below for the original input is
          // complex; for line mode a "no" simply leaves the original text
          // unexecuted. The user can rephrase as chat on the next prompt.
        }
        if (!chain_to_chat) {
          continue;
        }
      }
      // ExecDirect / Chat fall through to the existing dispatch below.
    }
    if (input == "/exit" || input == "/quit" || input == "/q") {
      break;
    }
    if (input == "/help" || input == "/?") {
      std::cout << kSlashHelp << "\n";
      continue;
    }
    if (input == "/clear") {
      history.clear();
      continue;
    }
    if (input == "/status") {
      ParsedArgs args;
      cmd_status(args);
      continue;
    }
    if (input == "/hwid") {
      std::cout << license::get_hwid() << "\n";
      continue;
    }
    if (starts_with(input, "/license")) {
      const std::string tail = trim_ws(input.substr(8));
      if (!tail.empty()) {
        std::string msg;
        save_license_key(tail, msg);
        std::cout << msg << "\n";
      } else {
        ParsedArgs args;
        cmd_license(args);
      }
      continue;
    }
    if (input == "/rag") {
      std::cout << list_rag_docs();
      continue;
    }
    if (input == "/history") {
      std::cout << "history: " << history.size() << " messages (" +
                       history_path() + ")\n";
      continue;
    }
    if (starts_with(input, "/model")) {
      const std::string tail = trim_ws(input.substr(6));
      const Provider cur =
          detect_provider(api_key, model_override, provider_override);
      if (cur.url.empty()) {
        std::cout << "set a provider first: /provider <name>\nknown: "
                  << provider_list() << "\n";
        continue;
      }
      const std::vector<CatalogEntry> cat = provider_models(cur.name);
      const std::string effective =
          model_override.empty() ? cur.model : model_override;
      if (tail.empty()) {
        std::cout << "provider: " << cur.name << "\nmodels:\n";
        for (std::size_t idx = 0; idx < cat.size(); ++idx) {
          std::cout << "  " << (idx + 1) << ". " << cat[idx].id << " — "
                    << cat[idx].note
                    << (effective == cat[idx].id ? "  [current]\n" : "\n");
        }
        if (cat.empty()) {
          std::cout << "  (custom provider — any model id accepted)\n";
        }
        std::cout << "select: /model <number|id> · back to default: /model "
                     "auto\n";
        continue;
      }
      if (lower_of(tail) == "auto") {
        model_override.clear();
        save_repl_config(provider_override, "");
        std::cout << "model back to default (" << cur.model << ")\n";
        continue;
      }
      bool numeric = !tail.empty();
      for (char ch : tail) {
        if (ch < '0' || ch > '9') {
          numeric = false;
        }
      }
      std::string pick;
      if (numeric) {
        const std::size_t num = static_cast<std::size_t>(std::stoul(tail));
        if (num >= 1 && num <= cat.size()) {
          pick = cat[num - 1].id;
        }
      } else {
        for (const CatalogEntry& item : cat) {
          if (lower_of(item.id) == lower_of(tail)) {
            pick = item.id;
            break;
          }
        }
        if (pick.empty()) {
          pick = tail;
        }
      }
      if (pick.empty()) {
        std::cout << "no model #" << tail << " (1-" << cat.size() << ")\n";
        continue;
      }
      model_override = pick;
      save_repl_config(provider_override, pick);
      std::cout << "model set to " << pick << " (saved)\n";
      continue;
    }
    if (starts_with(input, "/provider")) {
      const std::string tail = trim_ws(input.substr(9));
      if (tail.empty()) {
        const Provider cur =
            detect_provider(api_key, model_override, provider_override);
        std::cout << "provider: " + cur.name +
                         (cur.url.empty() ? "" : " (" + cur.url + ")") +
                         "\nknown: " + provider_list() + "\n";
      } else {
        Provider named;
        if (provider_by_name(lower_of(tail), named)) {
          provider_override = lower_of(tail);
          model_override.clear();
          save_repl_config(provider_override, "");
          std::cout << "provider set to " << provider_override
                    << " — model reset to default, pick with /model (saved)\n";
        } else {
          std::cout << "unknown provider: " << tail
                    << "\nknown: " + provider_list() + "\n";
        }
      }
      continue;
    }
    if (starts_with(input, "/key")) {
      const std::string tail = trim_ws(input.substr(4));
      if (tail.empty()) {
        std::cout << (api_key.empty() ? "HAQL_API_KEY not set\n"
                                      : "HAQL_API_KEY set (" +
                                            std::to_string(api_key.size()) +
                                            " chars)\n");
      } else {
        api_key = trim_ws(tail);
        ::setenv("HAQL_API_KEY", api_key.c_str(), 1);
        if (save_api_key_file(api_key)) {
          std::cout << "API key saved.\n";
        } else {
          std::cout << "API key set for this session only — could not write "
                    << api_key_file_path() << ".\n";
        }
      }
      continue;
    }
    if (starts_with(input, "/run ") || input == "/run" ||
        starts_with(input, "/predict ") || input == "/predict" ||
        starts_with(input, "/validate ") || input == "/validate") {
      const std::string::size_type space = input.find(' ');
      const std::string slash_cmd =
          (space == std::string::npos) ? input : input.substr(0, space);
      const std::string tail = (space == std::string::npos)
                                   ? ""
                                   : trim_ws(input.substr(space + 1));
      std::string detail;
      std::string hwid;
      if (!licensed_ok(detail, hwid)) {
        std::cout << slash_cmd.substr(1) << " requires a valid license.\n"
                  << detail << "\n";
        continue;
      }
      if (tail.empty()) {
        // Bare `/run` runs with defaults — announce them explicitly so the
        // command never executes silently.
        std::cout << "[haql] " << slash_cmd
                  << " with no args — using defaults: "
                  << describe_command_defaults(slash_cmd.substr(1)) << "\n";
      }
      const int run_code =
          run_subcommand(slash_cmd.substr(1), tokenize(tail));
      if (run_code == 0) {
        std::cout << "[haql] " << slash_cmd << " finished (exit 0).\n";
      } else {
        std::cout << "[haql] " << slash_cmd << " failed (exit " << run_code
                  << ").\n";
      }
      continue;
    }
    if (!input.empty() && input[0] == '/') {
      std::cout << "unknown command (try /help)\n";
      continue;
    }
    if (starts_with(input, "!read ")) {
      file_ctx = "File:\n" + read_user_file(trim_ws(input.substr(6)));
      std::cout << "attached (" << file_ctx.size() << " chars)\n";
      continue;
    }
    if (!input.empty() && input[0] == '!') {
      if (input == "!run") {
        std::cout << "usage: !run <haql-rs args>  e.g. !run -e 10 -n 500 -q\n";
        continue;
      }
      std::string shell = input.substr(1);
      if (starts_with(input, "!run ")) {
        // Safety gate: never exec unparsed text (router already gated, but
        // re-check here in case this block is reached directly).
        {
          const std::vector<std::string> check_toks =
              tokenize_cli_tail(trim_ws(input.substr(1)));
          if (!try_parse_cli_tokens(check_toks)) {
            std::cout << "could not parse as run flags — refusing to exec. "
                         "Rephrase with flags (e.g. `!run -e 10 -n 500 -q`) "
                         "or ask in plain words.\n";
            continue;
          }
        }
        const char* bin = std::getenv("HAQL_BIN");
        const std::string bin_str =
            (bin != nullptr && *bin != '\0') ? bin : "./build/src/haql-rs";
        shell = bin_str + " " + trim_ws(input.substr(5));
      } else {
        std::cout << "usage: !run <haql-rs args>  e.g. !run -e 10 -n 500 -q\n";
        continue;
      }
      int code = 0;
      const std::string out = run_shell_capture(shell, code);
      std::cout << out << "[exit " << code << "]\n";
      continue;
    }
    // Free text -> AI.
    {
      std::string detail;
      std::string hwid;
      if (!licensed_ok(detail, hwid)) {
        std::cout << "chat requires a valid license.\n" << detail << "\n";
        continue;
      }
      if (api_key.empty()) {
        std::cout << "HAQL_API_KEY not set.\n";
        continue;
      }
      std::string question = input;
      if (!file_ctx.empty()) {
        question += "\n\n[Context:\n" + file_ctx + "\n]";
        file_ctx.clear();
      }
      const std::string rag = match_rag(question);
      if (!rag.empty()) {
        question += "\n\n[Relevant reference:\n" + rag + "\n]";
      }
      history.push_back(ChatMsg{"user", question});
      const Provider prov =
          detect_provider(api_key, model_override, provider_override);
      if (prov.url.empty()) {
        std::cout << "cannot map this key to a provider (" << prov.name
                  << ") — set one: /provider <name>\nknown: "
                  << provider_list() << "\n";
        history.pop_back();
        continue;
      }
      if (color) {
        std::cout << "\n" << kBoldMagenta << "haql-rs" << kReset << "\n"
                  << std::flush;
      } else {
        std::cout << "\nhaql-rs\n" << std::flush;
      }
      std::string full;
      bool failed_turn = false;
      for (int round = 0; round < 3; ++round) {
        const AiResult res =
            ai_stream_retry(api_key, prov, history,
                      [&](const std::string& delta) {
                        full += delta;
                        std::cout << delta << std::flush;
                      },
                      []() {},
                      [](const std::string& note) {
                        std::cout << "\n" << note << "\n" << std::flush;
                      },
                      false);
        std::cout << "\n" << std::flush;
        if (res.cancelled) {
          full += "\n[cancelled]";
          break;
        }
        if (!res.ok) {
          if (color) {
            std::cout << kRed << res.error << kReset << "\n";
          } else {
            std::cout << res.error << "\n";
          }
          failed_turn = true;
          break;
        }
        const std::optional<ToolCall> tool = parse_tool_call(res.text);
        if (!tool.has_value() || round == 2) {
          break;
        }
        if (color) {
          std::cout << "⚙ " << tool->name << " `" << tool->args << "` — running…"
                    << std::flush;
        } else {
          std::cout << "* " << tool->name << " `" << tool->args << "` - running..."
                    << std::flush;
        }
        int tool_code = 0;
        const std::string tool_out = run_agent_tool(*tool, tool_code);
        std::cout << " exit " << tool_code << "\n" << std::flush;
        history.push_back(ChatMsg{"assistant", full});
        full.clear();
        history.push_back(
            ChatMsg{"user", "[tool " + tool->name + " exit " +
                                std::to_string(tool_code) + "]\n" + tool_out});
      }
      if (failed_turn) {
        history.pop_back();  // drop the failed user turn
      } else {
        history.push_back(ChatMsg{"assistant", full});
      }
      save_chat_history(history);
    }
  }
  save_chat_history(history);
  if (interactive) {
    std::cout << "bye\n";
  }
}
#endif

}  // namespace
}  // namespace haql

namespace haql {
int cmd_repl() {
#if defined(_WIN32)
  return windows_line_repl();
#else
  const char* no_tui = std::getenv("HAQL_NO_TUI");
  const bool tty = ::isatty(STDIN_FILENO) != 0 && ::isatty(STDOUT_FILENO) != 0;
  if (!tty || (no_tui != nullptr && *no_tui != '\0' && no_tui[0] != '0')) {
    fallback_repl();
    return 0;
  }
  Tui tui;
  return tui.run();
#endif
}
}  // namespace haql
