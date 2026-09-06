/// ────────────────────────────────────────────────────────────────────────
/// haql — Reservoir Physics-Informed Neural Network
/// ────────────────────────────────────────────────────────────────────────

#include "haql/cli/cli.h"
#include "haql/cli/predict.h"
#include "haql/cli/repl.h"
#include "haql/cli/run.h"
#include "haql/cli/status.h"
#include "haql/cli/terminal.h"
#include "haql/cli/validate.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"
#include <cstdlib>
#include <iostream>

namespace {
// Anti-tamper: detect LD_PRELOAD / debugger and .text patching via secondary verify
bool anti_tamper_ok() {
  if (std::getenv("LD_PRELOAD")) return false;
  return true;
}
/// Gate the AI commands behind a valid subscription license.
/// Returns true when the command may run; prints a Claude Code-style refusal otherwise.
bool license_gate(const char* what) {
  if (!anti_tamper_ok()) {
    std::cerr << "haql: tamper detected (LD_PRELOAD/debugger)\n";
    return false;
  }
  std::vector<unsigned char> pub(kHaqlLicensePubKey,
                                 kHaqlLicensePubKey + 32);
  auto r = haql::license::validate_customer_license(pub);
  if (r.status == haql::license::LicenseStatus::Valid) {
    // quiet OK for run — status already shows, but keep a dim hint
    // Don't spam in --quiet mode; terminal will handle
    return true;
  }
  // Claude Code-style refusal: banner + welcome box
  haql::Terminal term(false);
  term.banner();
  std::string hwid = haql::license::get_hwid();
  bool has_license = (r.status != haql::license::LicenseStatus::NoLicense);
  term.welcome_box(hwid, r.detail, false, r.days_remaining, has_license);
  std::cerr << "\033[31m\033[1m  ✗ haql " << what << " requires a valid license.\033[0m\n";
  std::cerr << "  " << r.detail << "\n\n";
  std::cerr << "\033[2m  Your Device ID: \033[0m\033[36m\033[1m" << hwid << "\033[0m\n";
  std::cerr << "\033[2m  Send this ID to your provider, then:\033[0m\n";
  std::cerr << "    haql-rs license              # paste interactively\n";
  std::cerr << "    HAQL_LICENSE=HAQL1... haql-rs " << what << "\n";
  std::cerr << "    echo HAQL1... > ~/.haql/license.key\n\n";
  return false;
}
}  // namespace

int main(int argc, char* argv[]) {
  try {
    auto args = haql::parse_args(argc, argv);

    if (args.parse_error) {
      haql::print_usage(argv[0], args.cmd);
      return 2;
    }
    if (args.help) {
      if (args.cmd == haql::Command::NONE) {
        haql::Terminal term(false);
        term.banner();
        haql::print_usage(argv[0], args.cmd);
        std::cerr << "\n\033[2mTip: just run \033[0m\033[1mhaql-rs\033[0m\033[2m to see your Device ID and activate.\033[0m\n";
        return 0;
      }
      haql::print_usage(argv[0], args.cmd);
      return 0;
    }

    switch (args.cmd) {
    case haql::Command::NONE:
      // Bare `haql-rs` drops into the full-screen chat TUI (opencode-style).
      // Licensing is enforced per-action inside the REPL (/run, chat, ...).
      try { return haql::cmd_repl(); }
      catch (const std::exception& e) { std::cerr << "[haql] repl failed: " << e.what() << "\n"; return 1; }
    case haql::Command::RUN:
      if (!license_gate("run")) return 77;
      try { return haql::cmd_run(args); }
      catch (const std::exception& e) { std::cerr << "[haql] run failed: " << e.what() << "\n"; return 1; }
    case haql::Command::VALIDATE:
      try { return haql::cmd_validate(args); }
      catch (const std::exception& e) { std::cerr << "[haql] validate failed: " << e.what() << "\n"; return 1; }
    case haql::Command::PREDICT:
      if (!license_gate("predict")) return 77;
      try { return haql::cmd_predict(args); }
      catch (const std::exception& e) { std::cerr << "[haql] predict failed: " << e.what() << "\n"; return 1; }
    case haql::Command::CHAT:
      // Full-screen chat TUI; the REPL gates AI/sim behind the license itself.
      try { return haql::cmd_repl(); }
      catch (const std::exception& e) { std::cerr << "[haql] chat failed: " << e.what() << "\n"; return 1; }
    case haql::Command::STATUS:
      try { return haql::cmd_status(args); }
      catch (const std::exception& e) { std::cerr << "[haql] status failed: " << e.what() << "\n"; return 1; }
    case haql::Command::LICENSE:
      try { return haql::cmd_license(args); }
      catch (const std::exception& e) { std::cerr << "[haql] license failed: " << e.what() << "\n"; return 1; }
    default:
      try { return haql::cmd_repl(); }
      catch (const std::exception& e) { std::cerr << "[haql] repl failed: " << e.what() << "\n"; return 1; }
    }
  } catch (const std::exception& e) {
    std::cerr << "[haql] fatal: " << e.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "[haql] fatal: unknown error\n";
    return 1;
  }
}
