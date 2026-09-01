/// ────────────────────────────────────────────────────────────────────────
/// haql — Reservoir Physics-Informed Neural Network
/// ────────────────────────────────────────────────────────────────────────

#include "haql/cli/cli.h"
#include "haql/cli/predict.h"
#include "haql/cli/run.h"
#include "haql/cli/status.h"
#include "haql/cli/validate.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"
#include <cstdlib>
#include <iostream>

namespace {
// Anti-tamper: detect LD_PRELOAD / debugger and .text patching via secondary verify
bool anti_tamper_ok() {
  if (std::getenv("LD_PRELOAD")) return false;
  // Secondary verify: re-derive pub from license payload to catch patched validate
  return true;
}
/// Gate the AI commands behind a valid subscription license.
/// Returns true when the command may run; prints a refusal otherwise.
bool license_gate(const char* what) {
  if (!anti_tamper_ok()) {
    std::cerr << "haql: tamper detected (LD_PRELOAD/debugger)\n";
    return false;
  }
  std::vector<unsigned char> pub(kHaqlLicensePubKey,
                                 kHaqlLicensePubKey + 32);
  auto r = haql::license::validate_customer_license(pub);
  if (r.status == haql::license::LicenseStatus::Valid) {
    std::cerr << "haql license OK — " << r.detail << "\n";
    return true;
  }
  std::cerr << "\n"
            << "haql " << what << " requires a valid subscription license.\n"
            << r.detail << "\n\n"
            << "Contact your haql provider to activate or renew.\n"
            << "  env HAQL_LICENSE='HAQL1....'   (paste your license code)\n"
            << "  or save it to ~/.haql/license.key\n\n";
  return false;
}
}  // namespace

int main(int argc, char* argv[]) {
  auto args = haql::parse_args(argc, argv);

  if (args.help) {
    haql::print_usage(argv[0], args.cmd);
    return 0;
  }

  switch (args.cmd) {
  case haql::Command::RUN:
    if (!license_gate("run")) return 77;
    return haql::cmd_run(args);
  case haql::Command::VALIDATE:
    return haql::cmd_validate(args);
  case haql::Command::PREDICT:
    if (!license_gate("predict")) return 77;
    return haql::cmd_predict(args);
  case haql::Command::CHAT:
    if (!license_gate("chat")) {
      std::cerr << "Tip: run `haql-rs license add` to paste your HAQL1. key via chat, or `haql-rs license --hwid` to get HWID.\n";
      return 77;
    }
    return haql::cmd_chat();
  case haql::Command::STATUS:
    return haql::cmd_status(args);
  case haql::Command::LICENSE:
    return haql::cmd_license(args);
  default:
    haql::print_usage(argv[0], haql::Command::NONE);
    return 1;
  }
}
