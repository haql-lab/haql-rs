#include "haql/cli/status.h"
#include "haql/cli/doctor.h"
#include "haql/cli/terminal.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"
#include "haql/version.h"
#include <cstdio>
#include <iostream>
#include <vector>

namespace haql {

int cmd_status(const ParsedArgs& args) {
  (void)args;

  std::vector<unsigned char> pub(kHaqlLicensePubKey, kHaqlLicensePubKey + 32);
  auto res = license::validate_customer_license(pub);
  std::string hwid = license::get_hwid();
  bool is_valid = (res.status == license::LicenseStatus::Valid);
  bool has_license = (res.status != license::LicenseStatus::NoLicense);

  const bool no_color = cli_no_color(args.no_color);
  const char* B = no_color ? "" : "\033[1m";
  const char* DIM = no_color ? "" : "\033[2m";
  const char* R = no_color ? "" : "\033[0m";

  // ── Machine-readable mode ─────────────────────────────────────────────
  if (args.json) {
    const char* st = is_valid ? "valid"
                   : (res.status == license::LicenseStatus::Expired) ? "expired"
                   : (res.status == license::LicenseStatus::NoLicense) ? "none"
                   : "invalid";
    std::cout << "{"
              << "\"version\":\"" << version_string() << "\""
              << ",\"license\":{\"status\":\"" << st << "\""
              << ",\"detail\":\"" << res.detail << "\""
              << ",\"days_remaining\":" << res.days_remaining
              << ",\"hwid\":\"" << hwid << "\"}"
              << ",\"engine\":{\"single_phase\":true,\"two_phase\":true,"
                 "\"three_phase\":true,\"idw_wells\":true,\"peaceman\":true,"
                 "\"pvt_spe1\":true,\"pvt_punq\":true,\"adaptive_sampling\":true,"
                 "\"eclipse_import\":true,\"repl\":true}"
              << "}\n";
    return 0;
  }

  // ── Human mode ────────────────────────────────────────────────────────
  Terminal term(false);
  term.banner();

  term.welcome_box(hwid, res.detail, is_valid, res.days_remaining, has_license);
  if (!is_valid) {
    std::cout << "  " << DIM << "  Device ID: " << R << B << hwid << R
              << "\n"
              << "  " << DIM << "  Activate:   " << R << "haql-rs license add\n\n";
  }

  std::cout << "  " << B << "haql — System Status" << R << "\n"
            << "  " << std::string(48, '-') << "\n\n"
            << "  " << B << "Version" << R << "\n"
            << "    haql v" << version_string() << "\n"
            << "    C++20  static binary  zero dependencies\n\n"
            << "  " << B << "Features" << R << "\n";
  struct { const char* name; bool enabled; } features[] = {
    {"Single-phase PINN",    true},
    {"Two-phase PINN",       true},
    {"Three-phase PINN",     true},
    {"IDW hard constraints", true},
    {"Mass conservation",    true},
    {"Peaceman wells",       true},
    {"PVT tables (spe1, punq)", true},
    {"Adaptive collocation", true},
    {"ECLIPSE import",       true},
    {"Chat TUI",             true},
  };
  for (auto& f : features) {
    std::cout << "    " << f.name
              << std::string(28 - std::char_traits<char>::length(f.name), ' ')
              << (f.enabled ? "\u2713" : "\u2717") << "\n";
  }

  std::cout << "\n"
            << "  " << DIM << "Next: haql-rs demo (5-second benchmark)  ·  haql-rs help run"
            << R << "\n\n";

  term.success("Status report complete");
  return 0;
}

} // namespace haql
