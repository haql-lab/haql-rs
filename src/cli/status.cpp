#include "haql/cli/status.h"
#include "haql/cli/terminal.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"
#include <cstdio>
#include <iostream>
#include <vector>

namespace haql {

static bool file_exists(const char* path) {
  FILE* f = std::fopen(path, "r");
  if (f) { std::fclose(f); return true; }
  return false;
}

int cmd_status(const ParsedArgs& args) {
  (void)args;
  Terminal term(false);
  term.banner();

  // ── License / Device ID (always shown, Claude Code-style) ─────────────
  {
    std::vector<unsigned char> pub(kHaqlLicensePubKey, kHaqlLicensePubKey + 32);
    auto res = license::validate_customer_license(pub);
    std::string hwid = license::get_hwid();
    bool is_valid = (res.status == license::LicenseStatus::Valid);
    bool has_license = (res.status != license::LicenseStatus::NoLicense);
    term.welcome_box(hwid, res.detail, is_valid, res.days_remaining, has_license);
    if (!is_valid) {
      std::cout << "  \033[2m  Device ID: \033[0m\033[36m\033[1m" << hwid << "\033[0m\n\n";
    }
  }

  std::cout << "  \033[1mhaql \u2014 System Status\033[0m\n"
            << "  " << std::string(48, '-') << "\n\n";

  std::cout << "  \033[1mVersion\033[0m\n"
            << "    haql v0.1.0\n"
            << "    C++20  static binary  zero dependencies\n\n";

  std::cout << "  \033[1mDefault Architecture\033[0m\n"
            << "    Shared trunk:  3 \u2192 64 \u2192 64 \u2192 64\n"
            << "    P branch:     64 \u2192 64 \u2192 1\n"
            << "    Sg branch:    64 \u2192 64 \u2192 1\n"
            << "    Parameters:   ~17,416\n"
            << "    Activation:   tanh\n\n";

  std::cout << "  \033[1mFeatures\033[0m\n";
  struct { const char* name; bool enabled; } features[] = {
    {"Single-phase PINN",    true},
    {"Two-phase PINN",       true},
    {"IDW hard constraints", true},
    {"Mass conservation",    true},
    {"Peaceman wells",       true},
    {"PVT tables",           true},
    {"Adaptive collocation", true},
    {"CLI (run)",            true},
    {"CLI (validate)",       true},
    {"CLI (predict)",        true},
    {"CLI (status)",         true},
    {"CLI (chat)",           true},
  };
  for (auto& f : features) {
    std::cout << "    " << f.name << std::string(24 - std::char_traits<char>::length(f.name), ' ')
              << (f.enabled ? "\033[32m\u2713\033[0m" : "\033[31m\u2717\033[0m") << "\n";
  }
  std::cout << "\n";

  std::cout << "  \033[1mReference Data\033[0m\n"
            << "    fdm_2p_results.csv:  "
            << (file_exists("fdm_2p_results.csv") ? "\033[32mfound\033[0m" : "\033[33mnot found\033[0m") << "\n"
            << "    pinn_results.csv:    "
            << (file_exists("pinn_results.csv") ? "\033[32mfound\033[0m" : "\033[33mnot found\033[0m") << "\n\n";

  std::cout << "  \033[1mFDM Reference Targets (t=100 days)\033[0m\n"
            << "    Injector p:  4801 psi\n"
            << "    Producer p:  3840 psi\n"
            << "    Producer Sg:   8.6%\n\n";

  term.success("Status report complete");
  return 0;
}

} // namespace haql
