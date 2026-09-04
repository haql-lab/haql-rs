#include "haql/cli/cli.h"
#include "haql/cli/terminal.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace haql {

int cmd_license(const ParsedArgs& args) {
  if (args.help) { print_usage("haql-rs", Command::LICENSE); return 0; }
  if (args.license_hwid) {
    std::cout << license::get_hwid() << "\n";
    return 0;
  }

  Terminal term(false);
  term.banner();

  std::vector<unsigned char> pub(kHaqlLicensePubKey, kHaqlLicensePubKey + 32);
  auto res = license::validate_customer_license(pub);
  std::string hwid = license::get_hwid();

  bool is_valid = (res.status == license::LicenseStatus::Valid);
  bool has_license = (res.status != license::LicenseStatus::NoLicense);

  // Show Claude Code-style box
  if (is_valid) {
    term.welcome_box(hwid, res.detail, true, res.days_remaining, true);
    std::cout << "  " << "\033[32m\033[1m  ✓ License active — no action needed.\033[0m\n";
    std::cout << "  " << "\033[2m  HWID: " << hwid << "  ·  " << res.detail << "\033[0m\n\n";
    return 0;
  }

  // Not valid: show welcome/license box with instructions
  term.welcome_box(hwid, res.detail, false, res.days_remaining, has_license);

  // If not a TTY (CI / piped), just show box and exit — don't block for input
#ifndef _WIN32
  bool is_tty = isatty(STDIN_FILENO);
#else
  bool is_tty = true;
#endif
  if (!is_tty) {
    // Piped input support: e.g. echo HAQL1... | haql-rs license
    std::string piped;
    if (std::getline(std::cin, piped)) {
      size_t aa = piped.find_first_not_of(" \t\r\n");
      if (aa != std::string::npos) {
        size_t bb = piped.find_last_not_of(" \t\r\n");
        piped = piped.substr(aa, bb - aa + 1);
        if (piped.rfind("HAQL1.", 0) == 0) {
          auto vr = license::validate_license(piped, pub);
          if (vr.status == license::LicenseStatus::Valid) {
            std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
            std::string dir = home + "/.haql";
            std::filesystem::create_directories(dir);
            std::string path = dir + "/license.key";
            std::ofstream f(path, std::ios::trunc);
            if (f) { f << piped << "\n"; f.close();
#ifndef _WIN32
              ::chmod(path.c_str(), 0600);
#endif
              { std::ofstream f2("haql.license", std::ios::trunc); if (f2) f2 << piped << "\n"; }
              term.success("Activated (piped) — " + vr.detail);
              std::cout << "  Saved to " << path << "\n";
              return 0;
            }
          } else {
            term.error("Piped license invalid: " + vr.detail);
            return 1;
          }
        }
      }
    }
    term.hint("Non-interactive — paste license via: echo HAQL1... > ~/.haql/license.key  or  HAQL_LICENSE=HAQL1... haql-rs run");
    return 1;
  }

  std::cout << "\033[1m  Paste HAQL1. license key \033[0m\033[2m(or 'exit' to skip)\033[0m\n";
  std::cout << "\033[2m  > \033[0m" << std::flush;
  std::string line;
  if (!std::getline(std::cin, line)) {
    std::cout << "\nCancelled.\n";
    return 1;
  }
  // Trim
  size_t a = line.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) {
    std::cout << "Cancelled.\n";
    return 1;
  }
  size_t b = line.find_last_not_of(" \t\r\n");
  line = line.substr(a, b - a + 1);
  if (line == "exit" || line == "/exit" || line.empty()) {
    std::cout << "Cancelled. Save later with:\n  echo HAQL1... > ~/.haql/license.key\n";
    return 1;
  }
  if (line.rfind("HAQL1.", 0) != 0) {
    term.error("Invalid: must start with HAQL1.");
    std::cout << "  Tip: copy the full line from your provider (HAQL1.<payload>.<sig>)\n";
    return 1;
  }
  auto vr = license::validate_license(line, pub);
  if (vr.status != license::LicenseStatus::Valid) {
    term.error("License invalid: " + vr.detail);
    if (vr.detail.find("HWID mismatch") != std::string::npos) {
      std::cout << "  This license is bound to a different Device ID.\n";
      std::cout << "  Your HWID: " << hwid << " — send this to your provider for a new key.\n";
    }
    return 1;
  }
  // Save to ~/.haql/license.key
  std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
  std::string dir = home + "/.haql";
  std::filesystem::create_directories(dir);
  std::string path = dir + "/license.key";
  std::ofstream f(path, std::ios::trunc);
  if (!f) { term.error("Cannot write " + path); return 1; }
  f << line << "\n";
  f.close();
#ifndef _WIN32
  ::chmod(path.c_str(), 0600);
#endif
  term.success("Saved to " + path + " — " + vr.detail);
  std::cout << "  Run \033[1mhaql-rs status\033[0m to verify, \033[1mhaql-rs run -e 5 -q\033[0m to test.\n";
  // Also copy to ./haql.license for portability (like tester does)
  {
    std::ofstream f2("haql.license", std::ios::trunc);
    if (f2) f2 << line << "\n";
  }
  return 0;
}

} // namespace haql
