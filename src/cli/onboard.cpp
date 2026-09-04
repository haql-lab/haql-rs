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

int cmd_onboard() {
  Terminal term(false);
  term.banner();

  std::vector<unsigned char> pub(kHaqlLicensePubKey, kHaqlLicensePubKey + 32);
  auto res = license::validate_customer_license(pub);
  std::string hwid = license::get_hwid();

  bool is_valid = (res.status == license::LicenseStatus::Valid);
  bool has_license = (res.status != license::LicenseStatus::NoLicense);

  term.welcome_box(hwid, res.detail, is_valid, res.days_remaining, has_license);

  if (is_valid) {
    // Licensed — show quick start, don't prompt
    return 0;
  }

  // Not licensed — offer inline paste if TTY
#ifndef _WIN32
  bool is_tty = isatty(STDIN_FILENO);
#else
  bool is_tty = true;
#endif
  if (!is_tty) {
    // CI / piped: don't block
    return 0;
  }

  std::cout << "\033[1m  Paste license now?\033[0m \033[2m[y/N]  (or press Enter to skip)\033[0m\n";
  std::cout << "\033[2m  > \033[0m" << std::flush;
  std::string ans;
  if (!std::getline(std::cin, ans)) return 0;
  // trim
  size_t a = ans.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return 0; // empty -> skip
  size_t b = ans.find_last_not_of(" \t\r\n");
  ans = ans.substr(a, b - a + 1);
  if (ans != "y" && ans != "Y" && ans != "yes" && ans.rfind("HAQL1.",0)==0) {
    // if they typed HAQL1. directly, treat as license line
    if (ans.rfind("HAQL1.",0)!=0) return 0;
  }
  std::string line;
  if (ans.rfind("HAQL1.",0)==0) {
    line = ans;
  } else {
    // They said y -> now prompt for actual key
    std::cout << "\033[2m  Paste HAQL1. key:\033[0m\n\033[2m  > \033[0m" << std::flush;
    if (!std::getline(std::cin, line)) return 0;
    size_t aa = line.find_first_not_of(" \t\r\n");
    if (aa == std::string::npos) return 0;
    size_t bb = line.find_last_not_of(" \t\r\n");
    line = line.substr(aa, bb - aa + 1);
  }
  if (line.empty() || line=="exit" || line=="/exit") return 0;
  if (line.rfind("HAQL1.",0)!=0) {
    term.error("Must start with HAQL1.");
    return 0;
  }
  auto vr = license::validate_license(line, pub);
  if (vr.status != license::LicenseStatus::Valid) {
    term.error("License invalid: " + vr.detail);
    if (vr.detail.find("HWID mismatch") != std::string::npos) {
      std::cout << "  Your HWID: " << hwid << "\n";
    }
    return 0;
  }
  std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
  std::string dir = home + "/.haql";
  std::filesystem::create_directories(dir);
  std::string path = dir + "/license.key";
  std::ofstream f(path, std::ios::trunc);
  if (!f) { term.error("Cannot write " + path); return 0; }
  f << line << "\n"; f.close();
#ifndef _WIN32
  ::chmod(path.c_str(), 0600);
#endif
  // also copy to ./haql.license for portability
  { std::ofstream f2("haql.license", std::ios::trunc); if (f2) f2 << line << "\n"; }
  term.success("Activated — " + vr.detail);
  std::cout << "  Saved to " << path << "  ·  run \033[1mhaql-rs status\033[0m or \033[1mhaql-rs run -e 5\033[0m\n";
  return 0;
}

} // namespace haql
