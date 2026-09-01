#include "haql/cli/cli.h"
#include "haql/license/license.h"
#include "haql/license/pubkey.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>

namespace haql {

int cmd_license(const ParsedArgs& args) {
  if (args.help) { print_usage("haql-rs", Command::LICENSE); return 0; }
  if (args.license_hwid) {
    std::cout << license::get_hwid() << "\n";
    return 0;
  }

  // Check for subcommand in raw argv via getenv hack: we look at original argv[2] if present
  // For status/add we handle interactively
  std::string sub;
  // Try to get subcommand from a global? Instead just check if perm_map is set as hack - better parse raw
  // Simple: if no license file, prompt for chat to add
  std::vector<unsigned char> pub(kHaqlLicensePubKey, kHaqlLicensePubKey + 32);
  auto res = license::validate_customer_license(pub);
  std::string hwid = license::get_hwid();

  // If called as `haql-rs license --hwid` show hwid
  // We detect via output arg or just show hwid on status
  if (res.status == haql::license::LicenseStatus::Valid) {
    std::cout << "License OK — " << res.detail << "\nHWID: " << hwid << "\n";
    return 0;
  }

  // Chat to add license
  std::cout << "=== haql license chat ===\n";
  std::cout << "HWID (this machine): " << hwid << "\n";
  std::cout << "Send this HWID to seller to get HAQL1. license.\n\n";
  if (res.status != haql::license::LicenseStatus::NoLicense) {
    std::cout << "Current: " << res.detail << "\n\n";
  } else {
    std::cout << "No license found (HAQL_LICENSE or ~/.haql/license.key)\n\n";
  }
  std::cout << "Paste HAQL1. license key (or 'exit'): \n> " << std::flush;
  std::string line;
  if (!std::getline(std::cin, line)) return 1;
  if (line == "exit" || line == "/exit" || line.empty()) {
    std::cout << "Cancelled.\n";
    return 1;
  }
  // Trim
  line.erase(0, line.find_first_not_of(" \t\r\n"));
  line.erase(line.find_last_not_of(" \t\r\n") + 1);
  if (line.rfind("HAQL1.", 0) != 0) {
    std::cerr << "Invalid: must start with HAQL1.\n";
    return 1;
  }
  auto vr = license::validate_license(line, pub);
  if (vr.status != haql::license::LicenseStatus::Valid) {
    std::cerr << "License invalid: " << vr.detail << "\n";
    return 1;
  }
  // Save to ~/.haql/license.key
  std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
  std::string dir = home + "/.haql";
  std::filesystem::create_directories(dir);
  std::string path = dir + "/license.key";
  std::ofstream f(path, std::ios::trunc);
  if (!f) { std::cerr << "Cannot write " << path << "\n"; return 1; }
  f << line << "\n";
  f.close();
#ifndef _WIN32
  ::chmod(path.c_str(), 0600);
#endif
  std::cout << "Saved to " << path << " — " << vr.detail << "\n";
  std::cout << "Run `haql-rs status` to verify, `haql-rs run -e 5 -q` to test.\n";
  return 0;
}

} // namespace haql
