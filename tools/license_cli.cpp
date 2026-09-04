// haql-license — standalone license server tool for haql Reservoir AI Studio.
//
// The seller runs this software to issue subscription license codes.
// A license code is an Ed25519-signed payload; haql binaries embed the
// public key and verify offline. The private key never leaves this tool.
//
// Commands:
//   keygen [--dir <dir>]                 create private.key + public.key
//   gen    --company <name> [--tier desktop|team|enterprise]
//          [--seats <n>] [--days <n>|--exp <YYYY-MM-DD>] [--iss <tag>] [--hwid <hex>|--unbound]
//                                        issue a license, print the code
//   list   [--dir <dir>]                 show issued licenses
//   revoke --id <nonce>                  revoke a license (registry only;
//                                        binaries verify offline, so revoked
//                                        codes die at next online check)
//   verify <code> [--dir <dir>]          check a code against public.key
//   export-pub [--dir <dir>]             print public.key as C array for
//                                        embedding into haql binaries
//   version
//
// All commands accept --json for machine-readable output.

#include "haql/license/license.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Args {
  std::string dir;
  std::string cmd;
  std::string company, tier, iss, exp, license, id, hwid;
  int seats = 0, days = 0;
  bool json = false;
};

bool parse_args(int argc, char** argv, Args& a) {
  if (argc < 2) return false;
  a.cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    auto need = [&](const char* /*what*/) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << arg << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--dir") a.dir = need("dir");
    else if (arg == "--company") a.company = need("company");
    else if (arg == "--tier") a.tier = need("tier");
    else if (arg == "--seats") a.seats = std::atoi(need("seats").c_str());
    else if (arg == "--days") a.days = std::atoi(need("days").c_str());
    else if (arg == "--exp") a.exp = need("exp");
    else if (arg == "--iss") a.iss = need("iss");
    else if (arg == "--id") a.id = need("id");
    else if (arg == "--hwid") a.hwid = need("hwid");
    else if (arg == "--unbound" || arg == "--no-hwid") a.hwid = "unbound";
    else if (arg == "--json") a.json = true;
    else if (a.cmd == "verify") a.license = arg;
    else {
      std::cerr << "unknown option: " << arg << "\n";
      return false;
    }
  }
  if (a.dir.empty()) a.dir = haql::license::default_license_dir();
  if (a.tier.empty()) a.tier = "desktop";
  if (a.iss.empty()) a.iss = "haql";
  return true;
}

void usage() {
  std::cerr
    << "haql-license — issue and verify haql subscription licenses\n\n"
    << "  keygen [--dir <dir>]\n"
    << "  gen --company <name> [--tier desktop|team|enterprise]\n"
    << "      [--seats <n>] [--days <n>|--exp <YYYY-MM-DD>] [--iss <tag>] [--hwid <hex>|--unbound]\n"
    << "  list [--dir <dir>]\n"
    << "  revoke --id <nonce>\n"
    << "  verify <code> [--dir <dir>]\n"
    << "  export-pub [--dir <dir>]\n"
    << "  version\n\n"
    << "All commands accept --json.\n";
}

std::string today_plus_days(int days) {
  std::time_t t = std::time(nullptr);
  t += static_cast<std::time_t>(days) * 86400;
  std::tm tm{};
#if defined(_WIN32)
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", tm.tm_year + 1900,
                tm.tm_mon + 1, tm.tm_mday);
  return buf;
}

struct RegistryEntry {
  std::string nonce, company, tier, exp, code;
  int seats = 0;
  bool revoked = false;
};

std::string registry_path(const std::string& dir) { return dir + "/registry.json"; }

bool load_registry(const std::string& dir, std::vector<RegistryEntry>& reg) {
  std::ifstream f(registry_path(dir));
  if (!f) return true;  // empty registry is fine
  std::string line;
  // simple line-per-entry JSON (escaped with \n, no raw newlines inside)
  while (std::getline(f, line)) {
    if (line.empty() || line[0] != '{') continue;
    RegistryEntry e;
    size_t p;
    auto grab = [&](const std::string& key, std::string& out) {
      std::string pat = "\"" + key + "\":\"";
      p = line.find(pat);
      if (p != std::string::npos) {
        p += pat.size();
        size_t q = line.find('"', p);
        if (q != std::string::npos) out = line.substr(p, q - p);
      }
    };
    auto grab_num = [&](const std::string& key, int& out) {
      std::string pat = "\"" + key + "\":";
      p = line.find(pat);
      if (p != std::string::npos) {
        p += pat.size();
        out = std::atoi(line.c_str() + p);
      }
    };
    int revoked_int = 0;
    grab("nonce", e.nonce);
    grab("company", e.company);
    grab("tier", e.tier);
    grab("exp", e.exp);
    grab("code", e.code);
    grab_num("seats", e.seats);
    grab_num("revoked", revoked_int);
    e.revoked = revoked_int != 0;
    if (!e.nonce.empty()) reg.push_back(e);
  }
  return true;
}

bool save_registry(const std::string& dir, const std::vector<RegistryEntry>& reg) {
  std::ofstream f(registry_path(dir), std::ios::trunc);
  if (!f) return false;
  for (const auto& e : reg) {
    f << "{\"nonce\":\"" << e.nonce << "\",\"company\":\"" << e.company
      << "\",\"tier\":\"" << e.tier << "\",\"seats\":" << e.seats
      << ",\"exp\":\"" << e.exp << "\",\"revoked\":"
      << (e.revoked ? 1 : 0) << ",\"code\":\"" << e.code << "\"}\n";
  }
  f.close();
  return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  if (!parse_args(argc, argv, a)) {
    usage();
    return 2;
  }
  using namespace haql::license;

  if (a.cmd == "version") {
    std::cout << "haql-license 1.0.0\n";
    return 0;
  }

  if (a.cmd == "keygen") {
    std::vector<uint8_t> priv, pub;
    if (!generate_keypair(priv, pub)) {
      std::cerr << "keygen failed\n";
      return 1;
    }
    // Safe directory creation — no shell
    try {
      std::error_code ec;
      std::filesystem::create_directories(a.dir, ec);
      if (ec) { std::cerr << "mkdir failed: " << ec.message() << "\n"; return 1; }
      if (!std::filesystem::is_directory(a.dir)) { std::cerr << "not a directory: " << a.dir << "\n"; return 1; }
    } catch (const std::exception& e) {
      std::cerr << "mkdir error: " << e.what() << "\n"; return 1;
    }
    if (!write_private_key(a.dir, priv) || !write_public_key(a.dir, pub)) {
      std::cerr << "failed to write keys to " << a.dir << "\n";
      return 1;
    }
    if (a.json) {
      std::cout << "{\"ok\":true,\"dir\":\"" << a.dir
                << "\",\"pub_hex\":\"";
      for (auto b : pub) std::printf("%02x", b);
      std::cout << "\"}\n";
    } else {
      std::cout << "keys written to " << a.dir << "/ (private.key 0600)\n";
    }
    return 0;
  }

  if (a.cmd == "export-pub") {
    std::vector<uint8_t> pub;
    if (!read_public_key(a.dir, pub)) {
      std::cerr << "no public.key in " << a.dir << " (run keygen first)\n";
      return 1;
    }
    std::cout << "// haql public license key (auto-generated, do not edit)\n"
              << "static const unsigned char kHaqlLicensePubKey[32] = {";
    for (size_t i = 0; i < pub.size(); ++i) {
      if (i % 12 == 0) std::cout << "\n  ";
      std::printf("0x%02x,", pub[i]);
    }
    std::cout << "\n};\n";
    return 0;
  }

  if (a.cmd == "gen") {
    if (a.company.empty()) {
      std::cerr << "gen requires --company <name>\n";
      return 2;
    }
    std::vector<uint8_t> priv;
    if (!read_private_key(a.dir, priv)) {
      std::cerr << "no private.key in " << a.dir << " (run keygen first)\n";
      return 1;
    }
    std::string exp = a.exp;
    if (exp.empty()) {
      if (a.days == 0) a.days = 365;
      exp = today_plus_days(a.days);
    }
    std::string err;
    std::string hw = a.hwid; // empty=auto(local HWID), "unbound"=portable
    std::string code = make_license(a.company, a.tier, a.seats, exp, a.iss,
                                    priv, &err, hw);
    if (code.empty()) {
      std::cerr << "gen failed: " << err << "\n";
      return 1;
    }
    // registry
    auto r = validate_license(code, [&] {
      std::vector<uint8_t> pub;
      read_public_key(a.dir, pub);
      return pub;
    }());
    std::vector<RegistryEntry> reg;
    load_registry(a.dir, reg);
    RegistryEntry e;
    e.nonce = r.info.nonce;
    e.company = a.company;
    e.tier = a.tier;
    e.seats = a.seats;
    e.exp = exp;
    e.code = code;
    reg.push_back(e);
    save_registry(a.dir, reg);

    if (a.json) {
      std::cout << "{\"ok\":true,\"company\":\"" << a.company
                << "\",\"tier\":\"" << a.tier << "\",\"seats\":" << a.seats
                << ",\"exp\":\"" << exp << "\",\"nonce\":\"" << e.nonce
                << "\",\"license\":\"" << code << "\"}\n";
    } else {
      std::cout << "Company : " << a.company << "\n"
                << "Tier    : " << a.tier << "\n"
                << "Seats   : " << (a.seats > 0 ? std::to_string(a.seats)
                                                : "unlimited")
                << "\n"
                << "Expires : " << exp << "\n"
                << "Nonce   : " << e.nonce << "\n"
                << "License :\n" << code << "\n";
    }
    return 0;
  }

  if (a.cmd == "list") {
    std::vector<RegistryEntry> reg;
    load_registry(a.dir, reg);
    if (a.json) {
      std::cout << "{\"licenses\":[";
      for (size_t i = 0; i < reg.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << "{\"nonce\":\"" << reg[i].nonce << "\",\"company\":\""
                  << reg[i].company << "\",\"tier\":\"" << reg[i].tier
                  << "\",\"seats\":" << reg[i].seats << ",\"exp\":\""
                  << reg[i].exp << "\",\"revoked\":"
                  << (reg[i].revoked ? "true" : "false") << "}";
      }
      std::cout << "]}\n";
    } else {
      std::cout << "issued licenses (" << reg.size() << "):\n";
      for (const auto& e : reg) {
        std::cout << "  " << e.nonce << "  " << e.company << "  "
                  << e.tier << "  seats=" << e.seats << "  until " << e.exp
                  << (e.revoked ? "  [REVOKED]" : "") << "\n";
      }
    }
    return 0;
  }

  if (a.cmd == "revoke") {
    if (a.id.empty()) {
      std::cerr << "revoke requires --id <nonce>\n";
      return 2;
    }
    std::vector<RegistryEntry> reg;
    load_registry(a.dir, reg);
    bool found = false;
    for (auto& e : reg) {
      if (e.nonce == a.id) {
        e.revoked = true;
        found = true;
      }
    }
    if (!found) {
      std::cerr << "no license with nonce " << a.id << "\n";
      return 1;
    }
    save_registry(a.dir, reg);
    std::cout << (a.json ? "{\"ok\":true,\"revoked\":\"" + a.id + "\"}\n"
                         : "revoked " + a.id + "\n");
    return 0;
  }

  if (a.cmd == "verify") {
    if (a.license.empty()) {
      std::cerr << "verify requires a license code\n";
      return 2;
    }
    std::vector<uint8_t> pub;
    if (!read_public_key(a.dir, pub)) {
      std::cerr << "no public.key in " << a.dir << " (run keygen first)\n";
      return 1;
    }
    auto r = validate_license(a.license, pub);
    if (a.json) {
      std::cout << "{\"ok\":" << (r.status == LicenseStatus::Valid ? "true"
                                                                   : "false")
                << ",\"status\":\"" << static_cast<int>(r.status)
                << "\",\"detail\":\"" << r.detail << "\",\"days_remaining\":"
                << r.days_remaining << "}\n";
    } else {
      std::cout << (r.status == LicenseStatus::Valid ? "VALID: " : "INVALID: ")
                << r.detail << "\n";
    }
    return r.status == LicenseStatus::Valid ? 0 : 3;
  }

  usage();
  return 2;
}