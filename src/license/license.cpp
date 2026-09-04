#include "haql/license/license.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

#if defined(_WIN32)
#include <io.h>
#endif
#include <sys/stat.h>
#if !defined(_WIN32)
#include <unistd.h>
#include <sys/wait.h>
#endif

extern "C" {
#include "ed25519/ed25519.h"
}

namespace haql {
namespace license {

std::string get_hwid() {
  // Stable HWID from /etc/machine-id or hostname fallback, hashed via FNV-1a
  std::string src;
  std::ifstream f1("/etc/machine-id");
  if (f1 && std::getline(f1, src) && !src.empty()) {
    // use as is
  } else {
    std::ifstream f2("/var/lib/dbus/machine-id");
    if (f2 && std::getline(f2, src) && !src.empty()) {}
    else {
      const char* h = std::getenv("HOSTNAME");
      src = h ? h : "unknown";
    }
  }
  // FNV-1a 64 hex
  uint64_t h = 1469598103934665603ULL;
  for (char ch : src) { h ^= static_cast<uint64_t>(static_cast<unsigned char>(ch)); h *= 1099511628211ULL; }
  char buf[17]; std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

namespace {

std::string b64url_encode(const std::vector<uint8_t>& in) {
  static const char* T =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  std::string out;
  out.reserve(((in.size() + 2) / 3) * 4);
  for (size_t i = 0; i < in.size(); i += 3) {
    uint32_t n = static_cast<uint32_t>(in[i]) << 16;
    if (i + 1 < in.size()) n |= static_cast<uint32_t>(in[i + 1]) << 8;
    if (i + 2 < in.size()) n |= static_cast<uint32_t>(in[i + 2]);
    out.push_back(T[(n >> 18) & 63]);
    out.push_back(T[(n >> 12) & 63]);
    out.push_back(i + 1 < in.size() ? T[(n >> 6) & 63] : '=');
    out.push_back(i + 2 < in.size() ? T[n & 63] : '=');
  }
  // strip padding (URL-safe compact)
  out.erase(std::remove(out.begin(), out.end(), '='), out.end());
  return out;
}

bool b64url_decode(const std::string& in, std::vector<uint8_t>& out) {
  if (in.empty() || in.size() % 4 == 1) return false;
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '-') return 62;
    if (c == '_') return 63;
    return -1;
  };
  std::string s = in;
  while (!s.empty() && s.back() == '=') s.pop_back();
  out.clear();
  out.reserve((s.size() * 3) / 4);
  uint32_t buf = 0;
  int bits = 0;
  for (char c : s) {
    int v = val(c);
    if (v < 0) return false;
    buf = (buf << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFF));
    }
  }
  return true;
}

std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o += buf;
        } else {
          o += c;
        }
    }
  }
  return o;
}

bool json_get_string(const std::string& json, const std::string& key,
                     std::string& out) {
  std::string pat = "\"" + key + "\"";
  size_t p = json.find(pat);
  if (p == std::string::npos) return false;
  p = json.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  p = json.find('"', p + 1);
  if (p == std::string::npos) return false;
  ++p;
  std::string v;
  while (p < json.size() && json[p] != '"') {
    if (json[p] == '\\' && p + 1 < json.size()) {
      char c = json[p + 1];
      if (c == 'n') v += '\n';
      else if (c == 'r') v += '\r';
      else if (c == 't') v += '\t';
      else if (c == 'u' && p + 5 < json.size()) {
        v += static_cast<char>(std::strtol(json.substr(p + 2, 4).c_str(),
                                           nullptr, 16));
        p += 4;
      } else v += c;
      p += 2;
    } else {
      v += json[p++];
    }
  }
  out = v;
  return true;
}

bool json_get_int(const std::string& json, const std::string& key, int& out) {
  std::string pat = "\"" + key + "\"";
  size_t p = json.find(pat);
  if (p == std::string::npos) return false;
  p = json.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  p = json.find_first_of("-0123456789", p + 1);
  if (p == std::string::npos) return false;
  out = std::atoi(json.c_str() + p);
  return true;
}

}  // namespace

std::string iso_today_utc() {
  std::time_t t = std::time(nullptr);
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

bool generate_keypair(std::vector<uint8_t>& priv, std::vector<uint8_t>& pub) {
  std::random_device rd;
  std::array<uint8_t, 32> seed{};
  for (auto& b : seed) b = static_cast<uint8_t>(rd());
  priv.assign(seed.begin(), seed.end());
  pub.resize(32);
  std::array<uint8_t, 64> expanded{};
  ed25519_create_keypair(pub.data(), expanded.data(), priv.data());
  return true;
}

std::string sign_payload(const std::vector<uint8_t>& payload,
                         const std::vector<uint8_t>& priv_key,
                         std::string* error) {
  if (priv_key.size() != 32) {
    if (error) *error = "private key must be 32 bytes (seed)";
    return "";
  }
  std::array<uint8_t, 64> expanded{};
  std::array<uint8_t, 64> pub{};
  ed25519_create_keypair(pub.data(), expanded.data(), priv_key.data());
  std::vector<uint8_t> sig(64);
  ed25519_sign(sig.data(), payload.data(), payload.size(), pub.data(),
               expanded.data());
  return b64url_encode(sig);
}

bool verify_payload(const std::vector<uint8_t>& payload,
                    const std::vector<uint8_t>& pub_key,
                    const std::vector<uint8_t>& sig) {
  if (pub_key.size() < 32 || sig.size() != 64) return false;
  return ed25519_verify(sig.data(), payload.data(), payload.size(),
                        pub_key.data()) == 1;
}

std::string make_license(const std::string& company, const std::string& tier,
                          int seats, const std::string& exp,
                          const std::string& issuer,
                          const std::vector<uint8_t>& priv_key,
                          std::string* error,
                          const std::string& hwid) {
  if (company.empty() || exp.empty()) {
    if (error) *error = "company and expiry date are required";
    return "";
  }
  std::random_device rd;
  std::array<uint8_t, 16> nonce{};
  for (auto& b : nonce) b = static_cast<uint8_t>(rd());

  std::ostringstream os;
  os << "{\"comp\":\"" << json_escape(company)
     << "\",\"tier\":\"" << json_escape(tier)
     << "\",\"seats\":" << (seats > 0 ? seats : 0)
     << ",\"exp\":\"" << json_escape(exp)
     << "\",\"iss\":\"" << json_escape(issuer)
     << "\",\"nonce\":\"" << b64url_encode(std::vector<uint8_t>(nonce.begin(),
                                                                 nonce.end()))
     << "\"";
  std::string h;
  if (hwid.empty()) {
    h = get_hwid();
  } else if (hwid == "unbound" || hwid == "none" || hwid == "__unbound__") {
    h = "";
  } else {
    h = hwid;
  }
  if (!h.empty()) os << ",\"hwid\":\"" << json_escape(h) << "\"";
  os << "}";
  std::string json = os.str();
  std::vector<uint8_t> payload(json.begin(), json.end());
  std::string sig = sign_payload(payload, priv_key, error);
  if (sig.empty()) return "";
  return "HAQL1." + b64url_encode(payload) + "." + sig;
}

LicenseResult validate_license(const std::string& license,
                               const std::vector<uint8_t>& pub_key,
                               const std::string& now_iso) {
  LicenseResult r;
  r.status = LicenseStatus::Malformed;
  if (license.rfind("HAQL1.", 0) != 0 || (pub_key.size() != 32 && pub_key.size() != 64)) {
    r.detail = "malformed license (expected HAQL1.<payload>.<sig>)";
    return r;
  }
  size_t d1 = license.find('.', 6);
  if (d1 == std::string::npos) return r;
  std::string payload_b64 = license.substr(6, d1 - 6);
  std::string sig_b64 = license.substr(d1 + 1);
  std::vector<uint8_t> payload, sig;
  if (!b64url_decode(payload_b64, payload) || !b64url_decode(sig_b64, sig) ||
      sig.size() != 64) {
    return r;
  }
  if (!verify_payload(payload, pub_key, sig)) {
    r.status = LicenseStatus::InvalidSignature;
    r.detail = "signature does not match the embedded license key";
    return r;
  }
  std::string json(payload.begin(), payload.end());
  LicenseInfo info;
  if (!json_get_string(json, "comp", info.company) ||
      !json_get_string(json, "tier", info.tier) ||
      !json_get_string(json, "exp", info.exp) ||
      !json_get_string(json, "iss", info.issuer) ||
      !json_get_string(json, "nonce", info.nonce)) {
    r.status = LicenseStatus::Malformed;
    r.detail = "license payload missing required fields";
    return r;
  }
  json_get_int(json, "seats", info.seats);
  // HWID binding (if present, must match current machine)
  std::string lic_hwid;
  if (json_get_string(json, "hwid", lic_hwid) && !lic_hwid.empty()) {
    std::string cur = get_hwid();
    if (lic_hwid != cur) {
      r.status = LicenseStatus::InvalidSignature;
      r.detail = "license HWID mismatch (bound to " + lic_hwid + ", this host " + cur + ")";
      return r;
    }
  }
  info.raw = license;
  r.info = info;

  // Expiry check (ISO dates compare lexicographically)
  std::string today = now_iso.empty() ? iso_today_utc() : now_iso;
  if (info.exp < today) {
    r.status = LicenseStatus::Expired;
    r.detail = "license expired " + info.exp + " (" + info.company + ")";
    return r;
  }
  // days remaining (approximate, date-only math)
  std::tm a{}, b{};
  std::istringstream sa(info.exp), sb(today);
  sa >> std::get_time(&a, "%Y-%m-%d");
  sb >> std::get_time(&b, "%Y-%m-%d");
  std::time_t ta = std::mktime(&a), tb = std::mktime(&b);
  if (ta != static_cast<std::time_t>(-1) && tb != static_cast<std::time_t>(-1))
    r.days_remaining = static_cast<int>((ta - tb) / 86400);

  // Online revocation check (if HAQL_LIC_SERVER set, e.g. https://lic.haql.com/check)
  // Hardened: no shell, safe fork+exec, strict URL validation, timeout 3s
  if (const char* srv = std::getenv("HAQL_LIC_SERVER"); srv && *srv) {
    std::string srv_str(srv);
    // ── URL validation ──────────────────────────────────────────────────
    if (srv_str.size() > 2048) {
      std::cerr << "[haql] HAQL_LIC_SERVER URL too long\n";
    } else if (srv_str.find('\0')!=std::string::npos || srv_str.find('\n')!=std::string::npos || srv_str.find('\r')!=std::string::npos) {
      std::cerr << "[haql] HAQL_LIC_SERVER contains illegal char\n";
    } else if (srv_str.find(';')!=std::string::npos || srv_str.find('|')!=std::string::npos || srv_str.find('&')!=std::string::npos || srv_str.find('`')!=std::string::npos || srv_str.find('$')!=std::string::npos || srv_str.find('"')!=std::string::npos || srv_str.find('\'')!=std::string::npos) {
      std::cerr << "[haql] HAQL_LIC_SERVER contains shell metachar\n";
    } else if (!(srv_str.rfind("https://",0)==0 || srv_str.rfind("http://",0)==0)) {
      std::cerr << "[haql] HAQL_LIC_SERVER must start with https:// or http://\n";
    } else {
      // Validate payload_b64 charset (b64url)
      bool b64_ok=true;
      for(char c: payload_b64){ if(!((c>='A'&&c<='Z')||(c>='a'&&c<='z')||(c>='0'&&c<='9')||c=='-'||c=='_' )) {b64_ok=false;break;}}
      if(!b64_ok){
        std::cerr << "[haql] license payload has illegal chars\n";
      } else {
        std::string url = srv_str + "?lic=" + payload_b64;
        if (url.size() > 4096) {
          std::cerr << "[haql] revocation URL too long\n";
        } else {
#if defined(_WIN32)
          // Windows: skip online check (no fork), remain offline-hardened
          (void)url;
#else
          // Safe fork+pipe+execlp without shell
          int pipefd[2];
          if (pipe(pipefd)==0) {
            pid_t pid = fork();
            if (pid==0) {
              // child
              close(pipefd[0]);
              dup2(pipefd[1], STDOUT_FILENO);
              close(pipefd[1]);
              // close stdin/stderr to avoid leakage
              // execlp curl -s -m 3 <url> (no shell)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wold-style-cast"
              execlp("curl", "curl", "-s", "-m", "3", url.c_str(), (char*)nullptr);
#pragma GCC diagnostic pop
              _exit(127);
            } else if (pid > 0) {
              close(pipefd[1]);
              char buf[64]={0};
              ssize_t n = read(pipefd[0], buf, sizeof(buf)-1);
              close(pipefd[0]);
              int status=0;
              // wait with timeout? rely on curl -m 3
              waitpid(pid, &status, 0);
              if (n>0) {
                std::string resp(buf, static_cast<size_t>(n));
                if (resp.find("REVOKED") != std::string::npos) {
                  r.status = LicenseStatus::InvalidSignature;
                  r.detail = "license revoked (server)";
                  return r;
                }
              }
            } else {
              close(pipefd[0]); close(pipefd[1]);
              std::cerr << "[haql] fork failed for license check\n";
            }
          } else {
            std::cerr << "[haql] pipe failed for license check\n";
          }
#endif
        }
      }
    }
    // No REVOKED -> allow offline fallback (don't fail closed for air-gap)
  }

  r.status = LicenseStatus::Valid;
  r.detail = info.company + " (" + info.tier +
             (info.seats > 0 ? ", " + std::to_string(info.seats) + " seats"
                             : ", unlimited seats") +
             ") until " + info.exp;
  return r;
}

// ── Storage helpers ─────────────────────────────────────────────────────

std::string default_license_dir() {
  const char* env = std::getenv("HAQL_LIC_DIR");
  if (env && *env) return env;
  const char* home = std::getenv("HOME");
  if (home && *home) return std::string(home) + "/.haql-license";
  return ".haql-license";
}

namespace {
bool write_bytes(const std::string& path, const std::vector<uint8_t>& b,
                 bool secret) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write(reinterpret_cast<const char*>(b.data()),
          static_cast<std::streamsize>(b.size()));
  f.close();
  if (!f) return false;
    if (secret) {
#if defined(_WIN32)
      if (_chmod(path.c_str(), _S_IREAD) != 0) return false;
#else
      if (::chmod(path.c_str(), 0600) != 0) return false;
#endif
    }
  return true;
}
bool read_bytes(const std::string& path, std::vector<uint8_t>& b) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  b.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return !b.empty();
}
}  // namespace

bool write_private_key(const std::string& dir, const std::vector<uint8_t>& priv) {
  return write_bytes(dir + "/private.key", priv, true);
}
bool read_private_key(const std::string& dir, std::vector<uint8_t>& priv) {
  return read_bytes(dir + "/private.key", priv) && priv.size() == 32;
}
bool write_public_key(const std::string& dir, const std::vector<uint8_t>& pub) {
  return write_bytes(dir + "/public.key", pub, false);
}
bool read_public_key(const std::string& dir, std::vector<uint8_t>& pub) {
  return read_bytes(dir + "/public.key", pub) && (pub.size() == 32 || pub.size() == 64);
}

// ── Customer-side lookup ────────────────────────────────────────────────

std::optional<std::string> find_license_file() {
  const char* env = std::getenv("HAQL_LICENSE");
  if (env && *env) return std::string(env);
  std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
  std::vector<std::string> candidates;
  if (!home.empty()) {
    candidates.push_back(home + "/.haql/license.key");
    candidates.push_back(home + "/.haql-license/license.key");
  }
  candidates.push_back("haql.license");
  for (const auto& c : candidates) {
    std::vector<uint8_t> b;
    if (read_bytes(c, b)) {
      std::string s(b.begin(), b.end());
      // trim whitespace/newline from file
      size_t a = s.find_first_not_of(" \t\r\n");
      size_t z = s.find_last_not_of(" \t\r\n");
      if (a != std::string::npos && z != std::string::npos) s = s.substr(a, z - a + 1);
      if (s.rfind("HAQL1.", 0) == 0) return s;
    }
  }
  return std::nullopt;
}

LicenseResult validate_customer_license(const std::vector<uint8_t>& pub_key,
                                        const std::string& now_iso) {
  auto lic = find_license_file();
  if (!lic) {
    LicenseResult r;
    r.status = LicenseStatus::NoLicense;
    r.detail = "no license found (set HAQL_LICENSE or ~/.haql/license.key)";
    return r;
  }
  return validate_license(*lic, pub_key, now_iso);
}

}  // namespace license
}  // namespace haql