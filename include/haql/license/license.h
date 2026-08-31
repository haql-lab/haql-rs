#ifndef HAQL_LICENSE_LICENSE_H
#define HAQL_LICENSE_LICENSE_H

// Offline Ed25519-signed license codes for haql (haql Reservoir AI Studio).
//
// License format (compact, copy-pasteable):
//   HAQL1.<base64url(payload_json)>.<base64url(ed25519_signature)>
//
// payload_json fields:
//   comp  — company name
//   tier  — "desktop" | "team" | "enterprise"
//   seats — max concurrent seats (0 = unlimited)
//   exp   — ISO date YYYY-MM-DD (last valid day, inclusive)
//   iss   — issuer tag
//   nonce — random 16-byte id (also used for revocation)
//
// The private key lives ONLY with the seller (haql-license keygen).
// Every haql binary embeds the public key and verifies offline —
// no network, no license server needed by the customer, no forging
// possible without the private key.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace haql {
namespace license {

struct LicenseInfo {
  std::string company;
  std::string tier;      // desktop | team | enterprise
  int seats = 0;         // 0 = unlimited
  std::string exp;       // YYYY-MM-DD
  std::string issuer;
  std::string nonce;
  std::string raw;       // original license string
};

enum class LicenseStatus {
  Valid,
  Expired,
  InvalidSignature,
  Malformed,
  WrongKey,   // verified, but public key differs from the one provided
  NoLicense,  // no license found
};

struct LicenseResult {
  LicenseStatus status = LicenseStatus::NoLicense;
  LicenseInfo info;
  int days_remaining = 0;   // signed: negative = expired by N days
  std::string detail;       // human-readable reason / company / expiry
};

// ── Core (used by both the generator and the verifier) ────────────────

// Sign payload bytes with a 32-byte ed25519 private key (seed form).
std::string sign_payload(const std::vector<uint8_t>& payload,
                         const std::vector<uint8_t>& priv_key,
                         std::string* error = nullptr);

// Verify payload bytes against a 64-byte ed25519 public key + 64-byte sig.
bool verify_payload(const std::vector<uint8_t>& payload,
                    const std::vector<uint8_t>& pub_key,
                    const std::vector<uint8_t>& sig);

// Build a license code from fields. Returns "" on error (sets *error).
// hwid: optional hardware binding (if empty, current host HWID is used)
std::string make_license(const std::string& company, const std::string& tier,
                         int seats, const std::string& exp,
                         const std::string& issuer,
                         const std::vector<uint8_t>& priv_key,
                         std::string* error = nullptr,
                         const std::string& hwid = "");
std::string get_hwid();

// Parse + validate a license string. `pub_key` = 64-byte ed25519 key.
// `now_iso` defaults to today (UTC) if empty.
LicenseResult validate_license(const std::string& license,
                               const std::vector<uint8_t>& pub_key,
                               const std::string& now_iso = "");

// ── Keys ───────────────────────────────────────────────────────────────

// Generate an ed25519 keypair: priv (32-byte seed) + pub (64-byte).
bool generate_keypair(std::vector<uint8_t>& priv_key,
                      std::vector<uint8_t>& pub_key);

// ── Storage helpers (seller-side) ──────────────────────────────────────

// Default key/registry directory: ~/.haql-license (or HAQL_LIC_DIR env).
std::string default_license_dir();
bool write_private_key(const std::string& dir, const std::vector<uint8_t>& priv);
bool read_private_key(const std::string& dir, std::vector<uint8_t>& priv);
bool write_public_key(const std::string& dir, const std::vector<uint8_t>& pub);
bool read_public_key(const std::string& dir, std::vector<uint8_t>& pub);

// ── Customer-side lookup ───────────────────────────────────────────────

// Search order: HAQL_LICENSE env → ./haql.license → ~/.haql/license.key
// → <dir>/license.key. Returns the license string (raw) if found.
std::optional<std::string> find_license_file();

// Validate the customer's license against an embedded 64-byte public key.
// Returns Valid / Expired / InvalidSignature / NoLicense + readable detail.
LicenseResult validate_customer_license(
    const std::vector<uint8_t>& pub_key,
    const std::string& now_iso = "");

// ISO today (UTC) in YYYY-MM-DD.
std::string iso_today_utc();

}  // namespace license
}  // namespace haql

#endif  // HAQL_LICENSE_LICENSE_H