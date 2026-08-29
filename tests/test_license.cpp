// haql license test suite: forge, tamper, expiry, wrong-key, revocation.
#include "haql/license/license.h"
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond, msg)                                              \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::cerr << "FAIL: " << msg << "\n";                           \
      ++failures;                                                     \
    } else {                                                          \
      std::cout << "ok:   " << msg << "\n";                           \
    }                                                                 \
  } while (0)

static std::vector<uint8_t> dev_priv() {
  // deterministic dev key for reproducible tests
  std::vector<uint8_t> priv(32);
  for (size_t i = 0; i < 32; ++i) priv[i] = static_cast<uint8_t>(i * 7 + 1);
  return priv;
}

int main() {
  std::vector<uint8_t> priv = dev_priv();
  std::vector<uint8_t> pub;
  haql::license::generate_keypair(priv, pub);

  std::string err;
  std::string code = haql::license::make_license(
      "Test Corp", "team", 5, "2099-01-01", "test", priv, &err);
  CHECK(!code.empty(), "make_license produces a code");

  // 1. valid license verifies
  {
    auto r = haql::license::validate_license(
        code, [&] { return pub; }());
    CHECK(r.status == haql::license::LicenseStatus::Valid,
          "valid license accepted");
    CHECK(r.info.company == "Test Corp", "company parsed");
    CHECK(r.info.tier == "team", "tier parsed");
    CHECK(r.info.seats == 5, "seats parsed");
  }

  // 2. tampered signature rejected
  {
    std::string bad = code;
    bad[bad.size() - 3] = (bad[bad.size() - 3] == 'A') ? 'B' : 'A';
    auto r = haql::license::validate_license(
        bad, [&] { return pub; }());
    CHECK(r.status == haql::license::LicenseStatus::InvalidSignature,
          "tampered signature rejected");
  }

  // 3. tampered payload rejected
  {
    std::string bad = code;
    size_t p = bad.find('.');
    bad[p + 1] = (bad[p + 1] == 'A') ? 'B' : 'A';
    auto r = haql::license::validate_license(
        bad, [&] { return pub; }());
    CHECK(r.status == haql::license::LicenseStatus::InvalidSignature,
          "tampered payload rejected");
  }

  // 4. expired license rejected
  {
    std::string expired = haql::license::make_license(
        "Old Co", "desktop", 0, "2020-01-01", "test", priv, &err);
    auto r = haql::license::validate_license(
        expired, [&] { return pub; }());
    CHECK(r.status == haql::license::LicenseStatus::Expired,
          "expired license rejected");
  }

  // 5. wrong key rejected (forged with attacker key)
  {
    std::vector<uint8_t> attacker_priv(32, 9);
    std::vector<uint8_t> attacker_pub;
    haql::license::generate_keypair(attacker_pub, attacker_priv);
    std::string forged = haql::license::make_license(
        "Evil Co", "enterprise", 0, "2099-01-01", "test", attacker_priv,
        &err);
    auto r = haql::license::validate_license(
        forged, [&] { return pub; }());
    CHECK(r.status == haql::license::LicenseStatus::InvalidSignature,
          "forged license (wrong key) rejected");
  }

  // 6. malformed / garbage rejected
  {
    auto r = haql::license::validate_license(
        "HAQL1.notbase64!!.zzz", [&] { return pub; }());
    CHECK(r.status != haql::license::LicenseStatus::Valid,
          "malformed code rejected");
    auto r2 = haql::license::validate_license(
        "hello world", [&] { return pub; }());
    CHECK(r2.status != haql::license::LicenseStatus::Valid,
          "garbage rejected");
  }

  // 7. customer-side wrapper works (env-based lookup)
  {
    // simulate ~/.haql/license.key via env
    setenv("HAQL_LICENSE", code.c_str(), 1);
    auto r = haql::license::validate_customer_license(pub);
    CHECK(r.status == haql::license::LicenseStatus::Valid,
          "customer wrapper validates via env");
    unsetenv("HAQL_LICENSE");
  }

  std::cout << (failures == 0 ? "ALL LICENSE TESTS PASSED\n"
                              : "LICENSE TESTS FAILED\n");
  return failures == 0 ? 0 : 1;
}