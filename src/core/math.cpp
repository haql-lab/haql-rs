#include "haql/core/math.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace haql {

// ── exp ──────────────────────────────────────────────────────────────────
// Use a Pade approximant: exp(x) ≈ 1 + x + x^2/2 + x^3/6 + ... (Horner)
Real math_exp(Real x) {
  // For negatively large x use identity: exp(x) = 1/exp(-x)
  // to avoid divergent alternating Taylor series for x < -5.
  if (x < -5.0) {
    return 1.0 / math_exp(-x);
  }
  // For large positive x fall back to std::exp.
  if (x > 40.0) {
    return std::exp(x);
  }
  // Taylor series up to order 12 (convergent for |x| <= 5 after range reduction).
  Real sum = 1.0;
  Real term = 1.0;
  for (int k = 1; k <= 12; ++k) {
    term *= x / static_cast<Real>(k);
    sum += term;
    if (math_abs(term) < 1e-16) break;
  }
  return sum;
}

// ── log1p ──────────────────────────────────────────────────────────────
// Self-contained: does NOT call math_log (avoids infinite recursion).
Real math_log1p(Real x) {
  if (x <= -1.0) {
    if (x == -1.0) return -std::numeric_limits<Real>::infinity();
    return std::numeric_limits<Real>::quiet_NaN();
  }
  // For |x| > 0.5, use the identity log1p(x) = e*ln2 + log1p(y) with y = (1+x)/2^e - 1
  // but simpler: just fall back to the direct series which converges
  // slower for large |x| but is bounded.
  // Series: log(1+x) = x - x^2/2 + x^3/3 - x^4/4 + ...
  // For x near 0 this converges quickly; for larger values we use
  // the decomposition.
  Real y = 1.0 + x;
  // Decompose y = m * 2^e
  int e = 0;
  Real m = y;
  while (m >= 2.0) { m *= 0.5; ++e; }
  while (m < 0.5)  { m *= 2.0; --e; }
  Real t = m - 1.0;
  Real t_pow = t;
  Real sum = 0.0;
  for (int k = 1; k <= 60; ++k) {
    Real prev = sum;
    Real term = t_pow / static_cast<Real>(k);
    if (k % 2 == 0) term = -term;
    sum += term;
    if (sum == prev) break;
    t_pow *= t;
  }
  return static_cast<Real>(e) * static_cast<Real>(0.6931471805599453) + sum;
}

// ── log ──────────────────────────────────────────────────────────────────
Real math_log(Real x) {
  if (x <= 0.0) {
    if (x == 0.0) return -std::numeric_limits<Real>::infinity();
    return std::numeric_limits<Real>::quiet_NaN();
  }
  // Decompose x = m * 2^e, then log(x) = e*log(2) + log(m)
  int e = 0;
  Real m = x;
  while (m >= 2.0) { m *= 0.5; ++e; }
  while (m < 0.5)  { m *= 2.0; --e; }
  // m is in [0.5, 2). Compute log(m) = log(1 + (m-1)) directly via series.
  Real t = m - 1.0;  // t ∈ [-0.5, 1.0)
  Real t_pow = t;
  Real sum = 0.0;
  for (int k = 1; k <= 60; ++k) {
    Real prev = sum;
    Real term = t_pow / static_cast<Real>(k);
    if (k % 2 == 0) term = -term;
    sum += term;
    if (sum == prev) break;
    t_pow *= t;
  }
  return static_cast<Real>(e) * static_cast<Real>(0.6931471805599453) + sum;
}

// ── pow ──────────────────────────────────────────────────────────────────
Real math_pow(Real x, Real y) {
  if (x == 0.0) {
    if (y == 0.0) return 1.0;
    if (y < 0.0) return std::numeric_limits<Real>::infinity();
    return 0.0;
  }
  if (x < 0.0 && std::floor(y) != y) {
    return std::numeric_limits<Real>::quiet_NaN();
  }
  // Use identity: x^y = exp(y * log(x))
  // However this only works for x > 0.
  if (x < 0.0) {
    // x is negative, y is integer.
    Real result = math_exp(y * math_log(-x));
    return (static_cast<long long>(y) % 2 == 0) ? result : -result;
  }
  return math_exp(y * math_log(x));
}

// ── sqrt ─────────────────────────────────────────────────────────────────
Real math_sqrt(Real x) {
  if (x < 0.0) return std::numeric_limits<Real>::quiet_NaN();
  if (x == 0.0) return 0.0;
  Real r = x;
  for (int iter = 0; iter < 30; ++iter) {
    Real nr = 0.5 * (r + x / r);
    if (math_abs(nr - r) < 1e-15) break;
    r = nr;
  }
  return r;
}

// ── tanh ─────────────────────────────────────────────────────────────────
Real math_tanh(Real x) {
  if (x > 20.0) return 1.0;
  if (x < -20.0) return -1.0;
  Real e2x = math_exp(2.0 * x);
  return (e2x - 1.0) / (e2x + 1.0);
}

// ── sigmoid ──────────────────────────────────────────────────────────────
Real math_sigmoid(Real x) {
  if (x < -40.0) return 0.0;
  if (x > 40.0) return 1.0;
  return 1.0 / (1.0 + math_exp(-x));
}

// ── sin (Taylor) ──────────────────────────────────────────────────────────
Real math_sin(Real x) {
  // Reduce to [-pi, pi]
  constexpr Real pi = 3.14159265358979323846;
  x = std::fmod(x, 2.0 * pi);
  if (x > pi) x -= 2.0 * pi;
  else if (x < -pi) x += 2.0 * pi;

  Real sum = x;
  Real term = x;
  for (int k = 1; k <= 20; ++k) {
    term *= -x * x / (static_cast<Real>((2*k) * (2*k+1)));
    Real prev = sum;
    sum += term;
    if (sum == prev) break;
  }
  return sum;
}

// ── cos (Taylor) ──────────────────────────────────────────────────────────
Real math_cos(Real x) {
  constexpr Real pi = 3.14159265358979323846;
  x = std::fmod(x, 2.0 * pi);
  if (x > pi) x -= 2.0 * pi;
  else if (x < -pi) x += 2.0 * pi;

  Real sum = 1.0;
  Real term = 1.0;
  for (int k = 1; k <= 20; ++k) {
    term *= -x * x / (static_cast<Real>((2*k-1) * (2*k)));
    Real prev = sum;
    sum += term;
    if (sum == prev) break;
  }
  return sum;
}

} // namespace haql
