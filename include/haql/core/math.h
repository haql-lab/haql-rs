#ifndef RESPIN_CORE_MATH_H
#define RESPIN_CORE_MATH_H

#include "haql/core/types.h"
#include <cmath>

namespace haql {

// ── Polynomial / series approximations (from-scratch, no libm dependency) ──
// These are used as the primary implementation and also serve as a fallback.

/// Compute exp(x) using a Taylor series with Horner form.
Real math_exp(Real x);

/// Compute log(1+x) for |x| < 1 using series.
Real math_log1p(Real x);

/// Natural logarithm via log1p decomposition.
Real math_log(Real x);

/// Power: x^y = exp(y * log(x)).
Real math_pow(Real x, Real y);

/// Square root via Newton-Raphson.
Real math_sqrt(Real x);

/// tanh via exp: tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
Real math_tanh(Real x);

/// Sigmoid: 1 / (1 + exp(-x))
Real math_sigmoid(Real x);

/// sin via Taylor series.
Real math_sin(Real x);

/// cos via Taylor series.
Real math_cos(Real x);

/// Absolute value.
inline Real math_abs(Real x) { return x < 0 ? -x : x; }

/// Minimum of two values.
inline Real math_min(Real a, Real b) { return a < b ? a : b; }

/// Maximum of two values.
inline Real math_max(Real a, Real b) { return a > b ? a : b; }

/// Clamp value to [lo, hi].
inline Real math_clamp(Real x, Real lo, Real hi) {
  return math_max(lo, math_min(x, hi));
}

} // namespace haql

#endif
