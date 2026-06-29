#ifndef RESPIN_CORE_TYPES_H
#define RESPIN_CORE_TYPES_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace haql {

/// Default floating point type used throughout the library.
using Real = double;

/// Index type for dimensions and sizes.
using Index = std::size_t;

/// Alias for 64-bit integer used in size computations.
using Size = std::size_t;

/// Saturating (non-throwing) checked cast between arithmetic types.
template <typename To, typename From,
          typename = std::enable_if_t<std::is_arithmetic_v<To> &&
                                      std::is_arithmetic_v<From>>>
constexpr To checked_cast(From value) {
  if constexpr (std::is_same_v<To, From>) {
    return value;
  } else if constexpr (std::is_integral_v<To> && std::is_integral_v<From>) {
    if (value < static_cast<From>(std::numeric_limits<To>::min()) ||
        value > static_cast<From>(std::numeric_limits<To>::max())) {
      throw std::overflow_error("checked_cast: value out of range for target type");
    }
    return static_cast<To>(value);
  } else {
    return static_cast<To>(value);
  }
}

/// Safe multiply: checks for overflow.
constexpr Size safe_mul(Size a, Size b) {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<Size>::max() / b) {
    throw std::overflow_error("safe_mul: integer overflow");
  }
  return a * b;
}

/// Safe add: checks for overflow.
constexpr Size safe_add(Size a, Size b) {
  if (b > std::numeric_limits<Size>::max() - a) {
    throw std::overflow_error("safe_add: integer overflow");
  }
  return a + b;
}

/// Cast size_t to Index safely.
inline Index to_index(std::size_t val) {
  return static_cast<Index>(val);
}

} // namespace haql

#endif
