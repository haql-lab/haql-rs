#ifndef RESPIN_IO_CONFIG_H
#define RESPIN_IO_CONFIG_H

#include "haql/core/types.h"
#include <string>
#include <unordered_map>

namespace haql {

/// Minimal key=value config parser (no JSON dependency).
/// Lines starting with '#' are comments.
class Config {
public:
  /// Load from file.
  /// Format: key = value  (one per line, '#' comments, blank lines ignored).
  void load(const std::string& path);

  /// Get a value as Real.
  [[nodiscard]] Real get_real(const std::string& key, Real default_val) const;

  /// Get a value as Index.
  [[nodiscard]] Index get_index(const std::string& key, Index default_val) const;

  /// Get a value as string.
  [[nodiscard]] std::string get_string(const std::string& key,
                                        const std::string& default_val) const;

  /// Get a value as bool.
  [[nodiscard]] bool get_bool(const std::string& key, bool default_val) const;

  /// Check if key exists.
  [[nodiscard]] bool has(const std::string& key) const;

  /// Dump all key-value pairs.
  void dump() const;

private:
  std::unordered_map<std::string, std::string> store_;
};

} // namespace haql

#endif
