#include "haql/io/config.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace haql {

void Config::load(const std::string& path) {
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("Config::load: cannot open: " + path);
  }

  std::string line;
  Index lineno = 0;
  while (std::getline(file, line)) {
    ++lineno;
    // Strip leading/trailing whitespace.
    line.erase(0, line.find_first_not_of(" \t\r\n"));
    line.erase(line.find_last_not_of(" \t\r\n") + 1);

    // Skip empty lines and comments.
    if (line.empty() || line[0] == '#') continue;

    auto eq_pos = line.find('=');
    if (eq_pos == std::string::npos) {
      std::cerr << "Config warning: ignoring malformed line " << lineno
                << ": " << line << std::endl;
      continue;
    }

    std::string key = line.substr(0, eq_pos);
    std::string value = line.substr(eq_pos + 1);

    // Trim key.
    key.erase(0, key.find_first_not_of(" \t\r\n"));
    key.erase(key.find_last_not_of(" \t\r\n") + 1);

    // Trim value.
    value.erase(0, value.find_first_not_of(" \t\r\n"));
    value.erase(value.find_last_not_of(" \t\r\n") + 1);

    store_[key] = value;
  }
}

bool Config::has(const std::string& key) const {
  return store_.count(key) > 0;
}

Real Config::get_real(const std::string& key, Real default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  try {
    return std::stod(it->second);
  } catch (...) {
    throw std::runtime_error("Config: cannot parse key '" + key +
                             "' as Real: " + it->second);
  }
}

Index Config::get_index(const std::string& key, Index default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  try {
    long long val = std::stoll(it->second);
    if (val < 0) {
      throw std::runtime_error("Config: key '" + key + "' cannot be negative");
    }
    return static_cast<Index>(val);
  } catch (...) {
    throw std::runtime_error("Config: cannot parse key '" + key +
                             "' as Index: " + it->second);
  }
}

std::string Config::get_string(const std::string& key,
                                const std::string& default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  return it->second;
}

bool Config::get_bool(const std::string& key, bool default_val) const {
  auto it = store_.find(key);
  if (it == store_.end()) return default_val;
  std::string lower = it->second;
  std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
  if (lower == "true" || lower == "1" || lower == "yes") return true;
  if (lower == "false" || lower == "0" || lower == "no") return false;
  throw std::runtime_error("Config: cannot parse key '" + key +
                           "' as bool: " + it->second);
}

void Config::dump() const {
  for (const auto& [key, value] : store_) {
    std::cout << key << " = " << value << std::endl;
  }
}

} // namespace haql
